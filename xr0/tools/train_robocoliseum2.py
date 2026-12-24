#!/usr/bin/env python3
"""Explicit-update DeepSpeed EEF64 training, independent of legacy JSON runner.

Launch with torchrun. Same topology resumes only from a published complete tag.
All ranks/microsteps have full, nonempty samples by GlobalUpdateSampler; the
whole-update denominator is therefore G * training_repeat, validated every step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import uuid

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import deepspeed
from accelerate import init_empty_weights

from mibot.models.VLA.XR0 import XR0
from mibot.robocoliseum2.checkpoint import load_base_strict
from mibot.robocoliseum2.data import sha256
from mibot.robocoliseum2.dataset import RoboColiseum2Dataset, RoboColiseum2Collate
from mibot.robocoliseum2.losses import scale_for_update
from mibot.robocoliseum2.sampling import GlobalUpdateSampler
from mibot.robocoliseum2.retention import prune_checkpoints


def write(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def code_sha():
    """Bind the training implementation and its repository dependencies."""
    digest = hashlib.sha256()
    root = Path(__file__).resolve().parents[1]
    paths = (
        "mibot/__init__.py",
        "mibot/models/__init__.py",
        "mibot/models/VLA/XR0.py",
        "mibot/models/VLM/qwen3vl.py",
        "mibot/models/runner/base_runner.py",
        "mibot/robocoliseum2/__init__.py",
        "mibot/robocoliseum2/checkpoint.py",
        "mibot/robocoliseum2/contract.py",
        "mibot/robocoliseum2/data.py",
        "mibot/robocoliseum2/dataset.py",
        "mibot/robocoliseum2/losses.py",
        "mibot/robocoliseum2/migration.py",
        "mibot/robocoliseum2/prompt.py",
        "mibot/robocoliseum2/retention.py",
        "mibot/robocoliseum2/sampling.py",
        "mibot/utils/__init__.py",
        "mibot/utils/io.py",
        "mibot/utils/model_utils.py",
        "tools/train_robocoliseum2.py",
    )
    for relative_path in sorted(paths):
        digest.update(relative_path.encode())
        digest.update((root / relative_path).read_bytes())
    return digest.hexdigest()


def save(engine, sampler, output, binding, rank, world):
    if (
        engine.global_steps
        != sampler.epoch * sampler.updates + sampler.consumed_updates
    ):
        raise RuntimeError("Checkpoint optimizer/sampler update counts disagree")
    tag = f"step_{engine.global_steps:09d}"
    path = output / tag
    # A complete existing tag is immutable; repeated final-save is harmless.
    status = [None]
    if rank == 0:
        status[0] = (
            "complete"
            if (path / "complete.json").exists()
            else "incomplete" if path.exists() else "new"
        )
    dist.broadcast_object_list(status, src=0)
    if status[0] == "complete":
        complete = json.loads((path / "complete.json").read_text())
        if (
            complete["binding"] != binding
            or complete["global_step"] != engine.global_steps
        ):
            raise ValueError("Existing complete checkpoint binding/step mismatch")
        return tag
    if status[0] == "incomplete":
        raise FileExistsError(f"Incomplete tag requires a fresh output/attempt: {path}")
    state = sampler.state_dict(index_sha256=binding["index_sha256"])
    stage_name = [".incomplete_" + tag + "_" + uuid.uuid4().hex if rank == 0 else None]
    dist.broadcast_object_list(stage_name, src=0)
    stage = output / stage_name[0]
    if (
        engine.save_checkpoint(
            str(output),
            tag=stage_name[0],
            client_state={"binding": binding, "sampler": state},
            save_latest=False,
        )
        is False
    ):
        raise RuntimeError("DeepSpeed checkpoint save failed")
    rng = dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(),
    )
    torch.save(rng, stage / f"rng_rank_{rank:05d}.pt")
    dist.barrier()
    if rank == 0:
        if any(not (stage / f"rng_rank_{r:05d}.pt").is_file() for r in range(world)):
            raise RuntimeError("Incomplete rank RNG files")
        write(
            stage / "complete.json",
            {
                "tag": tag,
                "global_step": engine.global_steps,
                "binding": binding,
                "sampler": state,
                "world_size": world,
                "save_scope": "DeepSpeed model/optimizer/scheduler + rank RNG + consumed sampler updates",
            },
        )
        stage.rename(path)
        latest = output / "latest.tmp"
        latest.write_text(tag + "\n")
        latest.replace(output / "latest")
        policy = binding["config"]["checkpoint_policy"]
        prune_checkpoints(
            output,
            binding=binding,
            keep_latest=policy["keep_latest"],
            protect_epochs=policy["protect_epochs"],
        )
    dist.barrier()
    return tag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--resume", help="Explicit complete checkpoint tag within output"
    )
    parser.add_argument(
        "--stop-after-updates",
        type=int,
        help="Short-run boundary; schedule remains the full configured epochs",
    )
    parser.add_argument(
        "--local_rank", type=int, default=int(os.environ.get("LOCAL_RANK", 0))
    )
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    required = {
        "base",
        "processor",
        "index",
        "stats",
        "epochs",
        "micro_batch",
        "accumulation",
        "training_repeat",
        "seed",
        "migration_seed",
        "lr",
        "betas",
        "weight_decay",
        "warmup_updates",
        "min_lr_ratio",
        "gradient_clip",
        "block_weights",
        "mse_coefficient",
        "workers",
        "episode_cache",
        "save_updates",
        "offload_optimizer",
        "attention",
        "memory_fraction",
        "expected_world_size",
        "checkpoint_policy",
        "log_updates",
    }
    if set(cfg) != required:
        raise ValueError(
            f"Explicit config keys required; missing={required-set(cfg)}, extra={set(cfg)-required}"
        )
    for key in (
        "epochs",
        "micro_batch",
        "accumulation",
        "training_repeat",
        "save_updates",
        "log_updates",
        "expected_world_size",
    ):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"Positive integer required: {key}")
    policy = cfg["checkpoint_policy"]
    if (
        set(policy) != {"keep_latest", "protect_epochs"}
        or type(policy["keep_latest"]) is not int
        or policy["keep_latest"] < 1
        or not isinstance(policy["protect_epochs"], list)
        or any(
            type(e) is not int or not 1 <= e <= cfg["epochs"]
            for e in policy["protect_epochs"]
        )
        or len(set(policy["protect_epochs"])) != len(policy["protect_epochs"])
    ):
        raise ValueError("Invalid complete-checkpoint retention policy")
    if args.resume and (
        not args.resume.startswith("step_")
        or not args.resume[5:].isdigit()
        or len(args.resume[5:]) < 9
    ):
        raise ValueError("Resume requires an explicit owned step tag")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        raise ValueError("Positive short-run update count required")
    deepspeed.init_distributed(dist_backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != cfg["expected_world_size"]:
        raise ValueError(
            "Allocated world size differs from the selected 32/64-card configuration"
        )
    torch.cuda.set_device(args.local_rank)
    if not 0 < cfg["memory_fraction"] <= 1:
        raise ValueError("CUDA process memory fraction must be within (0, 1]")
    torch.cuda.set_per_process_memory_fraction(cfg["memory_fraction"])
    seed = cfg["seed"] + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    if rank == 0:
        if args.output.exists() and not args.resume:
            raise FileExistsError("New runs require a fresh output directory")
        args.output.mkdir(parents=True, exist_ok=bool(args.resume))
    dist.barrier()
    dataset = RoboColiseum2Dataset(
        cfg["index"], cfg["stats"], episode_cache=cfg["episode_cache"]
    )
    sampler = GlobalUpdateSampler(
        len(dataset),
        rank=rank,
        world_size=world,
        micro_batch=cfg["micro_batch"],
        accumulation=cfg["accumulation"],
        seed=cfg["seed"],
    )
    total_updates = sampler.updates * cfg["epochs"]
    if not 0 <= cfg["warmup_updates"] < total_updates:
        raise ValueError("Warmup must be shorter than the full training schedule")
    base = Path(cfg["base"])
    binding = dict(
        config=cfg,
        code_sha256=code_sha(),
        index_sha256=sha256(cfg["index"]),
        stats_sha256=sha256(cfg["stats"]),
        base_manifest_sha256=sha256(base / "base_manifest.json"),
        processor_manifest_sha256=sha256(
            Path(cfg["processor"]) / "metadata_manifest.json"
        ),
        world_size=world,
        global_batch=sampler.global_batch,
        updates_per_epoch=sampler.updates,
        total_updates=total_updates,
        loss_reduction="sample_block_mean",
        FFT=False,
        state_normalization="none",
        augmentation=False,
        torch=torch.__version__,
        deepspeed=deepspeed.__version__,
        numpy=np.__version__,
    )
    if rank == 0:
        resolved = args.output / "resolved.json"
        if args.resume:
            if json.loads(resolved.read_text()) != binding:
                raise ValueError("Run config/code/assets/topology changed on resume")
        else:
            write(resolved, binding)
    with init_empty_weights(include_buffers=False):
        model = XR0(
            state_shape=(1, 64),
            action_shape=(30, 64),
            strict_inputs=True,
            base_config_path=str(base / "config.json"),
            attn_implementation=cfg["attention"],
            training_repeat=cfg["training_repeat"],
            enable_freq=False,
            async_train=False,
            loss_reduction="sample_block_mean",
            block_weights=cfg["block_weights"],
            mse_coefficient=cfg["mse_coefficient"],
        )
    model.vlm.tie_weights()
    inventory = json.loads((base / "tensor_inventory.json").read_text())
    migration = load_base_strict(
        model, base, inventory=inventory, seed=cfg["migration_seed"], verify_hashes=True
    )
    if rank == 0 and not args.resume:
        write(args.output / "migration.json", migration)
    # DeepSpeed BF16 creates its FP32 optimizer master parameters. ZeRO2 shards
    # states/gradients; optional CPU offload is for development memory limits.
    zero = dict(
        stage=2,
        contiguous_gradients=True,
        reduce_scatter=True,
        reduce_bucket_size=50_000_000,
        allgather_bucket_size=50_000_000,
    )
    if cfg["offload_optimizer"]:
        zero["offload_optimizer"] = dict(device="cpu", pin_memory=True)
    ds_config = dict(
        train_micro_batch_size_per_gpu=cfg["micro_batch"],
        gradient_accumulation_steps=cfg["accumulation"],
        train_batch_size=sampler.global_batch,
        bf16={"enabled": True},
        fp16={"enabled": False},
        zero_optimization=zero,
        optimizer={
            "type": "AdamW",
            "params": {
                "lr": cfg["lr"],
                "betas": cfg["betas"],
                "weight_decay": cfg["weight_decay"],
                "eps": 1e-8,
            },
        },
        gradient_clipping=cfg["gradient_clip"],
        steps_per_print=1000000,
        wall_clock_breakdown=False,
    )

    def scheduler_factory(optimizer):
        def scale(update):
            warmup = cfg["warmup_updates"]
            if update < warmup:
                return (update + 1) / max(warmup, 1)
            progress = min(1.0, (update - warmup) / max(total_updates - warmup, 1))
            return (
                cfg["min_lr_ratio"]
                + (1 - cfg["min_lr_ratio"]) * (1 + math.cos(math.pi * progress)) / 2
            )

        return torch.optim.lr_scheduler.LambdaLR(optimizer, scale)

    engine, _, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds_config,
        lr_scheduler=scheduler_factory,
    )
    if args.resume:
        complete = json.loads((args.output / args.resume / "complete.json").read_text())
        if complete["binding"] != binding:
            raise ValueError("Checkpoint binding mismatch")
        path, state = engine.load_checkpoint(
            str(args.output),
            tag=args.resume,
            load_optimizer_states=True,
            load_lr_scheduler_states=True,
        )
        if path is None or state["binding"] != binding:
            raise RuntimeError("Full checkpoint restore failed")
        sampler.load_state_dict(state["sampler"], index_sha256=binding["index_sha256"])
        if engine.global_steps != complete["global_step"]:
            raise ValueError("DeepSpeed restored update position mismatch")
        if (
            engine.global_steps
            != sampler.epoch * sampler.updates + sampler.consumed_updates
        ):
            raise ValueError("Restored optimizer/sampler update counts disagree")
        rng = torch.load(
            args.output / args.resume / f"rng_rank_{rank:05d}.pt",
            map_location="cpu",
            weights_only=False,
        )
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state(rng["cuda"])
    collate = RoboColiseum2Collate(cfg["processor"])
    started_step = engine.global_steps
    for epoch in range(sampler.epoch, cfg["epochs"]):
        sampler.set_epoch(epoch)
        loader_options = dict(
            batch_size=cfg["micro_batch"],
            sampler=sampler,
            num_workers=cfg["workers"],
            collate_fn=collate,
            pin_memory=True,
            drop_last=False,
            # DataLoader base_seed must not consume the CPU
            # RNG used by XR0's Beta timestep sampler on resume.
            generator=torch.Generator().manual_seed(cfg["seed"] + 100000 + rank),
        )
        if cfg["workers"] > 0:
            loader_options.update(prefetch_factor=2, persistent_workers=False)
        loader = DataLoader(dataset, **loader_options)
        engine.train()
        update_metrics = torch.zeros(11, device=engine.device, dtype=torch.float64)
        previous_end = time.monotonic()
        for batch in loader:
            began = time.monotonic()
            data_wait = began - previous_end
            sample_ids = batch.pop("sample_id").tolist()
            groups = batch.pop("norm_group")
            batch = {
                k: v.to(
                    engine.device,
                    dtype=torch.bfloat16 if v.is_floating_point() else v.dtype,
                    non_blocking=True,
                )
                for k, v in batch.items()
            }
            output = engine(batch, return_loss=True)
            expected = cfg["micro_batch"] * cfg["training_repeat"]
            if int(output["valid_samples"]) != expected:
                raise ValueError("Full-update denominator assumption violated")
            loss = scale_for_update(
                output["loss_numerator"],
                global_valid_samples=sampler.global_batch * cfg["training_repeat"],
                world_size=world,
                accumulation_divisor=cfg["accumulation"],
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            metric_values = [output["loss_numerator"].detach(), output["valid_samples"]]
            for name in ("arms", "hands", "waist", "base"):
                metric_values.extend(
                    [output[f"block_{name}_sum"], output[f"block_{name}_samples"]]
                )
            metric_values.append(batch["action_mask"].any(-1).sum())
            update_metrics += torch.stack(
                [value.to(dtype=torch.float64) for value in metric_values]
            )
            boundary = engine.is_gradient_accumulation_boundary()
            previous_step = engine.global_steps
            engine.backward(loss)
            engine.step()
            if boundary:
                if engine.global_steps != previous_step + 1:
                    raise RuntimeError("Optimizer update did not complete")
                sampler.mark_consumed(sampler.consumed_updates + 1)
            record = dict(
                step=engine.global_steps,
                epoch=epoch,
                consumed_updates=sampler.consumed_updates,
                sample_ids=sample_ids,
                groups=groups,
                loss=float(loss.detach()),
                update_boundary=boundary,
                lr=engine.get_lr(),
                seconds_forward_backward_step=time.monotonic() - began,
                seconds_data_wait=data_wait,
                blocks={
                    name: {
                        "sum": float(output[f"block_{name}_sum"]),
                        "samples": int(output[f"block_{name}_samples"]),
                    }
                    for name in ("arms", "hands", "waist", "base")
                },
                cuda_peak_bytes=torch.cuda.max_memory_allocated(),
            )
            if boundary:
                dist.all_reduce(update_metrics, op=dist.ReduceOp.SUM)
                expected_count = sampler.global_batch * cfg["training_repeat"]
                if int(update_metrics[1]) != expected_count:
                    raise RuntimeError("Whole-update global sample count mismatch")
                record["global_update"] = dict(
                    loss=float(update_metrics[0] / update_metrics[1]),
                    valid_repeated_samples=int(update_metrics[1]),
                    source_valid_frames=int(update_metrics[-1]),
                    blocks={
                        name: {
                            "mean": float(
                                update_metrics[2 + 2 * i]
                                / update_metrics[3 + 2 * i].clamp_min(1)
                            ),
                            "samples": int(update_metrics[3 + 2 * i]),
                        }
                        for i, name in enumerate(("arms", "hands", "waist", "base"))
                    },
                )
                update_metrics.zero_()
            stop = (
                boundary
                and args.stop_after_updates is not None
                and engine.global_steps - started_step >= args.stop_after_updates
            )
            should_log = (
                engine.global_steps <= 8
                or engine.global_steps % cfg["log_updates"] == 0
                or stop
                or (boundary and sampler.consumed_updates == sampler.updates)
            )
            if should_log:
                with (args.output / f"rank_{rank:05d}.jsonl").open("a") as stream:
                    stream.write(json.dumps(record) + "\n")
            if boundary:
                if rank == 0 and should_log:
                    print("UPDATE", json.dumps(record), flush=True)
                if engine.global_steps % cfg["save_updates"] == 0 or stop:
                    save(engine, sampler, args.output, binding, rank, world)
                if stop:
                    dist.barrier()
                    dist.destroy_process_group()
                    return
            previous_end = time.monotonic()
        if sampler.consumed_updates != sampler.updates:
            raise RuntimeError("Epoch ended before all padded global updates")
        save(engine, sampler, args.output, binding, rank, world)
    dist.barrier()
    if rank == 0:
        write(
            args.output / "training_complete.json",
            dict(
                global_step=engine.global_steps,
                expected_updates=total_updates,
                epochs=cfg["epochs"],
                binding=binding,
            ),
        )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
