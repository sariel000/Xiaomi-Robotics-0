"""Actual offline XR0 EEF64 five-step Euler inference with strict input state."""

import json
from pathlib import Path
import threading

import numpy as np
import torch
from accelerate import init_empty_weights
from transformers import AutoProcessor

from mibot.models.VLA.XR0 import XR0

from .contract import inference_batch
from .data import sha256
from .inference_weights import read_export, load_export_strict


class XR0Predictor:
    def __init__(
        self,
        weights,
        *,
        device="cuda:0",
        memory_fraction=0.30,
        seed=42,
        base_assets=None,
        processor_assets=None,
        normalization_stats=None,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not 0 < memory_fraction <= 1:
            raise ValueError("CUDA inference and a memory fraction in (0,1] required")
        torch.cuda.set_device(self.device)
        torch.cuda.set_per_process_memory_fraction(memory_fraction, self.device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        self.manifest = read_export(weights)
        binding = self.manifest["training_binding"]
        cfg = binding["config"]
        base = Path(base_assets or cfg["base"])
        processor = Path(processor_assets or cfg["processor"])
        stats = Path(normalization_stats or cfg["stats"])
        self.normalization_stats = stats
        if (
            sha256(base / "config.json") != self.manifest["base_config_sha256"]
            or sha256(base / "tensor_inventory.json")
            != self.manifest["inventory_sha256"]
            or sha256(processor / "metadata_manifest.json")
            != binding["processor_manifest_sha256"]
            or sha256(stats) != binding["stats_sha256"]
        ):
            raise ValueError("Inference config/processor/inventory binding changed")
        processor_files = json.loads(
            (processor / "metadata_manifest.json").read_text()
        )["files"]
        if isinstance(processor_files, list):
            processor_files = {f.get("path", f.get("name")): f for f in processor_files}
        for name, expected in processor_files.items():
            if sha256(processor / name) != expected["sha256"]:
                raise ValueError("Inference processor asset SHA changed")
        self.processor = AutoProcessor.from_pretrained(
            processor, local_files_only=True, trust_remote_code=False
        )
        self.processor.tokenizer.padding_side = "right"
        with init_empty_weights(include_buffers=False):
            self.model = XR0(
                state_shape=(1, 64),
                action_shape=(30, 64),
                strict_inputs=True,
                base_config_path=str(base / "config.json"),
                attn_implementation="sdpa",
                num_steps=5,
                training_repeat=1,
                enable_freq=False,
                async_train=False,
                loss_reduction="sample_block_mean",
                block_weights=dict(arms=1.0, hands=1.0, waist=1.0, base=1.0),
                mse_coefficient=0.5,
            )
        self.model.vlm.tie_weights()
        load_export_strict(self.model, weights, self.manifest)
        self.model.to(device=self.device, dtype=torch.bfloat16).eval()
        self.lock = threading.Lock()
        self.calls = 0

    def __call__(self, chat, state, profile):
        # Serialize mutable tokenizer/model RNG use, never cache control state by
        # session/episode. The backend independently constructs each request codec.
        with self.lock, torch.inference_mode():
            inputs = self.processor.apply_chat_template(
                [chat],
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                padding=True,
                images_kwargs={"do_resize": False},
            )
            batch = inference_batch(
                inputs, np.asarray(state)[None], [profile], device=self.device
            )
            action = self.model(batch, return_loss=False)
            if action.shape != (1, 30, 64) or not torch.isfinite(action).all():
                raise ValueError("Actual model produced invalid EEF64 action")
            # Inactive flow noise is not a physical prediction; enforce the mask
            # after Euler integration before denormalization/control conversion.
            action = action.masked_fill(~batch["action_mask"], 0)
            self.calls += 1
            return action[0].float().cpu().numpy()
