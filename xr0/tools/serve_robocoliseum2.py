#!/usr/bin/env python3
"""Independent XR0 EEF64 official WebSocket server with automatic routing."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import signal

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
from mibot.robocoliseum2.backend import RoutedBackend
from mibot.robocoliseum2.ik_pool import CodecFactory, IKProcessPool
from mibot.robocoliseum2.codec import XR0Codec
from mibot.robocoliseum2.kinematics.sdk import dependency_identity, BACKEND
from mibot.robocoliseum2.data import sha256
from mibot.robocoliseum2.predictor import XR0Predictor
from mibot.robocoliseum2.routing import TaskRouter
from mibot.robocoliseum2.transport import WebSocketTransport
from mibot.robocoliseum2.qualification import QualificationSuite
from mibot.robocoliseum2.evaluation import EvaluationScope, scope_health
from mibot.robocoliseum2.service_scope import ExtendedServiceScope


async def run(args):
    if args.client_managed_cases and not (
        args.evaluation_manifest or args.service_scope_manifest
    ):
        raise ValueError("Client-managed cases require a pinned evaluation manifest")
    if args.ik_profile_dir and args.ik_workers:
        raise ValueError(
            "cProfile capture requires --ik-workers 0; pooled timing is reported separately"
        )
    if args.replay_only and args.host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("Unqualified replay server must bind loopback")
    args.output.mkdir(parents=True, exist_ok=False)
    binding_sha = sha256(args.binding)
    # Fail geometry qualification before loading the large model.
    router = TaskRouter(args.routes)
    scope = (
        QualificationSuite(
            args.qualification_manifest,
            binding=args.binding,
            router=router,
            weights=args.weights,
        )
        if args.qualification_manifest
        else None
    )
    if args.evaluation_manifest:
        scope = EvaluationScope(
            args.evaluation_manifest,
            binding=args.binding,
            router=router,
            weights=args.weights,
        )
    if args.service_scope_manifest:
        scope = ExtendedServiceScope(
            args.service_scope_manifest,
            binding=args.binding,
            router=router,
            weights=args.weights,
        )
    scope_identity = scope_health(
        scope,
        qualification_manifest=args.qualification_manifest,
        evaluation_manifest=args.evaluation_manifest,
    )
    if args.service_scope_manifest:
        scope_identity.update(
            service_scope=scope.record,
            service_scope_manifest_sha256=sha256(args.service_scope_manifest),
        )
    if scope:
        if scope.record.get("ik_backend", BACKEND) != BACKEND:
            raise ValueError("Evaluation scope IK backend differs from production SDK")
        router = scope
    sdk_identity = dependency_identity()
    solver_bindings = {}
    for profile in scope.profiles if scope else ("g2_crsb90d_manip",):
        prepared_codec = XR0Codec(
            profile,
            args.binding,
            allow_unqualified_for_replay=args.replay_only,
            qualification_profile=scope.codec_profile(profile) if scope else None,
        )
        solver_bindings[profile] = {}
        for side, arm in prepared_codec.arms.items():
            arm._ensure_sdk()
            solver_bindings[profile][side] = arm.backend_identity
    predictor = XR0Predictor(
        args.weights,
        device=args.device,
        memory_fraction=args.memory_fraction,
        base_assets=args.base_assets,
        processor_assets=args.processor_assets,
        normalization_stats=args.stats,
    )
    stats = predictor.normalization_stats
    stats_sha = predictor.manifest["training_binding"]["stats_sha256"]
    if sha256(stats) != stats_sha:
        raise ValueError("Inference statistics differ from the training checkpoint")

    factory = CodecFactory(
        args.binding,
        stats_path=stats,
        stats_sha256=stats_sha,
        allow_unqualified_for_replay=args.replay_only,
        qualified_profiles=scope.profiles if scope else (),
    )
    if factory.binding_sha != binding_sha:
        raise ValueError("Runtime binding changed during startup")
    pool = IKProcessPool(factory, args.ik_workers) if args.ik_workers else None

    backend = RoutedBackend(
        router,
        factory,
        predictor,
        execute_steps=args.execute_steps,
        ik_profile_dir=args.ik_profile_dir,
        legacy_g1_relabel_120=args.legacy_g1_relabel_120,
        ik_pool=pool,
    )
    health = dict(
        adapter_release="XR0-RoboColiseum2-EEF64-v1",
        service="xr0_eef64",
        mode="auto",
        replay_only=args.replay_only,
        geometry_qualified=json.loads(args.binding.read_text())["qualified"],
        source_checkpoint=predictor.manifest["source_checkpoint"],
        source_global_step=predictor.manifest["source_global_step"],
        weights_sha256=predictor.manifest["weights"]["sha256"],
        stats_sha256=stats_sha,
        routes_sha256=router.sha,
        binding_sha256=binding_sha,
        execute_steps=args.execute_steps,
        horizon=30,
        euler_steps=5,
        ik_profile_dir=str(args.ik_profile_dir) if args.ik_profile_dir else None,
        model_inputs="current three RGB, official prompt, bound raw joint/hand/WBC waist state and profile identity text",
        task_name_is_model_feature=False,
        terminal_model_forward=False,
    )
    health.update(
        ik_execution="spawn_process_pool" if pool else "in_process",
        ik_workers=args.ik_workers,
        parallelism=args.parallelism,
        ik_backend=BACKEND,
        ik_dependency=sdk_identity,
        ik_solver_bindings=solver_bindings,
    )
    health.update(scope_identity)
    health["legacy_g1_relabel_120"] = args.legacy_g1_relabel_120
    health["case_audit_mode"] = (
        "client_managed" if args.client_managed_cases else "worker_markers"
    )
    transport = WebSocketTransport(
        backend,
        health=health,
        audit_dir=args.output / "requests",
        concurrency=args.parallelism,
        require_case_markers=not args.client_managed_cases,
    )
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)
    try:
        if pool:
            await asyncio.to_thread(pool.start)
        async with transport.serve(args.host, args.port):
            (args.output / "ready.json").write_text(json.dumps(health, indent=2) + "\n")
            print("XR0_WS_READY", json.dumps(health), flush=True)
            await stop.wait()
    finally:
        if pool:
            await asyncio.to_thread(pool.close)
    (args.output / "stopped.json").write_text(
        json.dumps(dict(model_calls=predictor.calls, graceful_shutdown=True)) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--base-assets", type=Path)
    parser.add_argument("--processor-assets", type=Path)
    parser.add_argument("--stats", type=Path)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19301)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--memory-fraction", type=float, default=0.30)
    parser.add_argument("--parallelism", type=int, choices=range(1, 9), default=8)
    parser.add_argument(
        "--client-managed-cases",
        action="store_true",
        help="Accept ordinary official clients within pinned evaluation scope, without worker audit markers",
    )
    parser.add_argument(
        "--ik-workers",
        type=int,
        choices=range(0, 5),
        default=4,
        help="Spawn CPU IK workers; 0 retains in-process diagnostic mode",
    )
    parser.add_argument("--execute-steps", type=int, default=30)
    parser.add_argument(
        "--ik-profile-dir",
        type=Path,
        help="Capture first codec result per profile for CPU profiling/replay",
    )
    # Preserve explicit support for the older tagged G1 numeric convention.
    parser.add_argument(
        "--legacy-g1-relabel-120",
        action="store_true",
        help="Dedicated old tagged-G1 service: 0..120 observations / 0..1 actions",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--replay-only",
        action="store_true",
        help="Allow unqualified geometry only for loopback request replay",
    )
    mode.add_argument(
        "--qualification-manifest",
        type=Path,
        help="Explicit pinned physical trial(s); geometry stays unqualified",
    )
    mode.add_argument(
        "--service-scope-manifest",
        type=Path,
        help="Pinned service-only extension of a previously qualified evaluation scope",
    )
    mode.add_argument(
        "--evaluation-manifest",
        type=Path,
        help="Pinned fixed suite with static and seven-profile evidence; geometry stays unqualified",
    )
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
