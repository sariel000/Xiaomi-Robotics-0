"""Stateless per-request automatic XR0 control selection and binary responses."""

from dataclasses import asdict
import cProfile
import json
from pathlib import Path
import threading
import time

import numpy as np

from .prompt import messages
from .protocol import pack, unpack, parse_request
from .compat import adapt_request, adapt_result


class RoutedBackend:
    def __init__(
        self,
        router,
        codec_factory,
        predictor,
        *,
        execute_steps=30,
        ik_profile_dir=None,
        legacy_g1_relabel_120=False,
        ik_pool=None,
    ):
        if type(execute_steps) is not int or not 1 <= execute_steps <= 30:
            raise ValueError("Execution prefix must be within 1..30")
        self.router, self.codec_factory, self.predictor = (
            router,
            codec_factory,
            predictor,
        )
        self.ik_pool = ik_pool
        self.execute_steps = execute_steps
        self.legacy_g1_relabel_120 = legacy_g1_relabel_120
        self.ik_profile_dir = Path(ik_profile_dir) if ik_profile_dir else None
        if self.ik_profile_dir:
            self.ik_profile_dir.mkdir(parents=True, exist_ok=False)
        self._profiled = set()
        self._profile_guard = threading.Lock()

    def handle(self, request, *, session_id):
        if not isinstance(request, dict) or request.get("method") != "infer":
            raise ValueError("Official infer request required")
        params, compatibility = adapt_request(
            request["params"], legacy_g1_relabel_120=self.legacy_g1_relabel_120
        )
        adapted_request = dict(request, params=params)
        began = time.monotonic()
        route = self.router.select(params)
        parsed = parse_request(adapted_request, profile=route.profile)
        stages = dict(route_and_parse_ms=(time.monotonic() - began) * 1000)
        if parsed.terminal and "states" not in params:
            # Explicit control-plane probe, not an official consumable full
            # terminal. Identity/task/episode were validated above; no invented
            # zero actions or cross-session measured state are used.
            return dict(
                result=dict(ACK=True, episode_done=True),
                server_timing=dict(
                    session_id=session_id,
                    compatibility=compatibility,
                    control_selection=asdict(route),
                    model_forward_ms=0.0,
                    stages=stages,
                    terminal_response="control_probe_only_no_actions",
                ),
            )
        # A fresh codec owns its IK records/seeds for this request; nothing is
        # cached by episode number, task, session, or previous control mode.
        began = time.monotonic()
        codec = self.codec_factory(route.profile)
        stages["codec_construct_ms"] = (time.monotonic() - began) * 1000
        if (
            codec.p.norm_group != route.norm_group
            or codec.control["robot_model"] != route.ik_model
            or tuple(codec.sm) != route.state_mask
            or tuple(codec.am) != route.action_mask
        ):
            raise ValueError("Route/statistics/input mask/IK configuration disagree")
        if parsed.terminal:
            result, diagnostics = codec.terminal_hold(params)
            result.update(ACK=True, episode_done=True)
            model_ms = 0.0
        else:
            began = time.monotonic()
            observation = codec.observation(params)
            chat = messages(route.norm_group, parsed.instruction, parsed.images)
            stages["observation_and_prompt_ms"] = (time.monotonic() - began) * 1000
            began = time.monotonic()
            # Deliberately expose only model-allowed fields to a predictor.
            normalized = self.predictor(chat, observation.state, route.profile)
            model_ms = (time.monotonic() - began) * 1000
            physical = codec.denormalize(normalized)
            capture = False
            if self.ik_profile_dir:
                with self._profile_guard:
                    if route.profile not in self._profiled:
                        self._profiled.add(route.profile)
                        capture = True
            profiler = cProfile.Profile() if capture else None
            if capture:
                np.save(
                    self.ik_profile_dir / (route.profile + "_physical_action.npy"),
                    physical,
                )
                (
                    self.ik_profile_dir / (route.profile + "_observation.json")
                ).write_text(
                    json.dumps(
                        dict(
                            profile=route.profile,
                            params=params["states"],
                            robot_type=params["robot_type"],
                            ee_type=params.get("ee_type", ""),
                            execute_steps=self.execute_steps,
                        ),
                        default=lambda x: x.tolist(),
                    )
                )
            began = time.monotonic()
            try:
                if profiler:
                    profiler.enable()
                if self.ik_pool is None:
                    result, diagnostics = codec.result(
                        physical, observation, execute_steps=self.execute_steps
                    )
                    stages.update(ik_execution="in_process", ik_workers=0)
                else:
                    result, diagnostics, ik_timing = self.ik_pool.solve(
                        route.profile,
                        physical,
                        observation,
                        execute_steps=self.execute_steps,
                    )
                    stages.update(ik_timing)
            finally:
                if profiler:
                    profiler.disable()
                    profiler.dump_stats(
                        str(self.ik_profile_dir / (route.profile + ".prof"))
                    )
            stages["action_codec_ms"] = (time.monotonic() - began) * 1000
            stages["ik_profiled"] = capture
        channels = set(result) - {"history", "need_depth", "ACK", "episode_done"}
        if channels != set(route.output_channels):
            raise ValueError(
                "Result channels do not match this request's automatic route"
            )
        return {
            "result": adapt_result(result, compatibility),
            "server_timing": {
                "session_id": session_id,
                "compatibility": compatibility,
                "control_selection": asdict(route),
                "model_forward_ms": model_ms,
                "stages": stages,
                "terminal_response": "measured_state_hold" if parsed.terminal else None,
                "ik": diagnostics,
            },
        }

    def __call__(self, session_id, payload):
        try:
            return pack(self.handle(unpack(payload), session_id=session_id))
        except Exception as exc:
            return pack({"error": f"{type(exc).__name__}: {exc}"})
