"""Spawn-only CPU IK, with immutable configuration and request-local solver state."""

from concurrent.futures import ProcessPoolExecutor
import copy
import multiprocessing
import os
from pathlib import Path
import threading
import time

from .codec import XR0Codec
from .data import sha256


class CodecFactory:
    """Validate static assets once; clone prototypes without sharing native IK."""

    def __init__(
        self,
        binding,
        *,
        stats_path=None,
        stats_sha256=None,
        allow_unqualified_for_replay=False,
        qualified_profiles=()
    ):
        self.config = dict(
            binding=str(Path(binding).resolve()),
            stats_path=str(Path(stats_path).resolve()) if stats_path else None,
            stats_sha256=stats_sha256,
            allow_unqualified_for_replay=allow_unqualified_for_replay,
            qualified_profiles=tuple(qualified_profiles),
        )
        self.binding_sha = sha256(binding)
        self._prototypes = {}
        self._lock = threading.Lock()

    def __call__(self, profile):
        if sha256(self.config["binding"]) != self.binding_sha:
            raise ValueError("Runtime binding changed during serving")
        with self._lock:
            if profile not in self._prototypes:
                cfg = self.config
                self._prototypes[profile] = XR0Codec(
                    profile,
                    cfg["binding"],
                    stats_path=cfg["stats_path"],
                    stats_sha256=cfg["stats_sha256"],
                    allow_unqualified_for_replay=cfg["allow_unqualified_for_replay"],
                    qualification_profile=(
                        profile if profile in cfg["qualified_profiles"] else None
                    ),
                )
            return copy.deepcopy(self._prototypes[profile])


_factory = None


def _initialize(config, binding_sha):
    global _factory
    _factory = CodecFactory(**config)
    if _factory.binding_sha != binding_sha:
        raise ValueError("IK worker geometry differs from serving geometry")


def _ready():
    return os.getpid()


def _solve(profile, action, observation, execute_steps):
    began = time.monotonic()
    codec = _factory(profile)
    result, diagnostics = codec.result(action, observation, execute_steps=execute_steps)
    return (
        result,
        diagnostics,
        dict(
            ik_worker_pid=os.getpid(),
            ik_worker_compute_ms=(time.monotonic() - began) * 1000,
        ),
    )


class IKProcessPool:
    def __init__(self, factory, workers):
        if type(workers) is not int or not 1 <= workers <= 4:
            raise ValueError("IK worker count must be integer 1..4")
        self.config, self.binding_sha = factory.config, factory.binding_sha
        self.workers = workers
        self._executor = None
        self._lock = threading.Lock()
        self._closed = False

    def start(self):
        with self._lock:
            if self._closed:
                raise RuntimeError("IK pool is closed")
            if self._executor is None:
                self._executor = ProcessPoolExecutor(
                    max_workers=self.workers,
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize,
                    initargs=(self.config, self.binding_sha),
                )
                try:
                    for f in [
                        self._executor.submit(_ready) for _ in range(self.workers)
                    ]:
                        f.result()
                except BaseException:
                    self._executor.shutdown(wait=True, cancel_futures=True)
                    self._executor = None
                    raise
        return self

    def solve(self, profile, action, observation, *, execute_steps):
        self.start()
        began = time.monotonic()
        result, diagnostics, timing = self._executor.submit(
            _solve, profile, action, observation, execute_steps
        ).result()
        timing.update(
            ik_execution="spawn_process_pool",
            ik_workers=self.workers,
            ik_queue_and_ipc_ms=max(
                0.0, (time.monotonic() - began) * 1000 - timing["ik_worker_compute_ms"]
            ),
        )
        return result, diagnostics, timing

    def close(self):
        with self._lock:
            self._closed = True
            executor, self._executor = self._executor, None
        if executor:
            executor.shutdown(wait=True, cancel_futures=False)
