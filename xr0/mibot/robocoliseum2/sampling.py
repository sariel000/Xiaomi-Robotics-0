"""Full global-update padding; checkpoints record consumed updates, not prefetch."""

from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class GlobalUpdateSampler(Sampler):
    def __init__(self, size, *, rank, world_size, micro_batch, accumulation=1, seed=42):
        for name, value in (
            ("size", size),
            ("world_size", world_size),
            ("micro_batch", micro_batch),
            ("accumulation", accumulation),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("Invalid rank")
        self.size, self.rank, self.world_size = size, rank, world_size
        self.micro_batch, self.accumulation, self.seed = micro_batch, accumulation, seed
        self.global_batch = world_size * micro_batch * accumulation
        self.updates = (size + self.global_batch - 1) // self.global_batch
        self.epoch, self.consumed_updates = 0, 0

    def set_epoch(self, epoch):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        if epoch != self.epoch:
            self.consumed_updates = 0
        self.epoch = epoch

    def __iter__(self):
        order = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch])
        ).permutation(self.size)
        total = self.updates * self.global_batch
        padded = np.resize(order, total).reshape(
            self.updates, self.accumulation, self.world_size, self.micro_batch
        )
        local = padded[self.consumed_updates :, :, self.rank, :].reshape(-1)
        # Intentionally do not mutate progress here: the data loader may prefetch.
        yield from map(int, local)

    def __len__(self):
        return (
            (self.updates - self.consumed_updates)
            * self.accumulation
            * self.micro_batch
        )

    def mark_consumed(self, completed_updates):
        if (
            type(completed_updates) is not int
            or not self.consumed_updates <= completed_updates <= self.updates
        ):
            raise ValueError("Invalid consumed-update position")
        self.consumed_updates = completed_updates

    def state_dict(self, *, index_sha256):
        if len(index_sha256) != 64:
            raise ValueError("Index SHA256 required")
        return {
            "schema": "xr0_global_update_sampler_v1",
            "size": self.size,
            "world_size": self.world_size,
            "micro_batch": self.micro_batch,
            "accumulation": self.accumulation,
            "seed": self.seed,
            "epoch": self.epoch,
            "consumed_updates": self.consumed_updates,
            "index_sha256": index_sha256,
            "numpy_version": np.__version__,
            "augmentation_replay": False,
        }

    def load_state_dict(self, state, *, index_sha256):
        expected = self.state_dict(index_sha256=index_sha256)
        for key in (
            "schema",
            "size",
            "world_size",
            "micro_batch",
            "accumulation",
            "seed",
            "index_sha256",
            "numpy_version",
        ):
            if state[key] != expected[key]:
                raise ValueError(f"Sampler resume mismatch: {key}")
        self.set_epoch(state["epoch"])
        self.consumed_updates = 0
        self.mark_consumed(state["consumed_updates"])
