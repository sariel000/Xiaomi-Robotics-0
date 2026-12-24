"""Masked sample/block loss terms with an explicit optimizer-update denominator."""

from __future__ import annotations

import torch

from .contract import BLOCKS, DIM


def sample_block_terms(pred, target, mask, *, block_weights=None):
    """Return differentiable numerator and detached counts, not a local mean.

    The training integration must reduce counts over ALL ranks and accumulation
    microsteps of an optimizer update before applying framework gradient scaling.
    This function deliberately performs no hidden distributed collectives.
    """
    if (
        pred.ndim != 3
        or pred.shape[-1] != DIM
        or pred.shape != target.shape
        or mask.shape != pred.shape
    ):
        raise ValueError("pred/target/mask require the same B,L,64 shape")
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError("Nonfinite loss inputs")
    if not torch.all((mask == 0) | (mask == 1)):
        raise ValueError("Mask must be binary")
    weights = (
        dict.fromkeys(BLOCKS, 1.0) if block_weights is None else dict(block_weights)
    )
    if set(weights) != set(BLOCKS) or any(
        not isinstance(w, (float, int)) or w <= 0 or not torch.isfinite(torch.tensor(w))
        for w in weights.values()
    ):
        raise ValueError(
            "Explicit positive finite weights required for all four blocks"
        )
    error = (pred.float() - target.float()).square()
    sample_sum = error.new_zeros(pred.shape[0])
    sample_weight = error.new_zeros(pred.shape[0])
    diagnostics = {}
    for name, dims in BLOCKS.items():
        valid = mask[:, :, dims].bool()
        count = valid.sum(dim=(1, 2))
        block_sum = torch.where(valid, error[:, :, dims], 0).sum(dim=(1, 2))
        mean = block_sum / count.clamp_min(1)
        present = count > 0
        sample_sum = sample_sum + weights[name] * mean
        sample_weight = sample_weight + weights[name] * present
        diagnostics[name] = {
            "sum": mean[present].sum().detach(),
            "samples": present.sum().detach(),
            "elements": count.sum().detach(),
        }
    valid_samples = sample_weight > 0
    # Channels outside BLOCKS must never silently contribute to a global count.
    active = torch.zeros(DIM, dtype=torch.bool, device=mask.device)
    for dims in BLOCKS.values():
        active[list(dims)] = True
    if mask[:, :, ~active].any():
        raise ValueError("Mask enables reserved action channels")
    terms = sample_sum / sample_weight.clamp_min(1)
    return terms[valid_samples].sum(), valid_samples.sum().detach(), diagnostics


def scale_for_update(
    numerator, *, global_valid_samples, world_size=1, accumulation_divisor=1
):
    """Compensate framework DDP mean and accumulation division exactly once.

    global_valid_samples is the whole optimizer-update count, not a microbatch
    count. The caller explicitly declares its framework's accumulation divisor.
    """
    count = torch.as_tensor(
        global_valid_samples, device=numerator.device, dtype=numerator.dtype
    )
    if count.numel() != 1 or not torch.isfinite(count) or count <= 0:
        raise ValueError("Whole-update valid sample count must be positive and finite")
    if (
        type(world_size) is not int
        or world_size < 1
        or type(accumulation_divisor) is not int
        or accumulation_divisor < 1
    ):
        raise ValueError("Invalid framework reduction factors")
    return numerator * (world_size * accumulation_divisor) / count
