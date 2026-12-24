"""Explicit 32-to-64 migration; never prefix-copy action semantics."""

from __future__ import annotations

import math

import torch

EEF_MAP = list(
    zip(list(range(6)) + list(range(14, 20)), list(range(6)) + list(range(7, 13)))
)
STATE_MAP = list(
    zip(
        list(range(7, 13)) + list(range(21, 27)) + [6, 20],
        list(range(6)) + list(range(7, 13)) + [22, 42],
    )
)


def migrate_state_dict(source, *, seed=42):
    """Return a new state dict and audit; source tensors remain unmodified.

    Callers must still compare every key/shape against the instantiated target.
    This implements the audited local source layout, not an arbitrary HF model.
    """
    roots = {
        "state_projector.layers.0.weight",
        "action_projector.layers.0.weight",
        "action_output_layer.layers.0.weight",
        "action_output_layer.layers.2.weight",
    }
    prefix = "model." if all("model." + k in source for k in roots) else ""
    if not all(prefix + k in source for k in roots):
        raise ValueError("Missing audited projection tensors")
    names = {k: prefix + k for k in roots}
    state, action = (
        source[names["state_projector.layers.0.weight"]],
        source[names["action_projector.layers.0.weight"]],
    )
    a, b = (
        source[names["action_output_layer.layers.0.weight"]],
        source[names["action_output_layer.layers.2.weight"]],
    )
    hidden = state.shape[0]
    if (
        state.shape != (hidden, 32)
        or action.shape != (hidden, 32)
        or a.shape != (32, hidden)
        or b.shape != (32, 32)
    ):
        raise ValueError(
            "Source projection layout is not the audited 32-dimensional architecture"
        )
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def initialized(shape, ref):
        bound = 1 / math.sqrt(shape[1])
        return (
            torch.empty(shape, dtype=torch.float32)
            .uniform_(-bound, bound, generator=generator)
            .to(ref.dtype)
        )

    new_state = initialized((hidden, 64), state)
    new_action = initialized((hidden, 64), action)
    new_a = initialized((64, hidden), a)
    new_b = initialized((64, 64), b)
    for old, new in STATE_MAP:
        new_state[:, new] = state[:, old]
    for old, new in EEF_MAP:
        new_action[:, new] = action[:, old]
        new_b[new, :32] = b[old]
        new_b[new, 32:] = 0
    new_a[:32] = a
    updated = {
        "state_projector.layers.0.weight": new_state,
        "action_projector.layers.0.weight": new_action,
        "action_output_layer.layers.0.weight": new_a,
        "action_output_layer.layers.2.weight": new_b,
    }
    result = dict(source)
    report = {
        "schema": "xr0_eef64_migration_v1",
        "seed": seed,
        "state_mapping": STATE_MAP,
        "eef_mapping": EEF_MAP,
        "physical_model_equivalence_claimed": False,
        "tensors": {},
    }
    for key, value in updated.items():
        full = names[key]
        result[full] = value
        report["tensors"][full] = {
            "source_shape": list(source[full].shape),
            "target_shape": list(value.shape),
        }
    return result, report
