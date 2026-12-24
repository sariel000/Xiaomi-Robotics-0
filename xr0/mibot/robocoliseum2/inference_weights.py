"""Owned ZeRO2 checkpoint -> standalone safetensors with explicit bindings."""

import json
from pathlib import Path
import uuid

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .checkpoint import TIED_ALIASES, tied_aliases
from .data import sha256

SHAPES64 = {
    "state_projector.layers.0.weight": [1024, 64],
    "action_projector.layers.0.weight": [1024, 64],
    "action_output_layer.layers.0.weight": [64, 1024],
    "action_output_layer.layers.2.weight": [64, 64],
}


def validate_weights(weights, inventory):
    expected = inventory.get("tensors", inventory)
    aliases = {a: s for a, s in TIED_ALIASES.items() if a not in expected}
    if set(weights) != set(expected) | set(aliases):
        raise ValueError("Checkpoint does not contain the full audited XR0 model")
    for name, value in weights.items():
        original = expected[aliases.get(name, name)]["shape"]
        if (
            not isinstance(value, torch.Tensor)
            or value.is_meta
            or list(value.shape) != SHAPES64.get(name, original)
        ):
            raise ValueError(f"Inference tensor type/shape mismatch: {name}")
        if not value.is_floating_point():
            raise ValueError(f"Unexpected nonfloating model parameter: {name}")
    for alias, source in aliases.items():
        a, b = weights[alias], weights[source]
        if (
            a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr()
            or a.storage_offset() != b.storage_offset()
            or a.stride() != b.stride()
        ):
            raise ValueError("Checkpoint omitted alias requires proven shared storage")
    return aliases


def export_checkpoint(checkpoint, output):
    checkpoint, output = Path(checkpoint), Path(output)
    if output.exists():
        raise FileExistsError(output)
    marker = checkpoint / "complete.json"
    complete = json.loads(marker.read_text())
    binding, step = complete["binding"], complete["global_step"]
    if complete["tag"] != checkpoint.name or checkpoint.name != f"step_{step:09d}":
        raise ValueError("Explicit complete checkpoint tag required")
    base = Path(binding["config"]["base"])
    if sha256(base / "base_manifest.json") != binding["base_manifest_sha256"]:
        raise ValueError("Base manifest changed")
    inventory = json.loads((base / "tensor_inventory.json").read_text())
    # Only our complete owned checkpoints are accepted. No optimizer is loaded.
    model_path = checkpoint / "mp_rank_00_model_states.pt"
    stored = torch.load(model_path, mmap=True, map_location="cpu", weights_only=False)
    if (
        stored["global_steps"] != step
        or stored["binding"] != binding
        or stored["sampler"] != complete["sampler"]
    ):
        raise ValueError("Checkpoint model/marker binding or progress mismatch")
    weights = stored["module"]
    aliases = validate_weights(weights, inventory)
    selected = {
        k: v.detach().contiguous() for k, v in weights.items() if k not in aliases
    }
    finite_elements = 0
    for value in selected.values():
        flat = value.reshape(-1)
        for chunk in flat.split(1_048_576):
            if not torch.isfinite(chunk).all():
                raise ValueError("Nonfinite checkpoint model weights")
        finite_elements += value.numel()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = output.parent / ("." + output.name + ".incomplete_" + uuid.uuid4().hex)
    stage.mkdir()
    weight_path = stage / "model.safetensors"
    save_file(selected, str(weight_path), metadata={"format": "pt", "xr0": "eef64"})
    manifest = dict(
        schema="xr0_eef64_inference_weights_v1",
        source_checkpoint=str(checkpoint),
        source_complete_sha256=sha256(marker),
        source_model_sha256=sha256(model_path),
        source_global_step=step,
        training_binding=binding,
        source_sampler=complete["sampler"],
        tensor_count=len(selected),
        model_state_keys=len(weights),
        proven_tied_aliases=aliases,
        finite_model_elements_checked=finite_elements,
        state_shape=[1, 64],
        action_shape=[30, 64],
        base_config_sha256=sha256(base / "config.json"),
        inventory_sha256=sha256(base / "tensor_inventory.json"),
        weights=dict(
            file="model.safetensors",
            bytes=weight_path.stat().st_size,
            sha256=sha256(weight_path),
        ),
        contains_optimizer=False,
        resumable_training_checkpoint=False,
    )
    (stage / "inference_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    (stage / "complete.json").write_text(
        json.dumps(
            dict(
                schema="xr0_inference_export_complete_v1",
                inference_manifest_sha256=sha256(stage / "inference_manifest.json"),
            ),
            indent=2,
        )
        + "\n"
    )
    stage.rename(output)
    return manifest


def read_export(path):
    path = Path(path)
    complete = json.loads((path / "complete.json").read_text())
    if (
        complete["schema"] != "xr0_inference_export_complete_v1"
        or sha256(path / "inference_manifest.json")
        != complete["inference_manifest_sha256"]
    ):
        raise ValueError("Complete inference manifest binding required")
    manifest = json.loads((path / "inference_manifest.json").read_text())
    if (
        manifest["schema"] != "xr0_eef64_inference_weights_v1"
        or manifest["weights"]["file"] != "model.safetensors"
    ):
        raise ValueError("XR0 standalone inference schema required")
    weight_path = path / "model.safetensors"
    if (
        weight_path.stat().st_size != manifest["weights"]["bytes"]
        or sha256(weight_path) != manifest["weights"]["sha256"]
    ):
        raise ValueError("Inference weights bytes/SHA mismatch")
    return manifest


def load_export_strict(model, path, manifest):
    weights = {}
    with safe_open(
        Path(path) / "model.safetensors", framework="pt", device="cpu"
    ) as stream:
        for name in stream.keys():
            weights[name] = stream.get_tensor(name)
    aliases = tied_aliases(model, weights)
    if aliases != manifest["proven_tied_aliases"]:
        raise ValueError("Standalone inference tied alias binding mismatch")
    for alias, source in aliases.items():
        weights[alias] = weights[source]
    model.load_state_dict(weights, strict=True, assign=True)
    model.vlm.tie_weights()
    if any(t.is_meta for t in (*model.parameters(), *model.buffers())):
        raise ValueError("Unmaterialized inference model tensor")
