"""Offline strict loading of the immutable, fully inventoried XR0 base."""

from __future__ import annotations

import json
from pathlib import Path

from safetensors import safe_open
import torch

from .data import sha256
from .migration import migrate_state_dict

TIED_ALIASES = {"vlm.lm_head.weight": "vlm.model.language_model.embed_tokens.weight"}


def tied_aliases(model, expected):
    """Prove the single HF-omitted tied tensor; no general missing-key bypass."""
    aliases = {}
    if "vlm.lm_head.weight" not in expected:
        head = model.vlm.lm_head.weight
        embedding = model.vlm.get_input_embeddings().weight
        if not model.vlm.config.tie_word_embeddings or head is not embedding:
            raise ValueError("Omitted lm_head requires a proven tied input embedding")
        if TIED_ALIASES["vlm.lm_head.weight"] not in expected:
            raise ValueError("Tied embedding source tensor missing")
        aliases = TIED_ALIASES.copy()
    return aliases


def compare_inventory(model, inventory, *, migrated=False):
    actual = model.state_dict()
    expected = inventory.get("tensors", inventory)
    aliases = tied_aliases(model, expected)
    expected = {
        **expected,
        **{alias: expected[source] for alias, source in aliases.items()},
    }
    missing, extra = sorted(set(actual) - set(expected)), sorted(
        set(expected) - set(actual)
    )
    changes = (
        {
            "state_projector.layers.0.weight": [1024, 64],
            "action_projector.layers.0.weight": [1024, 64],
            "action_output_layer.layers.0.weight": [64, 1024],
            "action_output_layer.layers.2.weight": [64, 64],
        }
        if migrated
        else {}
    )
    wrong = {
        key: dict(
            model=list(value.shape),
            checkpoint=expected[key]["shape"],
            required=changes.get(key, expected[key]["shape"]),
        )
        for key, value in actual.items()
        if key in expected
        and list(value.shape) != changes.get(key, expected[key]["shape"])
    }
    if missing or extra or wrong:
        raise ValueError(
            f"Strict checkpoint coverage failed: missing={missing}, extra={extra}, shapes={wrong}"
        )
    return {
        "keys": len(actual),
        "serialized_keys": len(inventory.get("tensors", inventory)),
        "proven_tied_aliases": aliases,
        "missing": missing,
        "extra": extra,
        "wrong_shapes": wrong,
        "migration_shapes": changes,
        "nonpersistent_buffers": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "is_meta": value.is_meta,
            }
            for name, value in model.named_buffers()
            if name not in actual
        },
    }


def load_base_strict(model, base, *, inventory, seed=42, verify_hashes=True):
    """Assign CPU mmap tensors then migrate four projections; no strict=False."""
    base = Path(base)
    compare_inventory(model, inventory, migrated=True)
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if set(index) != set(inventory.get("tensors", inventory)):
        raise ValueError("Base index/inventory keys mismatch")
    manifest = json.loads((base / "base_manifest.json").read_text())
    files = manifest["files"]
    # Inventory creation verifies source LFS SHA; loading rechecks immutable bytes.
    if isinstance(files, list):
        files = {f.get("path", f.get("name")): f for f in files}
    if manifest.get("status") != "download_verified":
        raise ValueError("Fully verified base manifest required")
    if verify_hashes:
        for name, expected in files.items():
            path = base / name
            if (
                path.stat().st_size != expected["bytes"]
                or sha256(path) != expected["sha256"]
            ):
                raise ValueError(f"Base asset bytes/SHA changed: {name}")
    weights = {}
    for file in sorted(set(index.values())):
        expected = files[file]
        with safe_open(base / file, framework="pt", device="cpu") as stream:
            for key in stream.keys():
                if index.get(key) != file or key in weights:
                    raise ValueError("Invalid shard key binding")
                weights[key] = stream.get_tensor(key)
    migrated, report = migrate_state_dict(weights, seed=seed)
    aliases = tied_aliases(model, inventory.get("tensors", inventory))
    for alias, source in aliases.items():
        migrated[alias] = migrated[source]
    result = model.load_state_dict(migrated, strict=True, assign=True)
    model.vlm.tie_weights()
    if result.missing_keys or result.unexpected_keys:
        raise AssertionError("Strict loading returned incompatible keys")
    if any(p.is_meta for p in model.parameters()) or any(
        b.is_meta for b in model.buffers()
    ):
        raise ValueError("Model contains unmaterialized parameters or buffers")
    report.update(
        keys_loaded=len(migrated),
        strict=True,
        hashes_rechecked=verify_hashes,
        inventory_sha256=sha256(base / "tensor_inventory.json"),
        proven_tied_aliases=aliases,
    )
    return report
