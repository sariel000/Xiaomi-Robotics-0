# Copyright (C) 2026 Xiaomi Corporation.
"""Load training registries on demand, keeping CPU data tools independent."""

from importlib import import_module

__all__ = ["BaseDataModule", "MIMODEL", "BaseRunner", "XR0"]


def __getattr__(name):
    if name == "BaseDataModule":
        return getattr(import_module("mibot.data"), name)
    if name in {"MIMODEL", "BaseRunner", "XR0"}:
        return getattr(import_module("mibot.models"), name)
    # Preserve explicitly requested legacy IO exports without eagerly importing
    # Lightning, DeepSpeed, or the VLM when importing a small data utility.
    module = import_module("mibot.utils.io")
    if hasattr(module, name):
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
