"""Opt-in device helpers for Dynamo callers.

This module never imports torch, installs a hook, or overrides Tensor.is_cuda.
Pass the returned function or device string directly to the caller that needs it::

    get_index = make_get_device_index_fn(default_index=1)
    index = get_index("cuda")                           # 1
    device = build_non_mutating_device_alias("cuda:2")  # "xpu:2"
    alias = build_non_mutating_device_alias("musa:3", map_all=True)  # "xpu:3"

Boolean indices follow Python's integer convention (False = 0, True = 1).
A supplied resolver's return value goes through int(). Ordinary exceptions
from the resolver or conversion fall back to the locally validated index.

The compatibility report inspects a supplied module without probing hardware.
Only an explicit ``with temporary_patch_context(obj, name, value):`` changes an
attribute. Use it on a controlled object, since other users of that object can
see the replacement for the duration of the block.

Run the complete CPU-only suite from the repository root::

    python -B -m unittest discover -s tests/esimd_bridge -p "test_dynamo_helpers.py" -v
"""
from __future__ import annotations

import re
from contextlib import contextmanager
from typing import Optional


_GPU_TYPES = ("cuda", "xpu", "musa")


def _parse_device(value: str) -> tuple[str, Optional[int]]:
    if not isinstance(value, str):
        raise TypeError("expected a device string")
    match = re.fullmatch(r"([a-z][a-z0-9_]*)(?::([0-9]+))?", value.strip().lower())
    if match is None:
        raise ValueError(f"invalid device string: {value!r}")
    kind, digits = match.groups()
    return kind, int(digits) if digits is not None else None


def normalize_device_index(device, default_index: int = 0) -> int:
    """Resolve an integer, CUDA/XPU/MUSA string, or device-like object's index.

    None, negative integer arguments, and omitted indices use default_index.
    False and True, including in device.index, return plain integers 0 and 1.
    An explicit string index must consist entirely of decimal digits.
    """
    if device is None:
        return default_index
    if isinstance(device, int):
        return int(device) if device >= 0 else default_index
    if isinstance(device, str):
        kind, index = _parse_device(device)
        if kind not in _GPU_TYPES:
            raise ValueError(f"unsupported device type: {kind!r}")
    else:
        try:
            index = device.index
        except AttributeError:
            raise TypeError("expected a device with an index attribute") from None

    if index is None:
        return default_index
    if not isinstance(index, int):
        raise TypeError("device.index must be an integer or None")
    return int(index)


def make_get_device_index_fn(underlying_fn=None, default_index: int = 0):
    """Create a read-only index resolver without changing any module globals.

    Validate inputs before delegation. If the supplied function fails or its
    result cannot be converted to int, use the locally resolved index.
    """

    def wrapper(device=None) -> int:
        """Resolve a device index without changing module state."""
        fallback = normalize_device_index(device, default_index)
        if underlying_fn is None:
            return fallback
        try:
            return int(underlying_fn(device))
        except Exception:
            return fallback

    wrapper.__name__ = "_get_device_index"
    if underlying_fn is not None:
        wrapper.__wrapped__ = underlying_fn
    return wrapper


def build_non_mutating_device_alias(
    device_value, target_type: str = "xpu", map_all: bool = False
) -> str:
    """Translate CUDA strings to a bare target type with the same optional index.

    None returns the bare target. Target strings are normalized as well.
    With map_all=True, XPU and MUSA are also translated. Other explicit
    device types such as CPU are preserved verbatim in either mode.
    """
    target, target_index = _parse_device(target_type)
    if target_index is not None:
        raise ValueError("target_type must be a device type without an index")
    if device_value is None:
        return target
    kind, index = _parse_device(device_value)
    if kind not in ("cuda", target) and not (map_all and kind in _GPU_TYPES):
        return device_value
    return target if index is None else f"{target}:{index}"


def build_compatibility_report(torch_like, *, eager_first: bool = True) -> dict:
    """Describe the supplied API. cuda_available_attr checks callability only."""
    try:
        version = str(getattr(torch_like, "__version__", "unknown"))
    except Exception:
        version = "unknown"
    try:
        has_xpu = hasattr(torch_like, "xpu")
    except Exception:
        has_xpu = False
    try:
        cuda_available_attr = callable(torch_like.cuda.is_available)
    except Exception:
        cuda_available_attr = False

    return {
        "torch_version": version,
        "has_xpu_attr": has_xpu,
        "cuda_available_attr": cuda_available_attr,
        "compile_mode": "eager_first" if eager_first else "custom_ops",
        "dynamo_policy": "minimal_non_lying_no_is_cuda_spoof",
        "supports_tensor_is_cuda_override": False,
    }


@contextmanager
def temporary_patch_context(target_obj, attr_name: str, new_value):
    """Yield new_value, then restore the original binding, including inheritance.

    A read-only property rejects the assignment before the block is entered.
    """
    namespace = getattr(target_obj, "__dict__", {})
    had_local = attr_name in namespace
    missing = object()
    # Direct lookup keeps the original descriptor (e.g. a staticmethod) intact.
    old_val = namespace[attr_name] if had_local else getattr(target_obj, attr_name, missing)
    setattr(target_obj, attr_name, new_value)
    created_local = not had_local and attr_name in namespace
    try:
        yield new_value
    finally:
        if created_local:
            # Remove a temporary shadow so future changes on the class are visible.
            if attr_name in namespace:
                delattr(target_obj, attr_name)
        elif old_val is not missing:
            # Slots and writable properties can store values outside __dict__.
            setattr(target_obj, attr_name, old_val)
        elif hasattr(target_obj, attr_name):
            delattr(target_obj, attr_name)
