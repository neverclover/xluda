"""cuda_a770 — Layer B transparent Python CUDA -> Intel Arc A770 PyTorch XPU driver."""

from __future__ import annotations

import os

from .hook import disable, enable, get_state, is_enabled

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "enable",
    "disable",
    "is_enabled",
    "get_state",
]

_disable_raw = (os.environ.get("CUDA_A770_DISABLE") or "").strip().lower()
_auto_raw = (os.environ.get("CUDA_A770_AUTO_ENABLE") or "").strip().lower()
if _disable_raw not in ("1", "true", "on", "yes") and _auto_raw in ("1", "true", "on", "yes"):
    enable()
