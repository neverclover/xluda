"""Workaround for wedged Windows WMI causing Python 3.13 platform.platform() hangs inside Blender."""

import os

if os.name == "nt":
    try:
        import platform

        platform._wmi = None  # type: ignore[attr-defined]
    except Exception:
        pass
