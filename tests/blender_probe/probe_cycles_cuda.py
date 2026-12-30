"""Headless Blender 5.1 Cycles CUDA probe script.

Usage:
  "C:\\Program Files\\Blender Foundation\\Blender 5.1\\blender.exe" -b --factory-startup --python probe_cycles_cuda.py

Queries Cycles preferences `get_devices()`, checks whether CUDA devices appear
via `nvcuda.dll`, prints all detected devices, and attempts a minimal 128x128
8-sample Cycles render when a CUDA device is available.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path

import bpy  # type: ignore


def main() -> int:
    result = {
        "blender_version": bpy.app.version_string,
        "cuda_detected": False,
        "devices": [],
        "render_attempted": False,
        "render_ok": False,
        "render_seconds": None,
        "render_path": None,
        "error": None,
    }

    try:
        prefs = bpy.context.preferences
        cycles_addon = prefs.addons.get("cycles")
        if cycles_addon is None:
            result["error"] = "Cycles addon not available"
            print("PROBE_JSON=" + json.dumps(result))
            return 1

        cprefs = cycles_addon.preferences
        cprefs.compute_device_type = "CUDA"

        # Refresh device list across backends
        try:
            cprefs.refresh_devices()
        except Exception:
            pass
        try:
            dev_groups = cprefs.get_devices()
        except TypeError:
            dev_groups = cprefs.get_devices(None)

        flat_devices = []
        if isinstance(dev_groups, tuple):
            for grp in dev_groups:
                if grp:
                    flat_devices.extend(grp)
        elif hasattr(cprefs, "devices"):
            flat_devices = list(cprefs.devices)

        cuda_devices = []
        print("=== Blender Cycles Detected Devices ===")
        for d in flat_devices:
            info = {
                "name": getattr(d, "name", ""),
                "type": getattr(d, "type", ""),
                "id": getattr(d, "id", ""),
                "use": bool(getattr(d, "use", False)),
            }
            result["devices"].append(info)
            print(f"  type={info['type']:8s} | use={str(info['use']):5s} | name={info['name']} | id={info['id']}")
            if info["type"] == "CUDA":
                cuda_devices.append(d)

        result["cuda_detected"] = len(cuda_devices) > 0
        if not cuda_devices:
            print("[INFO] No CUDA devices detected by Cycles via nvcuda.dll")
            print("PROBE_JSON=" + json.dumps(result))
            return 0

        # Enable only CUDA devices for the minimal probe render
        for d in flat_devices:
            d.use = (getattr(d, "type", "") == "CUDA")

        scene = bpy.context.scene
        scene.render.engine = "CYCLES"
        scene.cycles.device = "GPU"
        scene.cycles.samples = 8
        scene.cycles.use_denoising = False
        scene.render.resolution_x = 128
        scene.render.resolution_y = 128
        scene.render.resolution_percentage = 100
        out_path = str(Path(tempfile.gettempdir()) / "cuda_a770_blender_probe.png")
        scene.render.filepath = out_path
        scene.render.image_settings.file_format = "PNG"

        result["render_attempted"] = True
        result["render_path"] = out_path
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        dt = time.perf_counter() - t0
        result["render_seconds"] = round(dt, 3)
        result["render_ok"] = os.path.isfile(out_path) and os.path.getsize(out_path) > 0
        print(f"[PASS] Minimal 128x128 8-sample Cycles CUDA render: {dt:.3f}s -> {out_path}")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(f"[FAIL] {result['error']}")

    print("PROBE_JSON=" + json.dumps(result))
    return 0 if (not result["error"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
