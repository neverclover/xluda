"""Build, run, and verify the native C++/NVRTC CUDA 3DGS Rasterizer on Intel Arc A770."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

from PIL import Image
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_CPP = Path(__file__).resolve().parent / "app_3dgs_rasterizer.cpp"
INCLUDE_DIR = REPO_ROOT / "include"

DEFAULT_TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[3] / ".testbed")))
DEFAULT_BIN_DIR = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_LIB_DIR = DEFAULT_TESTBED / "build" / "obj"
DEFAULT_BUILD_DIR = DEFAULT_TESTBED / "build" / "frontier_apps"
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_frontier_3dgs"
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results" / "frontier_3dgs_faiss"
DEFAULT_PNG_OUT = DEFAULT_RESULTS_DIR / "3dgs_native_256.png"

VCVARS64_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
]


def find_vcvars64() -> Path:
    for cand in VCVARS64_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate Visual Studio 2022 vcvars64.bat")


def compile_native_3dgs(build_dir: Path, lib_dir: Path, force: bool = False) -> Dict[str, Any]:
    build_dir.mkdir(parents=True, exist_ok=True)
    exe_path = build_dir / "app_3dgs_rasterizer.exe"
    obj_path = build_dir / "app_3dgs_rasterizer.obj"

    if not force and exe_path.is_file() and exe_path.stat().st_mtime >= SRC_CPP.stat().st_mtime:
        return {"exe": str(exe_path), "rebuilt": False, "build_ms": 0.0}

    vcvars = find_vcvars64()
    bat_path = build_dir / "_build_3dgs.bat"
    libs = [
        str(lib_dir / "cudart64_12.lib"),
        str(lib_dir / "nvcuda.lib"),
        str(lib_dir / "nvrtc64_120_0.lib"),
    ]
    lib_str = " ".join(f'"{lp}"' for lp in libs)
    bat_text = (
        "@echo off\r\n"
        f'call "{vcvars}" >nul\r\n'
        "if errorlevel 1 exit /b %ERRORLEVEL%\r\n"
        f'cl.exe /nologo /O2 /std:c++20 /EHsc /MD /DWIN32_LEAN_AND_MEAN /DNOMINMAX /D_ENABLE_EXTENDED_ALIGNED_STORAGE '
        f'/I"{INCLUDE_DIR}" "{SRC_CPP}" /Fo:"{obj_path}" /Fe:"{exe_path}" /link {lib_str}\r\n'
        "exit /b %ERRORLEVEL%\r\n"
    )
    bat_path.write_bytes(bat_text.encode("ascii"))

    t0 = time.perf_counter()
    proc = subprocess.run(
        ["cmd.exe", "/d", "/c", str(bat_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(build_dir),
    )
    build_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        raise RuntimeError(
            f"MSVC compile failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return {"exe": str(exe_path), "rebuilt": True, "build_ms": round(build_ms, 2)}


def run_native_3dgs(
    build_dir: Path = DEFAULT_BUILD_DIR,
    bin_dir: Path = DEFAULT_BIN_DIR,
    lib_dir: Path = DEFAULT_LIB_DIR,
    png_out: Path = DEFAULT_PNG_OUT,
    iters: int = 100,
    force_build: bool = False,
) -> Dict[str, Any]:
    png_out.parent.mkdir(parents=True, exist_ok=True)
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    build_info = compile_native_3dgs(build_dir, lib_dir, force=force_build)
    exe_path = build_info["exe"]

    launcher = bin_dir / "cuda-a770-run.exe"
    if not launcher.is_file():
        launcher = DEFAULT_BIN_DIR / "cuda-a770-run.exe"

    env = os.environ.copy()
    env["CUDA_A770_CACHE_DIR"] = str(DEFAULT_CACHE_DIR)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"

    cmd = [
        str(launcher),
        "--bin-dir", str(bin_dir),
        exe_path,
        "--out", str(png_out),
        "--iters", str(iters),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    run_s = time.perf_counter() - t0

    metrics: Dict[str, Any] = {}
    for line in proc.stdout.splitlines():
        if line.startswith("JSON_METRICS="):
            raw_json = line[len("JSON_METRICS="):].strip()
            metrics = json.loads(raw_json)
            break

    # Verify rendered PNG with PIL
    png_info: Dict[str, Any] = {}
    if png_out.is_file():
        with Image.open(png_out) as img:
            arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
            png_info = {
                "exists": True,
                "size": list(img.size),
                "mean_rgb": [round(float(x), 4) for x in arr.mean(axis=(0, 1))],
                "std_rgb": round(float(arr.std()), 4),
            }
    else:
        png_info = {"exists": False}

    passed = (
        proc.returncode == 0
        and metrics.get("status") == "PASS"
        and metrics.get("mae", 1.0) < 1e-3
        and metrics.get("psnr_db", 0.0) > 65.0
        and png_info.get("exists", False)
        and png_info.get("std_rgb", 0.0) > 0.05
    )

    return {
        "status": "PASS" if passed else "FAIL",
        "exit_code": proc.returncode,
        "build": build_info,
        "run_s": round(run_s, 3),
        "metrics": metrics,
        "png": png_info,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & run native C++/NVRTC CUDA 3DGS rasterizer")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--force-build", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = run_native_3dgs(iters=args.iters, force_build=args.force_build)
    if args.json:
        out = dict(result)
        out.pop("stdout", None)
        out.pop("stderr", None)
        print(json.dumps(out, indent=2))
    else:
        print(result["stdout"])
        if result["stderr"].strip():
            print("STDERR:", result["stderr"], file=sys.stderr)
        print("PNG check:", result["png"])
        print("Status:", result["status"])
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
