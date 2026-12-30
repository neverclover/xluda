#!/usr/bin/env python3
"""Parallel prewarm of Blender Cycles' PTX cache for XLUDA's production studio scenario.

Cycles' largest OpenCL kernels (up to ~10 MB expanded OpenCL) take ~15-20 minutes to compile
serially in-process, exceeding scen_blender_studio's default 420 s timeout on a cold cache.
Once cached in .a770bin files, the studio scenario renders in ~9 s.

This script spawns independent worker processes (so oclocInvoke runs in parallel without the
per-process global mutex), each compiling disjoint kernels into the target cache directory via
cuda_a770_ptx.dll's a770_ptx_compile_single_entry export, then verifies that a second load
hits the persistent cache. Keys match Blender's own lazy single-entry compilation because
CUDA_A770_PTX_TARGET_SM=87 matches blender.exe's auto compute-cap profile, and dev/ext/fp64/salt
defaults match nvcuda.cpp's lazy loader.

Run with Blender's bundled Python (has zstandard) or pass --ptx <decompressed compute_75.ptx>.
"""
from __future__ import annotations

import argparse
import ctypes as C
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

STUDIO_KERNELS = [
    "kernel_gpu_integrator_shade_surface",
    "kernel_gpu_integrator_shade_shadow",
    "kernel_gpu_integrator_shade_background",
    "kernel_gpu_integrator_shade_light_forward",
    "kernel_gpu_integrator_intersect_shadow",
    "kernel_gpu_integrator_intersect_closest",
    "kernel_gpu_integrator_init_from_camera",
    "kernel_gpu_integrator_compact_shadow_states",
    "kernel_gpu_integrator_terminated_shadow_paths_array",
    "kernel_gpu_integrator_compact_shadow_paths_array",
    "kernel_gpu_integrator_sorted_paths_array",
    "kernel_gpu_integrator_queued_shadow_paths_array",
    "kernel_gpu_integrator_queued_paths_array",
    "kernel_gpu_integrator_reset",
    "kernel_gpu_prefix_sum",
]


def load_ptx_bytes(args) -> bytes:
    if args.ptx:
        return pathlib.Path(args.ptx).read_bytes()
    zst = pathlib.Path(args.blender_lib) / "kernel_compute_75.ptx.zst"
    if not zst.is_file():
        raise FileNotFoundError(f"Cycles PTX archive not found: {zst} (pass --ptx explicitly)")
    try:
        import zstandard as zstd  # type: ignore
        return zstd.ZstdDecompressor().decompress(zst.read_bytes())
    except ImportError:
        pass
    zstd_exe = shutil.which("zstd") or shutil.which("zstd.exe")
    if zstd_exe:
        r = subprocess.run([zstd_exe, "-d", "-c", str(zst)], capture_output=True, timeout=120)
        if r.returncode == 0 and r.stdout:
            return r.stdout
    raise RuntimeError(
        "Cannot decompress .ptx.zst (no zstandard module or zstd CLI). "
        "Re-run with Blender's python.exe or pass --ptx <decompressed PTX>."
    )


def setup_ptx_dll(bin_dir: pathlib.Path):
    os.add_dll_directory(str(bin_dir))
    oneapi_bin = pathlib.Path(os.environ.get("ONEAPI_ROOT", r"C:\Program Files (x86)\Intel\oneAPI")) / "compiler" / "latest" / "bin"
    for d in (oneapi_bin, oneapi_bin.parent / "compiler", pathlib.Path(r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin")):
        if d.is_dir():
            os.add_dll_directory(str(d))
    dll = C.CDLL(str(bin_dir / "cuda_a770_ptx.dll"))
    dll.a770_ptx_compile_single_entry.argtypes = [
        C.c_void_p, C.c_size_t, C.c_char_p, C.c_char_p, C.c_char_p,
        C.POINTER(C.c_void_p), C.c_char_p, C.c_size_t,
    ]
    dll.a770_ptx_compile_single_entry.restype = C.c_int32
    dll.a770_compiled_get_binary.argtypes = [C.c_void_p, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t), C.POINTER(C.c_int32)]
    dll.a770_compiled_get_binary.restype = C.c_int32
    dll.a770_compiled_was_cache_hit.argtypes = [C.c_void_p]
    dll.a770_compiled_was_cache_hit.restype = C.c_int32
    dll.a770_compiled_destroy.argtypes = [C.c_void_p]
    dll.a770_compiled_destroy.restype = None
    return dll


def compile_one(dll, ptx_ptr, ptx_len, name: str) -> dict:
    t0 = time.perf_counter()
    err = C.create_string_buffer(8192)
    mod = C.c_void_p()
    rc = dll.a770_ptx_compile_single_entry(ptx_ptr, ptx_len, name.encode("ascii"), b"dg2", None, C.byref(mod), err, 8192)
    dt = time.perf_counter() - t0
    bsize = 0
    first_hit = -1
    second_hit = -1
    ok = False
    msg = ""
    if rc == 0 and mod.value:
        first_hit = dll.a770_compiled_was_cache_hit(mod)
        out_data = C.c_void_p()
        bsize_c = C.c_size_t(0)
        is_spirv = C.c_int32(0)
        dll.a770_compiled_get_binary(mod, C.byref(out_data), C.byref(bsize_c), C.byref(is_spirv))
        bsize = int(bsize_c.value)
        dll.a770_compiled_destroy(mod)

        mod2 = C.c_void_p()
        err2 = C.create_string_buffer(8192)
        rc2 = dll.a770_ptx_compile_single_entry(ptx_ptr, ptx_len, name.encode("ascii"), b"dg2", None, C.byref(mod2), err2, 8192)
        if rc2 == 0 and mod2.value:
            second_hit = dll.a770_compiled_was_cache_hit(mod2)
            dll.a770_compiled_destroy(mod2)
        ok = (rc2 == 0 and bsize > 0 and second_hit == 1)
        if not ok:
            msg = f"cache verify failed: rc2={rc2} second_hit={second_hit} bsize={bsize}"
    else:
        msg = f"rc={rc}: {err.value.decode('utf-8', errors='replace')}"
    return {"name": name, "ok": ok, "elapsed_s": round(dt, 2), "bytes": bsize, "first_hit": first_hit, "second_hit": second_hit, "error": msg}


def worker_main(args) -> int:
    ptx_bytes = pathlib.Path(args.worker_ptx_file).read_bytes()
    buf = C.create_string_buffer(ptx_bytes, len(ptx_bytes))
    ptx_ptr = C.cast(buf, C.c_void_p)
    ptx_len = len(ptx_bytes)
    dll = setup_ptx_dll(pathlib.Path(args.bin_dir))
    work_dir = pathlib.Path(args.work_dir)

    ordered = sorted(STUDIO_KERNELS, key=lambda n: -len(n))
    # Prioritize known heavy integrator shade kernels first across workers
    heavy = [n for n in ordered if any(k in n for k in ("shade_shadow", "shade_surface", "shade_background", "shade_light_forward"))]
    ordered = heavy + [n for n in ordered if n not in heavy]

    while True:
        claimed = False
        for name in ordered:
            rp = work_dir / f"done_{name}.json"
            if rp.exists():
                continue
            lock_p = work_dir / f"lock_{name}"
            try:
                fd = os.open(str(lock_p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                continue
            os.close(fd)
            claimed = True
            res = compile_one(dll, ptx_ptr, ptx_len, name)
            tmp = work_dir / f"done_{name}.json.tmp{os.getpid()}"
            tmp.write_text(json.dumps(res), encoding="utf-8")
            os.replace(str(tmp), str(rp))
            print(f"[worker {args.worker_id}] {'OK' if res['ok'] else 'FAIL'} {name} {res['elapsed_s']}s "
                  f"({res['bytes']} B, first_hit={res['first_hit']}) {res['error']}", flush=True)
        done_ok = sum(1 for name in ordered if (work_dir / f"done_{name}.json").exists())
        if done_ok == len(ordered):
            return 0
        if not claimed:
            time.sleep(5)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bin-dir", default="", help="Directory containing cuda_a770_ptx.dll (default: repo build/bin/Release)")
    ap.add_argument("--cache-dir", default="", help="Target PTX cache dir (default: <testbed>/cache/ptx_blender_studio)")
    ap.add_argument("--ptx", default="", help="Path to decompressed kernel_compute_75.ptx (12744218 bytes for Blender 5.1)")
    ap.add_argument("--blender-lib", default=r"C:\Program Files\Blender Foundation\Blender 5.1\5.1\scripts\addons_core\cycles\lib")
    ap.add_argument("--workers", type=int, default=8, help="Parallel worker processes (default: 8)")
    ap.add_argument("--worker-id", type=int, default=-1)
    ap.add_argument("--work-dir", default="")
    ap.add_argument("--worker-ptx-file", default="")
    args = ap.parse_args(argv)

    repo_root = pathlib.Path(__file__).resolve().parents[1]
    bin_dir = pathlib.Path(args.bin_dir).resolve() if args.bin_dir else (repo_root / "build" / "bin" / "Release")
    testbed = pathlib.Path(os.environ.get("CUDA_A770_TESTBED", r"G:\cuda-a770-testbed"))
    cache_dir = pathlib.Path(args.cache_dir).resolve() if args.cache_dir else (testbed / "cache" / "ptx_blender_studio")

    if args.worker_id >= 0:
        return worker_main(args)

    ptx_bytes = load_ptx_bytes(args)
    if len(ptx_bytes) != 12744218:
        print(f"[prewarm] note: PTX size is {len(ptx_bytes)} bytes (expected 12744218 for Blender 5.1 compute_75)", flush=True)
    if not (bin_dir / "cuda_a770_ptx.dll").is_file():
        raise FileNotFoundError(f"cuda_a770_ptx.dll not found in {bin_dir}")
    cache_dir.mkdir(parents=True, exist_ok=True)

    work_dir = pathlib.Path(tempfile.mkdtemp(prefix="xluda_blender_prewarm_"))
    try:
        ptx_file = work_dir / "input.ptx"
        ptx_file.write_bytes(ptx_bytes)

        env = dict(os.environ)
        for k in (
            "CUDA_A770_COMPUTE_CAP", "CUDA_A770_FP64_MODE", "CUDA_A770_CACHE_SALT",
            "CUDA_A770_CC_PROFILE", "CUDA_A770_DISABLE_PROCESS_CC_PROFILE",
            "PYTHONPATH", "CUDA_A770_AUTO_ENABLE",
        ):
            env.pop(k, None)
        env["CUDA_A770_CACHE_DIR"] = str(cache_dir)
        env["CUDA_A770_PTX_TARGET_SM"] = "87"
        env["PYTHONUTF8"] = "1"
        env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")

        print(f"[prewarm] bin_dir={bin_dir}\n[prewarm] cache_dir={cache_dir}\n[prewarm] workers={args.workers}", flush=True)
        t0 = time.time()
        procs = []
        for wid in range(max(1, args.workers)):
            wargv = [
                sys.executable, "-u", str(pathlib.Path(__file__).resolve()),
                "--worker-id", str(wid),
                "--work-dir", str(work_dir),
                "--worker-ptx-file", str(ptx_file),
                "--bin-dir", str(bin_dir),
            ]
            procs.append(subprocess.Popen(wargv, env=env, cwd=str(work_dir)))

        rc_sum = 0
        for p in procs:
            rc_sum += (p.wait() or 0)
        results = []
        for name in STUDIO_KERNELS:
            rp = work_dir / f"done_{name}.json"
            results.append(json.loads(rp.read_text(encoding="utf-8")) if rp.exists() else {"name": name, "ok": False})
        ok_count = sum(1 for r in results if r.get("ok"))
        fresh = sum(1 for r in results if r.get("ok") and r.get("first_hit") == 0)
        print(f"[prewarm] completed: {ok_count}/{len(STUDIO_KERNELS)} cache-verified OK ({fresh} freshly compiled) "
              f"in {time.time() - t0:.1f}s (worker_rc_sum={rc_sum})", flush=True)
        return 0 if ok_count == len(STUDIO_KERNELS) and rc_sum == 0 else 1
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
