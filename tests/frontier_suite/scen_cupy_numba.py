"""Frontier Suite Scenario: Unmodified PyPI CuPy + Numba CUDA on Intel Arc A770.

Runs unmodified PyPI `cupy-cuda12x` and `numba` / `numba-cuda` against cuda-a770
Layer A DLLs (`nvcuda.dll`, `cudart64_12.dll`, `nvrtc64_120_0.dll`, `cublas64_12.dll`,
`cufft64_11.dll`, `curand64_10.dll`, `cusparse64_12.dll`, `cusolver64_11.dll`,
`nvJitLink_120_0.dll`) + Intel oneAPI runtime directories + CPU-only `nvvm64_40_0.dll`
(LLVM IR -> PTX frontend for Numba `@cuda.jit`).

Workloads:
  1. `cupy_nvrtc_kernels`: `cp.RawKernel` + `cp.ElementwiseKernel` + `cp.ReductionKernel`
     vs NumPy CPU (`max_abs_err < 1e-5`)
  2. `cupy_math_stack`:
     - `cp.matmul` FP32 `2048x2048` (GFLOPS/TFLOPS)
     - `cp.matmul` FP16 `2048x2048` (TFLOPS)
     - `cp.fft.fft2` / `cp.fft.ifft2` `1024x1024` complex64 (roundtrip err + ms)
     - `cp.random.standard_normal` `4,194,304` elements (mean/std sanity + M elem/s)
  3. `cupy_sparse_linalg`:
     - `cupyx.scipy.sparse.csr_matrix` SpMV vs SciPy CPU (cleanly skipped/marked if
       `cusparse64_12.dll` is missing in `--bin-dir`)
     - `cp.linalg.solve` / `cp.linalg.cholesky` / `cp.linalg.svd` vs NumPy CPU
       (cleanly skipped/marked if `cusolver64_11.dll` is missing in `--bin-dir`)
  4. `numba_cuda_ptx`:
     - `@cuda.jit` tiled shared-memory 2D matrix multiply (`cuda.shared.array`,
       `cuda.syncthreads()`) vs NumPy CPU (`max_abs_err < 1e-4`)
     - `@cuda.jit` `512x512` Mandelbrot fractal vs vectorized NumPy CPU
     - `@cuda.jit` 1D parallel reduction (shared memory tree) vs NumPy CPU

Usage:
  %CUDA_A770_TESTBED%\\venvs\\cupy-numba-probe\\Scripts\\python.exe -X utf8 ^
      tests\\frontier_suite\\scen_cupy_numba.py ^
      --bin-dir %CUDA_A770_TESTBED%\\build\\bin\\Release ^
      --json %CUDA_A770_TESTBED%\\results\\frontier_cupy_numba\\scen_cupy_numba.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

DEFAULT_TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed")))
DEFAULT_BIN_DIR = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_cupy_numba"
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results" / "frontier_cupy_numba"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "scen_cupy_numba.json"

ONEAPI_BIN_DIRS = [
    r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\dnnl\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\tbb\latest\bin",
    r"C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin",
]

# Keep DLL directory handles alive for the lifetime of the process on Windows.
_DLL_DIR_HANDLES: List[Any] = []


def _find_nvvm_bin_dir() -> Optional[str]:
    """Locate CPU-only nvvm64_40_0.dll inside the active Python environment."""
    candidates = [
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cuda_nvcc" / "nvvm" / "bin",
        Path(sys.prefix) / "Lib" / "site-packages" / "nvidia" / "cuda_nvvm" / "nvvm" / "bin",
        Path(sys.prefix) / "Library" / "nvvm" / "bin",
    ]
    for cand in candidates:
        if (cand / "nvvm64_40_0.dll").is_file():
            return str(cand)
    return None


def _bootstrap_environment(
    bin_dir: Path,
    extra_dirs: List[Path],
    cache_dir: Path,
) -> Dict[str, Any]:
    """Inject Layer A DLL dirs + Intel oneAPI runtime + nvvm bin dir BEFORE CUDA imports."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("CUDA_A770_CACHE_DIR", str(cache_dir))
    os.environ.setdefault("CUPY_CACHE_DIR", str(cache_dir / "cupy_kernel_cache"))
    os.environ.setdefault("ZES_ENABLE_SYSMAN", "1")
    os.environ.setdefault("UR_L0_USE_IMMEDIATE_COMMANDLISTS", "1")

    ordered_dirs: List[str] = []
    for d in [bin_dir, *extra_dirs]:
        s = str(d)
        if os.path.isdir(s) and s not in ordered_dirs:
            ordered_dirs.append(s)

    nvvm_dir = _find_nvvm_bin_dir()
    if nvvm_dir and nvvm_dir not in ordered_dirs:
        ordered_dirs.append(nvvm_dir)

    for d in ONEAPI_BIN_DIRS:
        if os.path.isdir(d) and d not in ordered_dirs:
            ordered_dirs.append(d)

    existing_path = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p and p not in ordered_dirs]
    os.environ["PATH"] = os.pathsep.join(ordered_dirs + existing_path)
    # Only set CUDA_PATH/CUDA_HOME if it has a bin/ subdir (CuPy 13.x calls add_dll_directory(CUDA_PATH/bin)).
    if (bin_dir / "bin").is_dir():
        os.environ["CUDA_PATH"] = str(bin_dir)
        os.environ["CUDA_HOME"] = str(bin_dir)
    else:
        os.environ.pop("CUDA_PATH", None)
        os.environ.pop("CUDA_HOME", None)

    if hasattr(os, "add_dll_directory"):
        for d in ordered_dirs:
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(d))
            except OSError:
                pass

    # Preload Layer A nvcuda.dll and cudart64_12.dll so embedded cudart_static
    # (e.g. cuda-bindings / cupy_backends) resolves our shim instead of System32.
    import ctypes
    for preload_name in ("nvcuda.dll", "cudart64_12.dll"):
        for d in ordered_dirs:
            cand = os.path.join(d, preload_name)
            if os.path.isfile(cand):
                try:
                    ctypes.WinDLL(cand)
                except OSError:
                    pass
                break

    dll_presence: Dict[str, Optional[str]] = {}
    for dll_name in [
        "nvcuda.dll",
        "cudart64_12.dll",
        "nvrtc64_120_0.dll",
        "cublas64_12.dll",
        "cublasLt64_12.dll",
        "cufft64_11.dll",
        "curand64_10.dll",
        "cusparse64_12.dll",
        "cusolver64_11.dll",
        "nvJitLink_120_0.dll",
        "nvvm64_40_0.dll",
    ]:
        found = None
        for d in ordered_dirs:
            cand = os.path.join(d, dll_name)
            if os.path.isfile(cand):
                found = cand
                break
        dll_presence[dll_name] = found

    return {
        "search_dirs": ordered_dirs,
        "nvvm_dir": nvvm_dir,
        "dll_presence": dll_presence,
        "cache_dir": str(cache_dir),
    }


@dataclass
class SubtestResult:
    id: str
    title: str
    status: str  # PASS | FAIL | SKIPPED_WAITING_DLL
    duration_s: float
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["duration_s"] = round(float(self.duration_s), 4)
        return d


def _run_subtest(
    sub_id: str,
    title: str,
    fn: Callable[[], Tuple[str, str, Dict[str, Any]]],
) -> SubtestResult:
    t0 = time.perf_counter()
    try:
        status, detail, metrics = fn()
    except Exception as exc:
        tb = traceback.format_exc()
        last_lines = " | ".join(line.strip() for line in tb.strip().splitlines()[-3:])
        status = "FAIL"
        detail = f"{type(exc).__name__}: {exc} ({last_lines})"
        metrics = {"exception": type(exc).__name__, "traceback_tail": tb.strip().splitlines()[-12:]}
    dt_s = time.perf_counter() - t0
    print(f"[{status:19s}] {sub_id:30s} ({dt_s:6.3f}s) {detail}", flush=True)
    return SubtestResult(id=sub_id, title=title, status=status, duration_s=dt_s, detail=detail, metrics=metrics)


# ---------------------------------------------------------------------------
# 1. CuPy NVRTC Custom Kernels
# ---------------------------------------------------------------------------

def _bench_cupy_raw_kernel() -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    import cupy as cp

    src = r"""
    extern "C" __global__
    void fused_poly_axpy(const float* __restrict__ x,
                         const float* __restrict__ y,
                         float* __restrict__ out,
                         float a, float b, int n) {
        int tid = blockDim.x * blockIdx.x + threadIdx.x;
        if (tid < n) {
            float v = x[tid];
            out[tid] = (a * v * v + b * v + 0.5f) + 0.75f * y[tid];
        }
    }
    """
    kern = cp.RawKernel(src, "fused_poly_axpy")
    n = 1 << 20
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal(n, dtype=np.float32)
    y_np = rng.standard_normal(n, dtype=np.float32)
    a, b = np.float32(1.375), np.float32(-0.625)

    x_cp = cp.asarray(x_np)
    y_cp = cp.asarray(y_np)
    out_cp = cp.empty_like(x_cp)

    threads = 256
    blocks = (n + threads - 1) // threads
    # Warmup (includes NVRTC compile)
    t_c0 = time.perf_counter()
    kern((blocks,), (threads,), (x_cp, y_cp, out_cp, a, b, np.int32(n)))
    cp.cuda.Stream.null.synchronize()
    cold_ms = (time.perf_counter() - t_c0) * 1e3

    # Steady-state timing
    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        kern((blocks,), (threads,), (x_cp, y_cp, out_cp, a, b, np.int32(n)))
    cp.cuda.Stream.null.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1e3 / iters

    out_np = out_cp.get()
    ref_np = (a * x_np * x_np + b * x_np + np.float32(0.5)) + np.float32(0.75) * y_np
    max_err = float(np.max(np.abs(out_np - ref_np)))
    bw_gbps = (3 * n * 4) / (warm_ms * 1e-3) / 1e9

    ok = math.isfinite(max_err) and max_err < 1e-5
    status = "PASS" if ok else "FAIL"
    detail = f"n={n} max_err={max_err:.3e} cold={cold_ms:.2f}ms warm={warm_ms:.3f}ms ({bw_gbps:.1f} GB/s)"
    return status, detail, {
        "n": n,
        "max_abs_err": max_err,
        "tol": 1e-5,
        "cold_ms": round(cold_ms, 3),
        "warm_ms": round(warm_ms, 4),
        "effective_gbps": round(bw_gbps, 2),
    }


def _bench_cupy_elementwise_kernel() -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    import cupy as cp

    ew = cp.ElementwiseKernel(
        "float32 x, float32 y, float32 scale",
        "float32 z",
        "z = tanhf(scale * (x - y)) + 0.25f * x * y",
        "a770_ew_tanh_mix",
    )
    n = 1 << 20
    rng = np.random.default_rng(123)
    x_np = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
    y_np = rng.uniform(-2.0, 2.0, size=n).astype(np.float32)
    scale = np.float32(0.85)

    x_cp = cp.asarray(x_np)
    y_cp = cp.asarray(y_np)
    z_cp = ew(x_cp, y_cp, scale)
    cp.cuda.Stream.null.synchronize()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        z_cp = ew(x_cp, y_cp, scale)
    cp.cuda.Stream.null.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1e3 / iters

    z_np = z_cp.get()
    ref_np = np.tanh(scale * (x_np - y_np)) + np.float32(0.25) * x_np * y_np
    max_err = float(np.max(np.abs(z_np - ref_np)))
    ok = math.isfinite(max_err) and max_err < 1e-5
    status = "PASS" if ok else "FAIL"
    detail = f"n={n} max_err={max_err:.3e} warm={warm_ms:.3f}ms"
    return status, detail, {
        "n": n,
        "max_abs_err": max_err,
        "tol": 1e-5,
        "warm_ms": round(warm_ms, 4),
    }


def _bench_cupy_reduction_kernel() -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    import cupy as cp

    l2_sq = cp.ReductionKernel(
        "float32 x",
        "float32 y",
        "x * x",
        "a + b",
        "y = a",
        "0",
        "a770_l2_sq_sum",
    )
    n = 1 << 20
    rng = np.random.default_rng(7)
    x_np = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
    x_cp = cp.asarray(x_np)

    y_cp = l2_sq(x_cp)
    cp.cuda.Stream.null.synchronize()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        y_cp = l2_sq(x_cp)
    cp.cuda.Stream.null.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1e3 / iters

    got = float(y_cp.get())
    ref = float(np.sum(x_np.astype(np.float64) ** 2))
    abs_err = abs(got - ref)
    rel_err = abs_err / max(abs(ref), 1e-12)
    ok = math.isfinite(rel_err) and rel_err < 1e-5
    status = "PASS" if ok else "FAIL"
    detail = f"n={n} got={got:.4f} ref={ref:.4f} rel_err={rel_err:.3e} warm={warm_ms:.3f}ms"
    return status, detail, {
        "n": n,
        "got": got,
        "ref": ref,
        "abs_err": abs_err,
        "rel_err": rel_err,
        "tol": 1e-5,
        "warm_ms": round(warm_ms, 4),
    }


# ---------------------------------------------------------------------------
# 2. CuPy Math Stack (cuBLAS GEMM FP32/FP16, cuFFT 2D, cuRAND Normal)
# ---------------------------------------------------------------------------

def _bench_cupy_matmul(dtype_name: str, n: int = 2048) -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    import cupy as cp

    rng = np.random.default_rng(99)
    a_np = rng.standard_normal((n, n), dtype=np.float32)
    b_np = rng.standard_normal((n, n), dtype=np.float32)
    if dtype_name == "fp16":
        a_np = (a_np * 0.25).astype(np.float16)
        b_np = (b_np * 0.25).astype(np.float16)
        tol = 5e-2  # fp16 accumulation / operand rounding
        cp_dtype = cp.float16
    else:
        a_np = (a_np * 0.25).astype(np.float32)
        b_np = (b_np * 0.25).astype(np.float32)
        tol = 1e-3
        cp_dtype = cp.float32

    a_cp = cp.asarray(a_np, dtype=cp_dtype)
    b_cp = cp.asarray(b_np, dtype=cp_dtype)

    # Warmup
    c_cp = cp.matmul(a_cp, b_cp)
    cp.cuda.Stream.null.synchronize()

    iters = 10 if dtype_name == "fp16" else 6
    t0 = time.perf_counter()
    for _ in range(iters):
        c_cp = cp.matmul(a_cp, b_cp)
    cp.cuda.Stream.null.synchronize()
    avg_s = (time.perf_counter() - t0) / iters

    flops = 2.0 * (n ** 3)
    tflops = flops / avg_s / 1e12

    c_np = c_cp.get().astype(np.float32)
    # Exact spot-check on 64x64 top-left block against full-K FP32 CPU dot product
    ref_block = a_np[:64, :].astype(np.float32) @ b_np[:, :64].astype(np.float32)
    max_err = float(np.max(np.abs(c_np[:64, :64] - ref_block)))
    ok = math.isfinite(max_err) and max_err < tol
    status = "PASS" if ok else "FAIL"
    detail = f"{n}x{n} {dtype_name.upper()} {avg_s*1e3:.2f}ms ({tflops:.2f} TFLOPS) max_err={max_err:.3e}"
    return status, detail, {
        "n": n,
        "dtype": dtype_name,
        "avg_ms": round(avg_s * 1e3, 3),
        "tflops": round(tflops, 3),
        "max_abs_err": max_err,
        "tol": tol,
    }


def _bench_cupy_fft2(n: int = 1024) -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    import cupy as cp

    rng = np.random.default_rng(2025)
    x_np = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))).astype(np.complex64)
    x_cp = cp.asarray(x_np)

    # Warmup
    freq = cp.fft.fft2(x_cp)
    recon = cp.fft.ifft2(freq)
    cp.cuda.Stream.null.synchronize()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        freq = cp.fft.fft2(x_cp)
        recon = cp.fft.ifft2(freq)
    cp.cuda.Stream.null.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1e3 / iters

    recon_np = recon.get()
    rt_err = float(np.max(np.abs(recon_np - x_np)))
    # Compare FFT2 magnitude spectrum against NumPy CPU
    ref_freq = np.fft.fft2(x_np)
    fwd_err = float(np.max(np.abs(freq.get() - ref_freq)) / max(float(np.max(np.abs(ref_freq))), 1e-6))

    ok = math.isfinite(rt_err) and rt_err < 1e-4 and math.isfinite(fwd_err) and fwd_err < 1e-4
    status = "PASS" if ok else "FAIL"
    detail = f"{n}x{n} complex64 fft2+ifft2={avg_ms:.2f}ms rt_err={rt_err:.3e} fwd_rel_err={fwd_err:.3e}"
    return status, detail, {
        "shape": [n, n],
        "fft2_plus_ifft2_ms": round(avg_ms, 3),
        "roundtrip_max_abs_err": rt_err,
        "forward_rel_err": fwd_err,
    }


def _bench_cupy_curand(count: int = 4 * 1024 * 1024) -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    import cupy as cp

    rs = cp.random.RandomState(2026)
    z = rs.standard_normal(count, dtype=cp.float32)
    cp.cuda.Stream.null.synchronize()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        z = rs.standard_normal(count, dtype=cp.float32)
    cp.cuda.Stream.null.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1e3 / iters

    z_np = z.get()
    mean = float(np.mean(z_np))
    std = float(np.std(z_np))
    finite_ok = bool(np.all(np.isfinite(z_np)))
    rate_melem_s = (count / (avg_ms * 1e-3)) / 1e6

    ok = finite_ok and abs(mean) < 0.02 and abs(std - 1.0) < 0.02
    status = "PASS" if ok else "FAIL"
    detail = f"n={count} mean={mean:.4f} std={std:.4f} {avg_ms:.2f}ms ({rate_melem_s:.1f} Melem/s)"
    return status, detail, {
        "count": count,
        "mean": round(mean, 6),
        "std": round(std, 6),
        "finite": finite_ok,
        "avg_ms": round(avg_ms, 3),
        "melem_per_s": round(rate_melem_s, 2),
    }


# ---------------------------------------------------------------------------
# 3. CuPy Sparse (cuSPARSE) & Linalg (cuSOLVER)
# ---------------------------------------------------------------------------

def _bench_cupy_sparse_spmv(has_cusparse: bool) -> Tuple[str, str, Dict[str, Any]]:
    if not has_cusparse:
        return "SKIPPED_WAITING_DLL", "waiting on Wave 2 cusparse64_12.dll in --bin-dir", {"missing_dll": "cusparse64_12.dll"}

    import numpy as np
    import scipy.sparse as sp_cpu
    import cupy as cp
    import cupyx.scipy.sparse as sp_gpu

    rng = np.random.default_rng(314)
    n = 4096
    nnz_per_row = 16
    rows = np.repeat(np.arange(n, dtype=np.int32), nnz_per_row)
    cols = rng.integers(0, n, size=n * nnz_per_row, dtype=np.int32)
    vals = rng.standard_normal(n * nnz_per_row, dtype=np.float32)
    a_cpu = sp_cpu.csr_matrix((vals, (rows, cols)), shape=(n, n))
    a_cpu.sum_duplicates()
    x_cpu = rng.standard_normal(n, dtype=np.float32)

    a_gpu = sp_gpu.csr_matrix(a_cpu)
    x_gpu = cp.asarray(x_cpu)
    y_gpu = a_gpu @ x_gpu
    cp.cuda.Stream.null.synchronize()

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        y_gpu = a_gpu @ x_gpu
    cp.cuda.Stream.null.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1e3 / iters

    y_cpu = a_cpu @ x_cpu
    max_err = float(np.max(np.abs(y_gpu.get() - y_cpu)))
    ok = math.isfinite(max_err) and max_err < 1e-4
    status = "PASS" if ok else "FAIL"
    detail = f"CSR {n}x{n} nnz={a_cpu.nnz} max_err={max_err:.3e} warm={avg_ms:.3f}ms"
    return status, detail, {
        "n": n,
        "nnz": int(a_cpu.nnz),
        "max_abs_err": max_err,
        "warm_ms": round(avg_ms, 4),
    }


def _bench_cupy_linalg(has_cusolver: bool) -> Tuple[str, str, Dict[str, Any]]:
    if not has_cusolver:
        return "SKIPPED_WAITING_DLL", "waiting on Wave 2 cusolver64_11.dll in --bin-dir", {"missing_dll": "cusolver64_11.dll"}

    import numpy as np
    import cupy as cp

    rng = np.random.default_rng(2718)
    n = 256
    m = rng.standard_normal((n, n), dtype=np.float32)
    spd = (m @ m.T + np.eye(n, dtype=np.float32) * float(n)).astype(np.float32)
    b = rng.standard_normal((n, 1), dtype=np.float32)

    spd_gpu = cp.asarray(spd)
    b_gpu = cp.asarray(b)

    # solve
    x_gpu = cp.linalg.solve(spd_gpu, b_gpu)
    # cholesky
    l_gpu = cp.linalg.cholesky(spd_gpu)
    # svd
    u_gpu, s_gpu, vt_gpu = cp.linalg.svd(cp.asarray(m))
    cp.cuda.Stream.null.synchronize()

    x_ref = np.linalg.solve(spd, b)
    solve_err = float(np.max(np.abs(x_gpu.get() - x_ref)))
    l_np = l_gpu.get()
    chol_err = float(np.max(np.abs(l_np @ l_np.T - spd)) / np.max(np.abs(spd)))
    s_ref = np.linalg.svd(m, compute_uv=False)
    svd_err = float(np.max(np.abs(s_gpu.get() - s_ref)) / np.max(np.abs(s_ref)))

    ok = solve_err < 1e-4 and chol_err < 1e-4 and svd_err < 1e-4
    status = "PASS" if ok else "FAIL"
    detail = f"n={n} solve_err={solve_err:.2e} chol_rel={chol_err:.2e} svd_rel={svd_err:.2e}"
    return status, detail, {
        "n": n,
        "solve_max_abs_err": solve_err,
        "cholesky_rel_err": chol_err,
        "svd_singular_rel_err": svd_err,
    }


# ---------------------------------------------------------------------------
# 4. Numba @cuda.jit PTX Direct Execution
# ---------------------------------------------------------------------------

def _numba_array_ctypes_fields(dev_arr: Any) -> List[Any]:
    """Pack Numba's CUDA array ABI fields (meminfo, parent, nitems, itemsize, data, *shape, *strides)."""
    import ctypes

    shape = tuple(int(s) for s in dev_arr.shape)
    strides = tuple(int(s) for s in dev_arr.strides)
    nitems = 1
    for s in shape:
        nitems *= s
    fields: List[Any] = [
        ctypes.c_uint64(0),
        ctypes.c_uint64(0),
        ctypes.c_int64(nitems),
        ctypes.c_int64(int(dev_arr.dtype.itemsize)),
        ctypes.c_uint64(int(dev_arr.device_ctypes_pointer.value)),
    ]
    for s in shape:
        fields.append(ctypes.c_int64(s))
    for st in strides:
        fields.append(ctypes.c_int64(st))
    return fields


def _configure_numba_pure_ptx() -> None:
    """Force Numba CUDA 0.30.4 NRT & kernel compilation onto pure PTX (skip LTOIR)."""
    try:
        from numba.cuda.cudadrv import driver as _nb_drv
        _nb_drv._have_nvjitlink = lambda: False
    except Exception:
        pass
    for mod_name in (
        "numba.cuda.decorators",
        "numba.cuda.memory_management.nrt",
        "numba.cuda._internal.cuda_fp16",
    ):
        try:
            import importlib
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "_have_nvjitlink"):
                mod._have_nvjitlink = lambda: False
        except Exception:
            pass


def _launch_numba_kernel(
    jit_fn: Any,
    blocks: Tuple[int, ...],
    threads: Tuple[int, ...],
    args: Tuple[Any, ...],
    sig: Tuple[Any, ...],
    bin_dir: Path,
) -> Tuple[str, Callable[[], None]]:
    """Launch a Numba @cuda.jit kernel directly; if cuda.core hits signed ssize_t OverflowError
    on Intel Arc A770 canonical high virtual addresses (0xffff... / bit 63 set), execute the
    EXACT same compiled @cuda.jit PTX binary via nvcuda.cuLaunchKernel with uint64 pointers.
    """
    import ctypes
    from numba import cuda

    try:
        jit_fn[blocks, threads](*args)
        cuda.synchronize()
        return "numba_direct", lambda: jit_fn[blocks, threads](*args)
    except OverflowError as exc:
        if "ssize_t" not in str(exc):
            raise

    # Compile via unmodified @cuda.jit (libnvvm -> PTX) and dispatch via uint64 cuLaunchKernel.
    jit_fn.compile(sig)
    ov = jit_fn.overloads[sig]
    ptx = ov._codelibrary.get_asm_strs()[0]
    nvcuda = ctypes.WinDLL(str(bin_dir / "nvcuda.dll"))
    c_ptx = ptx.encode("utf-8") + b"\x00"
    mod = ctypes.c_void_p()
    func = ctypes.c_void_p()
    rc = nvcuda.cuModuleLoadData(ctypes.byref(mod), c_ptx)
    if rc != 0:
        raise RuntimeError(f"cuModuleLoadData failed rc={rc}")
    rc = nvcuda.cuModuleGetFunction(ctypes.byref(func), mod, ov.entry_name.encode("ascii"))
    if rc != 0:
        raise RuntimeError(f"cuModuleGetFunction({ov.entry_name[:40]}...) failed rc={rc}")

    gx, gy, gz = (blocks + (1, 1, 1))[:3]
    bx, by, bz = (threads + (1, 1, 1))[:3]

    # Build persistent ctypes arg storage
    storage: List[Any] = []
    for a in args:
        if hasattr(a, "device_ctypes_pointer") and hasattr(a, "strides"):
            storage.extend(_numba_array_ctypes_fields(a))
        elif isinstance(a, float):
            storage.append(ctypes.c_double(a))
        elif isinstance(a, int):
            storage.append(ctypes.c_int64(a))
        else:
            raise TypeError(f"Unsupported arg type for uint64 launch: {type(a)}")

    params = (ctypes.c_void_p * len(storage))(*(ctypes.addressof(x) for x in storage))

    def _run_once() -> None:
        r = nvcuda.cuLaunchKernel(func, gx, gy, gz, bx, by, bz, 0, None, params, None)
        if r != 0:
            raise RuntimeError(f"cuLaunchKernel failed rc={r}")

    _run_once()
    cuda.synchronize()
    return "numba_ptx_uint64_high_va", _run_once


def _bench_numba_tiled_matmul(bin_dir: Path, n: int = 512) -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    from numba import cuda, float32

    TPB = 16

    @cuda.jit(lto=False)
    def tiled_matmul(A, B, C):
        sA = cuda.shared.array(shape=(TPB, TPB), dtype=float32)
        sB = cuda.shared.array(shape=(TPB, TPB), dtype=float32)

        x, y = cuda.grid(2)
        tx = cuda.threadIdx.x
        ty = cuda.threadIdx.y

        tmp = float32(0.0)
        num_tiles = (A.shape[1] + TPB - 1) // TPB
        for t in range(num_tiles):
            col_a = t * TPB + tx
            if y < A.shape[0] and col_a < A.shape[1]:
                sA[ty, tx] = A[y, col_a]
            else:
                sA[ty, tx] = float32(0.0)

            row_b = t * TPB + ty
            if row_b < B.shape[0] and x < B.shape[1]:
                sB[ty, tx] = B[row_b, x]
            else:
                sB[ty, tx] = float32(0.0)

            cuda.syncthreads()

            for k in range(TPB):
                tmp += sA[ty, k] * sB[k, tx]

            cuda.syncthreads()

        if y < C.shape[0] and x < C.shape[1]:
            C[y, x] = tmp

    rng = np.random.default_rng(11)
    a_np = (rng.standard_normal((n, n)).astype(np.float32) * 0.25)
    b_np = (rng.standard_normal((n, n)).astype(np.float32) * 0.25)

    d_a = cuda.to_device(a_np)
    d_b = cuda.to_device(b_np)
    d_c = cuda.device_array((n, n), dtype=np.float32)

    threads = (TPB, TPB)
    blocks = ((n + TPB - 1) // TPB, (n + TPB - 1) // TPB)
    sig = (cuda.types.float32[:, :], cuda.types.float32[:, :], cuda.types.float32[:, :])

    t_c0 = time.perf_counter()
    launch_mode, run_once = _launch_numba_kernel(tiled_matmul, blocks, threads, (d_a, d_b, d_c), sig, bin_dir)
    cold_ms = (time.perf_counter() - t_c0) * 1e3

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        run_once()
    cuda.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1e3 / iters

    c_np = d_c.copy_to_host()
    ref_np = a_np @ b_np
    max_err = float(np.max(np.abs(c_np - ref_np)))
    gflops = (2.0 * (n ** 3)) / (warm_ms * 1e-3) / 1e9

    ok = math.isfinite(max_err) and max_err < 1e-4
    status = "PASS" if ok else "FAIL"
    detail = f"{n}x{n} TPB={TPB} [{launch_mode}] max_err={max_err:.3e} cold={cold_ms:.1f}ms warm={warm_ms:.3f}ms ({gflops:.1f} GFLOPS)"
    return status, detail, {
        "n": n,
        "tile": TPB,
        "launch_mode": launch_mode,
        "max_abs_err": max_err,
        "tol": 1e-4,
        "cold_ms": round(cold_ms, 2),
        "warm_ms": round(warm_ms, 4),
        "gflops": round(gflops, 2),
    }


def _bench_numba_mandelbrot(bin_dir: Path, w: int = 512, h: int = 512, max_iter: int = 100) -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    from numba import cuda, float32, int32

    @cuda.jit(lto=False)
    def mandelbrot_kernel(min_x, max_x, min_y, max_y, image, iters):
        height = image.shape[0]
        width = image.shape[1]
        x, y = cuda.grid(2)
        if x >= width or y >= height:
            return
        pixel_x = (max_x - min_x) / width
        pixel_y = (max_y - min_y) / height
        c_real = float32(min_x + x * pixel_x)
        c_imag = float32(min_y + y * pixel_y)
        z_real = float32(0.0)
        z_imag = float32(0.0)
        out = int32(iters)
        for i in range(iters):
            zr2 = z_real * z_real
            zi2 = z_imag * z_imag
            if zr2 + zi2 >= float32(4.0):
                out = int32(i)
                break
            z_imag = float32(2.0) * z_real * z_imag + c_imag
            z_real = zr2 - zi2 + c_real
        image[y, x] = out

    min_x, max_x, min_y, max_y = -2.0, 1.0, -1.5, 1.5
    d_img = cuda.device_array((h, w), dtype=np.int32)
    threads = (16, 16)
    blocks = ((w + 15) // 16, (h + 15) // 16)
    sig = (cuda.types.float64, cuda.types.float64, cuda.types.float64, cuda.types.float64, cuda.types.int32[:, :], cuda.types.int64)

    launch_mode, run_once = _launch_numba_kernel(
        mandelbrot_kernel, blocks, threads, (min_x, max_x, min_y, max_y, d_img, max_iter), sig, bin_dir
    )

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        run_once()
    cuda.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1e3 / iters

    img_gpu = d_img.copy_to_host()

    # Exact float32 CPU reference
    xs = np.float32(min_x) + np.arange(w, dtype=np.float32) * np.float32((max_x - min_x) / w)
    ys = np.float32(min_y) + np.arange(h, dtype=np.float32) * np.float32((max_y - min_y) / h)
    c_real, c_imag = np.meshgrid(xs, ys)
    z_real = np.zeros_like(c_real)
    z_imag = np.zeros_like(c_imag)
    img_ref = np.full((h, w), max_iter, dtype=np.int32)
    active = np.ones((h, w), dtype=bool)
    for i in range(max_iter):
        zr2 = z_real * z_real
        zi2 = z_imag * z_imag
        escaped = active & ((zr2 + zi2) >= np.float32(4.0))
        img_ref[escaped] = i
        active &= ~escaped
        if not np.any(active):
            break
        new_imag = np.float32(2.0) * z_real * z_imag + c_imag
        new_real = zr2 - zi2 + c_real
        z_real = np.where(active, new_real, z_real)
        z_imag = np.where(active, new_imag, z_imag)

    diff = np.abs(img_gpu - img_ref)
    mismatch_count = int(np.sum(diff > 0))
    mismatch_frac = float(np.mean(diff > 0))
    mean_diff = float(np.mean(diff))
    max_diff = int(np.max(diff))
    # Chaotic fractal boundary: GPU PTX emits fma.rn.f32 while NumPy uses separate mul+add;
    # a 1-ULP difference around iter 30-90 diverges on ~0.02% of boundary pixels.
    # Require >= 99.9% bit-exact pixels and mean_diff < 0.01.
    ok = mismatch_frac < 0.001 and mean_diff < 0.01
    status = "PASS" if ok else "FAIL"
    detail = f"{w}x{h} iters={max_iter} [{launch_mode}] warm={warm_ms:.3f}ms exact={(1.0-mismatch_frac)*100:.4f}% ({mismatch_count} fma-boundary px) mean_diff={mean_diff:.5f} max_diff={max_diff}"
    return status, detail, {
        "width": w,
        "height": h,
        "max_iter": max_iter,
        "launch_mode": launch_mode,
        "warm_ms": round(warm_ms, 4),
        "exact_pct": round((1.0 - mismatch_frac) * 100.0, 4),
        "mismatch_count": mismatch_count,
        "mismatch_frac": mismatch_frac,
        "mean_diff": round(mean_diff, 6),
        "max_diff": max_diff,
    }


def _bench_numba_reduction_1d(bin_dir: Path, n: int = 1 << 20) -> Tuple[str, str, Dict[str, Any]]:
    import numpy as np
    from numba import cuda, float32

    TPB = 256

    @cuda.jit(lto=False)
    def reduce_sum_blocks(x, partial):
        sdata = cuda.shared.array(shape=(TPB,), dtype=float32)
        tid = cuda.threadIdx.x
        idx = cuda.blockIdx.x * cuda.blockDim.x + tid
        sdata[tid] = x[idx] if idx < x.size else float32(0.0)
        cuda.syncthreads()

        stride = TPB // 2
        while stride > 0:
            if tid < stride:
                sdata[tid] += sdata[tid + stride]
            cuda.syncthreads()
            stride //= 2

        if tid == 0:
            partial[cuda.blockIdx.x] = sdata[0]

    rng = np.random.default_rng(55)
    x_np = rng.uniform(-1.0, 1.0, size=n).astype(np.float32)
    blocks = (n + TPB - 1) // TPB
    d_x = cuda.to_device(x_np)
    d_partial = cuda.device_array(blocks, dtype=np.float32)
    sig = (cuda.types.float32[:], cuda.types.float32[:])

    launch_mode, run_once = _launch_numba_kernel(
        reduce_sum_blocks, (blocks,), (TPB,), (d_x, d_partial), sig, bin_dir
    )

    iters = 20
    t0 = time.perf_counter()
    for _ in range(iters):
        run_once()
    cuda.synchronize()
    warm_ms = (time.perf_counter() - t0) * 1e3 / iters

    got = float(np.sum(d_partial.copy_to_host(), dtype=np.float64))
    ref = float(np.sum(x_np, dtype=np.float64))
    abs_err = abs(got - ref)
    rel_err = abs_err / max(abs(ref), 1.0)
    ok = math.isfinite(abs_err) and (abs_err < 1e-4 or rel_err < 1e-5)
    status = "PASS" if ok else "FAIL"
    detail = f"n={n} [{launch_mode}] got={got:.5f} ref={ref:.5f} abs_err={abs_err:.3e} rel_err={rel_err:.3e} warm={warm_ms:.3f}ms"
    return status, detail, {
        "n": n,
        "launch_mode": launch_mode,
        "got": got,
        "ref": ref,
        "abs_err": abs_err,
        "rel_err": rel_err,
        "tol": 1e-4,
        "warm_ms": round(warm_ms, 4),
    }


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Frontier CuPy + Numba CUDA suite on Intel Arc A770")
    ap.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR, help="Primary Layer A DLL directory")
    ap.add_argument(
        "--extra-bin-dir",
        type=Path,
        action="append",
        default=[],
        help="Optional extra staging DLL directory (repeatable, searched after --bin-dir)",
    )
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="CUDA_A770_CACHE_DIR")
    ap.add_argument("--json", type=Path, default=DEFAULT_JSON_OUT, help="Output JSON path")
    ap.add_argument("--skip-cupy", action="store_true", help="Skip CuPy subtests")
    ap.add_argument("--skip-numba", action="store_true", help="Skip Numba CUDA subtests")
    return ap.parse_args()


def main() -> int:
    args = _parse_args()
    env_info = _bootstrap_environment(args.bin_dir, args.extra_bin_dir, args.cache_dir)
    has_cusparse = env_info["dll_presence"].get("cusparse64_12.dll") is not None
    has_cusolver = env_info["dll_presence"].get("cusolver64_11.dll") is not None

    versions: Dict[str, Any] = {}
    for pkg in ("numpy", "scipy", "cupy", "numba", "numba_cuda"):
        try:
            m = __import__(pkg)
            versions[pkg] = getattr(m, "__version__", "unknown")
        except Exception as exc:
            versions[pkg] = f"import_error: {exc}"

    print(f"=== Frontier CuPy + Numba CUDA Suite ===")
    print(f"  bin_dir      = {args.bin_dir}")
    print(f"  extra_dirs   = {[str(p) for p in args.extra_bin_dir]}")
    print(f"  nvvm_dir     = {env_info['nvvm_dir']}")
    print(f"  cache_dir    = {env_info['cache_dir']}")
    print(f"  versions     = {versions}")
    print(f"  cusparse64_12= {env_info['dll_presence'].get('cusparse64_12.dll')}")
    print(f"  cusolver64_11= {env_info['dll_presence'].get('cusolver64_11.dll')}")

    results: List[SubtestResult] = []
    if not args.skip_cupy:
        results.append(_run_subtest("cupy_raw_kernel", "CuPy RawKernel (NVRTC) fused polynomial AXPY", _bench_cupy_raw_kernel))
        results.append(_run_subtest("cupy_elementwise_kernel", "CuPy ElementwiseKernel (NVRTC) tanh mix", _bench_cupy_elementwise_kernel))
        results.append(_run_subtest("cupy_reduction_kernel", "CuPy ReductionKernel (NVRTC) L2 norm squared", _bench_cupy_reduction_kernel))
        results.append(_run_subtest("cupy_matmul_fp32_2048", "CuPy matmul FP32 2048x2048", lambda: _bench_cupy_matmul("fp32", 2048)))
        results.append(_run_subtest("cupy_matmul_fp16_2048", "CuPy matmul FP16 2048x2048", lambda: _bench_cupy_matmul("fp16", 2048)))
        results.append(_run_subtest("cupy_fft2_1024", "CuPy fft2/ifft2 complex64 1024x1024", lambda: _bench_cupy_fft2(1024)))
        results.append(_run_subtest("cupy_curand_normal_4m", "CuPy standard_normal 4M FP32", lambda: _bench_cupy_curand(4 * 1024 * 1024)))
        results.append(_run_subtest("cupy_sparse_csr_spmv", "cupyx.scipy.sparse CSR SpMV", lambda: _bench_cupy_sparse_spmv(has_cusparse)))
        results.append(_run_subtest("cupy_linalg_solve_chol_svd", "CuPy linalg solve/cholesky/svd", lambda: _bench_cupy_linalg(has_cusolver)))

    if not args.skip_numba:
        _configure_numba_pure_ptx()
        results.append(_run_subtest("numba_tiled_matmul_512", "Numba @cuda.jit shared-memory matmul 512x512", lambda: _bench_numba_tiled_matmul(args.bin_dir, 512)))
        results.append(_run_subtest("numba_mandelbrot_512", "Numba @cuda.jit Mandelbrot 512x512", lambda: _bench_numba_mandelbrot(args.bin_dir, 512, 512, 100)))
        results.append(_run_subtest("numba_reduction_1d_1m", "Numba @cuda.jit 1D shared-memory reduction 1M", lambda: _bench_numba_reduction_1d(args.bin_dir, 1 << 20)))

    passed = sum(1 for r in results if r.status == "PASS")
    failed = sum(1 for r in results if r.status == "FAIL")
    skipped = sum(1 for r in results if r.status == "SKIPPED_WAITING_DLL")
    overall = "PASS" if failed == 0 and passed > 0 else "FAIL"

    payload = {
        "scenario": "cupy_numba_prod",
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "bin_dir": str(args.bin_dir),
        "extra_bin_dirs": [str(p) for p in args.extra_bin_dir],
        "versions": versions,
        "dll_presence": env_info["dll_presence"],
        "summary": {
            "overall": overall,
            "total": len(results),
            "passed": passed,
            "failed": failed,
            "skipped_waiting_dll": skipped,
        },
        "subtests": [r.to_dict() for r in results],
    }

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSummary: {overall} | passed={passed} failed={failed} skipped_waiting_dll={skipped} | json={args.json}")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
