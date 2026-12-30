"""Entry point for the cuda-a770 Frontier CUDA Ecosystem Test Suite (100-pt honest rubric).

Tracks:
  1. new_math_dlls    (20 pts): test_cusparse (7) + test_cusolver (7) + test_cufftw_jitlink (6)
  2. onnxruntime_cuda (20 pts): PE 174/174 (2) + 3 models x 6 pts on CUDAExecutionProvider (0 CPU)
  3. cupy_numba       (15 pts): 3 Numba @cuda.jit kernels x 3 (9) + CuPy raw (3) + CuPy rest prorated (3)
  4. 3dgs_hashgrid    (20 pts): native 3DGS (8) + diff 3DGS (6) + Instant-NGP Hash-Grid (6)
  5. faiss_colmap     (15 pts): FAISS 500K FlatL2/IVF (8) + COLMAP 16K matching (7)
  6. torch_cu124_native (10 pts): official unmodified NVIDIA torch 2.5.1+cu124 (2 pts x 5 stages)

Usage:
  python -X utf8 tests/frontier_suite/run_frontier_suite.py
  python -X utf8 tests/frontier_suite/run_frontier_suite.py --only new_math_dlls,onnxruntime_cuda
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from compat_suite.paths import DEFAULT_TESTBED, DEFAULT_BIN_DIR
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "frontier_scorecard.json"
DEFAULT_MD_OUT = DEFAULT_RESULTS_DIR / "frontier_scorecard.md"
DEFAULT_ONEAPI_ROOT = Path(r"C:\Program Files (x86)\Intel\oneAPI")

ORT_PY = DEFAULT_TESTBED / "venvs" / "ort-cuda-probe" / "Scripts" / "python.exe"
CUPY_NUMBA_PY = DEFAULT_TESTBED / "venvs" / "cupy-numba-probe" / "Scripts" / "python.exe"
XPU_DAILY_PY = DEFAULT_TESTBED / "venvs" / "xpu-daily" / "Scripts" / "python.exe"
CU12_PROBE_PY = DEFAULT_TESTBED / "venvs" / "cu12-probe" / "Scripts" / "python.exe"
CU12_TORCH_LIB = DEFAULT_TESTBED / "venvs" / "cu12-probe" / "Lib" / "site-packages" / "torch" / "lib"

ONEAPI_SUBDIRS = [
    r"compiler\latest\bin",
    r"umf\latest\bin",
    r"tcm\latest\bin",
    r"mkl\latest\bin",
    r"dnnl\latest\bin",
    r"tbb\latest\bin",
    r"ocloc\latest\bin",
]

TRACK_ORDER = [
    "new_math_dlls",
    "onnxruntime_cuda",
    "cupy_numba",
    "3dgs_hashgrid",
    "faiss_colmap",
    "torch_cu124_native",
]


def _oneapi_dirs(root: Path = DEFAULT_ONEAPI_ROOT) -> List[str]:
    out: List[str] = []
    for sub in ONEAPI_SUBDIRS:
        p = root / sub
        if p.is_dir():
            out.append(str(p))
    return out


def _build_env(prepend_dirs: List[str], cache_dir: Optional[Path] = None) -> Dict[str, str]:
    env = os.environ.copy()
    existing = [p for p in env.get("PATH", "").split(os.pathsep) if p and p not in prepend_dirs]
    env["PATH"] = os.pathsep.join(prepend_dirs + existing)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
    env["PYTHONUTF8"] = "1"
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        env["CUDA_A770_CACHE_DIR"] = str(cache_dir)
    env["CUDA_A770_TESTBED"] = str(DEFAULT_TESTBED)
    return env


def _run_cmd(cmd: List[str], env: Dict[str, str], timeout_s: float) -> Tuple[int, str, float]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode, out.strip(), time.perf_counter() - t0
    except subprocess.TimeoutExpired:
        return -1, f"TIMEOUT after {timeout_s:.1f}s", time.perf_counter() - t0


def _parse_exe_summary(output: str) -> Tuple[Optional[int], Optional[int]]:
    # Matches patterns like "17/17 PASS", "15 / 15 passed", "PASSED: 13/13", "Total: 17, Passed: 17"
    m = re.search(r"(\d+)\s*/\s*(\d+)\s*(?:PASS|passed|OK)", output)
    if m:
        return int(m.group(1)), int(m.group(2))
    m_p = re.search(r"(?:passed|PASS)\s*[:=]\s*(\d+)", output, re.IGNORECASE)
    m_t = re.search(r"(?:total)\s*[:=]\s*(\d+)", output, re.IGNORECASE)
    if m_p and m_t:
        return int(m_p.group(1)), int(m_t.group(1))
    m_f = re.search(r"(?:failed|FAIL)\s*[:=]\s*(\d+)", output, re.IGNORECASE)
    if m_p and m_f:
        p, f = int(m_p.group(1)), int(m_f.group(1))
        return p, p + f
    return None, None


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _track_new_math_dlls(bin_dir: Path, timeout_scale: float) -> Dict[str, Any]:
    env = _build_env([str(bin_dir)] + _oneapi_dirs(), DEFAULT_TESTBED / "cache" / "ptx_compat")
    specs = [
        ("test_cusparse.exe", 7.0, 17),
        ("test_cusolver.exe", 7.0, 15),
        ("test_cufftw_jitlink.exe", 6.0, 13),
    ]
    checks: List[Dict[str, Any]] = []
    score = 0.0
    total_s = 0.0
    for exe_name, max_pts, expected in specs:
        exe = bin_dir / exe_name
        if not exe.is_file():
            checks.append({"name": exe_name, "status": "FAIL", "points": 0.0, "max_points": max_pts, "detail": "missing exe"})
            continue
        rc, out, dt = _run_cmd([str(exe)], env, 180.0 * timeout_scale)
        total_s += dt
        passed, total = _parse_exe_summary(out)
        if rc == 0 and (total is None or passed == total):
            pts = max_pts
            status = "PASS"
            detail = f"{passed}/{total} PASS" if total is not None else f"exit=0 ({expected} expected)"
        elif total is not None and total > 0 and passed is not None:
            pts = round(max_pts * (passed / total), 2)
            status = "PARTIAL" if passed > 0 else "FAIL"
            detail = f"{passed}/{total} passed (rc={rc})"
        else:
            pts = 0.0
            status = "FAIL"
            tail = " | ".join(out.splitlines()[-3:])[:180]
            detail = f"rc={rc}: {tail}"
        score += pts
        checks.append({"name": exe_name, "status": status, "points": pts, "max_points": max_pts, "detail": detail, "duration_s": round(dt, 3)})

    score = round(score, 2)
    return {
        "id": "new_math_dlls",
        "title": "New Math/FFT/Linker DLLs (cuSPARSE/cuSOLVER/cuFFTW/nvJitLink)",
        "score": score,
        "max_score": 20.0,
        "status": "PASS" if abs(score - 20.0) < 1e-6 else ("PARTIAL" if score > 0 else "FAIL"),
        "duration_s": round(total_s, 3),
        "checks": checks,
    }


def _track_onnxruntime_cuda(bin_dir: Path, timeout_scale: float) -> Dict[str, Any]:
    out_json = DEFAULT_RESULTS_DIR / "frontier_ort" / "scen_onnxruntime_cuda.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    script = REPO_ROOT / "tests" / "frontier_suite" / "scen_onnxruntime_cuda.py"
    env = _build_env([str(bin_dir)] + _oneapi_dirs(), DEFAULT_TESTBED / "cache" / "ptx_ort")
    rc, out, dt = _run_cmd(
        [str(ORT_PY), "-X", "utf8", str(script), "--bin-dir", str(bin_dir), "--warmup", "3", "--iters", "10", "--json", str(out_json)],
        env,
        300.0 * timeout_scale,
    )
    data = _read_json(out_json)
    checks: List[Dict[str, Any]] = []
    score = 0.0
    if not data:
        return {
            "id": "onnxruntime_cuda",
            "title": "Unmodified PyPI onnxruntime-gpu 1.26.0 CUDA EP",
            "score": 0.0,
            "max_score": 20.0,
            "status": "FAIL",
            "duration_s": round(dt, 3),
            "checks": [{"name": "runner", "status": "FAIL", "points": 0.0, "max_points": 20.0, "detail": f"rc={rc} no json"}],
        }

    pe = data.get("pe_audit", {})
    sat = int(pe.get("total_satisfied_symbols", 0))
    imp = int(pe.get("total_imported_symbols", 0))
    pe_ok = imp > 0 and sat == imp
    pe_pts = 2.0 if pe_ok else round(2.0 * (sat / imp), 2) if imp > 0 else 0.0
    score += pe_pts
    checks.append({
        "name": "pe_imports",
        "status": "PASS" if pe_ok else "FAIL",
        "points": pe_pts,
        "max_points": 2.0,
        "detail": f"{sat}/{imp} CUDA 12 imports satisfied",
    })

    model_map = {m.get("name"): m for m in data.get("models", [])}
    for mname in ("vision_convnet_cls", "transformer_encoder_block", "super_resolution_2x"):
        m = model_map.get(mname)
        if not m:
            checks.append({"name": mname, "status": "FAIL", "points": 0.0, "max_points": 6.0, "detail": "missing model result"})
            continue
        cuda_n = int(m.get("cuda_node_count", 0))
        cpu_n = int(m.get("cpu_node_count", -1))
        ok = (m.get("status") == "PASS") and (cuda_n > 0) and (cpu_n == 0)
        pts = 6.0 if ok else 0.0
        score += pts
        gpu_ms = m.get("gpu_latency", {}).get("median_ms")
        cpu_ms = m.get("cpu_latency", {}).get("median_ms")
        err = m.get("max_abs_err")
        detail = f"{cuda_n}/{cuda_n + max(cpu_n, 0)} CUDA nodes, cpu={cpu_n}, gpu={gpu_ms}ms vs cpu={cpu_ms}ms, max_err={err:.2e}" if (gpu_ms is not None and err is not None) else str(m.get("status"))
        checks.append({"name": mname, "status": "PASS" if ok else "FAIL", "points": pts, "max_points": 6.0, "detail": detail})

    score = round(score, 2)
    return {
        "id": "onnxruntime_cuda",
        "title": "Unmodified PyPI onnxruntime-gpu 1.26.0 CUDA EP",
        "score": score,
        "max_score": 20.0,
        "status": "PASS" if abs(score - 20.0) < 1e-6 else ("PARTIAL" if score > 0 else "FAIL"),
        "duration_s": round(dt, 3),
        "checks": checks,
    }


def _track_cupy_numba(bin_dir: Path, timeout_scale: float) -> Dict[str, Any]:
    out_json = DEFAULT_RESULTS_DIR / "frontier_cupy_numba" / "scen_cupy_numba.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    script = REPO_ROOT / "tests" / "frontier_suite" / "scen_cupy_numba.py"
    env = _build_env([str(bin_dir)] + _oneapi_dirs(), DEFAULT_TESTBED / "cache" / "ptx_cupy_numba")
    rc, out, dt = _run_cmd(
        [str(CUPY_NUMBA_PY), "-X", "utf8", str(script), "--bin-dir", str(bin_dir), "--json", str(out_json)],
        env,
        300.0 * timeout_scale,
    )
    data = _read_json(out_json)
    if not data:
        return {
            "id": "cupy_numba",
            "title": "Unmodified PyPI Numba CUDA + CuPy 13.4.1",
            "score": 0.0,
            "max_score": 15.0,
            "status": "FAIL",
            "duration_s": round(dt, 3),
            "checks": [{"name": "runner", "status": "FAIL", "points": 0.0, "max_points": 15.0, "detail": f"rc={rc} no json"}],
        }

    sub_map = {s.get("id"): s for s in data.get("subtests", [])}
    checks: List[Dict[str, Any]] = []
    score = 0.0

    # Numba: 3 kernels x 3 pts = 9 pts
    numba_ids = ["numba_tiled_matmul_512", "numba_mandelbrot_512", "numba_reduction_1d_1m"]
    numba_passed = 0
    for sid in numba_ids:
        s = sub_map.get(sid)
        ok = bool(s and s.get("status") == "PASS")
        if ok:
            numba_passed += 1
        pts = 3.0 if ok else 0.0
        score += pts
        detail = str(s.get("detail", ""))[:180] if s else "missing subtest"
        checks.append({"name": sid, "status": "PASS" if ok else "FAIL", "points": pts, "max_points": 3.0, "detail": detail})

    # CuPy: cupy_raw_kernel = 3 pts; remaining CuPy subtests = 3 pts prorated
    raw = sub_map.get("cupy_raw_kernel")
    raw_ok = bool(raw and raw.get("status") == "PASS")
    raw_pts = 3.0 if raw_ok else 0.0
    score += raw_pts
    checks.append({
        "name": "cupy_raw_kernel",
        "status": "PASS" if raw_ok else "FAIL",
        "points": raw_pts,
        "max_points": 3.0,
        "detail": str(raw.get("detail", "missing"))[:180] if raw else "missing",
    })

    cupy_rest = [s for s in data.get("subtests", []) if str(s.get("id", "")).startswith("cupy_") and s.get("id") != "cupy_raw_kernel"]
    rest_pass = sum(1 for s in cupy_rest if s.get("status") == "PASS")
    rest_total = len(cupy_rest)
    rest_pts = round(3.0 * (rest_pass / rest_total), 2) if rest_total > 0 else 0.0
    score += rest_pts
    checks.append({
        "name": "cupy_remaining",
        "status": "PASS" if (rest_total > 0 and rest_pass == rest_total) else ("PARTIAL" if rest_pass > 0 else "FAIL"),
        "points": rest_pts,
        "max_points": 3.0,
        "detail": f"{rest_pass}/{rest_total} remaining CuPy subtests passed (honest ecosystem boundary)",
    })

    score = round(score, 2)
    return {
        "id": "cupy_numba",
        "title": "Unmodified PyPI Numba CUDA + CuPy 13.4.1",
        "score": score,
        "max_score": 15.0,
        "status": "PASS" if abs(score - 15.0) < 1e-6 else ("PARTIAL" if numba_passed == 3 else "FAIL"),
        "numba_passed": numba_passed,
        "duration_s": round(dt, 3),
        "checks": checks,
    }


def _track_3dgs_hashgrid(bin_dir: Path, timeout_scale: float) -> Dict[str, Any]:
    out_json = DEFAULT_RESULTS_DIR / "frontier_3dgs_faiss" / "scen_3dgs_hashgrid.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    script = REPO_ROOT / "tests" / "frontier_suite" / "scen_3dgs_hashgrid.py"
    env = _build_env([str(bin_dir)] + _oneapi_dirs(), DEFAULT_TESTBED / "cache" / "ptx_frontier")
    env["CUDA_A770_BIN_DIR"] = str(bin_dir)
    rc, out, dt = _run_cmd(
        [str(XPU_DAILY_PY), "-X", "utf8", str(script), "--with-native", "--out", str(out_json)],
        env,
        300.0 * timeout_scale,
    )
    data = _read_json(out_json)
    if not data:
        return {
            "id": "3dgs_hashgrid",
            "title": "3D Gaussian Splatting (Native + Diff) & Instant-NGP Hash-Grid",
            "score": 0.0,
            "max_score": 20.0,
            "status": "FAIL",
            "duration_s": round(dt, 3),
            "checks": [{"name": "runner", "status": "FAIL", "points": 0.0, "max_points": 20.0, "detail": f"rc={rc} no json"}],
        }

    checks: List[Dict[str, Any]] = []
    score = 0.0

    nat = data.get("native_3dgs_rasterizer", {})
    nat_ok = nat.get("status") == "PASS"
    nm = nat.get("metrics", {})
    score += 8.0 if nat_ok else 0.0
    checks.append({
        "name": "native_3dgs_rasterizer",
        "status": "PASS" if nat_ok else "FAIL",
        "points": 8.0 if nat_ok else 0.0,
        "max_points": 8.0,
        "detail": f"full={nm.get('full_fps')} FPS, rast={nm.get('rast_fps')} FPS, PSNR={nm.get('psnr_db')} dB, MAE={nm.get('mae')}",
    })

    d3 = data.get("differentiable_3dgs", {})
    d3_ok = d3.get("status") == "PASS"
    score += 6.0 if d3_ok else 0.0
    checks.append({
        "name": "differentiable_3dgs",
        "status": "PASS" if d3_ok else "FAIL",
        "points": 6.0 if d3_ok else 0.0,
        "max_points": 6.0,
        "detail": f"PSNR {d3.get('init_psnr_db')} -> {d3.get('final_psnr_db')} dB ({d3.get('steps_per_s')} steps/s)",
    })

    hg = data.get("instant_ngp_hashgrid", {})
    hg_ok = hg.get("status") == "PASS"
    score += 6.0 if hg_ok else 0.0
    checks.append({
        "name": "instant_ngp_hashgrid",
        "status": "PASS" if hg_ok else "FAIL",
        "points": 6.0 if hg_ok else 0.0,
        "max_points": 6.0,
        "detail": f"PSNR {hg.get('init_psnr_db')} -> {hg.get('final_psnr_db')} dB ({hg.get('steps_per_s')} steps/s)",
    })

    score = round(score, 2)
    return {
        "id": "3dgs_hashgrid",
        "title": "3D Gaussian Splatting (Native + Diff) & Instant-NGP Hash-Grid",
        "score": score,
        "max_score": 20.0,
        "status": "PASS" if abs(score - 20.0) < 1e-6 else ("PARTIAL" if score > 0 else "FAIL"),
        "duration_s": round(dt, 3),
        "checks": checks,
    }


def _track_faiss_colmap(bin_dir: Path, timeout_scale: float) -> Dict[str, Any]:
    out_json = DEFAULT_RESULTS_DIR / "frontier_3dgs_faiss" / "scen_faiss_vector_search.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    script = REPO_ROOT / "tests" / "frontier_suite" / "scen_faiss_vector_search.py"
    env = _build_env([str(bin_dir)] + _oneapi_dirs(), DEFAULT_TESTBED / "cache" / "ptx_frontier")
    rc, out, dt = _run_cmd(
        [str(XPU_DAILY_PY), "-X", "utf8", str(script), "--out", str(out_json)],
        env,
        240.0 * timeout_scale,
    )
    data = _read_json(out_json)
    if not data:
        return {
            "id": "faiss_colmap",
            "title": "FAISS 500K Vector Search & COLMAP 16K Feature Matching",
            "score": 0.0,
            "max_score": 15.0,
            "status": "FAIL",
            "duration_s": round(dt, 3),
            "checks": [{"name": "runner", "status": "FAIL", "points": 0.0, "max_points": 15.0, "detail": f"rc={rc} no json"}],
        }

    checks: List[Dict[str, Any]] = []
    score = 0.0

    fa = data.get("faiss_vector_search", {})
    fa_ok = fa.get("status") == "PASS"
    fl = fa.get("flat_l2_fp32", {})
    score += 8.0 if fa_ok else 0.0
    checks.append({
        "name": "faiss_vector_search",
        "status": "PASS" if fa_ok else "FAIL",
        "points": 8.0 if fa_ok else 0.0,
        "max_points": 8.0,
        "detail": f"FlatL2 {fl.get('qps')} QPS, {fl.get('effective_gb_s')} GB/s, Recall@10={fl.get('recall_at_10_pct')}%",
    })

    co = data.get("colmap_feature_matching", {})
    co_ok = co.get("status") == "PASS"
    score += 7.0 if co_ok else 0.0
    checks.append({
        "name": "colmap_feature_matching",
        "status": "PASS" if co_ok else "FAIL",
        "points": 7.0 if co_ok else 0.0,
        "max_points": 7.0,
        "detail": f"{co.get('gpu_match_ms')} ms, {co.get('gpairs_per_s')} Gpairs/s, overlap={co.get('overlap_pct')}%",
    })

    score = round(score, 2)
    return {
        "id": "faiss_colmap",
        "title": "FAISS 500K Vector Search & COLMAP 16K Feature Matching",
        "score": score,
        "max_score": 15.0,
        "status": "PASS" if abs(score - 15.0) < 1e-6 else ("PARTIAL" if score > 0 else "FAIL"),
        "duration_s": round(dt, 3),
        "checks": checks,
    }


def _track_torch_cu124_native(bin_dir: Path, timeout_scale: float) -> Dict[str, Any]:
    out_json = DEFAULT_RESULTS_DIR / "cu12_binary_probe.json"
    script = REPO_ROOT / "tests" / "pytorch_daily" / "probe_cu12_binary.py"
    env = _build_env([str(CU12_TORCH_LIB), str(bin_dir)] + _oneapi_dirs(), DEFAULT_TESTBED / "cache" / "ptx_cu124")
    rc, out, dt = _run_cmd(
        [str(CU12_PROBE_PY), "-X", "utf8", str(script)],
        env,
        360.0 * timeout_scale,
    )
    data = _read_json(out_json)
    if not data:
        return {
            "id": "torch_cu124_native",
            "title": "Official Unmodified NVIDIA torch 2.5.1+cu124 Binary Probe",
            "score": 0.0,
            "max_score": 10.0,
            "status": "FAIL",
            "duration_s": round(dt, 3),
            "checks": [{"name": "runner", "status": "FAIL", "points": 0.0, "max_points": 10.0, "detail": f"rc={rc} no json"}],
        }

    stages = [
        "stage1_device_query",
        "stage2_alloc_copy",
        "stage3_cublas_matmul",
        "stage4_cudnn_conv2d",
        "stage5_ptx_elementwise",
    ]
    checks: List[Dict[str, Any]] = []
    score = 0.0
    for st in stages:
        sr = data.get(st, {})
        ok = sr.get("status") == "PASS"
        pts = 2.0 if ok else 0.0
        score += pts
        tail = " | ".join(line.strip() for line in sr.get("tail", []) if line.strip() and "Failed to initialize NumPy" not in line and "cpu = _conversion_method_template" not in line)[:180]
        checks.append({
            "name": st,
            "status": str(sr.get("status", "FAIL")),
            "points": pts,
            "max_points": 2.0,
            "detail": tail,
        })

    score = round(score, 2)
    return {
        "id": "torch_cu124_native",
        "title": "Official Unmodified NVIDIA torch 2.5.1+cu124 Binary Probe",
        "score": score,
        "max_score": 10.0,
        "status": "PASS" if abs(score - 10.0) < 1e-6 else ("PARTIAL" if score > 0 else "FAIL"),
        "duration_s": round(dt, 3),
        "checks": checks,
    }


TRACK_RUNNERS: Dict[str, Callable[[Path, float], Dict[str, Any]]] = {
    "new_math_dlls": _track_new_math_dlls,
    "onnxruntime_cuda": _track_onnxruntime_cuda,
    "cupy_numba": _track_cupy_numba,
    "3dgs_hashgrid": _track_3dgs_hashgrid,
    "faiss_colmap": _track_faiss_colmap,
    "torch_cu124_native": _track_torch_cu124_native,
}


def _write_markdown(card: Dict[str, Any], md_path: Path) -> None:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# cuda-a770 Frontier CUDA Ecosystem Scorecard",
        "",
        f"- **Timestamp**: `{card['timestamp']}`",
        f"- **Bin Dir**: `{card['bin_dir']}`",
        f"- **Honest Score**: **`{card['total_score']:.2f} / {card['applicable_max']:.2f}`** (`{card['elapsed_s']:.2f}s`)",
        f"- **Gate Status**: **`{card['gate_status']}`**",
        "",
        "| Track | Status | Score | Duration |",
        "| :--- | :--- | ---: | ---: |",
    ]
    for t in card["tracks"]:
        lines.append(f"| `{t['id']}` — {t['title']} | **{t['status']}** | {t['score']:.2f} / {t['max_score']:.2f} | {t['duration_s']:.1f}s |")
    lines.append("")
    for t in card["tracks"]:
        lines.append(f"## {t['id']} ({t['score']:.2f} / {t['max_score']:.2f})")
        lines.append("")
        lines.append("| Check | Status | Pts | Detail |")
        lines.append("| :--- | :--- | ---: | :--- |")
        for c in t.get("checks", []):
            det = str(c.get("detail", "")).replace("|", "\\|").replace("\n", " ")
            lines.append(f"| `{c['name']}` | {c['status']} | {c['points']:.2f}/{c['max_points']:.2f} | {det} |")
        lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_table(card: Dict[str, Any]) -> None:
    print("\n" + "=" * 78)
    print(f"FRONTIER CUDA ECOSYSTEM SCORECARD : {card['total_score']:.2f} / {card['applicable_max']:.2f}  [{card['gate_status']}]")
    print("=" * 78)
    for t in card["tracks"]:
        print(f"  {t['id']:<20} {t['status']:<8} {t['score']:6.2f} / {t['max_score']:5.2f}  ({t['duration_s']:6.1f}s)")
    print("-" * 78)
    print(f"  TOTAL ({card['elapsed_s']:.1f}s)                 {card['total_score']:6.2f} / {card['applicable_max']:5.2f}")
    print("=" * 78)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="cuda-a770 Frontier CUDA Ecosystem Test Suite (100-pt honest rubric)")
    parser.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR), help="Directory containing cuda-a770 DLLs and test_*.exe")
    parser.add_argument("--json", dest="json_out", default=str(DEFAULT_JSON_OUT), help="Output JSON scorecard path")
    parser.add_argument("--md", dest="md_out", default=str(DEFAULT_MD_OUT), help="Output Markdown scorecard path")
    parser.add_argument("--only", default=None, help=f"Comma-separated tracks: {','.join(TRACK_ORDER)}")
    parser.add_argument("--timeout-scale", type=float, default=1.0, help="Multiplier for subprocess timeouts")
    args = parser.parse_args(argv)

    bin_dir = Path(args.bin_dir)
    timeout_scale = max(0.1, float(args.timeout_scale))
    if args.only:
        selected = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = [x for x in selected if x not in TRACK_RUNNERS]
        if unknown:
            raise SystemExit(f"Unknown --only tracks: {unknown}. Valid: {', '.join(TRACK_ORDER)}")
    else:
        selected = list(TRACK_ORDER)

    print(f"[frontier-suite] tracks={len(selected)} bin_dir={bin_dir}", flush=True)
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    for tid in TRACK_ORDER:
        if tid not in selected:
            continue
        print(f"[frontier-suite] Running track: {tid} ...", flush=True)
        res = TRACK_RUNNERS[tid](bin_dir, timeout_scale)
        results.append(res)
        print(f"  -> {res['status']} {res['score']:.2f}/{res['max_score']:.2f} ({res['duration_s']:.1f}s)", flush=True)

    elapsed_s = time.perf_counter() - t0
    total_score = round(sum(r["score"] for r in results), 2)
    applicable_max = round(sum(r["max_score"] for r in results), 2)

    by_id = {r["id"]: r for r in results}
    gate_ok = True
    for strict_id, req in (("new_math_dlls", 20.0), ("onnxruntime_cuda", 20.0), ("3dgs_hashgrid", 20.0), ("faiss_colmap", 15.0)):
        if strict_id in by_id and by_id[strict_id]["score"] < req - 1e-6:
            gate_ok = False
    if "cupy_numba" in by_id and by_id["cupy_numba"].get("numba_passed", 0) < 3:
        gate_ok = False
    if "torch_cu124_native" in by_id and by_id["torch_cu124_native"]["score"] < 6.0 - 1e-6:
        gate_ok = False

    card = {
        "suite": "frontier_cuda_ecosystems",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bin_dir": str(bin_dir),
        "total_score": total_score,
        "applicable_max": applicable_max,
        "elapsed_s": round(elapsed_s, 3),
        "gate_status": "PASS" if gate_ok else "FAIL",
        "tracks": results,
    }

    json_path = Path(args.json_out) if args.json_out else None
    md_path = Path(args.md_out) if args.md_out else None
    if json_path:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if md_path:
        _write_markdown(card, md_path)

    _print_table(card)
    if json_path:
        print(f"[frontier-suite] JSON scorecard : {json_path}")
    if md_path:
        print(f"[frontier-suite] MD   scorecard : {md_path}")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
