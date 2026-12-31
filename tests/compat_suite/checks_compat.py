"""Compatibility rubric checks (100 points total across 7 categories)."""

from __future__ import annotations

import json
import os
import re
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .common import (
    DEFAULT_BIN_DIR,
    CategoryResult,
    CheckResult,
    SuiteContext,
    build_layer_a_env,
    build_python_env,
    has_garbled_repetition,
    parse_c_suite_summary,
    proportional_status,
    run_subprocess,
)


def _find_exe(ctx: SuiteContext, name: str) -> Optional[Path]:
    cand = ctx.bin_dir / name
    if cand.is_file():
        return cand
    if re.fullmatch(r"test_[A-Za-z0-9_]+\.exe", name):
        fallback = DEFAULT_BIN_DIR / name
        if fallback.is_file():
            return fallback
    return None


def _run_c_suite_exe(ctx: SuiteContext, exe_name: str, timeout: float = 180.0) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    exe = _find_exe(ctx, exe_name)
    if exe is None:
        return None, f"{exe_name} not found in {ctx.bin_dir}"
    env = build_layer_a_env(ctx)
    res = run_subprocess([str(exe), "--bin-dir", str(ctx.bin_dir)], env=env, cwd=ctx.bin_dir, timeout=timeout * ctx.timeout_scale)
    return res, None


def _ensure_cufft_curand_nvrtc(ctx: SuiteContext) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    cached = ctx.shared_metrics.get("_raw_cufft_curand_nvrtc")
    if cached is not None:
        return cached, None
    res, err = _run_c_suite_exe(ctx, "test_cufft_curand_nvrtc.exe", timeout=180.0)
    if res is not None:
        ctx.shared_metrics["_raw_cufft_curand_nvrtc"] = res
    return res, err


def _ensure_ptx_suite(ctx: SuiteContext) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    cached = ctx.shared_metrics.get("_raw_ptx_suite")
    if cached is not None:
        return cached, None
    res, err = _run_c_suite_exe(ctx, "test_ptx_suite.exe", timeout=240.0)
    if res is not None:
        ctx.shared_metrics["_raw_ptx_suite"] = res
        m = re.search(r"cold=([0-9.]+)\s*ms\s+warm=([0-9.]+)\s*ms\s*\(([0-9.]+)x\)", res["combined"])
        if m:
            ctx.shared_metrics["ptx_cache_cold_ms"] = float(m.group(1))
            ctx.shared_metrics["ptx_cache_warm_ms"] = float(m.group(2))
            ctx.shared_metrics["ptx_cache_speedup_x"] = float(m.group(3))
    return res, err


def _ensure_cublas_suite(ctx: SuiteContext) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    cached = ctx.shared_metrics.get("_raw_cublas")
    if cached is not None:
        return cached, None
    res, err = _run_c_suite_exe(ctx, "test_cublas.exe", timeout=180.0)
    if res is not None:
        ctx.shared_metrics["_raw_cublas"] = res
        for line in res["combined"].splitlines():
            m = re.search(r"(FP16|FP32)\s+(\d+)x\2:\s*([0-9.]+)\s*ms\s*->\s*([0-9.]+)\s*TFLOPS", line)
            if m:
                key = f"gemm_{m.group(1).lower()}_{m.group(2)}_tflops"
                ctx.shared_metrics[key] = float(m.group(4))
    return res, err


def _ensure_cudnn_suite(ctx: SuiteContext) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    cached = ctx.shared_metrics.get("_raw_cudnn")
    if cached is not None:
        return cached, None
    res, err = _run_c_suite_exe(ctx, "test_cudnn.exe", timeout=180.0)
    if res is not None:
        ctx.shared_metrics["_raw_cudnn"] = res
        best_speedup = 0.0
        best_pair: Optional[Tuple[float, float]] = None
        for m in re.finditer(r"cold=([0-9.]+)ms\s+warm=([0-9.]+)ms", res["combined"]):
            cold = float(m.group(1))
            warm = float(m.group(2))
            if warm > 0.0:
                sp = cold / warm
                if sp > best_speedup:
                    best_speedup = sp
                    best_pair = (cold, warm)
        if best_pair is not None:
            ctx.shared_metrics["cudnn_lru_cold_ms"] = best_pair[0]
            ctx.shared_metrics["cudnn_lru_warm_ms"] = best_pair[1]
            ctx.shared_metrics["cudnn_lru_speedup_x"] = round(best_speedup, 2)
    return res, err


def _ensure_driver_runtime_suite(ctx: SuiteContext) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    cached = ctx.shared_metrics.get("_raw_driver_runtime")
    if cached is not None:
        return cached, None
    res, err = _run_c_suite_exe(ctx, "test_driver_runtime.exe", timeout=180.0)
    if res is not None:
        ctx.shared_metrics["_raw_driver_runtime"] = res
        m_d2d = re.search(
            r"D2D\s*\(VRAM\s*\d+MB\):\s*([0-9.]+)\s*GB/s\s*payload\s*\(([0-9.]+)\s*GB/s\s*R\+W",
            res["combined"],
        )
        if m_d2d:
            ctx.shared_metrics["d2d_payload_gbs"] = float(m_d2d.group(1))
            ctx.shared_metrics["d2d_rw_gbs"] = float(m_d2d.group(2))
        m_h2d = re.search(r"H2D\s*\(pinned\s*\d+MB\):\s*([0-9.]+)\s*GB/s", res["combined"])
        if m_h2d:
            ctx.shared_metrics["h2d_pinned_gbs"] = float(m_h2d.group(1))
        m_d2h = re.search(r"D2H\s*\(pinned\s*\d+MB\):\s*([0-9.]+)\s*GB/s", res["combined"])
        if m_d2h:
            ctx.shared_metrics["d2h_pinned_gbs"] = float(m_d2h.group(1))
    return res, err


def check_driver_runtime(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("driver_runtime", "compatibility", "Driver & Runtime API", 15.0)
    res, err = _ensure_driver_runtime_suite(ctx)
    if res is None:
        cat.checks.append(CheckResult("test_driver_runtime.exe", 15.0, 0.0, "FAIL", err or "missing"))
        return cat

    passed, failed, skipped, _ = parse_c_suite_summary(res["combined"])
    expected = max(21, passed + failed)
    pts = (min(passed, expected) / expected) * 15.0 if res["rc"] >= 0 and not res["timed_out"] else 0.0
    if res["rc"] != 0 and failed == 0:
        pts = 0.0
    status = proportional_status(pts, 15.0, failed=failed if res["rc"] == 0 else max(1, failed))
    detail = f"{passed}/{expected} passed, {failed} failed, {skipped} skipped (rc={res['rc']})"
    if res["error"]:
        detail += f"; {res['error']}"
    metrics: Dict[str, Any] = {"passed": passed, "failed": failed, "skipped": skipped, "rc": res["rc"]}
    for k in ("h2d_pinned_gbs", "d2h_pinned_gbs", "d2d_payload_gbs", "d2d_rw_gbs"):
        if k in ctx.shared_metrics:
            metrics[k] = ctx.shared_metrics[k]
    cat.checks.append(CheckResult("test_driver_runtime.exe", 15.0, pts, status, detail, metrics, res["duration_s"]))
    return cat


def check_ptx_nvrtc(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("ptx_nvrtc", "compatibility", "PTX Translator & NVRTC", 15.0)

    # test_ptx_suite.exe (11 pts)
    res_p, err_p = _ensure_ptx_suite(ctx)
    if res_p is None:
        cat.checks.append(CheckResult("test_ptx_suite.exe", 11.0, 0.0, "FAIL", err_p or "missing"))
    else:
        passed, failed, skipped, _ = parse_c_suite_summary(res_p["combined"])
        expected = max(21, passed + failed)
        pts = (min(passed, expected) / expected) * 11.0 if res_p["rc"] >= 0 and not res_p["timed_out"] else 0.0
        if res_p["rc"] != 0 and failed == 0:
            pts = 0.0
        status = proportional_status(pts, 11.0, failed=failed if res_p["rc"] == 0 else max(1, failed))
        det = f"{passed}/{expected} passed, {failed} failed, {skipped} skipped (rc={res_p['rc']})"
        if "ptx_cache_speedup_x" in ctx.shared_metrics:
            det += f"; cache={ctx.shared_metrics['ptx_cache_speedup_x']:.1f}x"
        if res_p["error"]:
            det += f"; {res_p['error']}"
        cat.checks.append(
            CheckResult(
                "test_ptx_suite.exe",
                11.0,
                pts,
                status,
                det,
                {
                    "passed": passed,
                    "failed": failed,
                    "skipped": skipped,
                    "rc": res_p["rc"],
                    "cache_speedup_x": ctx.shared_metrics.get("ptx_cache_speedup_x"),
                },
                res_p["duration_s"],
            )
        )

    # NVRTC subtests from test_cufft_curand_nvrtc.exe (4 pts)
    res_c, err_c = _ensure_cufft_curand_nvrtc(ctx)
    if res_c is None:
        cat.checks.append(CheckResult("nvrtc_subtests", 4.0, 0.0, "FAIL", err_c or "missing"))
    else:
        _, _, _, entries = parse_c_suite_summary(res_c["combined"])
        nvrtc_entries = [(st, lbl, d) for st, lbl, d in entries if "nvrtc" in lbl.lower()]
        nv_pass = sum(1 for st, _, _ in nvrtc_entries if st == "PASS")
        nv_fail = sum(1 for st, _, _ in nvrtc_entries if st == "FAIL")
        expected = max(2, nv_pass + nv_fail)
        pts = (min(nv_pass, expected) / expected) * 4.0 if not res_c["timed_out"] else 0.0
        st_lbl = proportional_status(pts, 4.0, failed=nv_fail)
        det = f"{nv_pass}/{expected} NVRTC subtests passed, {nv_fail} failed"
        if res_c["error"]:
            det += f"; {res_c['error']}"
        cat.checks.append(
            CheckResult(
                "nvrtc_subtests",
                4.0,
                pts,
                st_lbl,
                det,
                {"passed": nv_pass, "failed": nv_fail, "rc": res_c["rc"]},
                res_c["duration_s"],
            )
        )
    return cat


def check_math_libs(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("math_libs", "compatibility", "cuBLAS / cuDNN / cuFFT / cuRAND", 20.0)

    # cuBLAS (8 pts)
    res_b, err_b = _ensure_cublas_suite(ctx)
    if res_b is None:
        cat.checks.append(CheckResult("test_cublas.exe", 8.0, 0.0, "FAIL", err_b or "missing"))
    else:
        passed, failed, skipped, _ = parse_c_suite_summary(res_b["combined"])
        expected = max(8, passed + failed)
        pts = (min(passed, expected) / expected) * 8.0 if res_b["rc"] >= 0 and not res_b["timed_out"] else 0.0
        if res_b["rc"] != 0 and failed == 0:
            pts = 0.0
        det = f"{passed}/{expected} passed, {failed} failed, {skipped} skipped (rc={res_b['rc']})"
        if "gemm_fp16_4096_tflops" in ctx.shared_metrics:
            det += f"; FP16_4096={ctx.shared_metrics['gemm_fp16_4096_tflops']:.2f} TFLOPS"
        cat.checks.append(
            CheckResult(
                "test_cublas.exe",
                8.0,
                pts,
                proportional_status(pts, 8.0, failed=failed if res_b["rc"] == 0 else max(1, failed)),
                det,
                {"passed": passed, "failed": failed, "rc": res_b["rc"]},
                res_b["duration_s"],
            )
        )

    # cuDNN (8 pts)
    res_d, err_d = _ensure_cudnn_suite(ctx)
    if res_d is None:
        cat.checks.append(CheckResult("test_cudnn.exe", 8.0, 0.0, "FAIL", err_d or "missing"))
    else:
        passed, failed, skipped, _ = parse_c_suite_summary(res_d["combined"])
        expected = max(13, passed + failed)
        pts = (min(passed, expected) / expected) * 8.0 if res_d["rc"] >= 0 and not res_d["timed_out"] else 0.0
        if res_d["rc"] != 0 and failed == 0:
            pts = 0.0
        det = f"{passed}/{expected} passed, {failed} failed, {skipped} skipped (rc={res_d['rc']})"
        if "cudnn_lru_speedup_x" in ctx.shared_metrics:
            det += f"; lru={ctx.shared_metrics['cudnn_lru_speedup_x']:.1f}x"
        cat.checks.append(
            CheckResult(
                "test_cudnn.exe",
                8.0,
                pts,
                proportional_status(pts, 8.0, failed=failed if res_d["rc"] == 0 else max(1, failed)),
                det,
                {"passed": passed, "failed": failed, "rc": res_d["rc"]},
                res_d["duration_s"],
            )
        )

    # cuFFT + cuRAND (4 pts)
    res_c, err_c = _ensure_cufft_curand_nvrtc(ctx)
    if res_c is None:
        cat.checks.append(CheckResult("cufft_curand_subtests", 4.0, 0.0, "FAIL", err_c or "missing"))
    else:
        _, _, _, entries = parse_c_suite_summary(res_c["combined"])
        fr_entries = [(st, lbl, d) for st, lbl, d in entries if "cufft" in lbl.lower() or "curand" in lbl.lower()]
        fr_pass = sum(1 for st, _, _ in fr_entries if st == "PASS")
        fr_fail = sum(1 for st, _, _ in fr_entries if st == "FAIL")
        expected = max(5, fr_pass + fr_fail)
        pts = (min(fr_pass, expected) / expected) * 4.0 if not res_c["timed_out"] else 0.0
        det = f"{fr_pass}/{expected} cuFFT/cuRAND subtests passed, {fr_fail} failed"
        cat.checks.append(
            CheckResult(
                "cufft_curand_subtests",
                4.0,
                pts,
                proportional_status(pts, 4.0, failed=fr_fail),
                det,
                {"passed": fr_pass, "failed": fr_fail, "rc": res_c["rc"]},
                res_c["duration_s"],
            )
        )
    return cat


def _query_nvml_ctypes(ctx: SuiteContext) -> Dict[str, Any]:
    """Direct ctypes query against bin_dir/nvml.dll for honest raw readings."""
    script = r"""
import ctypes, json, os, sys
bin_dir = sys.argv[1]
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(bin_dir)
os.environ["PATH"] = bin_dir + ";" + os.environ.get("PATH", "")
nvml = ctypes.WinDLL(os.path.join(bin_dir, "nvml.dll"), winmode=0)
out = {"ok": False}
rc = nvml.nvmlInit_v2()
if rc != 0:
    rc = nvml.nvmlInit()
out["init_rc"] = rc
if rc != 0:
    print(json.dumps(out))
    raise SystemExit(0)
dev = ctypes.c_void_p()
out["dev_rc"] = nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(dev))
if out["dev_rc"] == 0:
    temp = ctypes.c_uint(0)
    out["temp_rc"] = nvml.nvmlDeviceGetTemperature(dev, 0, ctypes.byref(temp))
    out["temp_c"] = int(temp.value)
    pwr = ctypes.c_uint(0)
    out["pwr_rc"] = nvml.nvmlDeviceGetPowerUsage(dev, ctypes.byref(pwr))
    out["power_w"] = round(pwr.value / 1000.0, 2)
    class MemInfo(ctypes.Structure):
        _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]
    mem = MemInfo()
    out["mem_rc"] = nvml.nvmlDeviceGetMemoryInfo(dev, ctypes.byref(mem))
    out["vram_total_mib"] = round(mem.total / (1024 * 1024), 1)
    out["vram_used_mib"] = round(mem.used / (1024 * 1024), 1)
    out["vram_free_mib"] = round(mem.free / (1024 * 1024), 1)
    clk_gfx = ctypes.c_uint(0)
    clk_mem = ctypes.c_uint(0)
    out["clk_gfx_rc"] = nvml.nvmlDeviceGetClockInfo(dev, 0, ctypes.byref(clk_gfx))
    out["clk_mem_rc"] = nvml.nvmlDeviceGetClockInfo(dev, 2, ctypes.byref(clk_mem))
    out["clock_gfx_mhz"] = int(clk_gfx.value)
    out["clock_mem_mhz"] = int(clk_mem.value)
    out["ok"] = True
nvml.nvmlShutdown()
print(json.dumps(out))
"""
    env = build_layer_a_env(ctx)
    res = run_subprocess([str(ctx.venv_python if ctx.venv_python.is_file() else Path("python")), "-X", "utf8", "-c", script, str(ctx.bin_dir)], env=env, timeout=30.0)
    if res["rc"] != 0:
        return {"ok": False, "error": res["combined"].strip()[:200]}
    try:
        return json.loads(res["stdout"].strip().splitlines()[-1])
    except Exception as exc:
        return {"ok": False, "error": f"parse error: {exc}"}


def parse_nvidia_smi_table(output: str) -> Dict[str, Any]:
    parsed: Dict[str, Any] = {
        "has_header": "NVIDIA-SMI" in output and "CUDA Version" in output,
        "has_a770": ("A770" in output or "Arc" in output),
        "temp_c": None,
        "power_w": None,
        "power_cap_w": None,
        "vram_used_mib": None,
        "vram_total_mib": None,
        "gpu_util_pct": None,
    }
    # Match line like: |  0%   42C    P0   35W / 225W  |   1024MiB /  15917MiB |  10%  Default |
    m = re.search(
        r"\|\s*\d+%\s+(-?\d+)C\s+\S+\s+([0-9.]+)W\s*/\s*([0-9.]+)W\s*\|\s*(\d+)MiB\s*/\s*(\d+)MiB\s*\|\s*(\d+)%",
        output,
    )
    if m:
        parsed["temp_c"] = int(m.group(1))
        parsed["power_w"] = float(m.group(2))
        parsed["power_cap_w"] = float(m.group(3))
        parsed["vram_used_mib"] = int(m.group(4))
        parsed["vram_total_mib"] = int(m.group(5))
        parsed["gpu_util_pct"] = int(m.group(6))
    return parsed


def check_nvml_telemetry(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("nvml_telemetry", "compatibility", "NVML & Live Telemetry", 10.0)

    # 1. test_nvml.exe (4.0 pts)
    res_n, err_n = _run_c_suite_exe(ctx, "test_nvml.exe", timeout=60.0)
    if res_n is None:
        cat.checks.append(CheckResult("test_nvml.exe", 4.0, 0.0, "FAIL", err_n or "missing"))
    else:
        passed, failed, skipped, _ = parse_c_suite_summary(res_n["combined"])
        expected = max(18, passed + failed)
        pts = (min(passed, expected) / expected) * 4.0 if res_n["rc"] >= 0 and not res_n["timed_out"] else 0.0
        if res_n["rc"] != 0 and failed == 0:
            pts = 0.0
        cat.checks.append(
            CheckResult(
                "test_nvml.exe",
                4.0,
                pts,
                proportional_status(pts, 4.0, failed=failed if res_n["rc"] == 0 else max(1, failed)),
                f"{passed}/{expected} passed, {failed} failed, {skipped} skipped (rc={res_n['rc']})",
                {"passed": passed, "failed": failed, "rc": res_n["rc"]},
                res_n["duration_s"],
            )
        )

    # 2. nvidia-smi CLI (1.5 pts)
    smi_exe = _find_exe(ctx, "nvidia-smi.exe")
    parsed_smi: Dict[str, Any] = {}
    if smi_exe is None:
        cat.checks.append(CheckResult("nvidia_smi_cli", 1.5, 0.0, "FAIL", f"nvidia-smi.exe not found in {ctx.bin_dir}"))
    else:
        env = build_layer_a_env(ctx)
        res_s = run_subprocess([str(smi_exe)], env=env, cwd=ctx.bin_dir, timeout=30.0)
        parsed_smi = parse_nvidia_smi_table(res_s["stdout"])
        ctx.shared_metrics["nvidia_smi_latency_s"] = round(res_s["duration_s"], 3)
        ok_smi = res_s["rc"] == 0 and parsed_smi.get("has_header", False) and parsed_smi.get("has_a770", False)
        pts = 1.5 if ok_smi else 0.0
        det = f"rc={res_s['rc']}, header={parsed_smi.get('has_header')}, a770={parsed_smi.get('has_a770')}, elapsed={res_s['duration_s']*1000:.0f}ms"
        cat.checks.append(CheckResult("nvidia_smi_cli", 1.5, pts, "PASS" if ok_smi else "FAIL", det, parsed_smi, res_s["duration_s"]))

    # 3-5. Direct NVML live telemetry checks
    nv = _query_nvml_ctypes(ctx)
    smi_temp = parsed_smi.get("temp_c")
    nv_temp = nv.get("temp_c")
    temp_ok = (
        nv.get("ok")
        and nv.get("temp_rc") == 0
        and isinstance(nv_temp, int)
        and 0 < nv_temp < 110
        and (smi_temp is None or (0 < smi_temp < 110))
    )
    cat.checks.append(
        CheckResult(
            "live_temperature",
            1.5,
            1.5 if temp_ok else 0.0,
            "PASS" if temp_ok else "FAIL",
            f"nvml={nv_temp}C (rc={nv.get('temp_rc')}), nvidia-smi={smi_temp}C (require 0 < T < 110)",
            {"nvml_temp_c": nv_temp, "smi_temp_c": smi_temp},
        )
    )

    smi_pwr = parsed_smi.get("power_w")
    nv_pwr = nv.get("power_w")
    pwr_ok = (
        nv.get("ok")
        and nv.get("pwr_rc") == 0
        and isinstance(nv_pwr, (int, float))
        and 0.0 < float(nv_pwr) < 300.0
        and (smi_pwr is None or (0.0 < float(smi_pwr) < 300.0))
    )
    cat.checks.append(
        CheckResult(
            "live_power",
            1.5,
            1.5 if pwr_ok else 0.0,
            "PASS" if pwr_ok else "FAIL",
            f"nvml={nv_pwr}W (rc={nv.get('pwr_rc')}), nvidia-smi={smi_pwr}W (require 0 < P < 300)",
            {"nvml_power_w": nv_pwr, "smi_power_w": smi_pwr},
        )
    )

    vram_total = nv.get("vram_total_mib")
    clk_gfx = nv.get("clock_gfx_mhz")
    clk_mem = nv.get("clock_mem_mhz")
    vram_ok = nv.get("ok") and nv.get("mem_rc") == 0 and isinstance(vram_total, (int, float)) and vram_total > 12000
    clk_ok = nv.get("ok") and nv.get("clk_gfx_rc") == 0 and isinstance(clk_gfx, int) and clk_gfx > 0
    vc_pts = (0.75 if vram_ok else 0.0) + (0.75 if clk_ok else 0.0)
    vc_st = "PASS" if (vram_ok and clk_ok) else ("FAIL" if vc_pts == 0.0 else "PARTIAL")
    cat.checks.append(
        CheckResult(
            "vram_and_clocks",
            1.5,
            vc_pts,
            vc_st,
            f"vram={nv.get('vram_used_mib')}/{vram_total} MiB, gfx_clk={clk_gfx} MHz, mem_clk={clk_mem} MHz",
            {
                "vram_total_mib": vram_total,
                "vram_used_mib": nv.get("vram_used_mib"),
                "clock_gfx_mhz": clk_gfx,
                "clock_mem_mhz": clk_mem,
            },
        )
    )
    return cat


def _extract_completion_after_prompt(stdout: str, prompt: str) -> str:
    idx = stdout.find(prompt)
    if idx != -1:
        return stdout[idx + len(prompt) :].strip()
    # Fall back to last non-empty block after stripping diagnostic log lines
    lines = [
        ln
        for ln in stdout.splitlines()
        if ln.strip() and not re.match(r"^\d+\.\d+\.\d+\.\d+\s+[IWE]\s+", ln) and not ln.startswith("[cuda-a770]")
    ]
    return "\n".join(lines).strip()


def check_app_llamacpp(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("app_llamacpp", "compatibility", "Unmodified llama.cpp CUDA 12.4", 15.0)
    if ctx.is_quick:
        cat.skipped = True
        cat.skip_reason = "Skipped in --quick mode (heavy LLM workload)"
        return cat

    comp_exe = ctx.llamacpp_dir / "llama-completion.exe"
    bench_exe = ctx.llamacpp_dir / "llama-bench.exe"
    if not comp_exe.is_file() or not ctx.model_path.is_file():
        cat.checks.append(
            CheckResult(
                "llamacpp_prereqs",
                15.0,
                0.0,
                "FAIL",
                f"missing exe ({comp_exe.is_file()}) or model ({ctx.model_path.is_file()})",
            )
        )
        return cat

    env = build_layer_a_env(
        ctx,
        {
            "CUDA_A770_COMPUTE_CAP": "6.1",
            "CUDA_A770_PTX_TARGET_SM": "61",
        },
    )

    # Prompt 1: single-turn chat France check -> "Paris" (6 pts)
    # Note: even official Vulkan misses raw -no-cnv "The capital of France is" on Qwen3.5-0.8B-Q4_K_M,
    # whereas single-turn chat (-st) deterministically outputs "The capital of France is Paris."
    p1 = "What is the capital of France? Answer in one sentence."
    cmd1 = [
        str(comp_exe),
        "-m", str(ctx.model_path),
        "-st",
        "-p", p1,
        "-n", "64",
        "-c", "2048",
        "-ngl", "99",
        "--temp", "0",
        "--no-warmup",
    ]
    r1 = run_subprocess(cmd1, env=env, cwd=ctx.llamacpp_dir, timeout=180.0 * ctx.timeout_scale)
    gen1 = _extract_completion_after_prompt(r1["stdout"], p1)
    garbled1 = has_garbled_repetition(gen1)
    ok1 = r1["rc"] == 0 and ("paris" in gen1.lower()) and (not garbled1)
    cat.checks.append(
        CheckResult(
            "completion_paris",
            6.0,
            6.0 if ok1 else 0.0,
            "PASS" if ok1 else "FAIL",
            f"rc={r1['rc']} garbled={garbled1} output={gen1[:80]!r}",
            {"rc": r1["rc"], "output": gen1[:120], "garbled": garbled1},
            r1["duration_s"],
        )
    )

    # Prompt 2: "2 + 2 =" -> "4" (4 pts)
    p2 = "2 + 2 ="
    cmd2 = [
        str(comp_exe),
        "-m", str(ctx.model_path),
        "-p", p2,
        "-n", "12",
        "-c", "2048",
        "-ngl", "99",
        "--temp", "0",
        "--no-warmup",
        "-no-cnv",
        "--no-display-prompt",
    ]
    r2 = run_subprocess(cmd2, env=env, cwd=ctx.llamacpp_dir, timeout=180.0 * ctx.timeout_scale)
    gen2 = _extract_completion_after_prompt(r2["stdout"], p2)
    garbled2 = has_garbled_repetition(gen2)
    ok2 = r2["rc"] == 0 and ("4" in gen2) and (not garbled2)
    cat.checks.append(
        CheckResult(
            "completion_math",
            4.0,
            4.0 if ok2 else 0.0,
            "PASS" if ok2 else "FAIL",
            f"rc={r2['rc']} garbled={garbled2} output={gen2[:80]!r}",
            {"rc": r2["rc"], "output": gen2[:120], "garbled": garbled2},
            r2["duration_s"],
        )
    )

    # llama-bench (5 pts: 2.5 exit 0 + 2.5 CUDA graphs reused)
    if not bench_exe.is_file():
        cat.checks.append(CheckResult("llama_bench", 5.0, 0.0, "FAIL", f"missing {bench_exe}"))
        return cat

    bcmd = [
        str(bench_exe),
        "-m", str(ctx.model_path),
        "-p", "512",
        "-n", "128",
        "-ngl", "99",
        "-r", "2",
        "-o", "json",
    ]
    rb = run_subprocess(bcmd, env=env, cwd=ctx.llamacpp_dir, timeout=240.0 * ctx.timeout_scale)
    pp_tps: Optional[float] = None
    tg_tps: Optional[float] = None
    try:
        rows = json.loads(rb["stdout"])
        if isinstance(rows, list):
            for row in rows:
                if row.get("n_prompt", 0) > 0 and row.get("n_gen", 0) == 0:
                    pp_tps = float(row.get("avg_ts", 0.0))
                if row.get("n_gen", 0) > 0 and row.get("n_prompt", 0) == 0:
                    tg_tps = float(row.get("avg_ts", 0.0))
    except Exception:
        m_pp = re.search(r"\bpp512\s*\|\s*([0-9]+(?:\.[0-9]+)?)", rb["combined"])
        m_tg = re.search(r"\btg128\s*\|\s*([0-9]+(?:\.[0-9]+)?)", rb["combined"])
        if m_pp:
            pp_tps = float(m_pp.group(1))
        if m_tg:
            tg_tps = float(m_tg.group(1))

    if pp_tps is not None:
        ctx.shared_metrics["llamacpp_pp512_tps"] = round(pp_tps, 2)
    if tg_tps is not None:
        ctx.shared_metrics["llamacpp_tg128_tps"] = round(tg_tps, 2)

    bench_ok = rb["rc"] == 0 and (pp_tps is not None or tg_tps is not None)
    cat.checks.append(
        CheckResult(
            "llama_bench_exit0",
            2.5,
            2.5 if bench_ok else 0.0,
            "PASS" if bench_ok else "FAIL",
            f"rc={rb['rc']} pp512={pp_tps} tok/s tg128={tg_tps} tok/s",
            {"rc": rb["rc"], "pp512_tps": pp_tps, "tg128_tps": tg_tps},
            rb["duration_s"],
        )
    )

    # Verify CUDA graphs reused from llama-completion's common_perf_print (fallback: llama-bench verbose/output)
    reused_counts: List[int] = []
    for txt in (r1["combined"], r2["combined"], rb["combined"]):
        for m in re.finditer(r"graphs?\s+reused\s*[:=]\s*(\d+)", txt, re.IGNORECASE):
            reused_counts.append(int(m.group(1)))
    reused_count = max(reused_counts) if reused_counts else 0
    m_realloc = re.search(r"graph\s+reallocs\s*=\s*(\d+)", r1["combined"], re.IGNORECASE)
    graph_reallocs = int(m_realloc.group(1)) if m_realloc else None
    use_graphs_flag = any(("USE_GRAPHS = 1" in t or "USE_GRAPHS=1" in t) for t in (r1["combined"], r2["combined"], rb["combined"]))
    graphs_ok = rb["rc"] == 0 and reused_count > 0
    cat.checks.append(
        CheckResult(
            "llama_bench_cuda_graphs",
            2.5,
            2.5 if graphs_ok else 0.0,
            "PASS" if graphs_ok else "FAIL",
            f"rc={rb['rc']} graphs_reused={reused_count} graph_reallocs={graph_reallocs} USE_GRAPHS={use_graphs_flag}",
            {"rc": rb["rc"], "graphs_reused": reused_count, "graph_reallocs": graph_reallocs, "use_graphs_flag": use_graphs_flag},
        )
    )
    return cat


def _analyze_png_pixels(png_path: Path) -> Dict[str, Any]:
    """Verify rendered PNG is genuinely non-black and non-uniform (PIL first, zlib fallback)."""
    if not png_path.is_file() or png_path.stat().st_size == 0:
        return {"ok": False, "error": "PNG file missing or empty"}

    try:
        from PIL import Image, ImageStat  # type: ignore

        with Image.open(png_path) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            stat = ImageStat.Stat(rgb)
            # Compute grayscale luminance mean/std using Rec.601 weights approx
            gray = rgb.convert("L")
            gstat = ImageStat.Stat(gray)
            mean_v = float(gstat.mean[0])
            std_v = float(gstat.stddev[0])
            extrema = gstat.extrema[0]
            hist = gray.histogram()
            total_px = max(1, w * h)
            non_black_pct = (total_px - hist[0]) / total_px * 100.0
            valid = mean_v > 1.0 and std_v > 1.0 and non_black_pct > 0.5
            return {
                "ok": valid,
                "decoder": "PIL",
                "width": w,
                "height": h,
                "file_bytes": png_path.stat().st_size,
                "mean_luma": round(mean_v, 3),
                "std_luma": round(std_v, 3),
                "min_luma": int(extrema[0]),
                "max_luma": int(extrema[1]),
                "non_black_pct": round(non_black_pct, 2),
                "rgb_mean": [round(x, 2) for x in stat.mean],
            }
    except ImportError:
        pass

    # Pure-stdlib PNG zlib fallback (supports 8-bit RGB/RGBA non-interlaced PNG)
    raw = png_path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        return {"ok": False, "error": "Invalid PNG signature"}
    pos = 8
    w = h = color_type = bit_depth = 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            w, h, bit_depth, color_type = struct.unpack(">IIBB", data[:10])
        elif ctype == b"IDAT":
            idat.extend(data)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (2, 6) or w <= 0 or h <= 0:
        return {"ok": False, "error": f"Unsupported PNG format bit={bit_depth} color={color_type}"}
    bpp = 3 if color_type == 2 else 4
    decomp = zlib.decompress(bytes(idat))
    stride = w * bpp
    vals: List[float] = []
    p = 0
    prev = bytearray(stride)
    for _ in range(h):
        flt = decomp[p]
        p += 1
        row = bytearray(decomp[p : p + stride])
        p += stride
        if flt == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                left = row[i - bpp] if i >= bpp else 0
                row[i] = (row[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = row[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                pr = a + b - c
                pa, pb, pc = abs(pr - a), abs(pr - b), abs(pr - c)
                pred = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                row[i] = (row[i] + pred) & 0xFF
        prev = row
        for x in range(0, stride, bpp):
            vals.append(0.299 * row[x] + 0.587 * row[x + 1] + 0.114 * row[x + 2])
    n = max(1, len(vals))
    mean_v = sum(vals) / n
    var_v = sum((v - mean_v) ** 2 for v in vals) / n
    std_v = var_v ** 0.5
    non_black_pct = sum(1 for v in vals if v > 0.5) / n * 100.0
    valid = mean_v > 1.0 and std_v > 1.0 and non_black_pct > 0.5
    return {
        "ok": valid,
        "decoder": "zlib",
        "width": w,
        "height": h,
        "file_bytes": len(raw),
        "mean_luma": round(mean_v, 3),
        "std_luma": round(std_v, 3),
        "non_black_pct": round(non_black_pct, 2),
    }


def check_app_blender(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("app_blender", "compatibility", "Blender 5.1 Cycles CUDA", 10.0)
    if ctx.is_quick:
        cat.skipped = True
        cat.skip_reason = "Skipped in --quick mode (heavy Cycles PTX render)"
        return cat

    if not ctx.blender_exe.is_file() or not ctx.blender_probe.is_file():
        cat.checks.append(CheckResult("blender_prereqs", 10.0, 0.0, "FAIL", f"missing blender ({ctx.blender_exe.is_file()}) or probe ({ctx.blender_probe.is_file()})"))
        return cat

    # Remove stale output PNG before running so we never verify an old artifact
    stale_png = Path(tempfile.gettempdir()) / "cuda_a770_blender_probe.png"
    if stale_png.exists():
        try:
            stale_png.unlink()
        except OSError:
            pass

    wmi_guard_dir = Path(__file__).resolve().parent / "_blender_wmi_guard"
    blender_extra = {"CUDA_A770_COMPUTE_CAP": ctx.compute_cap}
    blender_cache_default = ctx.cache_dir.parent / "ptx_blender"
    if blender_cache_default.is_dir() and str(ctx.cache_dir).lower().endswith("ptx_compat_suite"):
        blender_extra["CUDA_A770_CACHE_DIR"] = str(blender_cache_default)
    if wmi_guard_dir.is_dir():
        existing_pp = os.environ.get("PYTHONPATH", "")
        blender_extra["PYTHONPATH"] = f"{wmi_guard_dir};{existing_pp}" if existing_pp else str(wmi_guard_dir)
    env = build_layer_a_env(ctx, blender_extra)
    cmd = [
        str(ctx.blender_exe),
        "-b",
        "--factory-startup",
        "--python-use-system-env",
        "--python",
        str(ctx.blender_probe),
    ]
    res = run_subprocess(cmd, env=env, timeout=300.0 * ctx.timeout_scale)
    probe: Dict[str, Any] = {}
    for line in res["combined"].splitlines():
        if line.startswith("PROBE_JSON="):
            try:
                probe = json.loads(line[len("PROBE_JSON=") :])
            except Exception:
                pass

    exit_ok = res["rc"] == 0 and bool(probe) and not probe.get("error")
    cat.checks.append(
        CheckResult(
            "blender_exit0",
            2.0,
            2.0 if exit_ok else 0.0,
            "PASS" if exit_ok else "FAIL",
            f"rc={res['rc']} err={probe.get('error') or res['error']}",
            {"rc": res["rc"], "blender_version": probe.get("blender_version")},
            res["duration_s"],
        )
    )

    cuda_devs = [d for d in probe.get("devices", []) if d.get("type") == "CUDA"]
    a770_detected = bool(probe.get("cuda_detected")) and any(
        ("a770" in d.get("name", "").lower() or "arc" in d.get("name", "").lower()) for d in cuda_devs
    )
    cat.checks.append(
        CheckResult(
            "blender_detects_a770_cuda",
            3.0,
            3.0 if a770_detected else 0.0,
            "PASS" if a770_detected else "FAIL",
            f"cuda_detected={probe.get('cuda_detected')} cuda_devices={[d.get('name') for d in cuda_devs]} cap={ctx.compute_cap}",
            {"cuda_devices": cuda_devs},
        )
    )

    render_path = Path(probe.get("render_path") or stale_png)
    png_exists = bool(probe.get("render_ok")) and render_path.is_file() and render_path.stat().st_size > 0
    cat.checks.append(
        CheckResult(
            "blender_produces_png",
            2.0,
            2.0 if png_exists else 0.0,
            "PASS" if png_exists else "FAIL",
            f"render_ok={probe.get('render_ok')} path={render_path} bytes={render_path.stat().st_size if render_path.is_file() else 0}",
            {"render_seconds": probe.get("render_seconds")},
        )
    )

    if png_exists:
        px = _analyze_png_pixels(render_path)
        px_ok = bool(px.get("ok"))
        cat.checks.append(
            CheckResult(
                "blender_png_pixels_valid",
                3.0,
                3.0 if px_ok else 0.0,
                "PASS" if px_ok else "FAIL",
                f"mean={px.get('mean_luma')} std={px.get('std_luma')} non_black={px.get('non_black_pct')}% ({px.get('decoder')})",
                px,
            )
        )
    else:
        cat.checks.append(CheckResult("blender_png_pixels_valid", 3.0, 0.0, "FAIL", "No PNG rendered to inspect"))
    return cat


def check_python_ai_ecosystem(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("python_ai_ecosystem", "compatibility", "Python AI Ecosystem (Layer B)", 15.0)
    if ctx.is_quick:
        cat.skipped = True
        cat.skip_reason = "Skipped in --quick mode (heavy PyTorch/HF/Diffusers workloads)"
        return cat

    scripts = [
        ("test_unmodified_cuda_core.py", 2.5, 180.0),
        ("test_training_workloads.py", 2.5, 240.0),
        ("test_ai_ecosystem_shims.py", 2.5, 180.0),
        ("test_hf_transformers_llm.py", 2.5, 240.0),
        ("test_diffusers_timm_comfy_models.py", 2.5, 300.0),
        ("test_local_int4_fast.py", 2.5, 180.0),
    ]
    if not ctx.venv_python.is_file():
        cat.checks.append(CheckResult("venv_python", 15.0, 0.0, "FAIL", f"missing {ctx.venv_python}"))
        return cat

    env = build_python_env(ctx)
    for fname, pts_max, timeout_s in scripts:
        sp = ctx.pytorch_daily_dir / fname
        if not sp.is_file():
            cat.checks.append(CheckResult(fname, pts_max, 0.0, "FAIL", f"missing {sp}"))
            continue
        res = run_subprocess([str(ctx.venv_python), "-X", "utf8", str(sp)], env=env, cwd=ctx.pytorch_daily_dir, timeout=timeout_s * ctx.timeout_scale)
        comb = res["combined"]
        has_winerr_1114 = "WinError 1114" in comb
        ok = (
            res["rc"] == 0
            and not res["timed_out"]
            and not has_winerr_1114
            and "[BOUNDARY]" not in comb
            and "[FAIL]" not in comb
            and "Traceback" not in comb
        )
        if fname == "test_local_int4_fast.py":
            # Require all three Triton INT4 checks to have genuinely printed PASS (no silent early return 0).
            for required_marker in ("[PASS] triton_quantize_rowwise:", "[PASS] triton_int8_linear:", "[PASS] triton_int8_linear_per_row:"):
                if required_marker not in comb:
                    ok = False

        # Capture Layer B overhead vs native XPU for performance_parity
        if fname == "test_unmodified_cuda_core.py":
            overheads: Dict[str, float] = {}
            for line in comb.splitlines():
                m = re.search(r"^\s*(.+?)\s*\|\s*cuda=\s*[0-9.]+\s*ms\s*\|\s*xpu=\s*[0-9.]+\s*ms\s*\|\s*overhead=\s*([+-]?[0-9.]+)%", line)
                if m:
                    overheads[m.group(1).strip()] = float(m.group(2))
            if overheads:
                ctx.shared_metrics["layer_b_core_overheads_pct"] = overheads

        if fname == "test_training_workloads.py":
            tr_overheads: Dict[str, float] = {}
            for m in re.finditer(r"([A-Za-z0-9_ ()-]+?)\s+overhead=([+-]?[0-9.]+)%", comb):
                tr_overheads[m.group(1).strip()] = float(m.group(2))
            if tr_overheads:
                ctx.shared_metrics["layer_b_training_overheads_pct"] = tr_overheads

        det = f"rc={res['rc']}"
        if has_winerr_1114:
            det += " WinError 1114 detected!"
        if res["error"]:
            det += f" {res['error']}"
        elif not ok:
            tail = " | ".join(ln.strip() for ln in comb.splitlines()[-3:] if ln.strip())
            det += f" tail={tail[:120]}"

        cat.checks.append(CheckResult(fname, pts_max, pts_max if ok else 0.0, "PASS" if ok else "FAIL", det, {"rc": res["rc"], "winerror_1114": has_winerr_1114}, res["duration_s"]))

    return cat


COMPAT_CHECKERS = {
    "driver_runtime": check_driver_runtime,
    "ptx_nvrtc": check_ptx_nvrtc,
    "math_libs": check_math_libs,
    "nvml_telemetry": check_nvml_telemetry,
    "app_llamacpp": check_app_llamacpp,
    "app_blender": check_app_blender,
    "python_ai_ecosystem": check_python_ai_ecosystem,
}
