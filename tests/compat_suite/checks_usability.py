"""Usability rubric checks (100 points total across 5 categories)."""

from __future__ import annotations

import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .checks_compat import _ensure_cublas_suite, _ensure_cudnn_suite, _ensure_driver_runtime_suite, _ensure_ptx_suite
from .common import (
    DEFAULT_AILA_DIR,
    DEFAULT_COMFY_DIR,
    DEFAULT_SYS32_NVCUDA,
    REPO_ROOT,
    CategoryResult,
    CheckResult,
    SuiteContext,
    build_fresh_registry_env,
    build_layer_a_env,
    build_python_env,
    get_user_path_from_registry,
    run_subprocess,
)


def check_terminal_ux(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("terminal_ux", "usability", "Terminal UX & Zero-Conflict CLI", 25.0)
    fresh_env = build_fresh_registry_env()

    # 1. Fresh-PATH nvidia-smi (3 pts)
    r_where_smi = run_subprocess(["where.exe", "nvidia-smi"], env=fresh_env, timeout=10.0)
    r_smi = run_subprocess(["cmd.exe", "/c", "nvidia-smi"], env=fresh_env, timeout=20.0)
    resolved_smi = r_where_smi["stdout"].strip().splitlines()[0] if r_where_smi["stdout"].strip() else ""
    smi_ok = (
        r_where_smi["rc"] == 0
        and str(ctx.cli_dir).lower() in resolved_smi.lower()
        and r_smi["rc"] == 0
        and "NVIDIA-SMI" in r_smi["stdout"]
    )
    cat.checks.append(
        CheckResult(
            "fresh_path_nvidia_smi",
            3.0,
            3.0 if smi_ok else 0.0,
            "PASS" if smi_ok else "FAIL",
            f"resolved={resolved_smi!r} rc={r_smi['rc']} elapsed={r_smi['duration_s']*1000:.0f}ms",
            {"resolved": resolved_smi, "rc": r_smi["rc"]},
            r_smi["duration_s"],
        )
    )

    # 2. Fresh-PATH cuda-a770-run (3 pts)
    r_where_run = run_subprocess(["where.exe", "cuda-a770-run"], env=fresh_env, timeout=10.0)
    resolved_run = r_where_run["stdout"].strip().splitlines()[0] if r_where_run["stdout"].strip() else ""
    r_run = run_subprocess(["cmd.exe", "/c", "cuda-a770-run", "--", "cmd.exe", "/c", "echo", "A770_RUN_OK"], env=fresh_env, timeout=15.0)
    run_ok = (
        r_where_run["rc"] == 0
        and str(ctx.cli_dir).lower() in resolved_run.lower()
        and r_run["rc"] == 0
        and "A770_RUN_OK" in r_run["stdout"]
    )
    cat.checks.append(
        CheckResult(
            "fresh_path_cuda_a770_run",
            3.0,
            3.0 if run_ok else 0.0,
            "PASS" if run_ok else "FAIL",
            f"resolved={resolved_run!r} rc={r_run['rc']}",
            {"resolved": resolved_run, "rc": r_run["rc"]},
            r_run["duration_s"],
        )
    )

    # 3. Fresh-PATH cuda-a770-python (4 pts)
    r_where_py = run_subprocess(["where.exe", "cuda-a770-python"], env=fresh_env, timeout=10.0)
    resolved_py = r_where_py["stdout"].strip().splitlines()[0] if r_where_py["stdout"].strip() else ""
    py_probe = "import cuda_a770, torch; print('ENABLED=' + str(cuda_a770.is_enabled()) + ' CUDA=' + str(torch.cuda.is_available()))"
    r_py = run_subprocess(["cmd.exe", "/c", "cuda-a770-python", "-c", py_probe], env=fresh_env, timeout=60.0)
    py_ok = (
        r_where_py["rc"] == 0
        and str(ctx.cli_dir).lower() in resolved_py.lower()
        and r_py["rc"] == 0
        and "ENABLED=True" in r_py["stdout"]
        and "CUDA=True" in r_py["stdout"]
    )
    cat.checks.append(
        CheckResult(
            "fresh_path_cuda_a770_python",
            4.0,
            4.0 if py_ok else 0.0,
            "PASS" if py_ok else "FAIL",
            f"resolved={resolved_py!r} rc={r_py['rc']} out={r_py['stdout'].strip()[:90]!r}",
            {"resolved": resolved_py, "rc": r_py["rc"]},
            r_py["duration_s"],
        )
    )

    # 4. PowerShell cuda-a770-on / status / off exact PATH & env restore (6 pts)
    if not ctx.profile_ps1.is_file():
        cat.checks.append(CheckResult("ps_toggle_exact_restore", 6.0, 0.0, "FAIL", f"missing {ctx.profile_ps1}"))
    else:
        ps_script = f"""
$ErrorActionPreference = 'Stop'
. '{ctx.profile_ps1}'
$origPath = $env:PATH
$origCap = $env:CUDA_A770_COMPUTE_CAP
$origAuto = $env:CUDA_A770_AUTO_ENABLE
$origDisable = $env:CUDA_A770_DISABLE
$pyExe = '{ctx.venv_python}'
if (-not (Test-Path $pyExe)) {{ $pyExe = 'python' }}
$probeCode = 'import cuda_a770; print("XLUDA_CHILD_ENABLED=" + str(cuda_a770.is_enabled()))'
$env:PYTHONDONTWRITEBYTECODE = '1'
cuda-a770-on -Quiet
$onStatus = (cuda-a770-status | Out-String)
$onActive = ($env:CUDA_A770_AUTO_ENABLE -eq '1') -and ($env:PATH -ne $origPath) -and (-not $env:CUDA_A770_DISABLE)
cuda-a770-off -Quiet
$pathRestored = ($env:PATH -ceq $origPath)
$capRestored = ($env:CUDA_A770_COMPUTE_CAP -eq $origCap)
$autoRestored = ($env:CUDA_A770_AUTO_ENABLE -eq $origAuto)
$disableSetOnOff = ($env:CUDA_A770_DISABLE -eq '1')
$offChildOut = (& $pyExe -B -X utf8 -c $probeCode 2>$null | Out-String)
$offChildDisabled = ($offChildOut -match 'XLUDA_CHILD_ENABLED=False')
[Environment]::SetEnvironmentVariable('CUDA_A770_DISABLE', $null, 'Process')
$env:CUDA_A770_AUTO_ENABLE = '0'
$auto0ChildOut = (& $pyExe -B -X utf8 -c $probeCode 2>$null | Out-String)
$auto0ChildDisabled = ($auto0ChildOut -match 'XLUDA_CHILD_ENABLED=False')
[Environment]::SetEnvironmentVariable('CUDA_A770_AUTO_ENABLE', $origAuto, 'Process')
cuda-a770-on -Quiet
$reactivateOk = (($env:CUDA_A770_AUTO_ENABLE -eq '1') -and (-not $env:CUDA_A770_DISABLE))
cuda-a770-off -Quiet
[Environment]::SetEnvironmentVariable('CUDA_A770_AUTO_ENABLE', $origAuto, 'Process')
[Environment]::SetEnvironmentVariable('CUDA_A770_DISABLE', $origDisable, 'Process')
$env:PATH = $origPath
@{{
  on_active = $onActive
  path_restored = $pathRestored
  cap_restored = $capRestored
  auto_restored = $autoRestored
  disable_set_on_off = $disableSetOnOff
  child_off_disabled = $offChildDisabled
  child_auto0_disabled = $auto0ChildDisabled
  reactivate_ok = $reactivateOk
  orig_len = $origPath.Length
  final_len = $env:PATH.Length
  status_has_active = ($onStatus -match 'ACTIVE|ENABLED|ON')
}} | ConvertTo-Json -Compress
"""
        r_ps = run_subprocess(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_script], env=fresh_env, timeout=30.0)
        info: Dict[str, Any] = {}
        try:
            info = json.loads(r_ps["stdout"].strip().splitlines()[-1])
        except Exception:
            pass
        ok_ps = (
            r_ps["rc"] == 0
            and bool(info.get("on_active"))
            and bool(info.get("path_restored"))
            and bool(info.get("auto_restored"))
            and bool(info.get("cap_restored"))
            and bool(info.get("disable_set_on_off"))
            and bool(info.get("child_off_disabled"))
            and bool(info.get("child_auto0_disabled"))
            and bool(info.get("reactivate_ok"))
            and bool(info.get("status_has_active"))
        )
        cat.checks.append(
            CheckResult(
                "ps_toggle_exact_restore",
                6.0,
                6.0 if ok_ps else 0.0,
                "PASS" if ok_ps else "FAIL",
                f"rc={r_ps['rc']} on_active={info.get('on_active')} path_restored={info.get('path_restored')} "
                f"auto_restored={info.get('auto_restored')} cap_restored={info.get('cap_restored')} "
                f"disable_off={info.get('disable_set_on_off')} child_off_dis={info.get('child_off_disabled')} "
                f"child_auto0_dis={info.get('child_auto0_disabled')} react={info.get('reactivate_ok')} "
                f"len={info.get('orig_len')}->{info.get('final_len')}",
                info,
                r_ps["duration_s"],
            )
        )

    # 5. System32\nvcuda.dll absent (3 pts)
    sys32_absent = not DEFAULT_SYS32_NVCUDA.exists()
    cat.checks.append(
        CheckResult(
            "system32_nvcuda_absent",
            3.0,
            3.0 if sys32_absent else 0.0,
            "PASS" if sys32_absent else "FAIL",
            f"{DEFAULT_SYS32_NVCUDA} exists={not sys32_absent}",
        )
    )

    # 6. Zero DLLs in cli\ (3 pts)
    dlls_in_cli = [p.name for p in ctx.cli_dir.glob("*.dll")] if ctx.cli_dir.is_dir() else ["<cli_dir missing>"]
    zero_dlls = ctx.cli_dir.is_dir() and len(dlls_in_cli) == 0
    cat.checks.append(
        CheckResult(
            "zero_dlls_in_cli",
            3.0,
            3.0 if zero_dlls else 0.0,
            "PASS" if zero_dlls else "FAIL",
            f"dll_count={len(dlls_in_cli)} found={dlls_in_cli[:5]}",
            {"dlls": dlls_in_cli},
        )
    )

    # 7. User PATH has cli\ and NOT bin\ (3 pts)
    user_path = get_user_path_from_registry()
    entries = [e.strip().rstrip("\\").lower() for e in user_path.split(";") if e.strip()]
    cli_norm = str(ctx.cli_dir).rstrip("\\").lower()
    bin_norm = str(ctx.install_root / "bin").rstrip("\\").lower()
    has_cli = cli_norm in entries
    has_bin = bin_norm in entries
    path_ok = has_cli and not has_bin
    cat.checks.append(
        CheckResult(
            "user_path_clean",
            3.0,
            3.0 if path_ok else 0.0,
            "PASS" if path_ok else "FAIL",
            f"has_cli={has_cli} has_bin={has_bin}",
            {"has_cli": has_cli, "has_bin": has_bin},
        )
    )
    return cat


def check_startup_cache(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("startup_cache", "usability", "Startup Latency & Cache Speedups", 20.0)

    # 1. PTX cache warm/cold speedup >= 100x (6 pts)
    ptx_sp = ctx.shared_metrics.get("ptx_cache_speedup_x")
    if ptx_sp is None and not ctx.is_quick:
        _ensure_ptx_suite(ctx)
        ptx_sp = ctx.shared_metrics.get("ptx_cache_speedup_x")
    if ptx_sp is None:
        cat.checks.append(CheckResult("ptx_cache_speedup", 6.0, 0.0, "NA", "Skipped in --quick (no PTX suite metric yet)"))
    else:
        ok = float(ptx_sp) >= 100.0
        cat.checks.append(
            CheckResult(
                "ptx_cache_speedup",
                6.0,
                6.0 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"speedup={ptx_sp:.1f}x (cold={ctx.shared_metrics.get('ptx_cache_cold_ms')}ms warm={ctx.shared_metrics.get('ptx_cache_warm_ms')}ms; target >= 100x)",
                {"speedup_x": ptx_sp},
            )
        )

    # 2. cuDNN LRU speedup >= 10x (5 pts)
    cudnn_sp = ctx.shared_metrics.get("cudnn_lru_speedup_x")
    if cudnn_sp is None and not ctx.is_quick:
        _ensure_cudnn_suite(ctx)
        cudnn_sp = ctx.shared_metrics.get("cudnn_lru_speedup_x")
    if cudnn_sp is None:
        cat.checks.append(CheckResult("cudnn_lru_speedup", 5.0, 0.0, "NA", "Skipped in --quick (no cuDNN suite metric yet)"))
    else:
        ok = float(cudnn_sp) >= 10.0
        cat.checks.append(
            CheckResult(
                "cudnn_lru_speedup",
                5.0,
                5.0 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"speedup={cudnn_sp:.1f}x (cold={ctx.shared_metrics.get('cudnn_lru_cold_ms')}ms warm={ctx.shared_metrics.get('cudnn_lru_warm_ms')}ms; target >= 10x)",
                {"speedup_x": cudnn_sp},
            )
        )

    # 3. PowerShell profile load time < 150 ms (4.5 pts)
    if not ctx.profile_ps1.is_file():
        cat.checks.append(CheckResult("ps_profile_load_ms", 4.5, 0.0, "FAIL", f"missing {ctx.profile_ps1}"))
    else:
        samples_ms: List[float] = []
        ps_cmd = (
            f"$sw = [System.Diagnostics.Stopwatch]::StartNew(); "
            f". '{ctx.profile_ps1}'; $sw.Stop(); "
            f"Write-Output ([math]::Round($sw.Elapsed.TotalMilliseconds, 2))"
        )
        for _ in range(3):
            r = run_subprocess(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", ps_cmd], timeout=20.0)
            if r["rc"] == 0:
                try:
                    samples_ms.append(float(r["stdout"].strip().splitlines()[-1]))
                except ValueError:
                    pass
        if samples_ms:
            med_ms = statistics.median(samples_ms)
            ok = med_ms < 150.0
            cat.checks.append(
                CheckResult(
                    "ps_profile_load_ms",
                    4.5,
                    4.5 if ok else 0.0,
                    "PASS" if ok else "FAIL",
                    f"median={med_ms:.2f}ms samples={samples_ms} (target < 150ms)",
                    {"median_ms": med_ms, "samples_ms": samples_ms},
                )
            )
        else:
            cat.checks.append(CheckResult("ps_profile_load_ms", 4.5, 0.0, "FAIL", "Could not measure profile load time"))

    # 4. nvidia-smi CLI latency < 2.0 s (4.5 pts)
    smi_cmd = ctx.cli_dir / "nvidia-smi.cmd"
    if not smi_cmd.is_file():
        cat.checks.append(CheckResult("nvidia_smi_latency_s", 4.5, 0.0, "FAIL", f"missing {smi_cmd}"))
    else:
        fresh_env = build_fresh_registry_env()
        lats: List[float] = []
        rc_ok = True
        for _ in range(2):
            r = run_subprocess(["cmd.exe", "/c", str(smi_cmd)], env=fresh_env, timeout=20.0)
            if r["rc"] != 0:
                rc_ok = False
            lats.append(round(r["duration_s"], 3))
        med_s = statistics.median(lats)
        ok = rc_ok and med_s < 2.0
        cat.checks.append(
            CheckResult(
                "nvidia_smi_latency_s",
                4.5,
                4.5 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"median={med_s:.3f}s samples={lats} rc_ok={rc_ok} (target < 2.0s)",
                {"median_s": med_s, "samples_s": lats},
            )
        )
    return cat


def check_diagnostics_safety(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("diagnostics_safety", "usability", "Diagnostics, Safety & State Restore", 20.0)
    py_exe = str(ctx.venv_python) if ctx.venv_python.is_file() else "python"

    # 1. cuda_a770.disable() full state restore (incl. triton env) (8 pts)
    disable_script = r"""
import json, os, sys
import torch
import cuda_a770

# Start from disabled baseline if sitecustomize auto-enabled
cuda_a770.disable()

# Snapshot environment + key patch targets
tracked_prefixes = ("TRITON_", "CUDA_A770_", "TORCH_XPU_")
env_before = {k: v for k, v in os.environ.items() if k.startswith(tracked_prefixes)}
orig_cuda_fn = torch.Tensor.cuda
orig_avail_fn = torch.cuda.is_available
had_triton = "triton" in sys.modules

cuda_a770.enable()
enabled_ok = bool(cuda_a770.is_enabled())
avail_when_on = bool(torch.cuda.is_available())

cuda_a770.disable()
disabled_ok = not bool(cuda_a770.is_enabled())
env_after = {k: v for k, v in os.environ.items() if k.startswith(tracked_prefixes)}
tensor_cuda_restored = (torch.Tensor.cuda is orig_cuda_fn)
avail_fn_restored = (torch.cuda.is_available is orig_avail_fn)
triton_env_diffs = {}
all_keys = set(env_before) | set(env_after)
for k in sorted(all_keys):
    if env_before.get(k) != env_after.get(k):
        if "TRITON" in k or k not in ("CUDA_A770_BIN_DIR", "CUDA_A770_AUTO_ENABLE"):
            triton_env_diffs[k] = {"before": env_before.get(k), "after": env_after.get(k)}
all_env_diffs = {k: {"before": env_before.get(k), "after": env_after.get(k)} for k in sorted(all_keys) if env_before.get(k) != env_after.get(k)}

print(json.dumps({
    "enabled_ok": enabled_ok,
    "avail_when_on": avail_when_on,
    "disabled_ok": disabled_ok,
    "tensor_cuda_restored": tensor_cuda_restored,
    "avail_fn_restored": avail_fn_restored,
    "env_diffs": all_env_diffs,
    "triton_env_diffs": triton_env_diffs,
    "had_triton_before": had_triton,
}))
"""
    env_dis = build_python_env(ctx, {"CUDA_A770_AUTO_ENABLE": "0", "CUDA_A770_DISABLE": "1"})
    r_dis = run_subprocess([py_exe, "-B", "-X", "utf8", "-c", disable_script], env=env_dis, timeout=60.0)
    dis_info: Dict[str, Any] = {}
    if r_dis["rc"] == 0 and r_dis["stdout"].strip():
        try:
            dis_info = json.loads(r_dis["stdout"].strip().splitlines()[-1])
        except Exception:
            pass
    ok_dis = (
        r_dis["rc"] == 0
        and bool(dis_info.get("enabled_ok"))
        and bool(dis_info.get("avail_when_on"))
        and bool(dis_info.get("disabled_ok"))
        and bool(dis_info.get("tensor_cuda_restored"))
        and bool(dis_info.get("avail_fn_restored"))
        and len(dis_info.get("env_diffs", {})) == 0
    )
    det_dis = (
        f"rc={r_dis['rc']} enabled={dis_info.get('enabled_ok')} disabled={dis_info.get('disabled_ok')} "
        f"tensor_cuda_restored={dis_info.get('tensor_cuda_restored')} avail_restored={dis_info.get('avail_fn_restored')} "
        f"env_diffs={list(dis_info.get('env_diffs', {}).keys())}"
    )
    if r_dis["rc"] != 0:
        det_dis += f" err={r_dis['stderr'].strip()[:120]}"
    cat.checks.append(CheckResult("disable_full_state_restore", 8.0, 8.0 if ok_dis else 0.0, "PASS" if ok_dis else "FAIL", det_dis, dis_info, r_dis["duration_s"]))

    # 2. Clean error codes on invalid CUDA calls (no hard crash) (6 pts)
    err_script = r"""
import ctypes, json, os, sys
bin_dir = sys.argv[1]
if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(bin_dir)
os.environ["PATH"] = bin_dir + ";" + os.environ.get("PATH", "")
cu = ctypes.WinDLL(os.path.join(bin_dir, "nvcuda.dll"), winmode=0)
rt = ctypes.WinDLL(os.path.join(bin_dir, "cudart64_12.dll"), winmode=0)

cu.cuInit.restype = ctypes.c_int
init_rc = cu.cuInit(0)

dev = ctypes.c_int(-1)
cu.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
cu.cuDeviceGet.restype = ctypes.c_int
bad_dev_rc = cu.cuDeviceGet(ctypes.byref(dev), 999)

mod = ctypes.c_void_p()
cu.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
cu.cuModuleLoadData.restype = ctypes.c_int
bad_ptx = b"INVALID_PTX_GARBAGE_DATA\x00"
bad_mod_rc = cu.cuModuleLoadData(ctypes.byref(mod), bad_ptx)

cu.cuMemFree_v2.argtypes = [ctypes.c_ulonglong]
cu.cuMemFree_v2.restype = ctypes.c_int
free_null_rc = cu.cuMemFree_v2(0)

rt.cudaSetDevice.argtypes = [ctypes.c_int]
rt.cudaSetDevice.restype = ctypes.c_int
rt_bad_dev = rt.cudaSetDevice(999)

rt.cudaGetErrorString.argtypes = [ctypes.c_int]
rt.cudaGetErrorString.restype = ctypes.c_char_p
err_str = rt.cudaGetErrorString(rt_bad_dev)
err_str_txt = err_str.decode("utf-8", errors="replace") if err_str else ""

print(json.dumps({
    "init_rc": init_rc,
    "bad_dev_rc": bad_dev_rc,
    "bad_mod_rc": bad_mod_rc,
    "free_null_rc": free_null_rc,
    "rt_bad_dev": rt_bad_dev,
    "err_str": err_str_txt,
}))
"""
    env_a = build_layer_a_env(ctx)
    r_err = run_subprocess([py_exe, "-X", "utf8", "-c", err_script, str(ctx.bin_dir)], env=env_a, timeout=30.0)
    e_info: Dict[str, Any] = {}
    if r_err["rc"] == 0 and r_err["stdout"].strip():
        try:
            e_info = json.loads(r_err["stdout"].strip().splitlines()[-1])
        except Exception:
            pass
    ok_err = (
        r_err["rc"] == 0
        and e_info.get("init_rc") == 0
        and e_info.get("bad_dev_rc", 0) != 0
        and e_info.get("bad_mod_rc", 0) != 0
        and e_info.get("rt_bad_dev", 0) != 0
        and bool(e_info.get("err_str"))
    )
    cat.checks.append(
        CheckResult(
            "clean_invalid_cuda_errors",
            6.0,
            6.0 if ok_err else 0.0,
            "PASS" if ok_err else "FAIL",
            f"rc={r_err['rc']} bad_dev={e_info.get('bad_dev_rc')} bad_ptx={e_info.get('bad_mod_rc')} "
            f"rt_bad_dev={e_info.get('rt_bad_dev')} err_str={e_info.get('err_str')!r}"
            + (f" err={r_err['stderr'].strip()[:120]}" if r_err["rc"] != 0 else ""),
            e_info,
            r_err["duration_s"],
        )
    )

    # 3. CUDA_A770_SPOOF_NAME override works (3 pts Layer B + 3 pts Layer A = 6 pts)
    spoof_name = "NVIDIA GeForce RTX 4090 (Test)"
    spoof_script = r"""
import ctypes, json, os, sys
bin_dir = sys.argv[1]
import torch, cuda_a770
if not cuda_a770.is_enabled():
    cuda_a770.enable()
py_name = torch.cuda.get_device_name(0)

if hasattr(os, "add_dll_directory"):
    os.add_dll_directory(bin_dir)
os.environ["PATH"] = bin_dir + ";" + os.environ.get("PATH", "")
cu = ctypes.WinDLL(os.path.join(bin_dir, "nvcuda.dll"), winmode=0)
cu.cuInit(0)
dev = ctypes.c_int(0)
cu.cuDeviceGet(ctypes.byref(dev), 0)
buf = ctypes.create_string_buffer(256)
cu.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
cu.cuDeviceGetName.restype = ctypes.c_int
rc = cu.cuDeviceGetName(buf, 256, dev)
c_name = buf.value.decode("utf-8", errors="replace")
print(json.dumps({"layer_b_name": py_name, "layer_a_name": c_name, "cu_rc": rc}))
"""
    env_sp = build_python_env(ctx, {"CUDA_A770_SPOOF_NAME": spoof_name})
    r_sp = run_subprocess([py_exe, "-X", "utf8", "-c", spoof_script, str(ctx.bin_dir)], env=env_sp, timeout=45.0)
    sp_info: Dict[str, Any] = {}
    if r_sp["rc"] == 0 and r_sp["stdout"].strip():
        try:
            sp_info = json.loads(r_sp["stdout"].strip().splitlines()[-1])
        except Exception:
            pass
    b_ok = r_sp["rc"] == 0 and spoof_name in str(sp_info.get("layer_b_name", ""))
    a_ok = r_sp["rc"] == 0 and sp_info.get("cu_rc") == 0 and spoof_name in str(sp_info.get("layer_a_name", ""))
    sp_pts = (3.0 if b_ok else 0.0) + (3.0 if a_ok else 0.0)
    sp_st = "PASS" if (b_ok and a_ok) else ("FAIL" if sp_pts == 0.0 else "PARTIAL")
    cat.checks.append(
        CheckResult(
            "spoof_name_override",
            6.0,
            sp_pts,
            sp_st,
            f"LayerA={sp_info.get('layer_a_name')!r} (ok={a_ok}) LayerB={sp_info.get('layer_b_name')!r} (ok={b_ok})"
            + (f" err={r_sp['stderr'].strip()[:120]}" if r_sp["rc"] != 0 else ""),
            sp_info,
            r_sp["duration_s"],
        )
    )
    return cat


def check_performance_parity(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("performance_parity", "usability", "Hardware Performance Parity", 20.0)
    if ctx.is_quick:
        cat.skipped = True
        cat.skip_reason = "Skipped in --quick mode (requires heavy benchmarks)"
        return cat

    # Ensure prerequisite metrics exist if --only performance_parity was passed
    if "gemm_fp16_4096_tflops" not in ctx.shared_metrics and "gemm_fp16_2048_tflops" not in ctx.shared_metrics:
        _ensure_cublas_suite(ctx)
    if "d2d_rw_gbs" not in ctx.shared_metrics:
        _ensure_driver_runtime_suite(ctx)

    # 1. FP16 GEMM >= 80 TFLOPS (4 pts)
    fp16_vals = [v for k, v in ctx.shared_metrics.items() if k.startswith("gemm_fp16_") and k.endswith("_tflops")]
    best_fp16 = max(fp16_vals) if fp16_vals else None
    if best_fp16 is None:
        cat.checks.append(CheckResult("fp16_gemm_tflops", 4.0, 0.0, "FAIL", "No FP16 GEMM measurement collected"))
    else:
        ok = best_fp16 >= 80.0
        cat.checks.append(
            CheckResult(
                "fp16_gemm_tflops",
                4.0,
                4.0 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"best={best_fp16:.2f} TFLOPS (2048={ctx.shared_metrics.get('gemm_fp16_2048_tflops')}, 4096={ctx.shared_metrics.get('gemm_fp16_4096_tflops')}; target >= 80)",
                {"best_tflops": best_fp16},
            )
        )

    # 2. FP32 GEMM >= 15 TFLOPS (4 pts)
    fp32_vals = [v for k, v in ctx.shared_metrics.items() if k.startswith("gemm_fp32_") and k.endswith("_tflops")]
    best_fp32 = max(fp32_vals) if fp32_vals else None
    if best_fp32 is None:
        cat.checks.append(CheckResult("fp32_gemm_tflops", 4.0, 0.0, "FAIL", "No FP32 GEMM measurement collected"))
    else:
        ok = best_fp32 >= 15.0
        cat.checks.append(
            CheckResult(
                "fp32_gemm_tflops",
                4.0,
                4.0 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"best={best_fp32:.2f} TFLOPS (2048={ctx.shared_metrics.get('gemm_fp32_2048_tflops')}, 4096={ctx.shared_metrics.get('gemm_fp32_4096_tflops')}; target >= 15)",
                {"best_tflops": best_fp32},
            )
        )

    # 3. D2D >= 300 GB/s (R+W) (4 pts)
    d2d = ctx.shared_metrics.get("d2d_rw_gbs")
    if d2d is None:
        cat.checks.append(CheckResult("d2d_bandwidth_gbs", 4.0, 0.0, "FAIL", "No D2D bandwidth measurement collected"))
    else:
        ok = float(d2d) >= 300.0
        cat.checks.append(
            CheckResult(
                "d2d_bandwidth_gbs",
                4.0,
                4.0 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"d2d_rw={d2d:.2f} GB/s (payload={ctx.shared_metrics.get('d2d_payload_gbs')} GB/s; target >= 300 R+W)",
                {"d2d_rw_gbs": d2d},
            )
        )

    # 4. PyTorch Layer B overhead within +/-5% of native XPU (4 pts proportional across measured ops)
    overheads: Dict[str, float] = ctx.shared_metrics.get("layer_b_core_overheads_pct") or {}
    if not overheads:
        cat.checks.append(CheckResult("layer_b_overhead_vs_xpu", 4.0, 0.0, "NA", "test_unmodified_cuda_core.py did not run in this invocation"))
    else:
        within = [k for k, v in overheads.items() if abs(v) <= 5.0]
        pts = (len(within) / len(overheads)) * 4.0
        st = "PASS" if len(within) == len(overheads) else ("FAIL" if not within else "PARTIAL")
        summary = ", ".join(f"{k}={v:+.2f}%" for k, v in overheads.items())
        cat.checks.append(
            CheckResult(
                "layer_b_overhead_vs_xpu",
                4.0,
                pts,
                st,
                f"{len(within)}/{len(overheads)} ops within +-5%: {summary}",
                overheads,
            )
        )

    # 5. llama.cpp pp512 >= 1000 tok/s (2 pts) & tg128 >= 15 tok/s (2 pts)
    # Note: honest real-compute sm_61 PTX baseline (pp512 ~1482 t/s, tg128 ~18.1 t/s).
    # Earlier 7765 t/s figure was inflated by silent NO_DEVICE_CODE trap; no-ops.
    pp = ctx.shared_metrics.get("llamacpp_pp512_tps")
    tg = ctx.shared_metrics.get("llamacpp_tg128_tps")
    if pp is None:
        cat.checks.append(CheckResult("llamacpp_pp512", 2.0, 0.0, "NA", "llama-bench did not run in this invocation"))
    else:
        ok = float(pp) >= 1000.0
        cat.checks.append(
            CheckResult(
                "llamacpp_pp512",
                2.0,
                2.0 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"pp512={pp:.2f} tok/s (target >= 1000, real sm_61 compute baseline)",
                {"pp512_tps": pp},
            )
        )
    if tg is None:
        cat.checks.append(CheckResult("llamacpp_tg128", 2.0, 0.0, "NA", "llama-bench did not run in this invocation"))
    else:
        ok = float(tg) >= 15.0
        cat.checks.append(
            CheckResult(
                "llamacpp_tg128",
                2.0,
                2.0 if ok else 0.0,
                "PASS" if ok else "FAIL",
                f"tg128={tg:.2f} tok/s (target >= 15, real sm_61 compute baseline)",
                {"tg128_tps": tg},
            )
        )
    return cat


def _check_protected_dirs(ctx: SuiteContext) -> CheckResult:
    name = "protected_dirs_intact"
    protected = [p for p in (DEFAULT_COMFY_DIR, DEFAULT_AILA_DIR) if p is not None]
    protected.extend(
        Path(p.strip()) for p in os.environ.get("CUDA_A770_PROTECTED_DIRS", "").split(os.pathsep) if p.strip()
    )
    if protected:
        invalid = []
        for path in protected:
            try:
                with os.scandir(path) as entries:
                    if next(entries, None) is None:
                        invalid.append(str(path))
            except OSError:
                invalid.append(str(path))
        return CheckResult(
            name, 3.0, 0.0 if invalid else 3.0, "FAIL" if invalid else "PASS",
            f"checked={len(protected)} missing_unreadable_or_empty={invalid}",
            {"protected_count": len(protected), "invalid": invalid},
        )

    # Disable both the venv .pth bootstrap and module auto-enable before taking the snapshot.
    probe_code = """
import torch, cuda_a770

if cuda_a770.is_enabled():
    cuda_a770.disable()
orig_avail = torch.cuda.is_available
orig_zeros = torch.zeros
try:
    cuda_a770.enable()
    assert torch.cuda.is_available()
    assert torch.zeros(4, device="cuda").device.type == "xpu"
    assert torch.cuda.is_available is not orig_avail
finally:
    cuda_a770.disable()
assert torch.cuda.is_available is orig_avail and torch.zeros is orig_zeros and not cuda_a770.is_enabled()
print("XLUDA_ROLLBACK_OK")
"""
    py_exe = str(ctx.venv_python) if ctx.venv_python.is_file() else sys.executable
    env = build_python_env(ctx, {"CUDA_A770_AUTO_ENABLE": "0", "CUDA_A770_DISABLE": "1"})
    env.pop("PYTHONOPTIMIZE", None)  # Keep the probe's assertions active.
    r = run_subprocess([py_exe, "-B", "-X", "utf8", "-c", probe_code], env=env, timeout=60.0 * ctx.timeout_scale)
    ok = r["rc"] == 0 and "XLUDA_ROLLBACK_OK" in r["stdout"]
    detail = f"Layer B enable/disable rollback rc={r['rc']}"
    if not ok:
        detail += f" error={r['error'] or r['stderr'].strip()[-180:] or 'missing rollback marker'}"
    return CheckResult(
        name, 3.0, 3.0 if ok else 0.0, "PASS" if ok else "FAIL", detail,
        {"protected_count": 0, "rc": r["rc"]}, r["duration_s"],
    )


def _check_deploy_rollback_artifacts(ctx: SuiteContext) -> CheckResult:
    name = "deploy_rollback_artifacts_valid"
    uninstall = ctx.install_root / "uninstall.ps1"
    source = REPO_ROOT / "scripts" / "uninstall-terminal.ps1"
    try:
        if not ctx.profile_ps1.is_file():
            return CheckResult(name, 3.0, 0.0, "FAIL", f"missing {ctx.profile_ps1}")
        if uninstall.read_text(encoding="utf-8-sig") != source.read_text(encoding="utf-8-sig"):
            return CheckResult(name, 3.0, 0.0, "FAIL", f"{uninstall} differs from {source}")
    except (OSError, UnicodeError) as exc:
        return CheckResult(name, 3.0, 0.0, "FAIL", str(exc))

    ps_cmd = r"""
$ErrorActionPreference = 'Stop'
$tokens = $errors = $null
$ast = [System.Management.Automation.Language.Parser]::ParseFile($env:XLUDA_CHECK_PROFILE, [ref]$tokens, [ref]$errors)
if ($errors.Count -gt 0) { throw $errors[0].Message }
$names = $ast.FindAll({
    param($node)
    $node -is [System.Management.Automation.Language.FunctionDefinitionAst]
}, $true) | ForEach-Object { $_.Name -replace '^global:', '' }
foreach ($name in 'cuda-a770-on', 'cuda-a770-off', 'cuda-a770-status') {
    if ($names -notcontains $name) { throw "Missing function $name" }
}
[void][System.Management.Automation.Language.Parser]::ParseFile($env:XLUDA_CHECK_UNINSTALL, [ref]$tokens, [ref]$errors)
if ($errors.Count -gt 0) { throw $errors[0].Message }
"""
    env = os.environ.copy()
    env["XLUDA_CHECK_PROFILE"] = str(ctx.profile_ps1.absolute())
    env["XLUDA_CHECK_UNINSTALL"] = str(uninstall.absolute())
    r = run_subprocess(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_cmd], env=env, timeout=15.0)
    ok = r["rc"] == 0
    detail = "Profile functions and matching uninstall script parsed successfully" if ok else (
        r["error"] or r["stderr"].strip()[:180] or f"PowerShell rc={r['rc']}"
    )
    return CheckResult(
        name, 3.0, 3.0 if ok else 0.0, "PASS" if ok else "FAIL", detail, {"rc": r["rc"]}, r["duration_s"],
    )


def check_isolation_reversibility(ctx: SuiteContext) -> CategoryResult:
    cat = CategoryResult("isolation_reversibility", "usability", "Isolation & Reversibility", 15.0)
    bin_dir = ctx.install_root / "bin"
    cli_dir = ctx.install_root / "cli"

    # 1. The driver shim belongs only in the installed bin directory.
    windows = Path(os.environ.get("SystemRoot", r"C:\Windows"))
    try:
        sys32_absent = not (windows / "System32" / "nvcuda.dll").exists()
        wow64_absent = not (windows / "SysWOW64" / "nvcuda.dll").exists()
        installed = (bin_dir / "nvcuda.dll").is_file()
        ok = sys32_absent and wow64_absent and installed
        detail = f"system32_absent={sys32_absent} syswow64_absent={wow64_absent} installed={installed}"
    except OSError as exc:
        ok, detail = False, str(exc)
    cat.checks.append(CheckResult("system32_isolation", 3.0, 3.0 if ok else 0.0, "PASS" if ok else "FAIL", detail))

    # 2. Check the persistent user PATH independently of this shell.
    def normalize(entry: str) -> str:
        return os.path.normcase(os.path.normpath(os.path.expandvars(entry.strip().strip('"'))))

    entries = {normalize(e) for e in get_user_path_from_registry().split(";") if e.strip()}
    has_bin = normalize(str(bin_dir)) in entries
    has_cli = normalize(str(cli_dir)) in entries
    try:
        path_ok = not has_bin and (has_cli or not cli_dir.is_dir())
        detail = f"has_cli={has_cli} has_bin={has_bin}"
    except OSError as exc:
        path_ok, detail = False, str(exc)
    cat.checks.append(
        CheckResult(
            "user_registry_path_clean", 3.0, 3.0 if path_ok else 0.0, "PASS" if path_ok else "FAIL",
            detail, {"has_cli": has_cli, "has_bin": has_bin},
        )
    )

    # 3. The CLI directory contains ASCII launchers and no DLLs.
    try:
        files = [p for p in ctx.cli_dir.iterdir() if p.is_file()]
        cmds = [p for p in files if p.suffix.lower() == ".cmd"]
        dlls = [p.name for p in files if p.suffix.lower() == ".dll"]
        non_ascii = [p.name for p in cmds if not p.read_bytes().isascii()]
        ok = bool(cmds) and not dlls and not non_ascii
        detail = f"cmd_count={len(cmds)} dlls={dlls} non_ascii={non_ascii}"
    except OSError as exc:
        ok, detail = False, str(exc)
    cat.checks.append(CheckResult("cli_dir_no_dlls_and_ascii", 3.0, 3.0 if ok else 0.0, "PASS" if ok else "FAIL", detail))

    cat.checks.append(_check_protected_dirs(ctx))
    cat.checks.append(_check_deploy_rollback_artifacts(ctx))
    return cat


USABILITY_CHECKERS = {
    "terminal_ux": check_terminal_ux,
    "startup_cache": check_startup_cache,
    "diagnostics_safety": check_diagnostics_safety,
    "performance_parity": check_performance_parity,
    "isolation_reversibility": check_isolation_reversibility,
}
