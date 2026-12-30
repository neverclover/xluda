"""Production Native C++ CUDA Compute Applications Harness for cuda-a770.

Performs automatic incremental MSVC C++20 compilation (`cl.exe /nologo /O2 /std:c++20 /EHsc /MD`)
into `%CUDA_A770_TESTBED%\\build\\stage_native_apps\\` (linking read-only import `.lib`s in
`%CUDA_A770_TESTBED%\\build\\obj\\` and clean-room headers in `include\\`) and executes all
5 Real Native C++ CUDA Production Compute Applications on Intel Arc A770 via `cuda-a770-run.exe`:

  1. `app_spectral_fft2d.cpp`    : 1024x1024 2D cuFFT R2C/C2R + Live NVRTC Spectral Convolution
  2. `app_montecarlo_finance.cpp`: 8.39M cuRAND Normal + Live NVRTC Black-Scholes Call/Put Engine
  3. `app_mha_graph_pipeline.cpp`: 4-Stream Async Pinned FP16 MHA + CUDA Graph 100x Replay
  4. `app_cudnn_convnet.cpp`     : cuDNN 9 Multi-Layer CNN + cuBLASLt Fused GELU+Bias Vision Engine
  5. `app_nbody_scan.cpp`        : 16K 3D Gravitational N-Body + 1M Blelloch Scan & 256-Bin Histogram
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
NATIVE_APPS_SRC_DIR = REPO_ROOT / "tests" / "production_suite" / "native_apps"
INCLUDE_DIR = REPO_ROOT / "include"

DEFAULT_TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed")))
DEFAULT_BIN_DIR = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_LIB_DIR = DEFAULT_TESTBED / "build" / "obj"
DEFAULT_STAGE_DIR = DEFAULT_TESTBED / "build" / "stage_native_apps"
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_native_apps_prod"
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results" / "native_apps_prod"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "scen_native_cuda_apps.json"

VCVARS64_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"),
    Path(r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"),
]


@dataclass(frozen=True)
class AppSpec:
    id: str
    exe_stem: str
    title: str
    libs: Tuple[str, ...]


APP_SPECS: Tuple[AppSpec, ...] = (
    AppSpec(
        id="spectral_fft2d",
        exe_stem="app_spectral_fft2d",
        title="2D cuFFT + NVRTC Image Spectral Convolution (1024x1024)",
        libs=("cudart64_12.lib", "nvcuda.lib", "cufft64_11.lib", "nvrtc64_120_0.lib"),
    ),
    AppSpec(
        id="montecarlo_finance",
        exe_stem="app_montecarlo_finance",
        title="Quantitative Finance Black-Scholes Monte Carlo Engine (8.39M cuRAND + NVRTC)",
        libs=("cudart64_12.lib", "nvcuda.lib", "curand64_10.lib", "nvrtc64_120_0.lib"),
    ),
    AppSpec(
        id="mha_graph_pipeline",
        exe_stem="app_mha_graph_pipeline",
        title="4-Stream Async Pinned FP16 MHA + CUDA Graph 100x Replay",
        libs=("cudart64_12.lib", "nvcuda.lib", "cublas64_12.lib", "nvrtc64_120_0.lib"),
    ),
    AppSpec(
        id="cudnn_convnet",
        exe_stem="app_cudnn_convnet",
        title="Native C++ cuDNN 9 + cuBLASLt Fused Vision Inference Engine",
        libs=("cudart64_12.lib", "nvcuda.lib", "cudnn64_9.lib", "cublasLt64_12.lib"),
    ),
    AppSpec(
        id="nbody_scan",
        exe_stem="app_nbody_scan",
        title="16K 3D Gravitational N-Body + 1M Blelloch Scan & 256-Bin Atomic Histogram",
        libs=("cudart64_12.lib", "nvcuda.lib", "nvrtc64_120_0.lib"),
    ),
)


@dataclass
class AppRunResult:
    id: str
    exe: str
    title: str
    status: str
    rebuilt: bool
    build_ms: float
    run_s: float
    exit_code: int
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)
    stdout_tail: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["build_ms"] = round(float(self.build_ms), 2)
        d["run_s"] = round(float(self.run_s), 3)
        return d


def find_vcvars64() -> Path:
    for cand in VCVARS64_CANDIDATES:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate Visual Studio 2022 vcvars64.bat")


def find_launcher(bin_dir: Path) -> Path:
    direct = bin_dir / "cuda-a770-run.exe"
    if direct.is_file():
        return direct
    fallback = DEFAULT_BIN_DIR / "cuda-a770-run.exe"
    if fallback.is_file():
        return fallback
    raise FileNotFoundError(f"cuda-a770-run.exe not found in {bin_dir} or {DEFAULT_BIN_DIR}")


def needs_rebuild(src_cpp: Path, common_hpp: Path, out_exe: Path, force: bool) -> bool:
    if force or not out_exe.is_file():
        return True
    exe_mtime = out_exe.stat().st_mtime
    if src_cpp.stat().st_mtime > exe_mtime:
        return True
    if common_hpp.is_file() and common_hpp.stat().st_mtime > exe_mtime:
        return True
    return False


def capture_msvc_env(vcvars: Path, stage_dir: Path) -> Dict[str, str]:
    """Run vcvars64.bat once via an ASCII helper .bat and return the resulting environment."""
    obj_dir = stage_dir / "obj"
    obj_dir.mkdir(parents=True, exist_ok=True)
    helper_bat = obj_dir / "_capture_vcvars64.bat"
    bat_text = (
        "@echo off\r\n"
        f'call "{vcvars}"\r\n'
        "if errorlevel 1 exit /b %ERRORLEVEL%\r\n"
        "echo ===VCVARS_ENV_BEGIN===\r\n"
        "set\r\n"
    )
    helper_bat.write_bytes(bat_text.encode("ascii"))
    proc = subprocess.run(
        ["cmd.exe", "/d", "/c", str(helper_bat)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(obj_dir),
    )
    if proc.returncode != 0:
        detail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
        raise RuntimeError(f"vcvars64.bat failed (rc={proc.returncode}): {detail[-600:]}")

    env: Dict[str, str] = dict(os.environ)
    in_env = False
    for line in (proc.stdout or "").splitlines():
        if line.strip() == "===VCVARS_ENV_BEGIN===":
            in_env = True
            continue
        if in_env and "=" in line:
            k, v = line.split("=", 1)
            if k:
                env[k] = v
    return env


def find_cl_exe(msvc_env: Dict[str, str]) -> str:
    for entry in msvc_env.get("PATH", "").split(";"):
        if not entry:
            continue
        cand = Path(entry) / "cl.exe"
        if cand.is_file():
            return str(cand)
    return "cl.exe"


def build_app_incremental(
    spec: AppSpec,
    cl_exe: str,
    msvc_env: Dict[str, str],
    stage_dir: Path,
    lib_dir: Path,
    force_rebuild: bool,
) -> Tuple[bool, bool, float, str]:
    """Incrementally compile a single native C++ CUDA app if sources changed.

    Returns: (ok, rebuilt, build_ms, build_log)
    """
    src_cpp = NATIVE_APPS_SRC_DIR / f"{spec.exe_stem}.cpp"
    common_hpp = NATIVE_APPS_SRC_DIR / "native_common.hpp"
    obj_dir = stage_dir / "obj"
    stage_dir.mkdir(parents=True, exist_ok=True)
    obj_dir.mkdir(parents=True, exist_ok=True)

    out_exe = stage_dir / f"{spec.exe_stem}.exe"
    out_obj = obj_dir / f"{spec.exe_stem}.obj"

    if not src_cpp.is_file():
        return False, False, 0.0, f"Missing source file: {src_cpp}"

    if not needs_rebuild(src_cpp, common_hpp, out_exe, force_rebuild):
        return True, False, 0.0, "up-to-date (incremental skip)"

    cl_args = [
        cl_exe,
        "/nologo",
        "/O2",
        "/std:c++20",
        "/EHsc",
        "/MD",
        "/DWIN32_LEAN_AND_MEAN",
        "/DNOMINMAX",
        f"/I{INCLUDE_DIR}",
        str(src_cpp),
        f"/Fo:{out_obj}",
        f"/Fe:{out_exe}",
        "/link",
        f"/LIBPATH:{lib_dir}",
        *spec.libs,
    ]

    t0 = time.perf_counter()
    proc = subprocess.run(
        cl_args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(stage_dir),
        env=msvc_env,
    )
    build_ms = (time.perf_counter() - t0) * 1000.0
    combined_out = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    ok = (proc.returncode == 0) and out_exe.is_file()
    return ok, True, build_ms, combined_out


def format_app_summary(spec_id: str, m: Dict[str, Any]) -> str:
    if spec_id == "spectral_fft2d":
        return (
            f"gpu={m.get('gpu_ms_per_iter')}ms | bw={m.get('effective_bandwidth_gbps')} GB/s | "
            f"max_err={m.get('max_abs_err')} | PSNR={m.get('psnr_db')} dB"
        )
    if spec_id == "montecarlo_finance":
        return (
            f"rate={m.get('million_paths_per_sec')} M paths/s "
            f"({m.get('antithetic_million_paths_per_sec')} M anti/s) | "
            f"call_err={m.get('call_rel_err_pct')}% | put_err={m.get('put_rel_err_pct')}%"
        )
    if spec_id == "mha_graph_pipeline":
        return (
            f"4stream={m.get('four_stream_ms_per_iter')}ms | eager={m.get('eager_ms_per_iter')}ms | "
            f"graph={m.get('graph_ms_per_iter')}ms ({m.get('graph_effective_tflops')} TF, "
            f"{m.get('graph_vs_eager_speedup_x')}x) | err={m.get('max_abs_err')}"
        )
    if spec_id == "cudnn_convnet":
        return (
            f"throughput={m.get('images_per_sec')} img/s ({m.get('ms_per_batch')} ms/batch) | "
            f"fp32_err={m.get('max_abs_err')} | fp16_lt_err={m.get('fp16_gelu_head_max_abs_err')}"
        )
    if spec_id == "nbody_scan":
        return (
            f"nbody={m.get('ginteractions_per_s')} GInter/s ({m.get('nbody_gflops')} GF, "
            f"rel_err={m.get('nbody_acc_rel_err')}) | "
            f"scan={m.get('scan_melems_per_s')} Melem/s (int_diff={m.get('max_integer_diff')})"
        )
    return json.dumps(m)


def run_single_app(
    spec: AppSpec,
    launcher: Path,
    bin_dir: Path,
    stage_dir: Path,
    cache_dir: Path,
    results_dir: Path,
    cl_exe: str,
    msvc_env: Dict[str, str],
    lib_dir: Path,
    force_rebuild: bool,
    timeout_s: float,
) -> AppRunResult:
    ok_build, rebuilt, build_ms, build_log = build_app_incremental(
        spec=spec,
        cl_exe=cl_exe,
        msvc_env=msvc_env,
        stage_dir=stage_dir,
        lib_dir=lib_dir,
        force_rebuild=force_rebuild,
    )
    exe_path = stage_dir / f"{spec.exe_stem}.exe"
    if not ok_build:
        return AppRunResult(
            id=spec.id,
            exe=str(exe_path),
            title=spec.title,
            status="FAIL",
            rebuilt=rebuilt,
            build_ms=build_ms,
            run_s=0.0,
            exit_code=-1,
            detail=f"MSVC build failed: {build_log[-400:]}",
            stdout_tail=build_log[-1000:],
        )

    app_json_path = results_dir / f"{spec.exe_stem}.json"
    if app_json_path.exists():
        app_json_path.unlink()

    cmd = [
        str(launcher),
        "--bin-dir",
        str(bin_dir),
        "--cache-dir",
        str(cache_dir),
        "--",
        str(exe_path),
        "--json",
        str(app_json_path),
    ]

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(stage_dir),
    )
    try:
        out_s, err_s = proc.communicate(timeout=timeout_s)
        run_s = time.perf_counter() - t0
        rc = int(proc.returncode)
        combined = ((out_s or "") + ("\n" + err_s if err_s else "")).strip()
    except subprocess.TimeoutExpired:
        subprocess.run(
            ["taskkill.exe", "/F", "/T", "/PID", str(proc.pid)],
            capture_output=True,
        )
        try:
            out_s, err_s = proc.communicate(timeout=3.0)
        except Exception:
            out_s, err_s = "", ""
        run_s = time.perf_counter() - t0
        combined = ((out_s or "") + ("\n" + err_s if err_s else "")).strip()
        return AppRunResult(
            id=spec.id,
            exe=str(exe_path),
            title=spec.title,
            status="FAIL",
            rebuilt=rebuilt,
            build_ms=build_ms,
            run_s=run_s,
            exit_code=-9,
            detail=f"Timed out after {timeout_s:.1f}s",
            stdout_tail=combined[-1000:],
        )

    metrics: Dict[str, Any] = {}
    if app_json_path.is_file():
        try:
            metrics = json.loads(app_json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            metrics = {"json_parse_error": str(exc)}

    passed = (rc == 0) and (metrics.get("status") == "PASS")
    detail = format_app_summary(spec.id, metrics) if metrics else f"exit_code={rc} (no JSON emitted)"
    if not passed and rc != 0:
        detail = f"exit_code={rc} | {detail}"

    return AppRunResult(
        id=spec.id,
        exe=str(exe_path),
        title=spec.title,
        status="PASS" if passed else "FAIL",
        rebuilt=rebuilt,
        build_ms=build_ms,
        run_s=run_s,
        exit_code=rc,
        detail=detail,
        metrics=metrics,
        stdout_tail=combined[-1500:],
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build & run 5 Native C++ CUDA Production Compute Applications on Intel Arc A770"
    )
    parser.add_argument("--json", type=Path, default=DEFAULT_JSON_OUT, help="Output JSON summary path")
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_BIN_DIR, help="cuda-a770 DLL bin directory")
    parser.add_argument("--lib-dir", type=Path, default=DEFAULT_LIB_DIR, help="Read-only import .lib directory")
    parser.add_argument("--stage-dir", type=Path, default=DEFAULT_STAGE_DIR, help="Compiled native app exe directory")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR, help="PTX/OCL binary cache directory")
    parser.add_argument("--only", type=str, default="", help="Optional comma-separated filter of app ids/stems")
    parser.add_argument("--force-rebuild", action="store_true", help="Force full cl.exe recompilation of all apps")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-application execution timeout in seconds")
    args = parser.parse_args(argv)

    bin_dir = args.bin_dir.resolve()
    lib_dir = args.lib_dir.resolve()
    stage_dir = args.stage_dir.resolve()
    cache_dir = args.cache_dir.resolve()
    json_out = args.json.resolve()
    results_dir = json_out.parent
    results_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    vcvars = find_vcvars64()
    launcher = find_launcher(bin_dir)
    msvc_env = capture_msvc_env(vcvars, stage_dir)
    cl_exe = find_cl_exe(msvc_env)

    only_filters = [tok.strip().lower() for tok in args.only.split(",") if tok.strip()]
    selected_specs: List[AppSpec] = []
    for sp in APP_SPECS:
        if not only_filters or any(f in sp.id.lower() or f in sp.exe_stem.lower() for f in only_filters):
            selected_specs.append(sp)

    print("=" * 92)
    print("cuda-a770 Production Suite :: 5 Native C++ CUDA Production Compute Applications")
    print(f"  Compiler  : {cl_exe}")
    print(f"  Launcher  : {launcher}")
    print(f"  Bin Dir   : {bin_dir}")
    print(f"  Lib Dir   : {lib_dir}")
    print(f"  Stage Dir : {stage_dir}")
    print(f"  Cache Dir : {cache_dir}")
    print(f"  JSON Out  : {json_out}")
    print("=" * 92)

    suite_t0 = time.perf_counter()
    results: List[AppRunResult] = []
    for idx, spec in enumerate(selected_specs, start=1):
        res = run_single_app(
            spec=spec,
            launcher=launcher,
            bin_dir=bin_dir,
            stage_dir=stage_dir,
            cache_dir=cache_dir,
            results_dir=results_dir,
            cl_exe=cl_exe,
            msvc_env=msvc_env,
            lib_dir=lib_dir,
            force_rebuild=args.force_rebuild,
            timeout_s=args.timeout,
        )
        results.append(res)
        btag = f"built {res.build_ms:.0f}ms" if res.rebuilt else "cached-exe"
        print(
            f"[{res.status}] {idx}/{len(selected_specs)} {spec.exe_stem:<25} "
            f"({btag}, run {res.run_s:5.2f}s) :: {res.detail}"
        )
        if res.status != "PASS" and res.stdout_tail:
            print("  --- stdout/stderr tail ---")
            for line in res.stdout_tail.splitlines()[-12:]:
                print(f"    {line}")

    elapsed_s = time.perf_counter() - suite_t0
    passed_count = sum(1 for r in results if r.status == "PASS")
    total_count = len(results)
    overall_status = "PASS" if (passed_count == total_count and total_count > 0) else "FAIL"

    by_id = {r.id: r.metrics for r in results}
    headline_metrics: Dict[str, Any] = {
        "fft2d_ms": by_id.get("spectral_fft2d", {}).get("gpu_ms_per_iter"),
        "fft2d_bandwidth_gbps": by_id.get("spectral_fft2d", {}).get("effective_bandwidth_gbps"),
        "fft2d_psnr_db": by_id.get("spectral_fft2d", {}).get("psnr_db"),
        "fft2d_max_abs_err": by_id.get("spectral_fft2d", {}).get("max_abs_err"),
        "montecarlo_million_paths_per_sec": by_id.get("montecarlo_finance", {}).get("million_paths_per_sec"),
        "montecarlo_call_rel_err_pct": by_id.get("montecarlo_finance", {}).get("call_rel_err_pct"),
        "montecarlo_put_rel_err_pct": by_id.get("montecarlo_finance", {}).get("put_rel_err_pct"),
        "mha_four_stream_ms": by_id.get("mha_graph_pipeline", {}).get("four_stream_ms_per_iter"),
        "mha_eager_ms": by_id.get("mha_graph_pipeline", {}).get("eager_ms_per_iter"),
        "mha_graph_ms": by_id.get("mha_graph_pipeline", {}).get("graph_ms_per_iter"),
        "mha_graph_tflops": by_id.get("mha_graph_pipeline", {}).get("graph_effective_tflops"),
        "mha_max_abs_err": by_id.get("mha_graph_pipeline", {}).get("max_abs_err"),
        "convnet_images_per_sec": by_id.get("cudnn_convnet", {}).get("images_per_sec"),
        "convnet_max_abs_err": by_id.get("cudnn_convnet", {}).get("max_abs_err"),
        "nbody_ginteractions_per_s": by_id.get("nbody_scan", {}).get("ginteractions_per_s"),
        "nbody_acc_rel_err": by_id.get("nbody_scan", {}).get("nbody_acc_rel_err"),
        "scan_max_integer_diff": by_id.get("nbody_scan", {}).get("max_integer_diff"),
    }

    report: Dict[str, Any] = {
        "scenario": "native_cuda_apps_production",
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "status": overall_status,
        "passed": passed_count,
        "total": total_count,
        "elapsed_s": round(elapsed_s, 3),
        "bin_dir": str(bin_dir),
        "lib_dir": str(lib_dir),
        "stage_dir": str(stage_dir),
        "cache_dir": str(cache_dir),
        "headline_metrics": headline_metrics,
        "workloads": [r.to_dict() for r in results],
    }

    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("-" * 92)
    print(f"OVERALL: {overall_status} ({passed_count}/{total_count} native C++ CUDA apps) | elapsed={elapsed_s:.2f}s")
    print(f"Report : {json_out}")
    print("=" * 92)
    return 0 if overall_status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
