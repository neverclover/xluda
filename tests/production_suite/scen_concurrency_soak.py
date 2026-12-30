"""Production 3-Process Concurrency & 500-Cycle Zero-Leak Memory/Handle Soak Suite.

Exercises two real-world stability gates on Intel Arc A770 via Layer A & Layer B:

  Test A — 3-Process Simultaneous Live GPU Concurrency (>= 10s sustained overlap):
    1. Launches zero-config unmodified CUDA `llama-server.exe` (NO `CUDA_A770_COMPUTE_CAP`,
       HTTP proxy strictly bypassed via `ProxyHandler({})` + `NO_PROXY=127.0.0.1,localhost`).
    2. Concurrently fires OpenAI `/v1/chat/completions` requests verifying "Paris",
       "Berlin", "4", and "Tokyo" (0 errors), runs a parallel `cuda-a770-python` worker
       doing >= 40 iterations of FP16 GEMM (2048x2048) + Conv2d + SDPA (0 NaN/Inf), and
       polls `nvidia-smi` every 1.0s verifying valid temperature (0..105 C) & power (0..300 W).
    3. Guarantees clean termination of `llama-server.exe` and worker subprocesses in `finally:`.

  Test B — 500-Cycle Zero-Leak Memory & Handle Soak:
    - Layer A (`cudart64_12.dll` + `nvcuda.dll` via ctypes inside `cuda-a770-run.exe`):
      500 cycles of `cudaMalloc(4 MB)` -> `cudaMemsetAsync` -> `cudaMemcpyAsync` ->
      `cudaEventCreate/Record/Sync/Destroy` -> `cudaFree` + 50 cycles of
      `cudaStreamCreate/Destroy`. Checks VRAM drift (cycle 20 vs 500) < 32 MiB, 0 errors.
    - Layer B (`torch.cuda` inside `cuda-a770-python`):
      500 cycles of 4 MB FP16 tensor alloc + `torch.amp.autocast('cuda')` matmul +
      `Stream`/`Event` + `del` + periodic `empty_cache()`. Checks net
      `torch.cuda.memory_allocated()` drift < 1 MiB (target 0 B) and live VRAM drift < 32 MiB.
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import math
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed")))
DEFAULT_BIN_DIR = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_LLAMACPP_DIR = DEFAULT_TESTBED / "llamacpp-cuda-a770"
DEFAULT_MODEL_PATH = Path(
    os.environ.get("CUDA_A770_GGUF_MODEL", str(DEFAULT_TESTBED / "models" / "model.gguf"))
)
DEFAULT_FALLBACK_MODEL_PATH = DEFAULT_TESTBED / "models" / "Qwen3.5-0.8B-Q4_K_M.gguf"
DEFAULT_ONEAPI_ROOT = Path(r"C:\Program Files (x86)\Intel\oneAPI")
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_llama_prod"
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results" / "concurrency_prod"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "scen_concurrency_soak.json"
DEFAULT_CLI_DIR = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "cuda-a770" / "cli"
)

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

CHAT_CHECKS: Tuple[Tuple[str, str, str], ...] = (
    ("paris", "What is the capital of France? Reply with just the city name.", "paris"),
    ("berlin", "What is the capital of Germany? Reply with just the city name.", "berlin"),
    ("math4", "What is 2 + 2? Reply with just the number.", "4"),
    ("tokyo", "What is the capital of Japan? Reply with just the city name.", "tokyo"),
)


@dataclass
class WorkloadResult:
    id: str
    title: str
    status: str  # "PASS" or "FAIL"
    duration_s: float
    detail: str
    metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["duration_s"] = round(float(d["duration_s"]), 3)
        return d


def _get_oneapi_bin_dirs(oneapi_root: Path = DEFAULT_ONEAPI_ROOT) -> List[str]:
    subdirs = [
        r"compiler\latest\bin",
        r"umf\latest\bin",
        r"tcm\latest\bin",
        r"mkl\latest\bin",
        r"dnnl\latest\bin",
        r"tbb\latest\bin",
        r"ocloc\latest\bin",
    ]
    return [str(oneapi_root / sub) for sub in subdirs if (oneapi_root / sub).is_dir()]


def _resolve_model_path(explicit: Optional[str]) -> Path:
    if explicit:
        return Path(explicit)
    if DEFAULT_MODEL_PATH.is_file():
        return DEFAULT_MODEL_PATH
    if DEFAULT_FALLBACK_MODEL_PATH.is_file():
        return DEFAULT_FALLBACK_MODEL_PATH
    return DEFAULT_MODEL_PATH


def _resolve_python_cmd() -> List[str]:
    cmd_wrapper = DEFAULT_CLI_DIR / "cuda-a770-python.cmd"
    if cmd_wrapper.is_file():
        return [str(cmd_wrapper)]
    return [sys.executable, "-X", "utf8"]


def _resolve_launcher(bin_dir: Path) -> Path:
    p = bin_dir / "cuda-a770-run.exe"
    if p.is_file():
        return p
    alt = DEFAULT_CLI_DIR.parent / "bin" / "cuda-a770-run.exe"
    if alt.is_file():
        return alt
    raise FileNotFoundError(f"Could not find cuda-a770-run.exe in {bin_dir}")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _seed_cache_if_empty(target_cache: Path) -> int:
    target_cache.mkdir(parents=True, exist_ok=True)
    if list(target_cache.glob("*.a770bin")):
        return 0
    donor = DEFAULT_TESTBED / "cache" / "ptx_compat_suite"
    if not donor.is_dir():
        return 0
    copied = 0
    cutoff_ts = dt.datetime(2026, 12, 29, 18, 1, 0).timestamp()
    for src in donor.glob("*.a770bin"):
        try:
            if src.stat().st_mtime >= cutoff_ts:
                dst = target_cache / src.name
                if not dst.exists():
                    dst.write_bytes(src.read_bytes())
                    copied += 1
        except OSError:
            continue
    return copied


def _build_zero_config_env(bin_dir: Path, cache_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    prepend = [str(bin_dir)] + _get_oneapi_bin_dirs()
    env["PATH"] = ";".join(prepend) + ";" + env.get("PATH", "")
    env["CUDA_A770_BIN_DIR"] = str(bin_dir)
    env["CUDA_A770_CACHE_DIR"] = str(cache_dir)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    # Strictly zero-config for llama-server.exe
    env.pop("CUDA_A770_COMPUTE_CAP", None)
    env.pop("CUDA_A770_PTX_TARGET_SM", None)
    return env


def _terminate_proc(proc: Optional[subprocess.Popen], log_fh: Optional[Any] = None) -> None:
    if proc is not None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
        except OSError:
            pass
        if proc.poll() is None:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
    if log_fh is not None:
        try:
            log_fh.close()
        except Exception:
            pass


def _strip_think_blocks(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 90.0,
) -> Tuple[int, Dict[str, Any], str]:
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = {}
            return int(resp.status), parsed, raw
    except urllib.error.HTTPError as exc:
        raw = ""
        try:
            raw = exc.read().decode("utf-8", errors="replace")
        except Exception:
            pass
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            parsed = {}
        return int(exc.code), parsed, raw


def _parse_smi_csv(stdout: str) -> Optional[Dict[str, float]]:
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        vals: List[float] = []
        ok = True
        for p in parts[:4]:
            if p.upper() in ("N/A", "[N/A]", "ERR", ""):
                vals.append(float("nan"))
            else:
                try:
                    vals.append(float(p))
                except ValueError:
                    ok = False
                    break
        if ok:
            return {
                "temp_c": vals[0],
                "power_w": vals[1],
                "mem_used_mib": vals[2],
                "util_pct": vals[3],
            }
    return None


def _run_test_a_concurrency(
    bin_dir: Path,
    llamacpp_dir: Path,
    model_path: Path,
    cache_dir: Path,
    results_dir: Path,
    overlap_seconds: float,
    py_iters: int,
    startup_timeout: float,
) -> WorkloadResult:
    t0 = time.perf_counter()
    server_exe = llamacpp_dir / "llama-server.exe"
    nvidia_smi_exe = bin_dir / "nvidia-smi.exe"
    launcher = _resolve_launcher(bin_dir)

    if not server_exe.is_file():
        return WorkloadResult(
            id="live_3proc_concurrency",
            title="3-Process Live GPU Concurrency (llama-server + PyTorch + nvidia-smi)",
            status="FAIL",
            duration_s=time.perf_counter() - t0,
            detail=f"Missing llama-server.exe at {server_exe}",
        )
    if not model_path.is_file():
        return WorkloadResult(
            id="live_3proc_concurrency",
            title="3-Process Live GPU Concurrency (llama-server + PyTorch + nvidia-smi)",
            status="FAIL",
            duration_s=time.perf_counter() - t0,
            detail=f"Missing GGUF model at {model_path}",
        )

    _seed_cache_if_empty(cache_dir)
    env = _build_zero_config_env(bin_dir, cache_dir)
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = results_dir / "concurrency_llama_server.log"

    server_proc: Optional[subprocess.Popen] = None
    py_proc: Optional[subprocess.Popen] = None
    log_fh: Optional[Any] = None

    # Inline worker passed via --_py-conc-worker (never multiline -c through .cmd!)
    py_cmd = _resolve_python_cmd() + [
        str(Path(__file__).resolve()),
        "--_py-conc-worker",
        "--py-iters", str(py_iters),
        "--overlap-seconds", str(overlap_seconds),
    ]

    try:
        log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
        server_cmd = [
            str(server_exe),
            "-m", str(model_path),
            "-ngl", "99",
            "-np", "2",
            "-c", "2048",
            "--host", "127.0.0.1",
            "--port", str(port),
        ]
        server_proc = subprocess.Popen(
            server_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
        )

        # Wait for /health == 200
        ready = False
        ready_t0 = time.perf_counter()
        deadline = ready_t0 + startup_timeout
        while time.perf_counter() < deadline:
            if server_proc.poll() is not None:
                return WorkloadResult(
                    id="live_3proc_concurrency",
                    title="3-Process Live GPU Concurrency (llama-server + PyTorch + nvidia-smi)",
                    status="FAIL",
                    duration_s=time.perf_counter() - t0,
                    detail=f"llama-server exited early with rc={server_proc.returncode}",
                )
            try:
                st, body, _ = _http_json("GET", f"{base_url}/health", timeout=3.0)
                if st == 200 and body.get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.5)
        server_ready_s = round(time.perf_counter() - ready_t0, 3)

        if not ready:
            return WorkloadResult(
                id="live_3proc_concurrency",
                title="3-Process Live GPU Concurrency (llama-server + PyTorch + nvidia-smi)",
                status="FAIL",
                duration_s=time.perf_counter() - t0,
                detail=f"llama-server /health timed out after {startup_timeout}s",
            )

        # Launch parallel PyTorch worker subprocess
        py_env = os.environ.copy()
        py_env["CUDA_A770_BIN_DIR"] = str(bin_dir)
        py_env["CUDA_A770_AUTO_ENABLE"] = "1"
        py_env["NO_PROXY"] = "127.0.0.1,localhost"
        py_env["no_proxy"] = "127.0.0.1,localhost"

        overlap_start = time.perf_counter()
        py_proc = subprocess.Popen(
            py_cmd,
            env=py_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        # Shared collectors for HTTP thread & nvidia-smi thread
        http_results: List[Dict[str, Any]] = []
        http_errors: List[str] = []
        smi_samples: List[Dict[str, Any]] = []
        smi_errors: List[str] = []
        stop_smi = threading.Event()
        py_done = threading.Event()

        def _http_worker() -> None:
            round_idx = 0
            while True:
                for check_id, prompt, expected in CHAT_CHECKS:
                    if server_proc.poll() is not None:
                        http_errors.append(f"{check_id}: server exited rc={server_proc.returncode}")
                        return
                    req_t0 = time.perf_counter()
                    try:
                        st, body, raw = _http_json(
                            "POST",
                            f"{base_url}/v1/chat/completions",
                            payload={
                                "messages": [{"role": "user", "content": prompt}],
                                "max_tokens": 32,
                                "temperature": 0,
                                "chat_template_kwargs": {"enable_thinking": False},
                            },
                            timeout=120.0,
                        )
                        dt_ms = (time.perf_counter() - req_t0) * 1000.0
                        choices = body.get("choices") if isinstance(body, dict) else None
                        text = ""
                        if st == 200 and isinstance(choices, list) and choices:
                            msg = choices[0].get("message") or {}
                            text = _strip_think_blocks(msg.get("content") or "")
                        ok = (st == 200) and (expected.lower() in text.lower())
                        http_results.append({
                            "id": f"{check_id}_r{round_idx}" if round_idx > 0 else check_id,
                            "status": st,
                            "expected": expected,
                            "reply": text[:120],
                            "ok": ok,
                            "latency_ms": round(dt_ms, 1),
                        })
                        if not ok:
                            http_errors.append(
                                f"{check_id}_r{round_idx}: status={st} expected={expected!r} got={text[:80]!r} raw={raw[:120]!r}"
                            )
                    except Exception as exc:
                        http_errors.append(f"{check_id}_r{round_idx}: {type(exc).__name__}: {exc}")
                round_idx += 1
                if py_done.is_set() and (time.perf_counter() - overlap_start) >= overlap_seconds:
                    break
                if (time.perf_counter() - overlap_start) >= overlap_seconds + 20.0:
                    break

        def _smi_worker() -> None:
            smi_cmd = [
                str(launcher),
                "--",
                str(nvidia_smi_exe),
                "--query-gpu=temperature.gpu,power.draw,memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
            while not stop_smi.is_set():
                ts = round(time.perf_counter() - overlap_start, 2)
                try:
                    p = subprocess.run(
                        smi_cmd,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=8.0,
                    )
                    if p.returncode == 0:
                        sample = _parse_smi_csv(p.stdout)
                        if sample is not None:
                            sample["t_s"] = ts
                            smi_samples.append(sample)
                        else:
                            smi_errors.append(f"t={ts}: unparseable stdout={p.stdout.strip()!r}")
                    else:
                        smi_errors.append(f"t={ts}: rc={p.returncode} err={p.stderr.strip()[:80]!r}")
                except Exception as exc:
                    smi_errors.append(f"t={ts}: {type(exc).__name__}: {exc}")
                stop_smi.wait(1.0)

        t_http = threading.Thread(target=_http_worker, daemon=True)
        t_smi = threading.Thread(target=_smi_worker, daemon=True)
        t_http.start()
        t_smi.start()

        # Wait for both HTTP checks and Python GPU worker to finish
        py_stdout, py_stderr = py_proc.communicate(timeout=max(180.0, overlap_seconds + 120.0))
        py_done.set()
        t_http.join(timeout=180.0)
        overlap_elapsed = time.perf_counter() - overlap_start
        stop_smi.set()
        t_smi.join(timeout=10.0)

        py_rc = int(py_proc.returncode)
        py_info: Dict[str, Any] = {}
        for line in (py_stdout or "").splitlines():
            if line.startswith("PY_CONC_JSON="):
                try:
                    py_info = json.loads(line[len("PY_CONC_JSON="):])
                except json.JSONDecodeError:
                    pass

        server_alive_after = server_proc.poll() is None

        temps = [s["temp_c"] for s in smi_samples if math.isfinite(s["temp_c"])]
        powers = [s["power_w"] for s in smi_samples if math.isfinite(s["power_w"])]
        mems = [s["mem_used_mib"] for s in smi_samples if math.isfinite(s["mem_used_mib"])]
        utils = [s["util_pct"] for s in smi_samples if math.isfinite(s["util_pct"])]

        temp_ok = bool(temps) and all(0.0 < t < 105.0 for t in temps)
        power_ok = bool(powers) and all(0.0 < p < 300.0 for p in powers)
        http_ok = (len(http_results) >= len(CHAT_CHECKS)) and (len(http_errors) == 0)
        py_ok = (
            py_rc == 0
            and int(py_info.get("iters", 0)) >= py_iters
            and int(py_info.get("nan_inf_count", 1)) == 0
        )
        overlap_ok = overlap_elapsed >= overlap_seconds

        all_ok = server_alive_after and http_ok and py_ok and temp_ok and power_ok and overlap_ok

        metrics = {
            "server_ready_s": server_ready_s,
            "server_alive_after": server_alive_after,
            "overlap_s": round(overlap_elapsed, 3),
            "http_passed": sum(1 for r in http_results if r["ok"]),
            "http_total": len(http_results),
            "http_results": http_results,
            "http_errors": http_errors,
            "py_rc": py_rc,
            "py_iters": py_info.get("iters", 0),
            "py_elapsed_s": py_info.get("elapsed_s"),
            "py_nan_inf": py_info.get("nan_inf_count"),
            "py_stderr_tail": (py_stderr or "").strip()[-300:] if not py_ok else "",
            "smi_sample_count": len(smi_samples),
            "smi_errors": smi_errors[:5],
            "temp_min_c": round(min(temps), 1) if temps else None,
            "temp_max_c": round(max(temps), 1) if temps else None,
            "power_min_w": round(min(powers), 2) if powers else None,
            "power_max_w": round(max(powers), 2) if powers else None,
            "mem_used_max_mib": round(max(mems), 1) if mems else None,
            "util_max_pct": round(max(utils), 1) if utils else None,
            "temp_ok": temp_ok,
            "power_ok": power_ok,
        }

        detail = (
            f"overlap={overlap_elapsed:.2f}s | "
            f"HTTP={metrics['http_passed']}/{metrics['http_total']} | "
            f"Py={metrics['py_iters']} iters (nan={metrics['py_nan_inf']}) | "
            f"SMI={len(smi_samples)} samples "
            f"T=[{metrics['temp_min_c']},{metrics['temp_max_c']}]C "
            f"P=[{metrics['power_min_w']},{metrics['power_max_w']}]W"
        )
        if not all_ok:
            reasons = []
            if not server_alive_after:
                reasons.append("server_crashed")
            if not http_ok:
                reasons.append(f"http_err={http_errors}")
            if not py_ok:
                reasons.append(f"py_rc={py_rc}")
            if not temp_ok:
                reasons.append(f"temp_bad={temps}")
            if not power_ok:
                reasons.append(f"power_bad={powers}")
            if not overlap_ok:
                reasons.append(f"overlap={overlap_elapsed:.2f}s<{overlap_seconds}s")
            detail += " | FAIL: " + "; ".join(reasons)

        return WorkloadResult(
            id="live_3proc_concurrency",
            title="3-Process Live GPU Concurrency (llama-server + PyTorch + nvidia-smi)",
            status="PASS" if all_ok else "FAIL",
            duration_s=time.perf_counter() - t0,
            detail=detail,
            metrics=metrics,
        )
    finally:
        _terminate_proc(py_proc)
        _terminate_proc(server_proc, log_fh)


def _py_conc_worker(min_iters: int, min_secs: float) -> int:
    """Parallel PyTorch GPU load worker for Test A (invoked as script mode, not -c)."""
    import torch
    import torch.nn.functional as F

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"

    a = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    b = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    conv = torch.nn.Conv2d(32, 64, kernel_size=3, padding=1).to(device="cuda", dtype=torch.float16)
    x = torch.randn(4, 32, 64, 64, device="cuda", dtype=torch.float16)
    q = torch.randn(2, 8, 256, 64, device="cuda", dtype=torch.float16)
    k = torch.randn(2, 8, 256, 64, device="cuda", dtype=torch.float16)
    v = torch.randn(2, 8, 256, 64, device="cuda", dtype=torch.float16)

    # Warmup
    _ = a @ b
    _ = conv(x)
    _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    iters = 0
    nan_inf = 0
    while iters < min_iters or (time.perf_counter() - t0) < min_secs:
        c = torch.matmul(a, b)
        y = conv(x)
        s = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if not (
            torch.isfinite(c).all().item()
            and torch.isfinite(y).all().item()
            and torch.isfinite(s).all().item()
        ):
            nan_inf += 1
        iters += 1
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(
        "PY_CONC_JSON="
        + json.dumps({
            "iters": iters,
            "elapsed_s": round(elapsed, 3),
            "nan_inf_count": nan_inf,
            "device": torch.cuda.get_device_name(0),
        }),
        flush=True,
    )
    return 0 if nan_inf == 0 else 2


def _layer_b_worker(cycles: int, warmup: int) -> int:
    """Layer B 500-cycle torch.cuda soak worker (invoked as script mode, not -c)."""
    import gc
    import torch

    assert torch.cuda.is_available(), "torch.cuda.is_available() is False"

    def _used_vram_mib() -> float:
        free_b, total_b = torch.cuda.mem_get_info(0)
        return float(total_b - free_b) / (1024.0 ** 2)

    rhs = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)

    # Record baseline after cycle 20 AND after cycle 64 (once XPU's fixed round-robin
    # stream pool + first i%50 isfinite reduction kernel finish lazy init).
    pool_warmup = max(warmup, 64) if cycles >= 100 else warmup
    alloc_warmup_b = 0
    vram_warmup_mib = 0.0
    vram_c20_mib = 0.0
    nan_inf = 0
    t0 = time.perf_counter()

    for i in range(1, cycles + 1):
        # 2048 x 1024 FP16 = 4 MiB exact
        x = torch.randn(2048, 1024, device="cuda", dtype=torch.float16)
        st = torch.cuda.Stream()
        ev = torch.cuda.Event()
        with torch.cuda.stream(st):
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y = torch.matmul(x, rhs)
            ev.record(st)
        ev.synchronize()
        if i % 50 == 0:
            if not torch.isfinite(y).all().item():
                nan_inf += 1
        del x, y, st, ev
        if i % 50 == 0:
            torch.cuda.empty_cache()
        if i == warmup:
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            vram_c20_mib = _used_vram_mib()
        if i == pool_warmup:
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            alloc_warmup_b = int(torch.cuda.memory_allocated(0))
            vram_warmup_mib = _used_vram_mib()

    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    alloc_end_b = int(torch.cuda.memory_allocated(0))
    vram_end_mib = _used_vram_mib()
    elapsed_s = time.perf_counter() - t0

    payload = {
        "cycles": cycles,
        "warmup": warmup,
        "pool_warmup": pool_warmup,
        "nan_inf": nan_inf,
        "elapsed_s": round(elapsed_s, 3),
        "alloc_warmup_bytes": alloc_warmup_b,
        "alloc_end_bytes": alloc_end_b,
        "alloc_drift_bytes": alloc_end_b - alloc_warmup_b,
        "alloc_drift_mib": round((alloc_end_b - alloc_warmup_b) / (1024.0 ** 2), 4),
        "vram_c20_mib": round(vram_c20_mib, 3),
        "vram_warmup_mib": round(vram_warmup_mib, 3),
        "vram_end_mib": round(vram_end_mib, 3),
        "vram_drift_mib": round(vram_end_mib - vram_warmup_mib, 3),
    }
    print("LAYER_B_JSON=" + json.dumps(payload), flush=True)
    ok = (
        nan_inf == 0
        and abs(alloc_end_b - alloc_warmup_b) < 1024 * 1024
        and (vram_end_mib - vram_warmup_mib) < 32.0
    )
    return 0 if ok else 1


def _layer_a_worker(bin_dir_str: str, cycles: int, warmup: int) -> int:
    """Executed inside cuda-a770-run.exe so nvcuda/cudart load directly without torch."""
    bin_dir = Path(bin_dir_str)
    # Register bin_dir + oneAPI dirs with Windows DLL loader AND use winmode=0
    if hasattr(os, "add_dll_directory"):
        if bin_dir.is_dir():
            os.add_dll_directory(str(bin_dir))
        for d in _get_oneapi_bin_dirs():
            try:
                os.add_dll_directory(d)
            except OSError:
                pass
    cudart = ctypes.WinDLL(str(bin_dir / "cudart64_12.dll"), winmode=0)

    # Optional NVML live memory query
    nvml = None
    nvml_handle = ctypes.c_void_p(0)
    try:
        nvml_p = bin_dir / "nvml.dll"
        if nvml_p.is_file():
            nvml = ctypes.WinDLL(str(nvml_p), winmode=0)
            if nvml.nvmlInit_v2() == 0:
                nvml.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
                nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(nvml_handle))
    except Exception:
        nvml = None

    class _NvmlMem(ctypes.Structure):
        _fields_ = [
            ("total", ctypes.c_ulonglong),
            ("free", ctypes.c_ulonglong),
            ("used", ctypes.c_ulonglong),
        ]

    # Bindings
    cudart.cudaSetDevice.argtypes = [ctypes.c_int]
    cudart.cudaSetDevice.restype = ctypes.c_int
    cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    cudart.cudaMalloc.restype = ctypes.c_int
    cudart.cudaFree.argtypes = [ctypes.c_void_p]
    cudart.cudaFree.restype = ctypes.c_int
    cudart.cudaMemsetAsync.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_void_p]
    cudart.cudaMemsetAsync.restype = ctypes.c_int
    cudart.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    cudart.cudaMemcpyAsync.restype = ctypes.c_int
    cudart.cudaEventCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cudart.cudaEventCreate.restype = ctypes.c_int
    cudart.cudaEventRecord.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    cudart.cudaEventRecord.restype = ctypes.c_int
    cudart.cudaEventSynchronize.argtypes = [ctypes.c_void_p]
    cudart.cudaEventSynchronize.restype = ctypes.c_int
    cudart.cudaEventDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaEventDestroy.restype = ctypes.c_int
    cudart.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    cudart.cudaStreamCreate.restype = ctypes.c_int
    cudart.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    cudart.cudaStreamDestroy.restype = ctypes.c_int
    cudart.cudaDeviceSynchronize.argtypes = []
    cudart.cudaDeviceSynchronize.restype = ctypes.c_int
    cudart.cudaMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    cudart.cudaMemGetInfo.restype = ctypes.c_int

    def _query_used_mib() -> Tuple[float, Optional[float]]:
        free_b = ctypes.c_size_t(0)
        tot_b = ctypes.c_size_t(0)
        rc = cudart.cudaMemGetInfo(ctypes.byref(free_b), ctypes.byref(tot_b))
        used_rt = float(tot_b.value - free_b.value) / (1024.0 ** 2) if rc == 0 and tot_b.value > 0 else -1.0
        used_nvml: Optional[float] = None
        if nvml is not None and nvml_handle.value:
            try:
                m = _NvmlMem()
                nvml.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_NvmlMem)]
                if nvml.nvmlDeviceGetMemoryInfo(nvml_handle, ctypes.byref(m)) == 0:
                    used_nvml = float(m.used) / (1024.0 ** 2)
            except Exception:
                pass
        return used_rt, used_nvml

    t0 = time.perf_counter()
    errors = 0
    errors += int(cudart.cudaSetDevice(0) != 0)

    nbytes = 4 * 1024 * 1024  # 4 MiB
    host_buf = ctypes.create_string_buffer(b"\x5a" * nbytes, nbytes)
    cudaMemcpyHostToDevice = 1

    used_rt_after_warmup = -1.0
    used_nvml_after_warmup: Optional[float] = None

    for i in range(1, cycles + 1):
        d_ptr = ctypes.c_void_p(0)
        ev = ctypes.c_void_p(0)
        rc = cudart.cudaMalloc(ctypes.byref(d_ptr), nbytes)
        if rc != 0 or not d_ptr.value:
            errors += 1
            continue
        errors += int(cudart.cudaMemsetAsync(d_ptr, 0, nbytes, None) != 0)
        errors += int(
            cudart.cudaMemcpyAsync(d_ptr, host_buf, nbytes, cudaMemcpyHostToDevice, None) != 0
        )
        errors += int(cudart.cudaEventCreate(ctypes.byref(ev)) != 0)
        if ev.value:
            errors += int(cudart.cudaEventRecord(ev, None) != 0)
            errors += int(cudart.cudaEventSynchronize(ev) != 0)
            errors += int(cudart.cudaEventDestroy(ev) != 0)
        else:
            errors += 1
        errors += int(cudart.cudaFree(d_ptr) != 0)

        if i == warmup:
            errors += int(cudart.cudaDeviceSynchronize() != 0)
            used_rt_after_warmup, used_nvml_after_warmup = _query_used_mib()

    # 50 cycles of cudaStreamCreate / cudaStreamDestroy
    stream_cycles = 50
    for _ in range(stream_cycles):
        st = ctypes.c_void_p(0)
        if cudart.cudaStreamCreate(ctypes.byref(st)) != 0 or not st.value:
            errors += 1
            continue
        errors += int(cudart.cudaStreamDestroy(st) != 0)

    errors += int(cudart.cudaDeviceSynchronize() != 0)
    used_rt_end, used_nvml_end = _query_used_mib()
    elapsed_s = time.perf_counter() - t0

    rt_delta_mib = (
        round(used_rt_end - used_rt_after_warmup, 3)
        if used_rt_after_warmup >= 0.0 and used_rt_end >= 0.0
        else None
    )
    nvml_delta_mib = (
        round(used_nvml_end - used_nvml_after_warmup, 3)
        if used_nvml_after_warmup is not None and used_nvml_end is not None
        else None
    )

    if nvml is not None:
        try:
            nvml.nvmlShutdown()
        except Exception:
            pass

    payload = {
        "cycles": cycles,
        "warmup": warmup,
        "stream_cycles": stream_cycles,
        "errors": errors,
        "elapsed_s": round(elapsed_s, 3),
        "used_rt_warmup_mib": round(used_rt_after_warmup, 3),
        "used_rt_end_mib": round(used_rt_end, 3),
        "rt_delta_mib": rt_delta_mib,
        "used_nvml_warmup_mib": round(used_nvml_after_warmup, 3)
        if used_nvml_after_warmup is not None
        else None,
        "used_nvml_end_mib": round(used_nvml_end, 3) if used_nvml_end is not None else None,
        "nvml_delta_mib": nvml_delta_mib,
    }
    print("LAYER_A_JSON=" + json.dumps(payload), flush=True)
    ok = errors == 0 and (rt_delta_mib is not None and rt_delta_mib < 32.0)
    if nvml_delta_mib is not None:
        ok = ok and (nvml_delta_mib < 32.0)
    return 0 if ok else 1


def _run_test_b_layer_a(bin_dir: Path, cycles: int, warmup: int) -> WorkloadResult:
    t0 = time.perf_counter()
    launcher = _resolve_launcher(bin_dir)
    env = os.environ.copy()
    prepend = [str(bin_dir)] + _get_oneapi_bin_dirs()
    env["PATH"] = ";".join(prepend) + ";" + env.get("PATH", "")
    env["CUDA_A770_BIN_DIR"] = str(bin_dir)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"

    # Use raw base python (not xpu venv with torch loaded) so cudart64_12 loads cleanly
    cmd = [
        str(launcher),
        "--",
        sys.executable,
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--_layer-a-worker",
        "--bin-dir",
        str(bin_dir),
        "--soak-cycles",
        str(cycles),
        "--warmup-cycles",
        str(warmup),
    ]
    proc = subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=180.0,
    )
    info: Dict[str, Any] = {}
    for line in (proc.stdout or "").splitlines():
        if line.startswith("LAYER_A_JSON="):
            try:
                info = json.loads(line[len("LAYER_A_JSON="):])
            except json.JSONDecodeError:
                pass
    ok = proc.returncode == 0 and bool(info) and int(info.get("errors", 1)) == 0
    rt_delta = info.get("rt_delta_mib")
    nvml_delta = info.get("nvml_delta_mib")
    if ok:
        if rt_delta is None or rt_delta >= 32.0:
            ok = False
        if nvml_delta is not None and nvml_delta >= 32.0:
            ok = False
    detail = (
        f"{cycles} alloc/copy/event/free + 50 stream cycles | "
        f"errors={info.get('errors')} | "
        f"rt_delta={rt_delta} MiB | nvml_delta={nvml_delta} MiB"
    )
    if not ok and proc.stderr:
        detail += f" | stderr={proc.stderr.strip()[-180:]}"
    info["rc"] = proc.returncode
    return WorkloadResult(
        id="layer_a_cudart_soak",
        title="Layer A 500-Cycle cudart64_12 Memory/Event/Stream Zero-Leak Soak",
        status="PASS" if ok else "FAIL",
        duration_s=time.perf_counter() - t0,
        detail=detail,
        metrics=info,
    )


def _run_test_b_layer_b(bin_dir: Path, cycles: int, warmup: int) -> WorkloadResult:
    t0 = time.perf_counter()
    cmd = _resolve_python_cmd() + [
        str(Path(__file__).resolve()),
        "--_layer-b-worker",
        "--soak-cycles", str(cycles),
        "--warmup-cycles", str(warmup),
    ]
    env = os.environ.copy()
    env["CUDA_A770_BIN_DIR"] = str(bin_dir)
    env["CUDA_A770_AUTO_ENABLE"] = "1"

    proc = subprocess.run(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=240.0,
    )
    info: Dict[str, Any] = {}
    for line in (proc.stdout or "").splitlines():
        if line.startswith("LAYER_B_JSON="):
            try:
                info = json.loads(line[len("LAYER_B_JSON="):])
            except json.JSONDecodeError:
                pass
    ok = (
        proc.returncode == 0
        and bool(info)
        and int(info.get("nan_inf", 1)) == 0
        and abs(int(info.get("alloc_drift_bytes", 99999999))) < 1024 * 1024
        and float(info.get("vram_drift_mib", 999.0)) < 32.0
    )
    detail = (
        f"{cycles} FP16+autocast+Stream/Event cycles | "
        f"alloc_drift={info.get('alloc_drift_bytes')} B | "
        f"vram_drift={info.get('vram_drift_mib')} MiB | "
        f"nan_inf={info.get('nan_inf')}"
    )
    if not ok and proc.stderr:
        detail += f" | stderr={proc.stderr.strip()[-180:]}"
    info["rc"] = proc.returncode
    return WorkloadResult(
        id="layer_b_torch_soak",
        title="Layer B 500-Cycle torch.cuda Tensor/Autocast/Stream/Event Zero-Leak Soak",
        status="PASS" if ok else "FAIL",
        duration_s=time.perf_counter() - t0,
        detail=detail,
        metrics=info,
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="3-Process Live GPU Concurrency & 500-Cycle Zero-Leak Soak Suite"
    )
    parser.add_argument("--json", default=str(DEFAULT_JSON_OUT), help="Output JSON report path")
    parser.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR), help="cuda-a770 DLL bin dir")
    parser.add_argument("--llamacpp-dir", default=str(DEFAULT_LLAMACPP_DIR), help="llama.cpp dir")
    parser.add_argument("--model", default=None, help="GGUF model path")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="PTX cache dir")
    parser.add_argument("--overlap-seconds", type=float, default=10.0, help="Min overlap seconds")
    parser.add_argument("--py-iters", type=int, default=40, help="Min PyTorch GEMM+Conv+SDPA iters")
    parser.add_argument("--soak-cycles", type=int, default=500, help="Soak loop cycles")
    parser.add_argument("--warmup-cycles", type=int, default=20, help="Soak warmup cycles")
    parser.add_argument("--startup-timeout", type=float, default=240.0, help="Server startup timeout")
    parser.add_argument("--_layer-a-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_layer-b-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--_py-conc-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args._layer_a_worker:
        return _layer_a_worker(args.bin_dir, args.soak_cycles, args.warmup_cycles)
    if args._layer_b_worker:
        return _layer_b_worker(args.soak_cycles, args.warmup_cycles)
    if args._py_conc_worker:
        return _py_conc_worker(args.py_iters, args.overlap_seconds)

    bin_dir = Path(args.bin_dir).resolve()
    llamacpp_dir = Path(args.llamacpp_dir).resolve()
    model_path = _resolve_model_path(args.model)
    cache_dir = Path(args.cache_dir).resolve()
    json_out = Path(args.json).resolve()
    results_dir = json_out.parent
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("cuda-a770 Production Suite :: 3-Process Concurrency & 500-Cycle Zero-Leak Soak")
    print("=" * 88)
    print(f"Bin Dir   : {bin_dir}")
    print(f"llama.cpp : {llamacpp_dir}")
    print(f"Model     : {model_path}")
    print(f"Overlap   : >= {args.overlap_seconds:.1f}s | Py iters >= {args.py_iters} | Soak = {args.soak_cycles} cycles")
    print("-" * 88)

    suite_t0 = time.perf_counter()
    workloads: List[WorkloadResult] = []

    # Test A: 3-process simultaneous live GPU concurrency
    w_a = _run_test_a_concurrency(
        bin_dir=bin_dir,
        llamacpp_dir=llamacpp_dir,
        model_path=model_path,
        cache_dir=cache_dir,
        results_dir=results_dir,
        overlap_seconds=args.overlap_seconds,
        py_iters=args.py_iters,
        startup_timeout=args.startup_timeout,
    )
    workloads.append(w_a)
    print(f"[{w_a.status}] 1/3 {w_a.id:<26} ({w_a.duration_s:6.2f}s) :: {w_a.detail}", flush=True)

    # Test B1: Layer A cudart64_12 500-cycle soak
    w_b1 = _run_test_b_layer_a(bin_dir=bin_dir, cycles=args.soak_cycles, warmup=args.warmup_cycles)
    workloads.append(w_b1)
    print(f"[{w_b1.status}] 2/3 {w_b1.id:<26} ({w_b1.duration_s:6.2f}s) :: {w_b1.detail}", flush=True)

    # Test B2: Layer B torch.cuda 500-cycle soak
    w_b2 = _run_test_b_layer_b(bin_dir=bin_dir, cycles=args.soak_cycles, warmup=args.warmup_cycles)
    workloads.append(w_b2)
    print(f"[{w_b2.status}] 3/3 {w_b2.id:<26} ({w_b2.duration_s:6.2f}s) :: {w_b2.detail}", flush=True)

    elapsed_s = time.perf_counter() - suite_t0
    passed_count = sum(1 for w in workloads if w.status == "PASS")
    total_count = len(workloads)
    overall_status = "PASS" if passed_count == total_count else "FAIL"

    headline_metrics = {
        "overlap_s": w_a.metrics.get("overlap_s"),
        "http_passed": w_a.metrics.get("http_passed"),
        "http_total": w_a.metrics.get("http_total"),
        "py_iters": w_a.metrics.get("py_iters"),
        "temp_max_c": w_a.metrics.get("temp_max_c"),
        "power_max_w": w_a.metrics.get("power_max_w"),
        "layer_a_rt_delta_mib": w_b1.metrics.get("rt_delta_mib"),
        "layer_a_nvml_delta_mib": w_b1.metrics.get("nvml_delta_mib"),
        "layer_b_alloc_drift_bytes": w_b2.metrics.get("alloc_drift_bytes"),
        "layer_b_vram_drift_mib": w_b2.metrics.get("vram_drift_mib"),
    }

    report: Dict[str, Any] = {
        "scenario": "concurrency_soak_production",
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "status": overall_status,
        "passed": passed_count,
        "total": total_count,
        "elapsed_s": round(elapsed_s, 3),
        "bin_dir": str(bin_dir),
        "headline_metrics": headline_metrics,
        "workloads": [w.to_dict() for w in workloads],
    }

    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("-" * 88)
    print(f"OVERALL: {overall_status} ({passed_count}/{total_count} checks) | elapsed={elapsed_s:.2f}s")
    print(f"Report : {json_out}")
    print("=" * 88)
    return 0 if overall_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
