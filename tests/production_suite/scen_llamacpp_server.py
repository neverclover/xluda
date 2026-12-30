"""Production llama.cpp HTTP Server & Perplexity CLI Test Harness for cuda-a770.

Exercises unmodified official CUDA 12.4 `llama-server.exe` and `llama-perplexity.exe`
running on Intel Arc A770 via Layer A CUDA translation DLLs across 6 real workloads:
  1. Health & OpenAI Model Discovery (`GET /health`, `GET /v1/models`)
  2. OpenAI Streaming SSE (`POST /v1/chat/completions`, `stream=True`, TTFT & tok/s)
  3. Multi-Turn Stateful Conversation with KV Cache Reuse
  4. JSON Schema / Grammar-Constrained Structured Generation
  5. Concurrent Multi-Client Parallel Batching (`-np 2`, `ThreadPoolExecutor`)
  6. Perplexity / Logits Numerical Sanity (`llama-perplexity.exe --chunks 2`)

All localhost HTTP traffic explicitly bypasses system proxies via `ProxyHandler({})`,
and `llama-server.exe` is guaranteed to be terminated in `finally:`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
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
DEFAULT_LLAMACPP_DIR = DEFAULT_TESTBED / "llamacpp-cuda-a770"
DEFAULT_MODEL_PATH = Path(os.environ.get("CUDA_A770_GGUF_MODEL", str(DEFAULT_TESTBED / "models" / "model.gguf")))
DEFAULT_FALLBACK_MODEL_PATH = DEFAULT_TESTBED / "models" / "Qwen3.5-0.8B-Q4_K_M.gguf"
DEFAULT_BIN_DIR = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_ONEAPI_ROOT = Path(r"C:\Program Files (x86)\Intel\oneAPI")
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_llama_prod"
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results" / "llama_prod"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "scen_llamacpp_server.json"

# Strict proxy-free opener for 127.0.0.1 traffic (bypasses system proxy 127.0.0.1:7890)
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PPL_SAMPLE_TEXT = (
    "The Earth is the third planet from the Sun and the only astronomical object known to harbor life. "
    "This is enabled by Earth being an ocean world, the only one in the Solar System sustaining liquid "
    "surface water. Almost all of Earth's water is contained in its global ocean, covering more than "
    "seventy percent of Earth's crust. The remaining thirty percent of Earth's crust is land, most of "
    "which is located in the form of continental landmasses within Earth's land hemisphere. Most of "
    "Earth's land is at least somewhat humid and covered by vegetation, while large sheets of ice at "
    "Earth's polar regions retain more water than Earth's groundwater, lakes, rivers, and atmospheric "
    "water combined. Earth's crust consists of slowly moving tectonic plates, which interact to produce "
    "mountain ranges, volcanoes, and earthquakes. Earth also has a liquid outer core that generates a "
    "protective magnetosphere capable of deflecting most destructive solar winds and cosmic radiation.\n\n"
    "Earth has a dynamic atmosphere, which sustains surface conditions and protects the planet from most "
    "meteoroids and ultraviolet light upon entry. It has a composition of primarily nitrogen and oxygen. "
    "Water vapor is widely present in the atmosphere, forming clouds that cover much of the globe. The "
    "water vapor acts as a greenhouse gas and, together with other greenhouse gases in the atmosphere, "
    "particularly carbon dioxide, creates the conditions for both liquid surface water and water vapor "
    "to persist via the capturing of energy from sunlight. This process maintains the current average "
    "surface temperature of roughly fifteen degrees Celsius, at which water remains liquid under normal "
    "atmospheric pressure. Differences in captured solar energy between geographic regions, such as the "
    "equatorial belt receiving more direct sunlight than the polar regions, drive atmospheric winds and "
    "ocean currents, producing a global climate system with diverse weather phenomena.\n\n"
    "Earth is rounded into an ellipsoid with a circumference of about forty thousand kilometers, making "
    "it the densest planet in the Solar System and the largest of the four rocky planets. Earth is about "
    "eight light-minutes away from the Sun and orbits it once every year, taking roughly three hundred "
    "and sixty-five days to complete one full revolution. The planet rotates around its own axis in "
    "about twenty-four hours, and its axis of rotation is tilted relative to its orbital plane around "
    "the Sun, producing the cycle of spring, summer, autumn, and winter seasons across both hemispheres. "
    "Earth is orbited by one permanent natural satellite, the Moon, at a distance of about three hundred "
    "and eighty-four thousand kilometers. The Moon's gravitational pull helps stabilize Earth's axial "
    "tilt, drives ocean tides along coastlines around the world, and gradually slows Earth's rotation.\n\n"
    "Throughout human history, observations of the night sky led early astronomers and mathematicians "
    "to record the regular motions of the Sun, the Moon, and the visible planets across the stars. "
    "The invention of the optical telescope in the seventeenth century transformed astronomy by allowing "
    "scientists to observe craters on the Moon, the phases of Venus, and the four largest moons orbiting "
    "Jupiter. Isaac Newton later formulated the laws of motion and universal gravitation, demonstrating "
    "that the same physical force responsible for an apple falling toward the ground also keeps the Moon "
    "in orbit around the Earth and the planets in elliptical orbits around the Sun. Modern spaceflight "
    "and satellite instruments now measure Earth's oceans, ice sheets, forests, and atmosphere every day.\n"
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
        d["duration_s"] = round(float(self.duration_s), 3)
        return d


def get_oneapi_bin_dirs(oneapi_root: Path = DEFAULT_ONEAPI_ROOT) -> List[str]:
    subdirs = [
        r"compiler\latest\bin",
        r"umf\latest\bin",
        r"tcm\latest\bin",
        r"mkl\latest\bin",
        r"dnnl\latest\bin",
        r"tbb\latest\bin",
        r"ocloc\latest\bin",
    ]
    out: List[str] = []
    for sub in subdirs:
        p = oneapi_root / sub
        if p.is_dir():
            out.append(str(p))
    return out


def has_garbled_repetition(text: str, min_run: int = 8) -> bool:
    """Detect empty output or degenerate single-character repetition."""
    if not text or not text.strip():
        return True
    cleaned = text.strip()
    return re.search(r"(.)\1{" + str(min_run - 1) + r",}", cleaned) is not None


def strip_think_blocks(text: str) -> str:
    """Strip inline <think>...</think> blocks if reasoning was left inline."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def seed_cache_if_empty(target_cache: Path) -> int:
    """Seed empty dedicated cache from verified post-fix compat_suite cache if available."""
    target_cache.mkdir(parents=True, exist_ok=True)
    existing = list(target_cache.glob("*.a770bin"))
    if existing:
        return 0
    donor = DEFAULT_TESTBED / "cache" / "ptx_compat_suite"
    if not donor.is_dir():
        return 0
    copied = 0
    # Only copy recent .a770bin entries (avoiding any stale pre-fix binaries)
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


def build_llamacpp_env(
    bin_dir: Path,
    cache_dir: Path,
    zero_config: bool,
) -> Dict[str, str]:
    env = os.environ.copy()
    oneapi_dirs = get_oneapi_bin_dirs()
    prepend: List[str] = []
    if bin_dir.is_dir():
        prepend.append(str(bin_dir))
    prepend.extend(oneapi_dirs)
    if prepend:
        env["PATH"] = ";".join(prepend) + ";" + env.get("PATH", "")

    if bin_dir.is_dir():
        env["CUDA_A770_BIN_DIR"] = str(bin_dir)
    env["CUDA_A770_CACHE_DIR"] = str(cache_dir)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    if zero_config:
        # Strictly remove compute cap / target SM overrides to verify Wave 2 zero-config auto-profile
        env.pop("CUDA_A770_COMPUTE_CAP", None)
        env.pop("CUDA_A770_PTX_TARGET_SM", None)
    else:
        env["CUDA_A770_COMPUTE_CAP"] = "6.1"
        env["CUDA_A770_PTX_TARGET_SM"] = "61"

    return env


def http_json(
    method: str,
    url: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 120.0,
) -> Tuple[int, Dict[str, Any], str]:
    data: Optional[bytes] = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with NO_PROXY_OPENER.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except json.JSONDecodeError:
                parsed = {}
            return status, parsed, raw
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


def read_log_tail(log_path: Path, max_lines: int = 40) -> str:
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-max_lines:])
    except OSError:
        return ""


def terminate_process(proc: Optional[subprocess.Popen], log_fh: Optional[Any]) -> None:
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


def extract_message_text(choice_msg: Dict[str, Any]) -> str:
    content = (choice_msg.get("content") or "").strip()
    if content:
        cleaned = strip_think_blocks(content)
        return cleaned if cleaned else content
    # Fallback only if content was empty
    return ""


def run_workload_health_and_models(
    base_url: str,
    proc: subprocess.Popen,
    log_path: Path,
    startup_timeout: float,
) -> WorkloadResult:
    t0 = time.perf_counter()
    deadline = t0 + startup_timeout
    last_status = 0
    last_body = ""
    poll_count = 0
    health_ok = False

    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            dt_s = time.perf_counter() - t0
            tail = read_log_tail(log_path, 30)
            return WorkloadResult(
                id="health_and_models",
                title="Health & OpenAI Model Discovery",
                status="FAIL",
                duration_s=dt_s,
                detail=f"llama-server exited prematurely with rc={proc.returncode}; log_tail={tail[-300:]!r}",
                metrics={"server_exit_rc": proc.returncode, "polls": poll_count},
            )
        poll_count += 1
        try:
            st, body, raw = http_json("GET", f"{base_url}/health", timeout=3.0)
            last_status = st
            last_body = raw[:200]
            if st == 200 and body.get("status") == "ok":
                health_ok = True
                break
        except Exception as exc:
            last_body = f"{type(exc).__name__}: {exc}"
        time.sleep(0.25)

    ready_s = time.perf_counter() - t0
    if not health_ok:
        return WorkloadResult(
            id="health_and_models",
            title="Health & OpenAI Model Discovery",
            status="FAIL",
            duration_s=ready_s,
            detail=f"/health did not reach 200 OK within {startup_timeout:.1f}s (last_status={last_status}, body={last_body!r})",
            metrics={"server_ready_s": round(ready_s, 3), "last_status": last_status, "polls": poll_count},
        )

    st_m, models_json, raw_m = http_json("GET", f"{base_url}/v1/models", timeout=15.0)
    data_list = models_json.get("data") if isinstance(models_json, dict) else None
    model_ids: List[str] = []
    if isinstance(data_list, list):
        for item in data_list:
            if isinstance(item, dict) and item.get("id"):
                model_ids.append(str(item["id"]))

    # Warm up lazy Level Zero / CUDA module & graph initialization on the live server
    # so subsequent SSE TTFT & tok/s reflect steady-state serving (while recording warmup_ms transparently)
    t_warm0 = time.perf_counter()
    st_w, _, _ = http_json(
        "POST",
        f"{base_url}/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "Say OK."}],
            "max_tokens": 2,
            "temperature": 0,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=startup_timeout,
    )
    warmup_ms = (time.perf_counter() - t_warm0) * 1000.0
    dt_s = time.perf_counter() - t0

    ok = st_m == 200 and len(model_ids) >= 1 and st_w == 200
    return WorkloadResult(
        id="health_and_models",
        title="Health & OpenAI Model Discovery",
        status="PASS" if ok else "FAIL",
        duration_s=dt_s,
        detail=(
            f"health=200 OK in {ready_s:.2f}s, warmup={warmup_ms:.1f}ms, "
            f"/v1/models status={st_m} models={model_ids}"
        ),
        metrics={
            "server_ready_s": round(ready_s, 3),
            "first_inference_warmup_ms": round(warmup_ms, 2),
            "health_status": 200,
            "models_http_status": st_m,
            "model_count": len(model_ids),
            "model_ids": model_ids,
            "polls": poll_count,
        },
    )


def run_workload_streaming_sse(base_url: str, request_timeout: float) -> WorkloadResult:
    prompt = "What is the capital of France? Reply in one short sentence."
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "stream": True,
        "stream_options": {"include_usage": True},
        "temperature": 0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t_start = time.perf_counter()
    t_first_token: Optional[float] = None
    t_last_token: Optional[float] = None
    sse_data_chunks = 0
    token_chunks = 0
    saw_done = False
    http_status = 0
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    usage_completion_tokens: Optional[int] = None
    usage_prompt_tokens: Optional[int] = None
    server_predicted_tps: Optional[float] = None
    server_prompt_tps: Optional[float] = None

    try:
        with NO_PROXY_OPENER.open(req, timeout=request_timeout) as resp:
            http_status = int(resp.status)
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                payload_str = line[5:].strip()
                if payload_str == "[DONE]":
                    saw_done = True
                    break
                sse_data_chunks += 1
                chunk = json.loads(payload_str)
                if isinstance(chunk.get("usage"), dict):
                    u = chunk["usage"]
                    if u.get("completion_tokens") is not None:
                        usage_completion_tokens = int(u["completion_tokens"])
                    if u.get("prompt_tokens") is not None:
                        usage_prompt_tokens = int(u["prompt_tokens"])
                if isinstance(chunk.get("timings"), dict):
                    tm = chunk["timings"]
                    if tm.get("predicted_per_second") is not None:
                        server_predicted_tps = float(tm["predicted_per_second"])
                    if tm.get("prompt_per_second") is not None:
                        server_prompt_tps = float(tm["prompt_per_second"])

                choices = chunk.get("choices")
                if isinstance(choices, list) and choices:
                    delta = choices[0].get("delta") or {}
                    c_piece = delta.get("content") or ""
                    r_piece = delta.get("reasoning_content") or ""
                    if c_piece or r_piece:
                        now = time.perf_counter()
                        if t_first_token is None:
                            t_first_token = now
                        t_last_token = now
                        token_chunks += 1
                    if c_piece:
                        content_parts.append(c_piece)
                    if r_piece:
                        reasoning_parts.append(r_piece)
    except Exception as exc:
        dt_s = time.perf_counter() - t_start
        return WorkloadResult(
            id="streaming_sse_chat",
            title="OpenAI Streaming SSE (/v1/chat/completions)",
            status="FAIL",
            duration_s=dt_s,
            detail=f"Streaming error: {type(exc).__name__}: {exc}",
            metrics={"http_status": http_status},
        )

    t_end = time.perf_counter()
    dt_s = t_end - t_start
    raw_content = "".join(content_parts)
    clean_content = strip_think_blocks(raw_content)
    ttft_ms = ((t_first_token - t_start) * 1000.0) if t_first_token is not None else 0.0

    effective_tokens = usage_completion_tokens if (usage_completion_tokens and usage_completion_tokens > 0) else token_chunks
    if t_first_token is not None and t_last_token is not None and t_last_token > t_first_token and effective_tokens > 1:
        decode_window_s = t_last_token - t_first_token
        streaming_tok_s = (effective_tokens - 1) / decode_window_s
    elif dt_s > 0 and effective_tokens > 0:
        streaming_tok_s = effective_tokens / dt_s
    else:
        streaming_tok_s = 0.0

    e2e_tok_s = (effective_tokens / dt_s) if dt_s > 0 else 0.0
    garbled = has_garbled_repetition(clean_content)
    has_paris = "paris" in clean_content.lower()

    ok = (
        http_status == 200
        and saw_done
        and sse_data_chunks >= 3
        and token_chunks >= 3
        and has_paris
        and (not garbled)
        and ttft_ms > 0.0
        and streaming_tok_s > 0.0
    )

    return WorkloadResult(
        id="streaming_sse_chat",
        title="OpenAI Streaming SSE (/v1/chat/completions)",
        status="PASS" if ok else "FAIL",
        duration_s=dt_s,
        detail=(
            f"status={http_status} done={saw_done} chunks={sse_data_chunks} (token_chunks={token_chunks}) "
            f"TTFT={ttft_ms:.2f}ms stream={streaming_tok_s:.2f} tok/s reply={clean_content!r}"
        ),
        metrics={
            "http_status": http_status,
            "saw_done": saw_done,
            "sse_chunk_count": sse_data_chunks,
            "token_chunk_count": token_chunks,
            "completion_tokens": effective_tokens,
            "prompt_tokens": usage_prompt_tokens,
            "ttft_ms": round(ttft_ms, 2),
            "streaming_tok_s": round(streaming_tok_s, 2),
            "e2e_tok_s": round(e2e_tok_s, 2),
            "server_predicted_tok_s": round(server_predicted_tps, 2) if server_predicted_tps is not None else None,
            "server_prompt_tok_s": round(server_prompt_tps, 2) if server_prompt_tps is not None else None,
            "garbled": garbled,
            "reply": clean_content,
        },
    )


def run_workload_multiturn_kv_reuse(base_url: str, request_timeout: float) -> WorkloadResult:
    t0 = time.perf_counter()
    user_turn1 = "Remember the secret code: FALCON-770. Just say OK."

    # Step 1: Prime slot KV cache with Turn 1
    p1 = {
        "messages": [{"role": "user", "content": user_turn1}],
        "temperature": 0,
        "max_tokens": 32,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    st1, body1, raw1 = http_json("POST", f"{base_url}/v1/chat/completions", p1, timeout=request_timeout)
    t1_reply = ""
    if st1 == 200 and isinstance(body1.get("choices"), list) and body1["choices"]:
        t1_reply = extract_message_text(body1["choices"][0].get("message") or {})

    # Step 2: 3-message stateful history querying the remembered secret code
    messages_turn2 = [
        {"role": "user", "content": user_turn1},
        {"role": "assistant", "content": "OK."},
        {"role": "user", "content": "What was the exact secret code I asked you to remember?"},
    ]
    p2 = {
        "messages": messages_turn2,
        "temperature": 0,
        "max_tokens": 64,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    t2_start = time.perf_counter()
    st2, body2, raw2 = http_json("POST", f"{base_url}/v1/chat/completions", p2, timeout=request_timeout)
    turn2_ms = (time.perf_counter() - t2_start) * 1000.0
    dt_s = time.perf_counter() - t0

    t2_reply = ""
    if st2 == 200 and isinstance(body2.get("choices"), list) and body2["choices"]:
        t2_reply = extract_message_text(body2["choices"][0].get("message") or {})

    timings2 = body2.get("timings") if isinstance(body2, dict) else {}
    cache_n = timings2.get("cache_n") if isinstance(timings2, dict) else None
    garbled = has_garbled_repetition(t2_reply)
    has_code = "falcon-770" in t2_reply.lower()

    ok = st1 == 200 and st2 == 200 and has_code and (not garbled)
    return WorkloadResult(
        id="multiturn_kv_reuse",
        title="Multi-Turn Stateful Conversation (KV Cache Reuse)",
        status="PASS" if ok else "FAIL",
        duration_s=dt_s,
        detail=(
            f"turn1_status={st1} ({t1_reply!r}), turn2_status={st2} cache_n={cache_n} "
            f"turn2_ms={turn2_ms:.1f}ms reply={t2_reply!r}"
        ),
        metrics={
            "turn1_http_status": st1,
            "turn1_reply": t1_reply,
            "turn2_http_status": st2,
            "turn2_reply": t2_reply,
            "turn2_latency_ms": round(turn2_ms, 2),
            "kv_cache_reused_tokens": cache_n,
            "garbled": garbled,
        },
    )


def run_workload_json_schema(base_url: str, request_timeout: float) -> WorkloadResult:
    t0 = time.perf_counter()
    schema = {
        "type": "object",
        "properties": {
            "country": {"type": "string"},
            "capital": {"type": "string"},
        },
        "required": ["country", "capital"],
        "additionalProperties": False,
    }
    payload = {
        "messages": [
            {
                "role": "user",
                "content": (
                    "Output a JSON object for Japan and its capital city Tokyo "
                    "with keys \"country\" and \"capital\"."
                ),
            }
        ],
        "temperature": 0,
        "max_tokens": 96,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "country_capital",
                "strict": True,
                "schema": schema,
            },
        },
    }
    st, body, raw = http_json("POST", f"{base_url}/v1/chat/completions", payload, timeout=request_timeout)
    used_format = "json_schema"

    # Also support fallback check with {"type": "json_object"} if json_schema returned 400
    if st != 200:
        payload["response_format"] = {"type": "json_object"}
        st, body, raw = http_json("POST", f"{base_url}/v1/chat/completions", payload, timeout=request_timeout)
        used_format = "json_object"

    dt_s = time.perf_counter() - t0
    reply_text = ""
    if st == 200 and isinstance(body.get("choices"), list) and body["choices"]:
        reply_text = extract_message_text(body["choices"][0].get("message") or {})

    parsed_obj: Optional[Dict[str, Any]] = None
    parse_error: Optional[str] = None
    try:
        loaded = json.loads(reply_text)
        if isinstance(loaded, dict):
            parsed_obj = loaded
        else:
            parse_error = f"Expected JSON object, got {type(loaded).__name__}"
    except Exception as exc:
        parse_error = f"{type(exc).__name__}: {exc}"

    country_val = str(parsed_obj.get("country", "")).strip() if parsed_obj else ""
    capital_val = str(parsed_obj.get("capital", "")).strip() if parsed_obj else ""
    ok = (
        st == 200
        and parsed_obj is not None
        and country_val.lower() == "japan"
        and capital_val.lower() == "tokyo"
    )

    return WorkloadResult(
        id="json_schema_constrained",
        title="JSON Schema / Grammar Constrained Generation",
        status="PASS" if ok else "FAIL",
        duration_s=dt_s,
        detail=(
            f"status={st} format={used_format} parsed={parsed_obj} "
            f"error={parse_error} raw_reply={reply_text!r}"
        ),
        metrics={
            "http_status": st,
            "response_format": used_format,
            "raw_reply": reply_text,
            "parsed_json": parsed_obj,
            "parse_error": parse_error,
        },
    )


def run_workload_concurrent_parallel(base_url: str, request_timeout: float) -> WorkloadResult:
    barrier = threading.Barrier(2)
    specs = [
        ("germany_capital", "What is the capital of Germany? One word.", "berlin"),
        ("math_12_plus_15", "Compute 12 + 15. Reply with the number.", "27"),
    ]

    def _worker(tag: str, prompt: str, expected_substr: str) -> Dict[str, Any]:
        payload = {
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 48,
            "cache_prompt": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            barrier.wait(timeout=10.0)
        except threading.BrokenBarrierError:
            pass
        w_t0 = time.perf_counter()
        st, body, raw = http_json("POST", f"{base_url}/v1/chat/completions", payload, timeout=request_timeout)
        w_end = time.perf_counter()
        reply = ""
        slot_id = None
        if st == 200 and isinstance(body.get("choices"), list) and body["choices"]:
            reply = extract_message_text(body["choices"][0].get("message") or {})
        if isinstance(body, dict) and "slot_id" in body:
            slot_id = body.get("slot_id")
        matched = expected_substr in reply.lower() and not has_garbled_repetition(reply)
        return {
            "tag": tag,
            "http_status": st,
            "reply": reply,
            "matched": matched,
            "slot_id": slot_id,
            "start_offset_ms": w_t0,
            "end_offset_ms": w_end,
            "latency_ms": round((w_end - w_t0) * 1000.0, 2),
            "raw_error": None if st == 200 else raw[:200],
        }

    t_wall_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_worker, tag, pr, exp) for (tag, pr, exp) in specs]
        results = [f.result() for f in futs]
    t_wall_end = time.perf_counter()
    wall_s = t_wall_end - t_wall_start
    wall_ms = wall_s * 1000.0

    # Normalize timestamps relative to t_wall_start and compute true overlap duration
    for r in results:
        r["start_rel_ms"] = round((r.pop("start_offset_ms") - t_wall_start) * 1000.0, 2)
        r["end_rel_ms"] = round((r.pop("end_offset_ms") - t_wall_start) * 1000.0, 2)

    overlap_start = max(r["start_rel_ms"] for r in results)
    overlap_end = min(r["end_rel_ms"] for r in results)
    overlap_ms = max(0.0, overlap_end - overlap_start)

    server_errors = sum(1 for r in results if r["http_status"] != 200)
    ok = (
        len(results) == 2
        and server_errors == 0
        and all(r["http_status"] == 200 and r["matched"] for r in results)
    )

    return WorkloadResult(
        id="concurrent_parallel_batch",
        title="Concurrent Multi-Client Parallel Batching (-np 2)",
        status="PASS" if ok else "FAIL",
        duration_s=wall_s,
        detail=(
            f"wall={wall_ms:.1f}ms overlap={overlap_ms:.1f}ms server_errors={server_errors} "
            f"r0=({results[0]['http_status']}, {results[0]['latency_ms']:.1f}ms, {results[0]['reply']!r}) "
            f"r1=({results[1]['http_status']}, {results[1]['latency_ms']:.1f}ms, {results[1]['reply']!r})"
        ),
        metrics={
            "parallel_wall_ms": round(wall_ms, 2),
            "sum_individual_ms": round(sum(r["latency_ms"] for r in results), 2),
            "concurrent_overlap_ms": round(overlap_ms, 2),
            "server_errors": server_errors,
            "clients": results,
        },
    )


def parse_perplexity_value(output: str) -> Tuple[Optional[float], List[float]]:
    chunk_ppls: List[float] = []
    # Match "[1]12.3456,[2]11.2345" style progress updates
    for m in re.finditer(r"\[\d+\]\s*([0-9]+(?:\.[0-9]+)?|nan|inf)", output, re.IGNORECASE):
        try:
            chunk_ppls.append(float(m.group(1)))
        except ValueError:
            pass

    # Match "Final estimate: PPL = 11.2345 +/- 0.5678"
    m_final = re.search(
        r"Final\s+estimate:\s*PPL\s*=\s*([+-]?(?:[0-9]+(?:\.[0-9]+)?|nan|inf))",
        output,
        re.IGNORECASE,
    )
    if m_final:
        try:
            return float(m_final.group(1)), chunk_ppls
        except ValueError:
            pass

    if chunk_ppls:
        return chunk_ppls[-1], chunk_ppls
    return None, chunk_ppls


def run_workload_perplexity(
    llamacpp_dir: Path,
    model_path: Path,
    results_dir: Path,
    env: Dict[str, str],
    base_url_for_logprobs: Optional[str] = None,
    timeout: float = 180.0,
) -> WorkloadResult:
    t0 = time.perf_counter()

    # Optional server logprobs sanity probe before server shutdown if base_url provided
    logprobs_probe: Dict[str, Any] = {}
    if base_url_for_logprobs:
        lp_payload = {
            "prompt": "The capital of France is Paris.",
            "max_tokens": 1,
            "temperature": 0,
            "logprobs": 1,
        }
        st_lp, body_lp, _ = http_json("POST", f"{base_url_for_logprobs}/v1/completions", lp_payload, timeout=30.0)
        logprobs_probe["http_status"] = st_lp
        if st_lp == 200 and isinstance(body_lp.get("choices"), list) and body_lp["choices"]:
            lp_obj = body_lp["choices"][0].get("logprobs") or {}
            tok_lps = lp_obj.get("token_logprobs") or []
            finite_lps = [
                float(v) for v in tok_lps if v is not None and math.isfinite(float(v))
            ]
            logprobs_probe["token_logprobs"] = finite_lps

    ppl_exe = llamacpp_dir / "llama-perplexity.exe"
    if not ppl_exe.is_file():
        dt_s = time.perf_counter() - t0
        return WorkloadResult(
            id="perplexity_logits_sanity",
            title="Perplexity & Logits Numerical Sanity (llama-perplexity.exe)",
            status="FAIL",
            duration_s=dt_s,
            detail=f"Missing executable: {ppl_exe}",
            metrics={"logprobs_probe": logprobs_probe},
        )

    corpus_path = results_dir / "ppl_corpus_en.txt"
    corpus_path.write_text(PPL_SAMPLE_TEXT, encoding="utf-8")

    ctx_size = 256
    cmd = [
        str(ppl_exe),
        "-m", str(model_path),
        "-f", str(corpus_path),
        "-c", str(ctx_size),
        "-b", "256",
        "--chunks", "2",
        "-ngl", "99",
        "--no-warmup",
    ]

    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(llamacpp_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        rc = proc.returncode
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        rc = -1
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        combined = out + ("\n" + err if err else "")
        timed_out = True

    dt_s = time.perf_counter() - t0
    ppl_val, chunk_ppls = parse_perplexity_value(combined)
    is_finite = ppl_val is not None and math.isfinite(ppl_val) and (not math.isnan(ppl_val))
    ok = (not timed_out) and rc == 0 and is_finite and (0.5 < float(ppl_val) < 35.0)

    return WorkloadResult(
        id="perplexity_logits_sanity",
        title="Perplexity & Logits Numerical Sanity (llama-perplexity.exe)",
        status="PASS" if ok else "FAIL",
        duration_s=dt_s,
        detail=(
            f"rc={rc} timed_out={timed_out} PPL={ppl_val} (chunks={chunk_ppls}, threshold < 35.0)"
        ),
        metrics={
            "returncode": rc,
            "timed_out": timed_out,
            "perplexity": round(float(ppl_val), 4) if is_finite else ppl_val,
            "chunk_perplexities": [round(float(x), 4) for x in chunk_ppls if math.isfinite(x)],
            "threshold_max_ppl": 35.0,
            "ctx_size": ctx_size,
            "chunks": 2,
            "logprobs_probe": logprobs_probe,
        },
    )


def inspect_server_log(log_path: Path) -> Dict[str, Any]:
    if not log_path.is_file():
        return {"log_exists": False}
    txt = log_path.read_text(encoding="utf-8", errors="replace")
    cuda_devs = re.findall(r"Device\s+\d+:\s*([^\r\n]+)", txt)
    offload_m = re.search(r"offloaded\s+(\d+/\d+)\s+layers\s+to\s+GPU", txt, re.IGNORECASE)
    slots_m = re.search(r"initializing,\s*n_slots\s*=\s*(\d+),\s*n_ctx_slot\s*=\s*(\d+)", txt)
    reused_vals = [int(m.group(1)) for m in re.finditer(r"graphs\s+reused\s*=\s*(\d+)", txt)]
    realloc_vals = [int(m.group(1)) for m in re.finditer(r"graph\s+reallocs\s*=\s*(\d+)", txt)]
    ze_warns = re.findall(r"\[cuda-a770\]\[(?:WARN|ERR)[^\]]*\][^\r\n]+", txt)
    return {
        "log_exists": True,
        "log_bytes": len(txt.encode("utf-8", errors="replace")),
        "n_slots": int(slots_m.group(1)) if slots_m else None,
        "n_ctx_slot": int(slots_m.group(2)) if slots_m else None,
        "max_graphs_reused": max(reused_vals) if reused_vals else 0,
        "max_graph_reallocs": max(realloc_vals) if realloc_vals else 0,
        "cuda_devices_detected": cuda_devs[:4],
        "offloaded_layers": offload_m.group(1) if offload_m else None,
        "cuda_a770_warnings": ze_warns[:10],
        "cuda_a770_warning_count": len(ze_warns),
    }


def resolve_model_path(model_arg: Optional[str]) -> Path:
    if model_arg:
        return Path(model_arg)
    if DEFAULT_MODEL_PATH.is_file():
        return DEFAULT_MODEL_PATH
    if DEFAULT_FALLBACK_MODEL_PATH.is_file():
        return DEFAULT_FALLBACK_MODEL_PATH
    return DEFAULT_MODEL_PATH


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Production llama.cpp HTTP server & CLI verification suite on cuda-a770."
    )
    parser.add_argument(
        "--json",
        default=str(DEFAULT_JSON_OUT),
        help="Path to write JSON report (default: %CUDA_A770_TESTBED%\\results\\llama_prod\\scen_llamacpp_server.json)",
    )
    parser.add_argument(
        "--llamacpp-dir",
        default=str(DEFAULT_LLAMACPP_DIR),
        help="Directory containing llama-server.exe and llama-perplexity.exe",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Path to GGUF model file",
    )
    parser.add_argument(
        "--zero-config",
        action="store_true",
        help="Omit CUDA_A770_COMPUTE_CAP and CUDA_A770_PTX_TARGET_SM completely to test zero-config auto-profile",
    )
    parser.add_argument(
        "--bin-dir",
        default=str(DEFAULT_BIN_DIR),
        help="cuda-a770 DLL directory for PATH / CUDA_A770_BIN_DIR",
    )
    parser.add_argument(
        "--cache-dir",
        default=str(DEFAULT_CACHE_DIR),
        help="PTX binary cache directory",
    )
    parser.add_argument(
        "--startup-timeout",
        type=float,
        default=240.0,
        help="Maximum seconds to wait for llama-server /health 200 OK",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=180.0,
        help="HTTP request timeout in seconds",
    )
    args = parser.parse_args()

    llamacpp_dir = Path(args.llamacpp_dir)
    model_path = resolve_model_path(args.model)
    bin_dir = Path(args.bin_dir)
    cache_dir = Path(args.cache_dir)
    json_out = Path(args.json)
    results_dir = json_out.parent
    results_dir.mkdir(parents=True, exist_ok=True)

    server_exe = llamacpp_dir / "llama-server.exe"
    if not server_exe.is_file():
        print(f"[FAIL] Missing llama-server.exe at {server_exe}", file=sys.stderr)
        return 1
    if not model_path.is_file():
        print(f"[FAIL] Missing GGUF model at {model_path}", file=sys.stderr)
        return 1

    seeded_count = seed_cache_if_empty(cache_dir)
    env = build_llamacpp_env(bin_dir=bin_dir, cache_dir=cache_dir, zero_config=args.zero_config)
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    log_path = results_dir / "llama_server.log"

    server_cmd = [
        str(server_exe),
        "-m", str(model_path),
        "-ngl", "99",
        "-np", "2",
        "-c", "2048",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]

    print("=" * 84)
    print("cuda-a770 Production Suite :: llama.cpp Server & Perplexity Harness")
    print("=" * 84)
    print(f"Server Exe  : {server_exe}")
    print(f"Model       : {model_path}")
    print(f"Zero-Config : {args.zero_config} (CUDA_A770_COMPUTE_CAP={env.get('CUDA_A770_COMPUTE_CAP')!r})")
    print(f"Cache Dir   : {cache_dir} (seeded={seeded_count})")
    print(f"Endpoint    : {base_url} (proxy bypassed via ProxyHandler({{}}))")
    print("-" * 84)

    suite_t0 = time.perf_counter()
    workloads: List[WorkloadResult] = []
    proc: Optional[subprocess.Popen] = None
    log_fh: Optional[Any] = None

    try:
        log_fh = open(log_path, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            server_cmd,
            env=env,
            cwd=str(llamacpp_dir),
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
        )

        # 1. Health & Model Discovery
        w1 = run_workload_health_and_models(base_url, proc, log_path, args.startup_timeout)
        workloads.append(w1)
        print(f"[{w1.status}] 1/6 {w1.id:<26} ({w1.duration_s:6.2f}s) :: {w1.detail}")

        if w1.status == "PASS":
            # 2. OpenAI Streaming SSE
            w2 = run_workload_streaming_sse(base_url, args.request_timeout)
            workloads.append(w2)
            print(f"[{w2.status}] 2/6 {w2.id:<26} ({w2.duration_s:6.2f}s) :: {w2.detail}")

            # 3. Multi-Turn Stateful Conversation (KV Cache Reuse)
            w3 = run_workload_multiturn_kv_reuse(base_url, args.request_timeout)
            workloads.append(w3)
            print(f"[{w3.status}] 3/6 {w3.id:<26} ({w3.duration_s:6.2f}s) :: {w3.detail}")

            # 4. JSON Schema / Grammar Constrained Generation
            w4 = run_workload_json_schema(base_url, args.request_timeout)
            workloads.append(w4)
            print(f"[{w4.status}] 4/6 {w4.id:<26} ({w4.duration_s:6.2f}s) :: {w4.detail}")

            # 5. Concurrent Multi-Client Parallel Batching (-np 2)
            w5 = run_workload_concurrent_parallel(base_url, args.request_timeout)
            workloads.append(w5)
            print(f"[{w5.status}] 5/6 {w5.id:<26} ({w5.duration_s:6.2f}s) :: {w5.detail}")

            # Probe /v1/completions logprobs while server is still alive, then terminate cleanly before llama-perplexity
            lp_url: Optional[str] = base_url
        else:
            for skipped_id, skipped_title in (
                ("streaming_sse_chat", "OpenAI Streaming SSE (/v1/chat/completions)"),
                ("multiturn_kv_reuse", "Multi-Turn Stateful Conversation (KV Cache Reuse)"),
                ("json_schema_constrained", "JSON Schema / Grammar Constrained Generation"),
                ("concurrent_parallel_batch", "Concurrent Multi-Client Parallel Batching (-np 2)"),
            ):
                workloads.append(
                    WorkloadResult(
                        id=skipped_id,
                        title=skipped_title,
                        status="FAIL",
                        duration_s=0.0,
                        detail="Aborted because llama-server failed health check",
                    )
                )
            lp_url = None

        # Optional quick chat logprobs probe before shutting down server so GPU VRAM is free for llama-perplexity
        logprobs_snapshot: Dict[str, Any] = {}
        if lp_url is not None:
            st_lp, body_lp, _ = http_json(
                "POST",
                f"{lp_url}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": "Reply with the single word Paris."}],
                    "max_tokens": 4,
                    "temperature": 0,
                    "logprobs": True,
                    "top_logprobs": 2,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
                timeout=30.0,
            )
            logprobs_snapshot["http_status"] = st_lp
            if st_lp == 200 and isinstance(body_lp.get("choices"), list) and body_lp["choices"]:
                lp_obj = body_lp["choices"][0].get("logprobs") or {}
                lp_items = lp_obj.get("content") or []
                finite_lps = [
                    round(float(it["logprob"]), 5)
                    for it in lp_items
                    if isinstance(it, dict) and it.get("logprob") is not None and math.isfinite(float(it["logprob"]))
                ]
                logprobs_snapshot["token_logprobs"] = finite_lps
                logprobs_snapshot["all_finite"] = len(finite_lps) > 0

        # Shut down llama-server before running standalone llama-perplexity.exe
        terminate_process(proc, log_fh)
        proc = None
        log_fh = None

        # 6. Perplexity / Logits Sanity
        w6 = run_workload_perplexity(
            llamacpp_dir=llamacpp_dir,
            model_path=model_path,
            results_dir=results_dir,
            env=env,
            base_url_for_logprobs=None,
            timeout=args.request_timeout,
        )
        if logprobs_snapshot:
            w6.metrics["server_completions_logprobs"] = logprobs_snapshot
        workloads.append(w6)
        print(f"[{w6.status}] 6/6 {w6.id:<26} ({w6.duration_s:6.2f}s) :: {w6.detail}")

    finally:
        terminate_process(proc, log_fh)

    elapsed_s = time.perf_counter() - suite_t0
    log_diag = inspect_server_log(log_path)
    passed_count = sum(1 for w in workloads if w.status == "PASS")
    total_count = len(workloads)
    overall_status = "PASS" if (passed_count == total_count and total_count == 6) else "FAIL"

    # Extract headline performance metrics
    headline_metrics: Dict[str, Any] = {
        "server_ready_s": next((w.metrics.get("server_ready_s") for w in workloads if w.id == "health_and_models"), None),
        "first_inference_warmup_ms": next(
            (w.metrics.get("first_inference_warmup_ms") for w in workloads if w.id == "health_and_models"),
            None,
        ),
        "ttft_ms": next((w.metrics.get("ttft_ms") for w in workloads if w.id == "streaming_sse_chat"), None),
        "streaming_tok_s": next((w.metrics.get("streaming_tok_s") for w in workloads if w.id == "streaming_sse_chat"), None),
        "server_predicted_tok_s": next(
            (w.metrics.get("server_predicted_tok_s") for w in workloads if w.id == "streaming_sse_chat"),
            None,
        ),
        "kv_cache_reused_tokens": next(
            (w.metrics.get("kv_cache_reused_tokens") for w in workloads if w.id == "multiturn_kv_reuse"),
            None,
        ),
        "parallel_wall_ms": next(
            (w.metrics.get("parallel_wall_ms") for w in workloads if w.id == "concurrent_parallel_batch"),
            None,
        ),
        "concurrent_overlap_ms": next(
            (w.metrics.get("concurrent_overlap_ms") for w in workloads if w.id == "concurrent_parallel_batch"),
            None,
        ),
        "perplexity": next((w.metrics.get("perplexity") for w in workloads if w.id == "perplexity_logits_sanity"), None),
        "max_graphs_reused": log_diag.get("max_graphs_reused"),
    }

    report: Dict[str, Any] = {
        "scenario": "llamacpp_server_production",
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "status": overall_status,
        "passed": passed_count,
        "total": total_count,
        "elapsed_s": round(elapsed_s, 3),
        "zero_config": bool(args.zero_config),
        "compute_cap_env": env.get("CUDA_A770_COMPUTE_CAP"),
        "ptx_target_sm_env": env.get("CUDA_A770_PTX_TARGET_SM"),
        "llamacpp_dir": str(llamacpp_dir),
        "model_path": str(model_path),
        "cache_dir": str(cache_dir),
        "port": port,
        "headline_metrics": headline_metrics,
        "server_log_diagnostics": log_diag,
        "workloads": [w.to_dict() for w in workloads],
    }

    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("-" * 84)
    print(
        f"OVERALL: {overall_status} ({passed_count}/{total_count} workloads) | elapsed={elapsed_s:.2f}s | "
        f"TTFT={headline_metrics['ttft_ms']}ms | stream={headline_metrics['streaming_tok_s']} tok/s | "
        f"parallel={headline_metrics['parallel_wall_ms']}ms | PPL={headline_metrics['perplexity']}"
    )
    print(f"Report : {json_out}")
    print("=" * 84)
    return 0 if overall_status == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
