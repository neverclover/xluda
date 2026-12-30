"""Benchmark llama.cpp across CUDA-via-cuda-a770 vs native Vulkan / SYCL baselines.

Model:
  Reads CUDA_A770_GGUF_MODEL (or --model <path>)
  Fallback: auto-detects inside %CUDA_A770_TESTBED%\\models

Outputs JSON into %CUDA_A770_TESTBED%\\results\\llamacpp_compare_<timestamp>.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(Path(__file__).resolve().parents[2] / ".testbed")))
DOWNLOADS = TESTBED / "downloads"
RESULTS_DIR = TESTBED / "results"
DEFAULT_MODELS = [
    Path(os.environ["CUDA_A770_GGUF_MODEL"]) if os.environ.get("CUDA_A770_GGUF_MODEL") else TESTBED / "models" / "model.gguf",
    TESTBED / "models" / "Qwen3.5-0.8B-Q4_K_M.gguf",
]
DEFAULT_PROMPT = "Explain in two clear sentences how GPU matrix multiplication accelerates neural networks."


def _find_model(override: Optional[str]) -> Optional[Path]:
    if override:
        p = Path(override)
        return p if p.is_file() else None
    for p in DEFAULT_MODELS:
        if p.is_file():
            return p
    return None


def _extract_if_needed(zip_glob: str, dest: Path, allow_extract: bool) -> Optional[Path]:
    if dest.is_dir() and (dest / "llama-bench.exe").is_file():
        return dest
    if not allow_extract:
        return None
    zips = sorted(DOWNLOADS.glob(zip_glob))
    if not zips:
        return None
    dest.mkdir(parents=True, exist_ok=True)
    for zp in zips:
        print(f"Extracting {zp.name} -> {dest}")
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(dest)
    return dest if (dest / "llama-bench.exe").is_file() else None


def _discover_backends(allow_extract: bool) -> Dict[str, Optional[Path]]:
    cuda_dir = _extract_if_needed("llama-*-cuda-*.zip", DOWNLOADS / "llamacpp-cuda", allow_extract)
    if cuda_dir and allow_extract:
        # Also extract cudart sidecar if needed
        for zp in sorted(DOWNLOADS.glob("cudart-llama-*-cuda-*.zip")):
            if not (cuda_dir / "cudart64_12.dll").is_file():
                with zipfile.ZipFile(zp, "r") as zf:
                    zf.extractall(cuda_dir)

    vulkan_dir = DOWNLOADS / "llamacpp-vulkan"
    if not (vulkan_dir / "llama-bench.exe").is_file():
        vulkan_dir = _extract_if_needed("llama-*-vulkan-*.zip", vulkan_dir, allow_extract)

    sycl_dir = _extract_if_needed("llama-*-sycl-*.zip", DOWNLOADS / "llamacpp-sycl", allow_extract)
    return {
        "cuda_a770": cuda_dir if (cuda_dir and (cuda_dir / "llama-bench.exe").is_file()) else None,
        "vulkan": vulkan_dir if (vulkan_dir and (vulkan_dir / "llama-bench.exe").is_file()) else None,
        "sycl": sycl_dir if (sycl_dir and (sycl_dir / "llama-bench.exe").is_file()) else None,
    }


def _parse_bench_output(text: str) -> Dict[str, Optional[float]]:
    pp_tps: Optional[float] = None
    tg_tps: Optional[float] = None
    # Markdown table lines from llama-bench: | ... | pp512 | 1234.56 ± 12.34 |
    for line in text.splitlines():
        if "|" not in line:
            continue
        m_pp = re.search(r"\bpp\d+\s*\|\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_pp:
            pp_tps = float(m_pp.group(1))
        m_tg = re.search(r"\btg\d+\s*\|\s*([0-9]+(?:\.[0-9]+)?)", line)
        if m_tg:
            tg_tps = float(m_tg.group(1))
    return {"pp_tok_s": pp_tps, "tg_tok_s": tg_tps}


def _run_cmd(cmd: List[str], env: dict, timeout: int) -> Dict:
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return {"returncode": proc.returncode, "output": proc.stdout, "timed_out": False}
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return {"returncode": -1, "output": out, "timed_out": True}
    except Exception as exc:
        return {"returncode": -2, "output": str(exc), "timed_out": False}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None)
    parser.add_argument("--launcher", default=None, help="Path to cuda-a770-run.exe")
    parser.add_argument("--a770-bin-dir", default=None, help="Path to cuda-a770 DLL directory")
    parser.add_argument("--pp", type=int, default=512)
    parser.add_argument("--tg", type=int, default=128)
    parser.add_argument("--ngl", type=int, default=99)
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--extract-zips", action="store_true")
    parser.add_argument("--skip-cli", action="store_true")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    model = _find_model(args.model)
    if not model:
        print("[FAIL] Qwen3.5-0.8B-Q4_K_M.gguf not found in default paths.")
        return 1

    backends = _discover_backends(args.extract_zips)
    print(f"Model: {model}")
    print("Backends:", {k: str(v) if v else None for k, v in backends.items()})

    launcher = Path(args.launcher) if args.launcher else None
    if launcher is None:
        for cand in (
            TESTBED / "build" / "bin" / "cuda-a770-run.exe",
            Path(__file__).resolve().parents[2] / "build" / "Release" / "cuda-a770-run.exe",
        ):
            if cand.is_file():
                launcher = cand
                break

    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    summary: Dict = {
        "timestamp": ts,
        "model": str(model),
        "params": {"pp": args.pp, "tg": args.tg, "ngl": args.ngl, "reps": args.reps},
        "launcher": str(launcher) if launcher else None,
        "results": {},
    }

    for name, bdir in backends.items():
        if bdir is None:
            summary["results"][name] = {"status": "skipped", "reason": "binary directory not available (use --extract-zips)"}
            print(f"[SKIP] {name}: not available")
            continue

        bench_exe = str(bdir / "llama-bench.exe")
        cli_exe = str(bdir / "llama-cli.exe")
        env = os.environ.copy()
        prefix_cmd: List[str] = []

        if name == "cuda_a770":
            if launcher and launcher.is_file():
                prefix_cmd = [str(launcher)]
            elif args.a770_bin_dir:
                env["PATH"] = args.a770_bin_dir + os.pathsep + env.get("PATH", "")

        bench_cmd = prefix_cmd + [
            bench_exe,
            "-m", str(model),
            "-p", str(args.pp),
            "-n", str(args.tg),
            "-ngl", str(args.ngl),
            "-r", str(args.reps),
        ]
        print(f"\n--- Running llama-bench [{name}] ---")
        print("CMD:", " ".join(bench_cmd))
        bres = _run_cmd(bench_cmd, env, args.timeout)
        metrics = _parse_bench_output(bres["output"])
        entry: Dict = {
            "status": "ok" if bres["returncode"] == 0 else "error",
            "returncode": bres["returncode"],
            "timed_out": bres["timed_out"],
            "pp_tok_s": metrics["pp_tok_s"],
            "tg_tok_s": metrics["tg_tok_s"],
            "bench_output_tail": "\n".join(bres["output"].splitlines()[-20:]),
        }
        print(f"  [{name}] rc={bres['returncode']} pp={metrics['pp_tok_s']} tok/s | tg={metrics['tg_tok_s']} tok/s")

        if not args.skip_cli and os.path.isfile(cli_exe):
            cli_cmd = prefix_cmd + [
                cli_exe,
                "-m", str(model),
                "-ngl", str(args.ngl),
                "-n", "64",
                "--no-conversation",
                "-p", DEFAULT_PROMPT,
            ]
            cres = _run_cmd(cli_cmd, env, args.timeout)
            entry["cli_returncode"] = cres["returncode"]
            entry["cli_sample"] = cres["output"][-600:].strip()

        summary["results"][name] = entry

    out_file = RESULTS_DIR / f"llamacpp_compare_{ts}.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved results JSON -> {out_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
