"""Master Orchestrator for the 7 Real-World Production Readiness Scenarios (100.0 pt rubric).

Usage:
  cuda-a770-test --production
  cuda-a770-python -X utf8 tests/production_suite/run_production_suite.py
  cuda-a770-python -X utf8 tests/production_suite/run_production_suite.py --only llamacpp_server,concurrency_soak
  cuda-a770-python -X utf8 tests/production_suite/run_production_suite.py --skip-heavy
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
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from compat_suite.paths import DEFAULT_TESTBED, DEFAULT_BIN_DIR, DEFAULT_BUILD_ROOT, DEFAULT_OBJ_DIR

PROD_DIR = Path(__file__).resolve().parent
DEFAULT_STAGE_DIR = DEFAULT_BUILD_ROOT / "prod_apps"
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "production_scorecard.json"
DEFAULT_MD_OUT = DEFAULT_RESULTS_DIR / "production_scorecard.md"
DEFAULT_CLI_DIR = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "cuda-a770" / "cli"
)
AppPaths = Tuple[Optional[str], Optional[str], Optional[str]]


@dataclass(frozen=True)
class ScenarioSpec:
    id: str
    title: str
    script_name: str
    max_points: float
    json_rel: str
    heavy: bool
    timeout_s: float
    extra_args_kind: str  # "llama", "blender", "none", "native", "conc"


SCENARIOS: Tuple[ScenarioSpec, ...] = (
    ScenarioSpec(
        id="llamacpp_server",
        title="llama.cpp OpenAI HTTP Server & Perplexity (Zero-Config)",
        script_name="scen_llamacpp_server.py",
        max_points=15.0,
        json_rel=r"llama_prod\scen_llamacpp_server.json",
        heavy=False,
        timeout_s=600.0,
        extra_args_kind="llama",
    ),
    ScenarioSpec(
        id="blender_studio",
        title="Blender 5.1 Cycles Textured Multi-Material Studio (Zero-Config)",
        script_name="scen_blender_studio.py",
        max_points=15.0,
        json_rel=r"blender_prod\scen_blender_studio.json",
        heavy=False,
        timeout_s=600.0,
        extra_args_kind="blender",
    ),
    ScenarioSpec(
        id="comfy_aigc",
        title="ComfyUI / AIGC Multi-GB Safetensors + LoRA + INT8 Triton + 512px VAE",
        script_name="scen_comfy_aigc.py",
        max_points=15.0,
        json_rel=r"comfy_prod\scen_comfy_aigc.json",
        heavy=True,
        timeout_s=900.0,
        extra_args_kind="none",
    ),
    ScenarioSpec(
        id="llm_qlora",
        title="4-bit NF4 QLoRA Fine-Tuning, Reload & Merge (peft + bitsandbytes)",
        script_name="scen_llm_qlora.py",
        max_points=15.0,
        json_rel=r"qlora_prod\scen_llm_qlora.json",
        heavy=True,
        timeout_s=600.0,
        extra_args_kind="none",
    ),
    ScenarioSpec(
        id="cv_audio",
        title="CV (FasterRCNN/Kornia 1080p), Complex64 Audio DSP & Whisper/CLIP",
        script_name="scen_cv_audio.py",
        max_points=15.0,
        json_rel=r"cv_audio_prod\scen_cv_audio.json",
        heavy=True,
        timeout_s=600.0,
        extra_args_kind="none",
    ),
    ScenarioSpec(
        id="native_cuda_apps",
        title="5 Native C++ CUDA Production Compute Applications",
        script_name="scen_native_cuda_apps.py",
        max_points=15.0,
        json_rel=r"native_apps_prod\scen_native_cuda_apps.json",
        heavy=False,
        timeout_s=600.0,
        extra_args_kind="native",
    ),
    ScenarioSpec(
        id="concurrency_soak",
        title="3-Process Live GPU Concurrency & 500-Cycle Zero-Leak Soak",
        script_name="scen_concurrency_soak.py",
        max_points=10.0,
        json_rel=r"concurrency_prod\scen_concurrency_soak.json",
        heavy=False,
        timeout_s=600.0,
        extra_args_kind="conc",
    ),
)

SCENARIO_MAP: Dict[str, ScenarioSpec] = {s.id: s for s in SCENARIOS}


@dataclass
class ScenarioResult:
    id: str
    title: str
    max_points: float
    points: float
    applicable_max: float
    status: str  # PASS, PARTIAL, FAIL, NA
    passed_checks: int
    total_checks: int
    duration_s: float
    exit_code: Optional[int]
    json_path: str
    detail: str
    headline_metrics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["points"] = round(float(d["points"]), 2)
        d["max_points"] = round(float(d["max_points"]), 2)
        d["applicable_max"] = round(float(d["applicable_max"]), 2)
        d["duration_s"] = round(float(d["duration_s"]), 3)
        return d


def _build_scenario_cmd(
    spec: ScenarioSpec,
    json_path: Path,
    bin_dir: Path,
    stage_dir: Path,
    timeout_scale: float = 1.0,
) -> List[str]:
    script_path = PROD_DIR / spec.script_name
    py_prefix = [sys.executable, "-X", "utf8", str(script_path)]
    if spec.extra_args_kind == "llama":
        return py_prefix + ["--zero-config", "--bin-dir", str(bin_dir), "--json", str(json_path)]
    if spec.extra_args_kind == "blender":
        inner_timeout = str(int(max(420.0, 420.0 * timeout_scale)))
        return py_prefix + ["--bin-dir", str(bin_dir), "--timeout", inner_timeout, "--json", str(json_path)]
    if spec.extra_args_kind == "native":
        return py_prefix + [
            "--bin-dir", str(bin_dir),
            "--stage-dir", str(stage_dir),
            "--json", str(json_path),
        ]
    if spec.extra_args_kind == "conc":
        return py_prefix + ["--bin-dir", str(bin_dir), "--json", str(json_path)]
    return py_prefix + ["--json", str(json_path)]


def _extract_subchecks_and_metrics(
    spec: ScenarioSpec, data: Dict[str, Any]
) -> Tuple[int, int, Dict[str, Any], str]:
    """Return (passed_checks, total_checks, headline_metrics, summary_detail)."""
    headline = data.get("headline_metrics")
    if not isinstance(headline, dict):
        headline = {}

    # 1. `workloads` schema (llamacpp_server, comfy_aigc, cv_audio, native_cuda_apps, concurrency_soak)
    if isinstance(data.get("workloads"), list) and len(data["workloads"]) > 0:
        wlist = data["workloads"]
        total = len(wlist)
        passed = sum(1 for w in wlist if isinstance(w, dict) and w.get("status") == "PASS")
        failed_ids = [
            str(w.get("id", "?"))
            for w in wlist
            if isinstance(w, dict) and w.get("status") != "PASS"
        ]
        detail = f"{passed}/{total} workloads PASS"
        if failed_ids:
            detail += f" (failed: {', '.join(failed_ids)})"
        return passed, total, headline, detail

    # 2. `checks` dict schema (blender_studio)
    if isinstance(data.get("checks"), dict) and len(data["checks"]) > 0:
        checks = data["checks"]
        total = len(checks)
        passed = sum(1 for v in checks.values() if bool(v))
        failed_ids = [str(k) for k, v in checks.items() if not bool(v)]
        metrics = dict(data.get("metrics") or {})
        b_info = data.get("blender") or {}
        if b_info.get("gpu_render_seconds") is not None:
            metrics["gpu_render_s"] = b_info.get("gpu_render_seconds")
        if b_info.get("cpu_render_seconds") is not None:
            metrics["cpu_render_s"] = b_info.get("cpu_render_seconds")
        if b_info.get("cuTexObjectCreate_calls") is not None:
            metrics["cuTexObjectCreate_calls"] = b_info.get("cuTexObjectCreate_calls")
        detail = f"{passed}/{total} checks PASS"
        if failed_ids:
            detail += f" (failed: {', '.join(failed_ids)})"
        return passed, total, metrics, detail

    # 3. QLoRA single-report schema
    if spec.id == "llm_qlora":
        vram = data.get("vram") or {}
        tr = data.get("training") or {}
        rg = data.get("reload_and_generate") or {}
        mg = data.get("merge_and_unload") or {}
        sub = {
            "vram_nf4_ratio": (
                vram.get("nf4_to_fp16_ratio") is not None
                and float(vram["nf4_to_fp16_ratio"]) < float(vram.get("ratio_threshold", 0.45))
            ),
            "loss_convergence": (
                tr.get("loss_ratio") is not None and float(tr["loss_ratio"]) < 0.40
            ),
            "reload_and_generate": (
                rg.get("mean_token_accuracy") is not None
                and float(rg["mean_token_accuracy"]) >= 0.80
            ),
            "merge_and_unload": (
                mg.get("sample0_token_accuracy") is not None
                and float(mg["sample0_token_accuracy"]) >= 0.80
            ),
        }
        total = len(sub)
        passed = sum(1 for v in sub.values() if v)
        failed_ids = [k for k, v in sub.items() if not v]
        metrics = {
            "fp16_mib": vram.get("fp16_mib"),
            "nf4_4bit_mib": vram.get("nf4_4bit_mib"),
            "nf4_to_fp16_ratio": vram.get("nf4_to_fp16_ratio"),
            "loss_initial": tr.get("loss_initial"),
            "loss_final": tr.get("loss_final"),
            "loss_ratio": tr.get("loss_ratio"),
            "throughput_tok_per_s": tr.get("throughput_tok_per_s"),
            "mean_token_accuracy": rg.get("mean_token_accuracy"),
            "exact_matches": rg.get("exact_matches"),
            "num_prompts": rg.get("num_prompts"),
            "merge_sample0_acc": mg.get("sample0_token_accuracy"),
        }
        detail = f"{passed}/{total} QLoRA stages PASS"
        if failed_ids:
            detail += f" (failed: {', '.join(failed_ids)})"
        return passed, total, metrics, detail

    # Fallback binary pass/fail
    ok = data.get("status") == "PASS"
    return (1 if ok else 0), 1, headline, f"status={data.get('status')}"


def _run_scenario(
    spec: ScenarioSpec,
    bin_dir: Path,
    stage_dir: Path,
    results_dir: Path,
    timeout_scale: float,
    apps: Optional[AppPaths] = None,
) -> ScenarioResult:
    json_path = results_dir / spec.json_rel
    json_path.parent.mkdir(parents=True, exist_ok=True)
    # Remove stale report before launching so crashes never read old data
    if json_path.exists():
        try:
            json_path.unlink()
        except OSError:
            pass

    cmd = _build_scenario_cmd(spec, json_path, bin_dir, stage_dir, timeout_scale)
    env = os.environ.copy()
    env["CUDA_A770_TESTBED"] = str(DEFAULT_TESTBED)
    env["CUDA_A770_BIN_DIR"] = str(bin_dir)
    env["CUDA_A770_AUTO_ENABLE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"

    model, llama, blender = apps if apps else (None, None, None)
    if spec.extra_args_kind == "native" and DEFAULT_OBJ_DIR.is_dir():
        cmd += ["--lib-dir", str(DEFAULT_OBJ_DIR)]
    if spec.extra_args_kind in ("llama", "conc"):
        if model:
            m = str(Path(model).resolve())
            cmd += ["--model", m]
            env["CUDA_A770_GGUF_MODEL"] = m
        if llama:
            cmd += ["--llamacpp-dir", str(Path(llama).resolve())]
    if blender and spec.extra_args_kind == "blender":
        cmd += ["--blender-exe", str(Path(blender).resolve())]

    t0 = time.perf_counter()
    timeout_s = max(30.0, spec.timeout_s * timeout_scale)
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        duration_s = time.perf_counter() - t0
        rc: Optional[int] = int(proc.returncode)
        stdout_tail = "\n".join((proc.stdout or "").splitlines()[-12:])
        stderr_tail = "\n".join((proc.stderr or "").splitlines()[-8:])
    except subprocess.TimeoutExpired:
        return ScenarioResult(
            id=spec.id,
            title=spec.title,
            max_points=spec.max_points,
            points=0.0,
            applicable_max=spec.max_points,
            status="FAIL",
            passed_checks=0,
            total_checks=1,
            duration_s=time.perf_counter() - t0,
            exit_code=None,
            json_path=str(json_path),
            detail=f"TIMEOUT after {timeout_s:.0f}s",
        )

    if not json_path.is_file():
        err_hint = (stderr_tail or stdout_tail).strip().replace("\n", " | ")[-220:]
        return ScenarioResult(
            id=spec.id,
            title=spec.title,
            max_points=spec.max_points,
            points=0.0,
            applicable_max=spec.max_points,
            status="FAIL",
            passed_checks=0,
            total_checks=1,
            duration_s=duration_s,
            exit_code=rc,
            json_path=str(json_path),
            detail=f"Missing JSON report (rc={rc}): {err_hint}",
        )

    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return ScenarioResult(
            id=spec.id,
            title=spec.title,
            max_points=spec.max_points,
            points=0.0,
            applicable_max=spec.max_points,
            status="FAIL",
            passed_checks=0,
            total_checks=1,
            duration_s=duration_s,
            exit_code=rc,
            json_path=str(json_path),
            detail=f"Invalid JSON report (rc={rc}): {exc}",
        )

    passed, total, metrics, detail = _extract_subchecks_and_metrics(spec, data)
    ratio = (passed / total) if total > 0 else 0.0
    pts = spec.max_points * ratio
    if passed == total and total > 0 and rc == 0:
        status = "PASS"
    elif passed > 0:
        status = "PARTIAL"
        if rc != 0:
            detail += f" (rc={rc})"
    else:
        status = "FAIL"
        if rc != 0:
            detail += f" (rc={rc})"

    # Note: if JSON says all passed but rc != 0, cap slightly? Better: report exact status honestly
    if passed == total and total > 0 and rc != 0:
        pts = 0.0
        status = "FAIL"
        detail += f" [nonzero exit rc={rc}]"

    return ScenarioResult(
        id=spec.id,
        title=spec.title,
        max_points=spec.max_points,
        points=pts,
        applicable_max=spec.max_points,
        status=status,
        passed_checks=passed,
        total_checks=total,
        duration_s=duration_s,
        exit_code=rc,
        json_path=str(json_path),
        detail=detail,
        headline_metrics=metrics,
    )


def _format_headline_brief(s: ScenarioResult) -> str:
    m = s.headline_metrics or {}
    if not m:
        return s.detail
    parts: List[str] = []
    if s.id == "llamacpp_server":
        if m.get("ttft_ms") is not None:
            parts.append(f"TTFT={m['ttft_ms']}ms")
        if m.get("streaming_tok_s") is not None:
            parts.append(f"stream={m['streaming_tok_s']} tok/s")
        if m.get("perplexity") is not None:
            parts.append(f"PPL={m['perplexity']}")
    elif s.id == "blender_studio":
        if m.get("mae_255") is not None:
            parts.append(f"MAE={m['mae_255']}/255")
        if m.get("psnr_db") is not None:
            parts.append(f"PSNR={m['psnr_db']}dB")
        if m.get("gpu_render_s") is not None:
            parts.append(f"GPU={m['gpu_render_s']}s")
    elif s.id == "comfy_aigc":
        if m.get("lora_gpu_kernel_fusion_gb_s") is not None:
            parts.append(f"LoRA={m['lora_gpu_kernel_fusion_gb_s']} GB/s")
        if m.get("vae_512_psnr_db") is not None:
            parts.append(f"VAE={m['vae_512_psnr_db']}dB")
        if m.get("peak_vram_gib") is not None:
            parts.append(f"peak={m['peak_vram_gib']} GiB")
    elif s.id == "llm_qlora":
        if m.get("nf4_to_fp16_ratio") is not None:
            parts.append(f"VRAM={m['nf4_to_fp16_ratio']}x")
        if m.get("loss_initial") is not None and m.get("loss_final") is not None:
            parts.append(f"loss={m['loss_initial']}->{m['loss_final']}")
        if m.get("mean_token_accuracy") is not None:
            parts.append(f"acc={m['mean_token_accuracy']*100:.1f}%")
    elif s.id == "cv_audio":
        if m.get("fasterrcnn_eval_fps") is not None:
            parts.append(f"FRCNN={m['fasterrcnn_eval_fps']}FPS")
        if m.get("kornia_1080p_fps") is not None:
            parts.append(f"Kornia={m['kornia_1080p_fps']}FPS")
        if m.get("audio_istft_snr_db") is not None:
            parts.append(f"SNR={m['audio_istft_snr_db']}dB")
        if m.get("whisper_greedy_tok_s") is not None:
            parts.append(f"Whisper={m['whisper_greedy_tok_s']}tok/s")
    elif s.id == "native_cuda_apps":
        if m.get("fft2d_psnr_db") is not None:
            parts.append(f"FFT={m['fft2d_psnr_db']}dB")
        if m.get("montecarlo_million_paths_per_sec") is not None:
            parts.append(f"MC={m['montecarlo_million_paths_per_sec']}Mp/s")
        if m.get("mha_graph_ms") is not None:
            parts.append(f"MHA={m['mha_graph_ms']}ms")
        if m.get("convnet_images_per_sec") is not None:
            parts.append(f"CNN={m['convnet_images_per_sec']}img/s")
        if m.get("nbody_ginteractions_per_s") is not None:
            parts.append(f"NBody={m['nbody_ginteractions_per_s']}GI/s")
    elif s.id == "concurrency_soak":
        if m.get("overlap_s") is not None:
            parts.append(f"overlap={m['overlap_s']}s")
        if m.get("layer_a_rt_delta_mib") is not None:
            parts.append(f"dA={m['layer_a_rt_delta_mib']}MiB")
        if m.get("layer_b_alloc_drift_bytes") is not None:
            parts.append(f"dB={m['layer_b_alloc_drift_bytes']}B")
    return ", ".join(parts) if parts else s.detail


def _write_markdown(card: Dict[str, Any], md_path: Path) -> None:
    lines: List[str] = [
        "# cuda-a770 Production Readiness Scorecard",
        "",
        f"- **Timestamp**: `{card['timestamp']}`",
        f"- **Mode**: `{card['mode']}`",
        f"- **Bin Dir**: `{card['bin_dir']}`",
        f"- **Stage Dir**: `{card['stage_dir']}`",
        f"- **Elapsed**: `{card['elapsed_s']:.2f}s`",
        (
            f"- **Production Readiness Score**: "
            f"**`{card['prod_score']:.2f} / {card['prod_applicable_max']:.2f}`** "
            f"(rubric max `{card['prod_rubric_max']:.2f}`)"
        ),
        "",
        "| # | Scenario | Status | Checks | Score | Time (s) | Headline Metrics |",
        "|---:|---|---|---:|---:|---:|---|",
    ]
    for idx, s in enumerate(card["scenarios"], start=1):
        sr = ScenarioResult(**s)
        chk = f"{sr.passed_checks}/{sr.total_checks}" if sr.status != "NA" else "N/A"
        sc = f"{sr.points:.2f}/{sr.applicable_max:.2f}" if sr.status != "NA" else "N/A"
        lines.append(
            f"| {idx} | `{sr.id}` | **{sr.status}** | {chk} | {sc} | {sr.duration_s:.1f} | "
            f"{_format_headline_brief(sr)} |"
        )
    lines.append("")
    lines.append("## Detailed Results")
    lines.append("")
    for s in card["scenarios"]:
        lines.append(f"### `{s['id']}` — {s['title']}")
        lines.append(
            f"- Status: **{s['status']}** | Score: `{s['points']:.2f} / {s['applicable_max']:.2f}` | "
            f"Checks: `{s['passed_checks']}/{s['total_checks']}` | Time: `{s['duration_s']:.2f}s` | "
            f"RC: `{s['exit_code']}`"
        )
        lines.append(f"- Detail: {s['detail']}")
        lines.append(f"- Report: `{s['json_path']}`")
        if s.get("headline_metrics"):
            lines.append(f"- Metrics: `{json.dumps(s['headline_metrics'], ensure_ascii=False)}`")
        lines.append("")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def _print_summary_table(card: Dict[str, Any]) -> None:
    print("\n" + "=" * 100)
    print(f"PRODUCTION READINESS SCORECARD  (mode={card['mode']}, elapsed={card['elapsed_s']:.2f}s)")
    print("-" * 100)
    print(f"{'Scenario':<20} {'Status':<8} {'Checks':<8} {'Score':<14} {'Time':>7}  {'Headline Metrics'}")
    print("-" * 100)
    for s in card["scenarios"]:
        sr = ScenarioResult(**s)
        chk = f"{sr.passed_checks}/{sr.total_checks}" if sr.status != "NA" else "N/A"
        sc = f"{sr.points:.2f}/{sr.applicable_max:.2f}" if sr.status != "NA" else "N/A"
        print(
            f"{sr.id:<20} {sr.status:<8} {chk:<8} {sc:<14} {sr.duration_s:>6.1f}s  "
            f"{_format_headline_brief(sr)}"
        )
    print("-" * 100)
    print(
        f"TOTAL PRODUCTION READINESS SCORE: "
        f"{card['prod_score']:.2f} / {card['prod_applicable_max']:.2f} "
        f"(rubric max {card['prod_rubric_max']:.2f})"
    )
    print("=" * 100)


def main(argv: Optional[List[str]] = None, *, apps: Optional[AppPaths] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Orchestrate all 7 cuda-a770 real-world production scenarios (100.0 pt rubric)."
    )
    parser.add_argument("--json", dest="json_out", default=str(DEFAULT_JSON_OUT), help="Output JSON scorecard path")
    parser.add_argument("--md", dest="md_out", default=str(DEFAULT_MD_OUT), help="Output Markdown scorecard path")
    parser.add_argument("--only", default=None, help=f"Comma-separated scenario IDs: {','.join(SCENARIO_MAP)}")
    parser.add_argument("--skip-heavy", action="store_true", help="Skip multi-GB heavy scenarios (comfy_aigc, llm_qlora, cv_audio)")
    parser.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR), help="cuda-a770 DLL directory")
    parser.add_argument("--stage-dir", default=str(DEFAULT_STAGE_DIR), help="Native C++ app exe directory")
    parser.add_argument("--timeout-scale", type=float, default=1.0, help="Multiplier for scenario timeouts")
    args = parser.parse_args(argv)

    bin_dir = Path(args.bin_dir).resolve()
    stage_dir = Path(args.stage_dir).resolve()
    json_out = Path(args.json_out).resolve()
    md_out = Path(args.md_out).resolve()
    results_dir = json_out.parent if json_out.name == "production_scorecard.json" else DEFAULT_RESULTS_DIR

    if args.only:
        selected = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = [x for x in selected if x not in SCENARIO_MAP]
        if unknown:
            raise SystemExit(f"Unknown --only scenarios: {unknown}. Valid: {', '.join(SCENARIO_MAP)}")
        mode = "only"
    else:
        selected = [s.id for s in SCENARIOS]
        mode = "skip-heavy" if args.skip_heavy else "full"

    print(f"[prod-suite] mode={mode} scenarios={len(selected)} bin_dir={bin_dir} stage_dir={stage_dir}")
    t0 = time.perf_counter()
    results: List[ScenarioResult] = []

    for idx, spec in enumerate(SCENARIOS, start=1):
        if spec.id not in selected:
            continue
        if args.skip_heavy and spec.heavy and not args.only:
            sr = ScenarioResult(
                id=spec.id,
                title=spec.title,
                max_points=spec.max_points,
                points=0.0,
                applicable_max=0.0,
                status="NA",
                passed_checks=0,
                total_checks=0,
                duration_s=0.0,
                exit_code=None,
                json_path=str(results_dir / spec.json_rel),
                detail="Skipped via --skip-heavy",
            )
            results.append(sr)
            print(f"[prod-suite] {idx}/7 {spec.id:<18} -> NA (skipped via --skip-heavy)", flush=True)
            continue

        print(f"[prod-suite] {idx}/7 Running {spec.id} ({spec.max_points:.0f} pts) ...", flush=True)
        sr = _run_scenario(
            spec=spec,
            bin_dir=bin_dir,
            stage_dir=stage_dir,
            results_dir=results_dir,
            timeout_scale=max(0.1, float(args.timeout_scale)),
            apps=apps,
        )
        results.append(sr)
        print(
            f"  -> {sr.status} {sr.points:.2f}/{sr.applicable_max:.2f} "
            f"({sr.passed_checks}/{sr.total_checks} checks, {sr.duration_s:.1f}s) :: {sr.detail}",
            flush=True,
        )

    elapsed_s = time.perf_counter() - t0
    prod_score = sum(r.points for r in results if r.status != "NA")
    prod_applicable_max = sum(r.applicable_max for r in results if r.status != "NA")
    prod_rubric_max = sum(s.max_points for s in SCENARIOS)

    card: Dict[str, Any] = {
        "suite": "cuda-a770-production",
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "bin_dir": str(bin_dir),
        "stage_dir": str(stage_dir),
        "elapsed_s": round(elapsed_s, 3),
        "prod_score": round(prod_score, 2),
        "prod_applicable_max": round(prod_applicable_max, 2),
        "prod_rubric_max": round(prod_rubric_max, 2),
        "scenarios": [r.to_dict() for r in results],
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _write_markdown(card, md_out)
    _print_summary_table(card)
    print(f"[prod-suite] JSON scorecard : {json_out}")
    print(f"[prod-suite] MD   scorecard : {md_out}")

    full_pass = prod_applicable_max > 0 and abs(prod_score - prod_applicable_max) < 1e-6
    return 0 if full_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
