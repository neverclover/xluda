"""Entry point for the cuda-a770 High-Frequency AI Ops Test Suite (100-pt honest rubric).

Tracks:
  1. sage_sparge_attn     (20 pts): SageAttention (Triton-XPU INT8 XMX) + SpargeAttn
  2. flash_infer_xformers (20 pts): FlashAttn-2/3 KV-cache/RoPE + FlashInfer + xFormers
  3. fp8_quant_kernels    (15 pts): GPU-resident torch._scaled_mm FP8 + TE + AWQ/GPTQ/Nunchaku
  4. ssm_fla              (15 pts): causal_conv1d + Mamba-1/2 SSD + FLA (GLA / GatedDeltaNet)
  5. liger_apex           (15 pts): Liger-Kernel (incl. fused Linear CE VRAM) + Apex
  6. vision3d_ops         (15 pts): nvdiffrast + gsplat + MSDeformAttn + torch_scatter

Usage:
  cuda-a770-test --ai-ops
  python -X utf8 tests/ai_ops_suite/run_ai_ops_suite.py --only sage_sparge_attn,fp8_quant_kernels
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tests"))

from compat_suite.paths import DEFAULT_TESTBED

SUITE_DIR = Path(__file__).resolve().parent
DEFAULT_RESULTS_DIR = DEFAULT_TESTBED / "results"
DEFAULT_AI_OPS_DIR = DEFAULT_RESULTS_DIR / "ai_ops"
DEFAULT_JSON_OUT = DEFAULT_RESULTS_DIR / "ai_ops_scorecard.json"
DEFAULT_MD_OUT = DEFAULT_RESULTS_DIR / "ai_ops_scorecard.md"

TRACKS: List[Tuple[str, str, str, float, float]] = [
    ("sage_sparge_attn", "SageAttention (Triton INT8 XMX) & SpargeAttn", "test_sage_sparge_attn.py", 20.0, 420.0),
    ("flash_infer_xformers", "FlashAttn-2/3 KV-Cache, FlashInfer & xFormers", "test_flash_infer_xformers.py", 20.0, 240.0),
    ("fp8_quant_kernels", "FP8 torch._scaled_mm, TE & AWQ/GPTQ/Nunchaku", "test_fp8_quant_kernels.py", 15.0, 240.0),
    ("ssm_fla", "causal_conv1d, Mamba-1/2 SSD & FLA", "test_ssm_fla.py", 15.0, 240.0),
    ("liger_apex", "Liger-Kernel (Fused Linear CE VRAM) & Apex", "test_liger_apex.py", 15.0, 240.0),
    ("vision3d_ops", "nvdiffrast, gsplat, MSDeformAttn & torch_scatter", "test_vision3d_ops.py", 15.0, 240.0),
]

TRACK_MAP = {t[0]: t for t in TRACKS}


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _run_track(
    track_id: str,
    title: str,
    script_name: str,
    max_pts: float,
    base_timeout_s: float,
    timeout_scale: float,
) -> Dict[str, Any]:
    DEFAULT_AI_OPS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = DEFAULT_AI_OPS_DIR / f"{track_id}.json"
    if out_json.exists():
        try:
            out_json.unlink()
        except OSError:
            pass

    script = SUITE_DIR / script_name
    env = os.environ.copy()
    env["CUDA_A770_TESTBED"] = str(DEFAULT_TESTBED)
    py_path = str(REPO_ROOT / "python")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{py_path}{os.pathsep}{existing_pp}" if existing_pp else py_path
    env["CUDA_A770_AUTO_ENABLE"] = "1"
    env["PYTHONUTF8"] = "1"
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"

    timeout_s = max(60.0, base_timeout_s * timeout_scale)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "utf8", str(script), "--json", str(out_json)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
        )
        rc = proc.returncode
        tail = " | ".join(((proc.stdout or "") + "\n" + (proc.stderr or "")).strip().splitlines()[-4:])[:220]
    except subprocess.TimeoutExpired:
        return {
            "id": track_id,
            "title": title,
            "status": "FAIL",
            "score": 0.0,
            "max_score": max_pts,
            "passed": 0,
            "total": 1,
            "duration_s": round(time.perf_counter() - t0, 3),
            "checks": [{"name": "timeout", "status": "FAIL", "detail": f"TIMEOUT after {timeout_s:.1f}s"}],
            "metrics": {},
        }

    dt = time.perf_counter() - t0
    data = _read_json(out_json)
    if not data:
        return {
            "id": track_id,
            "title": title,
            "status": "FAIL",
            "score": 0.0,
            "max_score": max_pts,
            "passed": 0,
            "total": 1,
            "duration_s": round(dt, 3),
            "checks": [{"name": "runner", "status": "FAIL", "detail": f"rc={rc} missing json: {tail}"}],
            "metrics": {},
        }

    passed = int(data.get("passed", 0))
    total = int(data.get("total", 0))
    score = round(max_pts * (passed / total), 2) if total > 0 else 0.0
    status = "PASS" if (rc == 0 and total > 0 and passed == total) else ("PARTIAL" if passed > 0 else "FAIL")
    return {
        "id": track_id,
        "title": title,
        "status": status,
        "score": score,
        "max_score": max_pts,
        "passed": passed,
        "total": total,
        "duration_s": round(dt, 3),
        "checks": data.get("checks", []),
        "metrics": data.get("metrics", {}),
        "json_path": str(out_json),
    }


def _write_markdown(card: Dict[str, Any], md_path: Path) -> None:
    md_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# cuda-a770 High-Frequency AI Ops Scorecard",
        "",
        f"- **Timestamp**: `{card['timestamp']}`",
        f"- **Honest Score**: **`{card['total_score']:.2f} / {card['applicable_max']:.2f}`** (`{card['elapsed_s']:.2f}s`)",
        f"- **Gate Status**: **`{card['gate_status']}`**",
        "",
        "| Track | Status | Checks | Score | Duration |",
        "| :--- | :--- | :---: | ---: | ---: |",
    ]
    for t in card["tracks"]:
        lines.append(
            f"| `{t['id']}` — {t['title']} | **{t['status']}** | {t['passed']}/{t['total']} | "
            f"{t['score']:.2f} / {t['max_score']:.2f} | {t['duration_s']:.1f}s |"
        )
    lines.append("")
    for t in card["tracks"]:
        lines.append(f"## {t['id']} ({t['score']:.2f} / {t['max_score']:.2f})")
        lines.append("")
        checks = t.get("checks", [])
        if isinstance(checks, dict):
            normalized = []
            for k, v in checks.items():
                if isinstance(v, dict):
                    ok = bool(v.get("passed") if "passed" in v else v.get("ok", v.get("status") == "PASS"))
                    det = v.get("error") or v.get("detail") or v.get("details") or ""
                    normalized.append({"name": k, "status": "PASS" if ok else "FAIL", "detail": det})
                else:
                    normalized.append({"name": k, "status": "PASS" if v is True else ("FAIL" if v is False else str(v)), "detail": ""})
            checks = normalized
        lines.append("| Check | Status | Detail |")
        lines.append("| :--- | :---: | :--- |")
        for c in checks:
            if not isinstance(c, dict):
                continue
            name = c.get("name") or c.get("id") or "check"
            st = c.get("status") or ("PASS" if (c.get("passed") is True or c.get("ok") is True) else "FAIL")
            det = str(c.get("detail") or c.get("message") or "").replace("|", "\\|").replace("\n", " ")[:220]
            lines.append(f"| `{name}` | {st} | {det} |")
        lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_table(card: Dict[str, Any]) -> None:
    print("\n" + "=" * 82)
    print(f"AI OPS SCORECARD : {card['total_score']:.2f} / {card['applicable_max']:.2f}  [{card['gate_status']}]")
    print("=" * 82)
    for t in card["tracks"]:
        print(f"  {t['id']:<22} {t['status']:<8} {t['passed']:>2}/{t['total']:<2}  {t['score']:6.2f} / {t['max_score']:5.2f}  ({t['duration_s']:5.1f}s)")
    print("-" * 82)
    print(f"  TOTAL ({card['elapsed_s']:.1f}s)                         {card['total_score']:6.2f} / {card['applicable_max']:5.2f}")
    print("=" * 82)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="cuda-a770 High-Frequency AI Ops Test Suite (100-pt rubric)")
    parser.add_argument("--only", default=None, help=f"Comma-separated tracks: {','.join(TRACK_MAP)}")
    parser.add_argument("--json", dest="json_out", default=str(DEFAULT_JSON_OUT), help="Output JSON scorecard path")
    parser.add_argument("--md", dest="md_out", default=str(DEFAULT_MD_OUT), help="Output Markdown scorecard path")
    parser.add_argument("--timeout-scale", type=float, default=1.0, help="Multiplier for subprocess timeouts")
    args = parser.parse_args(argv)

    timeout_scale = max(0.1, float(args.timeout_scale))
    if args.only:
        selected = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = [x for x in selected if x not in TRACK_MAP]
        if unknown:
            raise SystemExit(f"Unknown --only tracks: {unknown}. Valid: {', '.join(TRACK_MAP)}")
    else:
        selected = [t[0] for t in TRACKS]

    print(f"[ai-ops-suite] tracks={len(selected)} python={sys.executable}", flush=True)
    t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    for tid, title, script_name, max_pts, base_to in TRACKS:
        if tid not in selected:
            continue
        print(f"[ai-ops-suite] Running track: {tid} ({max_pts:.0f} pts) ...", flush=True)
        res = _run_track(tid, title, script_name, max_pts, base_to, timeout_scale)
        results.append(res)
        print(f"  -> {res['status']} {res['passed']}/{res['total']} ({res['score']:.2f}/{res['max_score']:.2f}, {res['duration_s']:.1f}s)", flush=True)

    elapsed_s = time.perf_counter() - t0
    total_score = round(sum(r["score"] for r in results), 2)
    applicable_max = round(sum(r["max_score"] for r in results), 2)
    gate_ok = all(r["status"] == "PASS" for r in results)

    card = {
        "suite": "ai_ops_high_frequency",
        "timestamp": datetime.now(timezone.utc).isoformat(),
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
        print(f"[ai-ops-suite] JSON scorecard : {json_path}")
    if md_path:
        print(f"[ai-ops-suite] MD   scorecard : {md_path}")
    return 0 if gate_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
