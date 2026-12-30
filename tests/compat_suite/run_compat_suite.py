"""Entry point for the cuda-a770 Universal Compatibility & Usability Test Suite.

Usage:
  python -X utf8 tests/compat_suite/run_compat_suite.py --quick
  python -X utf8 tests/compat_suite/run_compat_suite.py --full
  python -X utf8 tests/compat_suite/run_compat_suite.py --production
  python -X utf8 tests/compat_suite/run_compat_suite.py --frontier
  python -X utf8 tests/compat_suite/run_compat_suite.py --ai-ops
  python -X utf8 tests/compat_suite/run_compat_suite.py --only terminal_ux,diagnostics_safety,isolation_reversibility
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

# Allow running directly as a script (`python run_compat_suite.py`) or as a module
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "tests"))

from compat_suite.checks_compat import COMPAT_CHECKERS
from compat_suite.checks_usability import USABILITY_CHECKERS
from compat_suite.common import (
    ALL_CATEGORIES,
    DEFAULT_BIN_DIR,
    DEFAULT_BLENDER_EXE,
    DEFAULT_BLENDER_PROBE,
    DEFAULT_CACHE_DIR,
    DEFAULT_INSTALL_ROOT,
    DEFAULT_JSON_OUT,
    DEFAULT_LLAMACPP_DIR,
    DEFAULT_MD_OUT,
    DEFAULT_MODEL_PATH,
    DEFAULT_ONEAPI_ROOT,
    DEFAULT_PYTORCH_DAILY_DIR,
    DEFAULT_VENV_PYTHON,
    CategoryResult,
    SuiteContext,
    build_scorecard,
    print_summary_table,
    write_reports,
)

_ALL_CHECKERS = {**COMPAT_CHECKERS, **USABILITY_CHECKERS}


def _parse_only(raw: str) -> List[str]:
    items = [x.strip() for x in raw.split(",") if x.strip()]
    unknown = [x for x in items if x not in _ALL_CHECKERS]
    if unknown:
        valid = ", ".join(ALL_CATEGORIES)
        raise SystemExit(f"Unknown --only categories: {unknown}. Valid choices: {valid}")
    return items


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Universal Compatibility & Usability Test Suite for cuda-a770 (100+100 pt rubric)"
    )
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--quick", action="store_true", help="Fast checks; marks heavy apps/benchmarks N/A")
    mode_grp.add_argument("--full", action="store_true", help="Run all 12 compatibility & usability categories")
    mode_grp.add_argument("--production", action="store_true", help="Run the 7-scenario production readiness suite (100 pt rubric)")
    mode_grp.add_argument("--frontier", action="store_true", help="Run the 6-track frontier CUDA ecosystem suite (100 pt honest rubric)")
    mode_grp.add_argument("--ai-ops", action="store_true", help="Run the 6-track high-frequency AI ops suite (100 pt rubric)")
    parser.add_argument("--only", default=None, help=f"Comma-separated categories: {','.join(ALL_CATEGORIES)}")
    parser.add_argument("--skip-heavy", action="store_true", help="With --production, skip multi-GB heavy scenarios")
    parser.add_argument("--json", dest="json_out", default=None, help="Output JSON scorecard path")
    parser.add_argument("--md", dest="md_out", default=None, help="Output Markdown scorecard path")
    parser.add_argument("--bin-dir", default=str(DEFAULT_BIN_DIR), help="Directory containing cuda-a770 DLLs and test_*.exe")
    parser.add_argument("--stage-dir", default=None, help="Native C++ app directory for --production (defaults to prod_apps under the build root)")
    parser.add_argument("--install-root", default=str(DEFAULT_INSTALL_ROOT), help="Terminal install root (default %%LOCALAPPDATA%%\\cuda-a770)")
    parser.add_argument("--llamacpp-dir", default=None, help="Unmodified CUDA llama.cpp directory (uses the suite default if omitted)")
    parser.add_argument("--model", default=None, help="GGUF model path for llama.cpp (uses the suite default if omitted)")
    parser.add_argument("--blender-exe", default=None, help="Blender executable path (uses the suite default if omitted)")
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR), help="Isolated PTX cache dir for suite runs")
    parser.add_argument("--compute-cap", default=None, help="Blender probe compute capability (defaults to CUDA_A770_COMPUTE_CAP or 8.7)")
    parser.add_argument("--timeout-scale", type=float, default=1.0, help="Multiplier for subprocess timeouts")
    args = parser.parse_args(argv)

    if args.production:
        from production_suite.run_production_suite import main as prod_main

        prod_argv: List[str] = ["--bin-dir", str(args.bin_dir), "--timeout-scale", str(args.timeout_scale)]
        if args.stage_dir:
            prod_argv.extend(["--stage-dir", str(args.stage_dir)])
        if args.only:
            prod_argv.extend(["--only", args.only])
        if args.skip_heavy:
            prod_argv.append("--skip-heavy")
        if args.json_out:
            prod_argv.extend(["--json", str(args.json_out)])
        if args.md_out:
            prod_argv.extend(["--md", str(args.md_out)])
        return prod_main(prod_argv, apps=(args.model, args.llamacpp_dir, args.blender_exe))

    if args.frontier:
        from frontier_suite.run_frontier_suite import main as frontier_main

        fr_argv: List[str] = ["--bin-dir", str(args.bin_dir), "--timeout-scale", str(args.timeout_scale)]
        if args.only:
            fr_argv.extend(["--only", args.only])
        if args.json_out:
            fr_argv.extend(["--json", str(args.json_out)])
        if args.md_out:
            fr_argv.extend(["--md", str(args.md_out)])
        return frontier_main(fr_argv)

    if args.ai_ops:
        from ai_ops_suite.run_ai_ops_suite import main as ai_ops_main

        ao_argv: List[str] = ["--timeout-scale", str(args.timeout_scale)]
        if args.only:
            ao_argv.extend(["--only", args.only])
        if args.json_out:
            ao_argv.extend(["--json", str(args.json_out)])
        if args.md_out:
            ao_argv.extend(["--md", str(args.md_out)])
        return ai_ops_main(ao_argv)

    if args.json_out is None:
        args.json_out = str(DEFAULT_JSON_OUT)
    if args.md_out is None:
        args.md_out = str(DEFAULT_MD_OUT)

    if args.only:
        mode = "only"
        selected = _parse_only(args.only)
    elif args.full:
        mode = "full"
        selected = list(ALL_CATEGORIES)
    else:
        # Default to --quick when neither --full nor --only is explicitly requested
        mode = "quick"
        selected = list(ALL_CATEGORIES)

    install_root = Path(args.install_root)
    ctx = SuiteContext(
        bin_dir=Path(args.bin_dir),
        install_root=install_root,
        cli_dir=install_root / "cli",
        profile_ps1=install_root / "profile.ps1",
        llamacpp_dir=Path(args.llamacpp_dir) if args.llamacpp_dir else DEFAULT_LLAMACPP_DIR,
        model_path=Path(args.model) if args.model else DEFAULT_MODEL_PATH,
        blender_exe=Path(args.blender_exe) if args.blender_exe else DEFAULT_BLENDER_EXE,
        blender_probe=DEFAULT_BLENDER_PROBE,
        pytorch_daily_dir=DEFAULT_PYTORCH_DAILY_DIR,
        venv_python=DEFAULT_VENV_PYTHON,
        oneapi_root=DEFAULT_ONEAPI_ROOT,
        cache_dir=Path(args.cache_dir),
        compute_cap=args.compute_cap or os.environ.get("CUDA_A770_COMPUTE_CAP", "8.7"),
        mode=mode,
        selected_categories=selected,
        timeout_scale=max(0.1, float(args.timeout_scale)),
    )

    print(f"[compat-suite] mode={mode} categories={len(selected)} bin_dir={ctx.bin_dir}")
    t0 = time.perf_counter()
    results: List[CategoryResult] = []

    for cat_id in ALL_CATEGORIES:
        if cat_id not in selected:
            continue
        print(f"[compat-suite] Running category: {cat_id} ...", flush=True)
        cat_res = _ALL_CHECKERS[cat_id](ctx)
        results.append(cat_res)
        if cat_res.skipped:
            print(f"  -> NA ({cat_res.skip_reason})", flush=True)
        else:
            print(
                f"  -> {cat_res.status} {cat_res.points:.2f}/{cat_res.applicable_max:.2f} "
                f"({len(cat_res.checks)} checks)",
                flush=True,
            )

    elapsed_s = time.perf_counter() - t0
    card = build_scorecard(ctx, results, elapsed_s)
    json_path = Path(args.json_out) if args.json_out else None
    md_path = Path(args.md_out) if args.md_out else None
    write_reports(card, json_path, md_path)
    print_summary_table(card)
    if json_path:
        print(f"[compat-suite] JSON scorecard : {json_path}")
    if md_path:
        print(f"[compat-suite] MD   scorecard : {md_path}")

    # Return 0 if all applicable checks achieved full marks, 1 otherwise
    full_pass = (
        card["compat_applicable_max"] == 0 or abs(card["compat_score"] - card["compat_applicable_max"]) < 1e-6
    ) and (
        card["usability_applicable_max"] == 0 or abs(card["usability_score"] - card["usability_applicable_max"]) < 1e-6
    )
    return 0 if full_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
