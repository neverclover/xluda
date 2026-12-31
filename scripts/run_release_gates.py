"""Run the P0.4 Windows release gates in declaration order.

Run with the host Python from the checkout, using a fresh directory per run.

    python -B scripts/run_release_gates.py --out-dir G:/runs/rc1 --comfy-dir G:/apps
    python -B scripts/run_release_gates.py --out-dir G:/runs/check --only-step quick_140

The optional --include-build runs both build scripts under the output directory.
PTX and native tests use that build or the existing testbed binaries. The official
CLI always tests the deployed bundle. No deployment is performed. The lock gets
1800 s to acquire the GPU and 600 s to run its child. The outer watchdog also
allows for lock cleanup. CPU steps run directly. With --continue-on-error, only
steps with failed or skipped prerequisites are skipped. Repeated --only-step
selects a subset in plan order and marks the manifest as partial.

The official quick compat_scorecard.json has a top-level total_score (140.0)
and no top-level status. AI ops and frontier use total_score and gate_status.
Production uses prod_score. Also accept score and applicable_total. Any explicit
gate_status or status must be PASS. Each scored command must refresh its card.
Quick, AI ops and frontier refresh the official files in the testbed. All --only
reports are private, including the combined 30-point production_core gate
(also selectable as blender_native_30). Supply the parent of ComfyUI with
--comfy-dir for the full 15-point python_ai_ecosystem check.

Logs go to logs/<id>.log. Exit codes are 0 for success and 2 for failure.
An unknown --only-step value stops the run before any gate starts.

Load release_gate_manifest.json with json.load and call verify_manifest(data).
The digest covers every field except the top-level manifest_sha256, using UTF-8
JSON with sorted keys, ensure_ascii=False and separators (",", ":"). This
detects changes relative to the stored digest. A writer with access to both
the content and digest can recompute it.

Run the offline tests from the checkout root. They use fake runners and need
no GPU lock. Append -k test_boundary_ to run just the boundary tests.

    python -B -m unittest discover -s tests/runtime_reliability -p test_run_release_gates.py -v
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
TESTBED_ROOT = Path(r"G:\cuda-a770-testbed")
INSTALL_ROOT = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "cuda-a770"
GPU_LOCK = Path(r"G:\xluda-esimd\gpu_lock.py")
LOCK_WAIT_S = 1800
COMMAND_S = 600
BINARIES = ("cuda_a770_core.dll", "nvcuda.dll", "cuda_a770_layerb_l0.dll")
MANIFEST = "release_gate_manifest.json"


def default_gate_steps(python_exe, cli_cmd, testbed_root, out_dir=None, *,
                       include_build=False, comfy_dir=None) -> list[dict]:
    """Use python_exe for XPU and the host interpreter for CPU work and locking.

    The three-argument form leaves private report paths relative to the output
    directory supplied to run_gates. For builds, supply out_dir here too so the
    executables and compiler output share one absolute build directory.
    """
    testbed = Path(testbed_root).absolute()
    if include_build and out_dir is None:
        raise ValueError("An output directory is required for build artifacts")
    out = Path(out_dir).absolute() if out_dir is not None else Path()
    build = (out if include_build else testbed) / "build"
    binaries = build / "bin" / "Release"
    lock = [sys.executable, "-B", str(GPU_LOCK), "--wait-timeout", str(LOCK_WAIT_S),
            "--cmd-timeout", str(COMMAND_S), "--"]
    steps = []

    def add(name, argv, *, gpu=True, minimum=None, card=None, **options):
        steps.append({
            "id": name, "resource": "gpu" if gpu else "cpu",
            "argv": (lock if gpu else []) + argv,
            "timeout_s": LOCK_WAIT_S + COMMAND_S + 30 if gpu else COMMAND_S,
            "min_score": minimum, "scorecard_path": str(card) if card else None,
            **options,
        })

    if include_build:
        for name in ("build_all", "build_tests"):
            add(name, ["cmd.exe", "/d", "/c", "call", str(ROOT / "scripts" / f"{name}.bat")],
                gpu=False, cwd=out, env={"CUDA_A770_BUILD_ROOT": str(build)},
                deps=["build_all"] if name == "build_tests" else [])

    unit = [sys.executable, "-B", "-m", "unittest", "discover", "-s"]
    add("ptx_unit", [*unit, "tests/ptx_unit_tests", "-t", "."], gpu=False,
        env={"CUDA_A770_PTX_DLL": str(binaries / "cuda_a770_ptx.dll")},
        deps=["build_all"] if include_build else [])
    add("layerb_l0", [str(python_exe), "-B", "-m", "unittest",
                      "tests.esimd_bridge.test_layerb_native_l0", "-v"])
    add("runtime_reliability", [*unit, "tests/runtime_reliability", "-v"])
    for suite in ("driver_runtime", "graph_replay", "cublas", "cusparse", "cusolver", "nvml"):
        add(f"cpp_{suite}", [str(binaries / f"test_{suite}.exe")],
            deps=["build_tests"] if include_build else [])

    cli = list(map(str, cli_cmd)) if isinstance(cli_cmd, (list, tuple)) else [str(cli_cmd)]
    for name, mode, stem, minimum in (
        ("quick_140", "--quick", "compat", 140.0),
        ("ai_ops_100", "--ai-ops", "ai_ops", 100.0),
        ("frontier_96", "--frontier", "frontier", 96.0),
    ):
        add(name, [*cli, mode], minimum=minimum,
            card=testbed / "results" / f"{stem}_scorecard.json")

    for name, selection, minimum in (
        ("production_core", ["--production", "--only", "blender_studio,native_cuda_apps"], 30.0),
        ("python_ai_ecosystem", ["--only", "python_ai_ecosystem"], 15.0),
        ("performance_parity", ["--only", "performance_parity"], 12.0),
    ):
        # The production runner uses this basename to colocate scenario reports.
        stem = "production_scorecard" if name == "production_core" else name
        card = out / "scorecards" / f"{stem}.json"
        env = {}
        if name == "python_ai_ecosystem" and comfy_dir:
            env["CUDA_A770_COMFY_DIR"] = str(Path(comfy_dir).absolute())
        add(name, [*cli, *selection, "--json", str(card), "--md", str(card.with_suffix(".md"))],
            minimum=minimum, card=card, env=env)
    return steps


def build_clean_env(base_env: dict, *, out_dir, install_root, testbed_root) -> dict:
    """Replace inherited runtime settings case-insensitively without changing base_env."""
    tmp = Path(out_dir).absolute() / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    bin_dir = str(Path(install_root) / "bin")
    updates = {
        "CUDA_A770_TESTBED": str(testbed_root), "CUDA_A770_BIN_DIR": bin_dir,
        "TEMP": str(tmp), "TMP": str(tmp), "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(ROOT / "python"),
    }
    env = {}
    path = ""
    for name, value in base_env.items():
        key = name.upper()
        if key == "PATH":
            path = value
        elif not key.startswith("CUDA_A770_") and key != "PYTHONHOME" and key not in updates:
            env[name] = value
    env["PATH"] = bin_dir + os.pathsep + path if path else bin_dir
    env.update(updates)
    return env


def _driver_version() -> str:
    try:
        import winreg
    except ImportError:
        return "unknown"
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    for slot in ("0000", "0001"):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base + "\\" + slot) as key:
                version, _ = winreg.QueryValueEx(key, "DriverVersion")
                if isinstance(version, str) and version.strip():
                    return version.strip()
        except OSError:
            continue
    return "unknown"


def collect_environment_fingerprint(*, testbed_root, install_root, runner=subprocess.run) -> dict:
    """Record only release metadata. Missing tools, drivers and DLLs are reportable."""
    commit = "unknown"
    try:
        git = runner(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                     text=True, timeout=10, check=False)
        if git.returncode == 0 and git.stdout.strip():
            commit = git.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    hashes = {}
    for name in BINARIES:
        try:
            with (Path(install_root) / "bin" / name).open("rb") as dll:
                hashes[name] = hashlib.file_digest(dll, "sha256").hexdigest()
        except OSError:
            hashes[name] = None
    return {
        "commit_sha": commit, "python_version": platform.python_version(),
        "driver_version": _driver_version(), "binary_sha256": hashes,
        "missing_binaries": [name for name, value in hashes.items() if value is None],
        "testbed_root": str(testbed_root), "install_root": str(install_root),
    }


def _run_process(step, env, cwd, timeout_s, *, logs_dir):
    start = time.monotonic()
    with (logs_dir / f"{step['id']}.log").open("wb") as log:
        proc = subprocess.Popen(step["argv"], cwd=cwd, env=env, stdout=log,
                                stderr=subprocess.STDOUT)
        try:
            rc = proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                try:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                                   stdout=log, stderr=subprocess.STDOUT, timeout=15, check=True)
                except (OSError, subprocess.SubprocessError):
                    proc.kill()
                proc.wait(timeout=15)
            rc = 124
    return {"rc": rc, "duration_s": time.monotonic() - start}


def _finite_number(value):
    return type(value) is int or (isinstance(value, float) and math.isfinite(value))


def _card_stamp(path):
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size, stat.st_ino
    except OSError:
        return None


def _check_score(path, minimum, previous):
    if minimum is None:
        return None, []
    current = _card_stamp(path) if path is not None else None
    if current is None:
        return None, ["missing_scorecard"]
    try:
        card = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None, ["invalid_scorecard"]
    if not isinstance(card, dict):
        return None, ["invalid_scorecard"]

    reasons = []
    if previous == current:
        reasons.append("stale_scorecard")
    keys = ("total_score", "prod_score", "score", "applicable_total")
    key = next((k for k in keys if k in card), None)
    score = card.get(key)
    if key is None:
        reasons.append("missing_score")
    elif not _finite_number(score):
        reasons.append("invalid_score")
        score = None
    elif score < minimum:
        reasons.append("score_below_threshold")
    for field in ("gate_status", "status"):
        if field in card and str(card[field]).strip().upper() != "PASS":
            reasons.append(f"{field}_not_pass")
    return score, reasons


def _prepare_steps(steps, out):
    """Check the entire plan before launching anything and bind private paths."""
    prepared = []
    seen = set()
    for spec in steps:
        step = spec.copy()
        name = step.get("id")
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
            raise ValueError("Invalid gate id")
        if name in seen:
            raise ValueError(f"Duplicate gate id {name}")
        if step.get("resource") not in ("cpu", "gpu"):
            raise ValueError(f"Invalid resource for {name}")
        timeout = step.get("timeout_s")
        if type(timeout) is not int or timeout <= 0:
            raise ValueError(f"Invalid timeout for {name}")
        if step.get("min_score") is not None and not _finite_number(step["min_score"]):
            raise ValueError(f"Invalid score floor for {name}")
        if not seen.issuperset(step.get("deps", ())):
            raise ValueError(f"Prerequisites must precede {name}")
        argv = step.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(a, str) for a in argv):
            raise ValueError(f"Invalid argv for {name}")
        if "--only" in argv:
            step["argv"] = argv.copy()
            for flag in ("--json", "--md"):
                if argv.count(flag) != 1 or argv[-1] == flag:
                    raise ValueError(f"{name} requires a private {flag} path")
                index = argv.index(flag) + 1
                path = (out / argv[index]).resolve()
                if out not in path.parents:
                    raise ValueError(f"{name} requires a private {flag} path")
                step["argv"][index] = str(path)
                if flag == "--json":
                    declared = step.get("scorecard_path")
                    if declared and (out / declared).resolve() != path:
                        raise ValueError(f"Wrong scorecard path for {name}")
                    step["scorecard_path"] = str(path)
        seen.add(name)
        prepared.append(step)
    if not prepared:
        raise ValueError("No gates selected")
    return prepared


def _run_step(step, env, runner):
    minimum = step.get("min_score")
    path = Path(step["scorecard_path"]) if step.get("scorecard_path") else None
    previous = _card_stamp(path) if path is not None and minimum is not None else None
    started = time.monotonic()
    try:
        result = runner(step, env | step.get("env", {}), step.get("cwd", ROOT), step["timeout_s"])
    except (subprocess.TimeoutExpired, TimeoutError):
        result = {"rc": 124, "timed_out": True}
    except OSError as exc:
        result = {"rc": 127, "error": type(exc).__name__}
    rc = result["rc"]
    # gpu_lock exits with -999, which Windows can report as an unsigned DWORD.
    timed_out = bool(result.get("timed_out") or rc in (124, -999, 2**32 - 999))
    score, reasons = _check_score(path, minimum, previous)
    record = {
        "id": step["id"], "rc": rc,
        "duration_s": round(result.get("duration_s", time.monotonic() - started), 6),
        "ok": rc == 0 and not timed_out and not reasons,
        "score": score, "score_reasons": reasons,
    }
    if minimum is not None:
        record["min_score"] = minimum
        record["scorecard_path"] = str(path) if path is not None else None
    if timed_out:
        record["timed_out"] = True
    if "error" in result:
        record["error"] = result["error"]
    return record


def _manifest_digest(manifest: dict) -> str:
    unsigned = {name: value for name, value in manifest.items() if name != "manifest_sha256"}
    canonical = json.dumps(unsigned, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_manifest(manifest: dict) -> bool:
    """Check a decoded manifest's digest without changing the supplied mapping."""
    if not isinstance(manifest, dict):
        return False
    expected = manifest.get("manifest_sha256")
    if not isinstance(expected, str) or len(expected) != 64:
        return False
    try:
        return expected == _manifest_digest(manifest)
    except (TypeError, ValueError, RecursionError, OverflowError):
        return False


def _write_manifest(out, manifest):
    manifest["manifest_sha256"] = _manifest_digest(manifest)
    target = out / MANIFEST
    tmp = target.with_suffix(".json.tmp")
    try:
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                       encoding="utf-8")
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _utc(value):
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    return datetime.fromtimestamp(value, timezone.utc)


def run_gates(steps, *, out_dir, base_env, runner_fn=None, fingerprint_fn=None, now_fn=None,
              fail_fast=True, partial_selection=False, install_root=INSTALL_ROOT,
              testbed_root=TESTBED_ROOT) -> dict:
    """Run steps serially as supplied. Optional deps must reference earlier steps.

    Inject runner_fn(step, env, cwd, timeout_s) returning rc and duration_s,
    fingerprint_fn() returning metadata and now_fn() returning a datetime or
    Unix timestamp. The manifest covers exactly the selected steps.
    """
    out = Path(out_dir).resolve()
    steps = _prepare_steps(steps, out)
    now = now_fn or time.time
    started = _utc(now())
    env = build_clean_env(base_env, out_dir=out, install_root=install_root,
                          testbed_root=testbed_root)
    for folder in ("logs", "scorecards"):
        (out / folder).mkdir(exist_ok=True)
    runner = runner_fn or partial(_run_process, logs_dir=out / "logs")
    fingerprint = (fingerprint_fn() if fingerprint_fn else
                   collect_environment_fingerprint(testbed_root=testbed_root,
                                                   install_root=install_root))
    records, failed, skipped = [], [], []
    passed = set()
    for step in steps:
        if (fail_fast and failed) or not passed.issuperset(step.get("deps", ())):
            skipped.append(step["id"])
            continue
        record = _run_step(step, env, runner)
        records.append(record)
        if record["ok"]:
            passed.add(step["id"])
        else:
            failed.append(step["id"])

    finished = _utc(now())
    manifest = {
        "schema_version": 1,
        "started_utc": started.isoformat().replace("+00:00", "Z"),
        "finished_utc": finished.isoformat().replace("+00:00", "Z"),
        "duration_s": max(0.0, (finished - started).total_seconds()),
        "all_passed": not failed and not skipped,
        "commit_sha": fingerprint.get("commit_sha", "unknown"),
        "environment": fingerprint,
        "steps": records, "skipped_steps": skipped, "failed_steps": failed,
        "partial_selection": partial_selection,
    }
    _write_manifest(out, manifest)
    return manifest


def main(argv=None, *, runner_fn=None, fingerprint_fn=None) -> int:
    parser = argparse.ArgumentParser(description="Run the Windows release gates in order.")
    parser.add_argument("--out-dir", required=True, type=Path, help="Directory for this run")
    parser.add_argument("--include-build", action="store_true", help="Build runtime and test binaries")
    parser.add_argument("--continue-on-error", action="store_true",
                        help="Run remaining independent gates")
    parser.add_argument("--only-step", action="append", help="Select a gate by ID (repeatable)")
    parser.add_argument("--comfy-dir", type=Path, help="Parent of ComfyUI for python_ai_ecosystem")
    args = parser.parse_args(argv)
    steps = default_gate_steps(
        TESTBED_ROOT / "venvs/xpu-daily/Scripts/python.exe",
        INSTALL_ROOT / "cli/cuda-a770-test.cmd", TESTBED_ROOT, out_dir=args.out_dir,
        include_build=args.include_build, comfy_dir=args.comfy_dir,
    )
    if args.only_step:
        aliases = {"blender_native_30": "production_core"}
        selected = {aliases.get(name, name) for name in args.only_step}
        unknown = selected.difference(step["id"] for step in steps)
        if unknown:
            values = ", ".join(repr(name) for name in sorted(unknown))
            parser.error(f"Unknown or disabled --only-step value(s) {values}")
        steps = [step for step in steps if step["id"] in selected]
        for step in steps:
            step["deps"] = [dep for dep in step.get("deps", ()) if dep in selected]

    report = run_gates(
        steps, out_dir=args.out_dir, base_env=os.environ, runner_fn=runner_fn,
        fingerprint_fn=fingerprint_fn, fail_fast=not args.continue_on_error,
        partial_selection=bool(args.only_step), install_root=INSTALL_ROOT,
        testbed_root=TESTBED_ROOT,
    )
    return 0 if report["all_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
