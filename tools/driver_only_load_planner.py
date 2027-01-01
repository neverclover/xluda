"""Plan isolated Windows driver-only DLL probes and summarize their results.

This module only handles strings and JSON-compatible data. It never runs a
command, looks for an installation, changes PATH or loads a library.

    names = ["a.dll", "b.dll", "a.dll"]
    plan = build_probe_plan("C:/release/bin", dll_names=names)
    assert plan["total_planned_tasks"] == 6
    expected = [{"scenario_id": s["scenario_id"]}
                for s in plan["scenarios"] if s["enabled"]]
    # Predeclare enabled scenarios so a missing batch cannot pass.
    # Example of a single response from the external runner.
    records = [{"scenario_id": "win_only_path", "dll_name": "a.dll",
                "rc": 0, "stdout_json": {"ok": False, "winerror": 126}}]
    report = summarize_probe_results(expected + records, dll_count=len(set(names)))
    failures = classify_load_failures(records)
    assert not report["overall_ok"] and report["errors_count"] == 1
    assert failures["winerror_126_missing_module"]["count"] == 1

Only tasks are executable. Scenario argv describes the batch with a template
identifier. Each task carries the full fixed source and exactly one DLL name.
An external runner should use a fresh Python process per task, pass argv
directly without a shell, and use an absolute python_exe for an isolated PATH.
Expand the two %SystemRoot% labels on the target machine and replace the
child's PATH with path_entries joined by Windows semicolons. Start with a
clean child environment and apply env_overrides. Leave the parent untouched.

The first three scenarios check load dependencies without a Clang override.
Only no_clangxx_forced points CUDA_A770_NVRTC_CLANGXX at a nonexistent
clang++.exe to request NVRTC fallback. Loading a DLL alone cannot establish
that compilation took the fallback. Python 3.8+ WinDLL uses secure Windows
search flags by default, so a dependency may be invisible even on PATH.
Error 126 alone cannot identify which transitive dependency was missing.

For each task, retain scenario_id, dll_name, integer rc and parsed stdout_json.
An explicit runner ok takes precedence. Only boolean True signals success.
Without runner ok, success requires both an integer exit code of zero and
boolean True in the child's ok field. Record missing output as None so a
crash counts as a failure. Non-object JSON is treated as missing output.
Classify the original records to retain any runner or child diagnostics.
Failures without recognized codes or text fall under other_or_unknown.

Run the complete CPU-only suite from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_driver_only_load_planner.py" -v

Append -k ProbeBoundaryTests to run the boundary and stress cases alone.
The tests use a simulated WinDLL loader and never launch a probe process.
"""

import ntpath
import re


_SYSTEM_ONLY = "windows_system_only"
_WITH_BIN = "system_plus_install_bin"
_WITH_REDIST = "system_plus_install_bin_and_redist"
_SYSTEM_PATH = ("%SystemRoot%/System32", "%SystemRoot%")
_CLANGXX = "CUDA_A770_NVRTC_CLANGXX"

_SCENARIOS = {
    "win_only_path": (
        _SYSTEM_ONLY,
        "Load by full path with only System32 and Windows on PATH.",
    ),
    "win_plus_install_bin": (
        _WITH_BIN,
        "Append the installed bin directory to the Windows system PATH.",
    ),
    "win_install_bin_redist_dir": (
        _WITH_REDIST,
        "Append the installed bin and redistributable directories in that order.",
    ),
    "no_clangxx_forced": (
        _WITH_BIN,
        "Point NVRTC at a nonexistent clang++.exe to force non-Clang fallback.",
    ),
}
PROBE_SCENARIOS = tuple(_SCENARIOS)

# Keep arguments out of the source. Only the external runner executes this.
_CHILD_CODE = """\
import ctypes
import json
import os
import sys

args = sys.argv[1:]
name = None
winerror = None
error = None
if len(args) != 4 or args[0] != "--install-bin" or args[2] != "--dlls":
    error = "Expected --install-bin DIR --dlls NAME for exactly one DLL"
else:
    install_bin, name = args[1], args[3]
    if not install_bin or not name or name in (".", "..") or os.path.basename(name) != name:
        error = "Expected an install directory and one DLL basename"
    else:
        full_path = os.path.join(install_bin, name)
        try:
            library = ctypes.WinDLL(full_path)
        except OSError as exc:
            winerror = getattr(exc, "winerror", None)
            # Exception strings can include paths or other private details.
            # ctypes may report a missing module without a numeric error.
            if winerror == 126 or (winerror is None and isinstance(exc, FileNotFoundError)):
                error = "Could not find module or one of its dependencies"
            elif winerror == 193:
                error = "Not a valid Win32 application"
            else:
                error = "LoadLibrary failed"
        except AttributeError:
            error = "WinDLL is unavailable on this platform"

ok = error is None
print(json.dumps({"dll": name, "ok": ok, "winerror": winerror,
                  "error": None if ok else error[:200]}))
sys.exit(0 if ok else 1)
"""


def render_probe_child_code() -> str:
    """Return the fixed source for one invocation of Python -B -c."""
    return _CHILD_CODE


def _require_text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError(f"{field} must be a nonempty string without NUL")


def _check_directory(path: str, field: str) -> None:
    _require_text(path, field)
    # ntpath.isabs on Python 3.13 rejects a single leading POSIX slash.
    if not (ntpath.isabs(path) or path.startswith("/")) or ";" in path:
        raise ValueError(f"{field} must be a single absolute PATH entry")


def _unique_dlls(dll_names: list[str] | tuple[str, ...]) -> list[str]:
    if not isinstance(dll_names, (list, tuple)):
        raise ValueError("dll_names must be a list or tuple of DLL basenames")
    for name in dll_names:
        _require_text(name, "dll_name")
        if ntpath.basename(name) != name or name in (".", "..") or ":" in name:
            raise ValueError("dll_names must contain only basenames")
    return list(dict.fromkeys(dll_names))


def build_probe_plan(
    install_bin_dir: str,
    *,
    redist_dir: str | None = None,
    nvrtc_clangxx_path: str = "C:/nonexistent/xluda_no_clang/clang++.exe",
    dll_names: list[str] | tuple[str, ...] = (),
    python_exe: str = "python",
) -> dict:
    """Build a version 1 plan in scenario order, then first-seen DLL order.

    Directories must be single absolute PATH entries. DLL names are basenames
    so joining one cannot redirect the load outside install_bin_dir. All path
    checks are lexical. No directory or executable needs to exist locally.
    """
    _check_directory(install_bin_dir, "install_bin_dir")
    if redist_dir is not None:
        _check_directory(redist_dir, "redist_dir")
    _require_text(python_exe, "python_exe")
    _require_text(nvrtc_clangxx_path, "nvrtc_clangxx_path")
    names = _unique_dlls(dll_names)

    scenarios = []
    tasks = []
    python_args = [python_exe, "-B", "-c"]
    probe_args = ["--install-bin", install_bin_dir, "--dlls"]
    source = render_probe_child_code()
    for scenario_id in PROBE_SCENARIOS:
        mode, description = _SCENARIOS[scenario_id]
        requires_redist = mode == _WITH_REDIST
        enabled = not requires_redist or redist_dir is not None
        entries = list(_SYSTEM_PATH)
        if mode != _SYSTEM_ONLY:
            entries.append(install_bin_dir)
        if requires_redist and redist_dir is not None:
            entries.append(redist_dir)
        overrides = {_CLANGXX: nvrtc_clangxx_path} if scenario_id == "no_clangxx_forced" else {}

        scenarios.append({
            "scenario_id": scenario_id,
            "description": description,
            "enabled": enabled,
            "requires_redist_dir": requires_redist,
            "path_mode": mode,
            "path_entries": entries,
            "env_overrides": overrides,
            "argv": [*python_args, "<probe_child_v1>", *probe_args, *names],
        })
        if not enabled:
            continue
        for name in names:
            tasks.append({
                "task_key": f"{scenario_id}::{name}",
                "scenario_id": scenario_id,
                "dll_name": name,
                "enabled": True,
                "argv": [*python_args, source, *probe_args, name],
                "env_overrides": overrides.copy(),
                "path_mode": mode,
                "path_entries": entries.copy(),
            })

    return {
        "version": 1,
        "install_bin_dir": install_bin_dir,
        "redist_dir": redist_dir,
        "scenarios": scenarios,
        "tasks": tasks,
        "total_planned_tasks": len(tasks),
    }


def _is_scenario_marker(record: dict) -> bool:
    return record.keys() == {"scenario_id"}


def _child_payload(record: dict) -> dict:
    payload = record.get("stdout_json")
    return payload if isinstance(payload, dict) else {}


def _passed(record: dict) -> bool:
    if "ok" in record:
        return record["ok"] is True
    rc = record.get("rc")
    # JSON false compares equal to zero in Python.
    return type(rc) is int and rc == 0 and _child_payload(record).get("ok") is True


def summarize_probe_results(results: list[dict], *, dll_count: int | None = None) -> dict:
    """Summarize observed scenarios, optionally checking the expected DLL count.

    A record containing only scenario_id declares an enabled scenario without
    adding a result. This distinguishes missing batches from disabled ones.
    With dll_count, require one result per DLL and the same set in each batch.
    Counts include repeated attempts. A DLL with any failure in a scenario
    fails there even if another attempt succeeded. Missing observations are
    never counted as an explicit failure or as a pass.
    """
    if dll_count is not None and (type(dll_count) is not int or dll_count < 0):
        raise ValueError("dll_count must be a nonnegative integer or None")

    batches = {}
    for record in results:
        batch = batches.setdefault(record["scenario_id"], [])
        if not _is_scenario_marker(record):
            batch.append((record["dll_name"], _passed(record)))

    per_scenario = {}
    passed_names = []
    failed_in = {}
    errors = 0
    for scenario_id, batch in batches.items():
        total = len(batch)
        passed = sum(ok for _, ok in batch)
        failed_dlls = {name for name, ok in batch if not ok}
        errors += total - passed
        passed_names.append({name for name, ok in batch if ok} - failed_dlls)
        for name in failed_dlls:
            failed_in.setdefault(name, []).append(scenario_id)
        per_scenario[scenario_id] = {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate_pct": round(100 * passed / total, 2) if total else 0.0,
            "failed_dlls": sorted(failed_dlls),
        }

    candidates = passed_names[0] if passed_names else ()
    common = sorted(
        name for name in candidates if all(name in names for names in passed_names)
    )
    overall_ok = bool(batches) and errors == 0 and all(batches.values())
    if dll_count is not None:
        overall_ok = overall_ok and len(common) == dll_count and all(
            len(batch) == dll_count for batch in batches.values()
        )
    return {
        "per_scenario": per_scenario,
        "overall_ok": overall_ok,
        "dlls_ok_in_all_scenarios": common,
        "partial_dlls": {name: sorted(failed_in[name]) for name in sorted(failed_in)},
        "errors_count": errors,
    }


_MISSING = "winerror_126_missing_module"
_BAD_FORMAT = "winerror_193_bad_format"
_OTHER = "other_or_unknown"
_MISSING_TEXT = re.compile(
    r"(?<!\d)126(?!\d)|找不到指定的模块|cannot find|could not find (?:the )?module"
    r"|module (?:could not be found|not found)",
    re.IGNORECASE,
)
_BAD_FORMAT_TEXT = re.compile(
    r"(?<!\d)193(?!\d)|不是有效的\s*win32|not a valid win32|bad exe format",
    re.IGNORECASE,
)


def _failure_bucket(record: dict) -> str:
    payload = _child_payload(record)
    codes = (record.get("winerror"), payload.get("winerror"))
    messages = [msg for msg in (record.get("error"), payload.get("error")) if isinstance(msg, str)]
    if 126 in codes or any(_MISSING_TEXT.search(msg) for msg in messages):
        return _MISSING
    if 193 in codes or any(_BAD_FORMAT_TEXT.search(msg) for msg in messages):
        return _BAD_FORMAT
    return _OTHER


def classify_load_failures(summary_or_results: list[dict]) -> dict:
    """Count each failing record once, returning only task keys in input order.

    Read codes and messages from the runner or child. Missing-module evidence
    takes precedence over bad-format evidence when the two sources disagree.
    """
    keys = {_MISSING: [], _BAD_FORMAT: [], _OTHER: []}
    for record in summary_or_results:
        if _is_scenario_marker(record) or _passed(record):
            continue
        bucket = _failure_bucket(record)
        keys[bucket].append(f"{record['scenario_id']}::{record['dll_name']}")
    return {
        bucket: {"count": len(items), "task_keys": items}
        for bucket, items in keys.items()
    }
