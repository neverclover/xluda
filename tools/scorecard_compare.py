"""Read and compare release scorecards (ROADMAP P0.4 and §4 Release Gate Matrix).

Offline usage after importing this module as sc:

    baseline = sc.load_scorecard("baseline.json")
    candidate = sc.load_scorecard("candidate.json")
    for result in (baseline, candidate):
        if not result["ok"]:
            raise ValueError(result["error"])
    gate = sc.evaluate_gate(candidate["data"], "quick")
    diff = sc.compare_scorecards(baseline["data"], candidate["data"])
    accepted = gate["ok"] and diff["ok"]

Top-level keys verified in the three JSON files in the testbed results folder:

* compat_scorecard.json: timestamp, mode, selected_categories, bin_dir,
  install_root, llamacpp_dir, model_path, compute_cap, elapsed_s, compat_score,
  compat_max, compat_applicable_max, compat_pct_of_applicable, usability_score,
  usability_max, usability_applicable_max, usability_pct_of_applicable,
  total_score, total_max, total_applicable_max, categories, shared_metrics.
* frontier_scorecard.json: suite, timestamp, bin_dir, total_score,
  applicable_max, elapsed_s, gate_status, tracks. The AI ops runner also
  writes tracks with nested checks.
* production_scorecard.json: suite, timestamp, mode, bin_dir, stage_dir,
  elapsed_s, prod_score, prod_applicable_max, prod_rubric_max, scenarios.

Public API (all return dictionaries):

* load_scorecard(path: str | Path) reads UTF-8 JSON. Success includes ok,
  data and path. Missing files return file_not_found and path. Broken JSON
  and non-object roots return invalid_json_or_not_dict. Other I/O errors
  propagate. Invalid argument types raise TypeError.
* normalize_checks(data) uses the first source yielding checks, in order:
  categories[].checks, tracks[].checks, scenarios, checks, results. A nested
  name is group_id/name so two tracks may both report e.g. "timeout".
  List rows use name, id or check. Object keys supply names directly. Invalid
  rows are skipped, no checks gives {}, duplicate names raise ValueError.
  Explicit booleans and case-insensitive exact PASS must agree. Check status
  keeps its whitespace. Only finite JSON numbers count as scores. A score
  alone needs full positive credit if a maximum is given, otherwise a
  positive score. Malformed passed/ok values block score-only inference.
* evaluate_gate(data, gate, rules=None) checks the first numeric score,
  total_score, final_score, score_total or prod_score. A supplied gate_status
  must be a string equal to PASS after trimming outer whitespace and
  uppercasing. The report returns that normalized string. Interior spaces
  and suffixes fail the gate. Custom rules replace GATE_RULES. An absent
  gate returns unknown_gate. Malformed gate rules raise TypeError/ValueError.
  Empty checks, only/filter/only_scenarios/filtered, mode only or skip-heavy,
  explicit SKIP/[SKIP] checks and counts below total_checks, total_scenarios
  or a track's total mark a run partial. Official layouts must include the
  requested gate's category/track/scenario IDs. Quick normally has four
  skipped NA categories. Frontier can pass with a PARTIAL track.
  Flat cards without coverage metadata can only be checked
  for visible omissions, so also compare against a complete baseline.
  Partial runs fail only when require_full is true.
* compare_scorecards(baseline, candidate, *, ignored_checks=()) excludes
  ignored names from counts and lists. Only missing checks and PASS to
  non-PASS regressions fail the comparison. score_drop contains informational
  (name, before, after) tuples for numeric decreases. score_drop_warn lists
  names whose score/max_score fell by more than five percentage points, using
  the other card's maximum if one is absent. Differences within 1e-12 of
  0.05 in the normalized ratio count as equal. All lists are sorted by name.

Run the offline CPU suite from the repository root. The 0.5 second limit
for 1,000 checks covers only compare_scorecards, excluding fixture creation.
python -B -m unittest discover -s tests/runtime_reliability -p "test_scorecard_compare.py" -v
"""

import json
import math
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path


GATE_RULES = {
    "quick": {"min_score": 140.0, "require_full": True},
    "ai_ops": {"min_score": 100.0, "require_full": True},
    "frontier": {"min_score": 96.0, "require_full": True},
    "production": {"min_score": 30.0, "require_full": False},
}

# Mirror the four suite runners without importing them or starting their probes.
_QUICK_HEAVY = {"app_llamacpp", "app_blender", "python_ai_ecosystem", "performance_parity"}
_CATEGORIES = _QUICK_HEAVY | {
    "driver_runtime", "ptx_nvrtc", "math_libs", "nvml_telemetry",
    "terminal_ux", "startup_cache", "diagnostics_safety", "isolation_reversibility",
}
_COVERAGE = {
    "quick": ("categories", _CATEGORIES),
    "ai_ops": ("tracks", {
        "sage_sparge_attn", "flash_infer_xformers", "fp8_quant_kernels",
        "ssm_fla", "liger_apex", "vision3d_ops",
    }),
    "frontier": ("tracks", {
        "new_math_dlls", "onnxruntime_cuda", "cupy_numba",
        "3dgs_hashgrid", "faiss_colmap", "torch_cu124_native",
    }),
    "production": ("scenarios", {
        "llamacpp_server", "blender_studio", "comfy_aigc", "llm_qlora",
        "cv_audio", "native_cuda_apps", "concurrency_soak",
    }),
}


def _invalid_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def load_scorecard(path: str | Path) -> dict:
    """Read a scorecard without modifying it or following any paths inside it."""
    if not isinstance(path, (str, Path)):
        raise TypeError("path must be a str or pathlib.Path")
    try:
        with Path(path).open(encoding="utf-8-sig") as stream:
            data = json.load(stream, parse_constant=_invalid_constant)
    except FileNotFoundError:
        return {"ok": False, "error": "file_not_found", "path": str(path)}
    except ValueError:
        return {"ok": False, "error": "invalid_json_or_not_dict"}
    if not isinstance(data, dict):
        return {"ok": False, "error": "invalid_json_or_not_dict"}
    return {"ok": True, "data": data, "path": str(path)}


def _number(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        try:
            if math.isfinite(value):
                return float(value)
        except OverflowError:
            return None
    return None


def _first_number(row: dict, *keys: str) -> tuple[str | None, float | None]:
    for key in keys:
        value = _number(row.get(key))
        if value is not None:
            return key, value
    return None, None


def _rows(container: object) -> Iterator[tuple[str, object]]:
    if isinstance(container, dict):
        for name, value in container.items():
            if isinstance(name, str) and name.strip():
                yield name, value
    elif isinstance(container, list):
        for row in container:
            if isinstance(row, dict):
                for key in ("name", "id", "check"):
                    name = row.get(key)
                    if isinstance(name, str) and name.strip():
                        yield name, row
                        break


def _check(value: object) -> dict | None:
    if isinstance(value, bool):
        value = {"passed": value}
    elif isinstance(value, (int, float)):
        value = {"score": value}
    elif isinstance(value, str):
        value = {"status": value}
    if not isinstance(value, dict):
        return None

    _, score = _first_number(value, "score", "points")
    _, maximum = _first_number(value, "max_score", "max_points")
    status = value.get("status")
    flags = [value[k] for k in ("passed", "ok") if isinstance(value.get(k), bool)]
    if "status" in value:
        flags.append(isinstance(status, str) and status.upper() == "PASS")
    if flags:
        passed = all(flags)
    elif score is None:
        return None
    elif "passed" in value or "ok" in value:
        # A malformed flag such as "false" must not turn into a pass via credit.
        passed = False
    else:
        passed = score > 0 if maximum is None else maximum > 0 and score >= maximum
    return {
        "passed": passed,
        "score": score,
        "max_score": maximum,
        "status": status if isinstance(status, str) else ("PASS" if passed else "FAIL"),
    }


def _sources(data: dict, key: str) -> Iterator[tuple[str, object]]:
    if key in ("categories", "tracks"):
        for group_id, group in _rows(data.get(key)):
            if isinstance(group, dict):
                yield group_id + "/", group.get("checks")
    else:
        yield "", data.get(key)


def normalize_checks(data: dict) -> dict[str, dict]:
    """Return check name -> passed, score, max_score and status."""
    if not isinstance(data, dict):
        raise TypeError("scorecard data must be a dict")
    checks = {}
    for key in ("categories", "tracks", "scenarios", "checks", "results"):
        for prefix, container in _sources(data, key):
            for name, value in _rows(container):
                item = _check(value)
                if item is None:
                    continue
                full_name = prefix + name
                if full_name in checks:
                    raise ValueError(f"Duplicate check name: {full_name!r}")
                checks[full_name] = item
        if checks:
            break
    return checks


def _skip_marker(value: object) -> bool:
    return isinstance(value, str) and (value.upper() == "SKIP" or value.upper().startswith("[SKIP]"))


def _has_skip(container: object) -> bool:
    """Inspect raw rows too, since a skip placeholder may lack a check name."""
    if isinstance(container, dict):
        if any(_skip_marker(name) for name in container):
            return True
        rows = container.values()
    elif isinstance(container, list):
        rows = container
    else:
        return False
    for row in rows:
        if isinstance(row, dict):
            if row.get("skipped") is True or any(
                _skip_marker(row.get(k)) for k in ("name", "id", "check", "status")
            ):
                return True
        elif _skip_marker(row):
            return True
    return False


def _is_partial(data: dict, gate: str, checks: dict) -> bool:
    if not checks or data.get("mode") in ("only", "skip-heavy"):
        return True
    if any(data.get(k) for k in ("only", "filter", "only_scenarios", "filtered")):
        return True
    for key in ("total_checks", "total_scenarios"):
        count = _number(data.get(key))
        if count is not None and len(checks) < count:
            return True
    if any(_has_skip(data.get(k)) for k in ("checks", "results", "scenarios")):
        return True

    if gate == "quick" and "selected_categories" in data:
        selected = data["selected_categories"]
        if not isinstance(selected, list) or any(name not in selected for name in _CATEGORIES):
            return True
    if gate not in _COVERAGE:
        return False
    key, required = _COVERAGE[gate]
    if key not in data:
        # A different suite's groups cannot satisfy this gate, even at a higher score.
        return any(field in data for field in ("categories", "tracks", "prod_score"))
    if key == "scenarios":
        return not required.issubset(checks)

    # Frontier and AI ops omit unselected tracks entirely, even with gate_status PASS.
    counts = Counter(name.partition("/")[0] for name in checks if "/" in name)
    covered = set()
    for group_id, group in _rows(data[key]):
        if not isinstance(group, dict):
            continue
        if key == "categories" and group_id in _QUICK_HEAVY and group.get("status") == "NA":
            covered.add(group_id)
            continue
        if group.get("skipped") or _skip_marker(group.get("status")) or _has_skip(group.get("checks")):
            return True
        total = _number(group.get("total"))
        if total is not None and counts[group_id] < total:
            return True
        if counts[group_id]:
            covered.add(group_id)
    return not required.issubset(covered)


def evaluate_gate(data: dict, gate: str, rules: dict | None = None) -> dict:
    """Apply the selected threshold, optional gate status and coverage policy."""
    if not isinstance(data, dict):
        raise TypeError("scorecard data must be a dict")
    if not isinstance(gate, str):
        raise TypeError("gate must be a string")
    if rules is None:
        rules = GATE_RULES
    if not isinstance(rules, dict):
        raise TypeError("rules must be a dict or None")
    if gate not in rules:
        return {"gate": gate, "ok": False, "reasons": ["unknown_gate"]}
    rule = rules[gate]
    if not isinstance(rule, dict):
        raise TypeError(f"rule for {gate!r} must be a dict")
    minimum = _number(rule.get("min_score"))
    if minimum is None:
        raise ValueError(f"rule for {gate!r} needs a finite numeric min_score")
    require_full = rule.get("require_full", GATE_RULES.get(gate, {}).get("require_full", True))
    if not isinstance(require_full, bool):
        raise TypeError(f"require_full for {gate!r} must be a bool")

    score_key, score = _first_number(
        data, "score", "total_score", "final_score", "score_total", "prod_score"
    )
    _, maximum = _first_number(
        data, "max_score", "total_max", "applicable_max", "prod_applicable_max", "prod_rubric_max"
    )
    gate_status = data.get("gate_status")
    if isinstance(gate_status, str):
        gate_status = gate_status.strip().upper()
    checks = normalize_checks(data)
    partial = _is_partial(data, gate, checks)
    reasons = []
    if score is None:
        reasons.append("missing_score")
    elif score < minimum:
        reasons.append("score_below_threshold")
    if "gate_status" in data and gate_status != "PASS":
        reasons.append("gate_status_not_pass")
    if require_full and partial:
        reasons.append("partial_only_run_not_full_gate")
    return {
        "gate": gate,
        "score": score,
        "score_key": score_key,
        "max_score": maximum,
        "min_score": minimum,
        "gate_status": gate_status,
        "checks_count": len(checks),
        "checks_passed": sum(item["passed"] for item in checks.values()),
        "is_partial": partial,
        "ok": not reasons,
        "reasons": reasons,
    }


def _warn_drop(before: dict, after: dict) -> bool:
    old_max = before["max_score"]
    new_max = after["max_score"]
    if old_max is None:
        old_max = new_max
    if new_max is None:
        new_max = old_max
    if old_max is None or old_max <= 0 or new_max <= 0:
        return False
    diff = before["score"] / old_max - after["score"] / new_max
    # 1.0 - 0.95 is slightly above 0.05 in binary floating point.
    return diff > 0.05 and not math.isclose(diff, 0.05, rel_tol=0, abs_tol=1e-12)


def compare_scorecards(
    baseline: dict, candidate: dict, *, ignored_checks: Iterable[str] = ()
) -> dict:
    """Fail on lost coverage or a lost PASS. Report score changes independently."""
    if isinstance(ignored_checks, str) or not isinstance(ignored_checks, Iterable):
        raise TypeError("ignored_checks must be an iterable of check names")
    ignored = set()
    for name in ignored_checks:
        if not isinstance(name, str):
            raise TypeError("ignored_checks must contain strings")
        ignored.add(name)

    old = normalize_checks(baseline)
    new = normalize_checks(candidate)
    old_names = old.keys() - ignored
    new_names = new.keys() - ignored
    missing = sorted(old_names - new_names)
    regressed, fixed, drops, warnings = [], [], [], []
    for name in sorted(old_names & new_names):
        before, after = old[name], new[name]
        if before["passed"] and not after["passed"]:
            regressed.append(name)
        elif after["passed"] and not before["passed"]:
            fixed.append(name)
        if before["score"] is not None and after["score"] is not None:
            if after["score"] < before["score"]:
                drops.append((name, before["score"], after["score"]))
            if _warn_drop(before, after):
                warnings.append(name)

    return {
        "ok": not missing and not regressed,
        "baseline_count": len(old_names),
        "candidate_count": len(new_names),
        "missing_in_candidate": missing,
        "regressed_pass_to_fail": regressed,
        "fixed_fail_to_pass": fixed,
        "score_drop": drops,
        "score_drop_warn": warnings,
        "added_in_candidate": sorted(new_names - old_names),
    }
