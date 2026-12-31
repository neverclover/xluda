"""Validate release capability matrices for ROADMAP.md Principle 5 (Never-Silent-Wrong).

This module operates on decoded JSON only. Source-level stub checks belong to
scripts/audit_semantic_tiers.py. Pass a schema_version of 1 and a capabilities
list, with one entry per public API. API names are stripped and case sensitive.

validate_matrix(matrix: dict) -> dict
    Return ok, errors, warnings, entry_count and tier_counts. Invalid JSON
    shapes produce diagnostics. Entry codes identify an API after a colon or
    use a zero-based index when the API cannot be identified. entry_count
    counts all dictionary entries, including duplicates and invalid entries.
    Each recognized tier contributes to its count even on an invalid entry.

    Tier 1 (semantically exact) needs evidence_tests and forbids caveats.
    Tier 2 (documented safe emulation / hint) needs evidence_tests,
    semantic_caveats and an opt_out_env string. Both required lists must
    contain one or more nonblank strings. Tier 3 (explicitly unsupported)
    needs unsupported_reason and error_behavior and forbids an opt_out_env.
    For Tier 3, evidence_tests and semantic_caveats may be omitted or empty.
    Every element in either list must still be a nonblank string.
    The default status is implemented. Tier 3 with implemented is valid when
    the shim explicitly returns NOT_SUPPORTED or raises ValueError. Tests of
    that error are allowed. Planned Tier 3 warns, while planned Tier 1 fails.

diff_matrices(baseline: dict, candidate: dict) -> dict
    Each input must be a dictionary with a capabilities list or the function
    raises ValueError. Skip entries without a usable API. For duplicates the last
    entry wins. Compare tiers only when both are known. Run validation as a
    separate gate since a missing Tier 2 opt-out must remain visible in diffs.
    A removed API, a higher numeric tier or a lost opt-out on a continuing
    Tier 2 API blocks the diff. All lists are sorted by API. Changes use
    {api, from, to} records. opt_out_changes reports nonempty replacements.
    notes_added lists shared APIs gaining at least one distinct nonblank
    note in the optional notes field (a string or list of strings).

Given two decoded JSON matrices, keep all three reports for release review.
    import json
    from tools.api_contract_matrix import diff_matrices, validate_matrix

    reports = [validate_matrix(previous), validate_matrix(current),
               diff_matrices(previous, current)]
    can_release = all(report["ok"] for report in reports)
    audit_json = json.dumps(reports, allow_nan=False)

Run the offline CPU suite from the repository root with
    python -B -m unittest discover -s tests/runtime_reliability -p "test_api_contract_matrix.py" -v
Append -k MatrixBoundaryTests for boundary and performance tests only. The
0.5-second limit covers validation of both 1,000-API matrices and their diff,
excluding fixture construction and JSON serialization.
"""

SCHEMA_VERSION = 1
VALID_TIERS = ("tier1_exact", "tier2_emulation", "tier3_unsupported")
VALID_STATUSES = ("implemented", "partial", "planned")
RANK = {"tier3_unsupported": 3, "tier2_emulation": 2, "tier1_exact": 1}


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _text_list(value: object, *, allow_empty: bool = False) -> bool:
    return (
        isinstance(value, list)
        and (allow_empty or bool(value))
        and all(_text(item) for item in value)
    )


def _check_contract(
    entry: dict, location: str, errors: list[str], warnings: list[str]
) -> None:
    tier = entry.get("tier")
    status = entry.get("status", "implemented")
    if status not in VALID_STATUSES:
        errors.append(f"invalid_status:{location}")

    if tier == "tier1_exact":
        if not _text_list(entry.get("evidence_tests")):
            errors.append(f"tier1_requires_evidence_tests:{location}")
        if entry.get("semantic_caveats"):
            errors.append(f"tier1_cannot_have_semantic_caveats:{location}")
        if status == "planned":
            errors.append(f"planned_api_cannot_be_tier1_exact:{location}")
    elif tier == "tier2_emulation":
        if not _text(entry.get("opt_out_env")):
            errors.append(f"tier2_requires_opt_out_env:{location}")
        if not _text_list(entry.get("semantic_caveats")):
            errors.append(f"tier2_requires_semantic_caveats:{location}")
        if not _text_list(entry.get("evidence_tests")):
            errors.append(f"tier2_requires_evidence_tests:{location}")
    elif tier == "tier3_unsupported":
        for field in ("evidence_tests", "semantic_caveats"):
            if field in entry and not _text_list(entry[field], allow_empty=True):
                errors.append(f"tier3_invalid_{field}:{location}")
        if not _text(entry.get("unsupported_reason")):
            errors.append(f"tier3_requires_unsupported_reason:{location}")
        if not _text(entry.get("error_behavior")):
            errors.append(f"tier3_requires_error_behavior:{location}")
        opt_out = entry.get("opt_out_env")
        if opt_out and (not isinstance(opt_out, str) or opt_out.strip()):
            errors.append(f"tier3_must_not_declare_opt_out_env:{location}")
        if status == "planned":
            warnings.append(f"tier3_status_planned:{location}")


def validate_matrix(matrix: dict) -> dict:
    """Collect all schema violations and count dictionary entries by tier."""
    errors = []
    warnings = []
    counts = dict.fromkeys(VALID_TIERS, 0)
    result = {
        "ok": False,
        "errors": errors,
        "warnings": warnings,
        "entry_count": 0,
        "tier_counts": counts,
    }
    if not isinstance(matrix, dict):
        errors.append("matrix_not_dict")
        return result

    version = matrix.get("schema_version")
    if type(version) is not int or version != SCHEMA_VERSION:
        errors.append("unsupported_schema_version")
    entries = matrix.get("capabilities")
    if not isinstance(entries, list):
        errors.append("capabilities_not_list")
        return result

    seen = set()
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"entry_not_dict_at_{index}")
            continue
        result["entry_count"] += 1
        api = _text(entry.get("api"))
        if not api:
            errors.append(f"invalid_api_at_{index}")
        elif api in seen:
            errors.append(f"duplicate_api:{api}")
        else:
            seen.add(api)

        location = api or f"at_{index}"
        tier = entry.get("tier")
        if tier in VALID_TIERS:
            counts[tier] += 1
        else:
            errors.append(f"invalid_tier:{location}")
        _check_contract(entry, location, errors, warnings)

    result["ok"] = not errors
    return result


def _index(matrix: dict, name: str) -> dict[str, dict]:
    if not isinstance(matrix, dict) or not isinstance(matrix.get("capabilities"), list):
        raise ValueError(f"{name} must be a dict with a capabilities list")

    entries = {}
    for entry in matrix["capabilities"]:
        if isinstance(entry, dict):
            api = _text(entry.get("api"))
            if api:
                entries[api] = entry
    return entries


def _notes(entry: dict) -> set[str]:
    notes = entry.get("notes", [])
    if not isinstance(notes, list):
        notes = [notes]
    return {text for note in notes if (text := _text(note))}


def diff_matrices(baseline: dict, candidate: dict) -> dict:
    """Audit API removals, semantic tier changes and loss of Tier 2 opt-outs."""
    before = _index(baseline, "baseline")
    after = _index(candidate, "candidate")
    added = sorted(after.keys() - before.keys())
    removed = sorted(before.keys() - after.keys())
    changes = []
    promotions = []
    regressions = []
    lost_opt_outs = []
    opt_out_changes = []
    notes_added = []

    for api in sorted(before.keys() & after.keys()):
        old, new = before[api], after[api]
        if _notes(new) - _notes(old):
            notes_added.append(api)

        old_tier, new_tier = old.get("tier"), new.get("tier")
        if old_tier not in VALID_TIERS or new_tier not in VALID_TIERS:
            continue
        if old_tier != new_tier:
            change = {"api": api, "from": old_tier, "to": new_tier}
            changes.append(change)
            if RANK[new_tier] > RANK[old_tier]:
                regressions.append(change)
            else:
                promotions.append(change)
        elif old_tier == "tier2_emulation":
            old_opt = _text(old.get("opt_out_env"))
            new_opt = _text(new.get("opt_out_env"))
            if old_opt and not new_opt:
                lost_opt_outs.append(api)
            elif old_opt and old_opt != new_opt:
                opt_out_changes.append({"api": api, "from": old_opt, "to": new_opt})

    return {
        "added_apis": added,
        "removed_apis": removed,
        "tier_changes": changes,
        "tier_promotions": promotions,
        "tier_regressions": regressions,
        "opt_out_removed_on_tier2": lost_opt_outs,
        "opt_out_changes": opt_out_changes,
        "notes_added": notes_added,
        "ok": not regressions and not removed and not lost_opt_outs,
    }
