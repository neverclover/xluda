"""CPU reference for module target resolution, fatbin selection and function data.

Inputs are snapshots supplied by the caller. No process, environment, driver or
thread state is read. The fatbin ranking arch can differ from the PTX directive.
"""

import re
from copy import deepcopy


SUPPORTED_TARGET_SM = (61, 70, 75, 80, 86, 87, 89, 90)


def design_schema_version() -> str:
    return "p13b-v1"


def _integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be a non-bool int >= {minimum}")
    return int(value)


def select_ptx_entry(entries: list[dict], target_sm: int) -> dict | None:
    """Mirror select_best_ptx_entry. A tie keeps the first input, ignoring id."""
    target_sm = _integer(target_sm, "target_sm", 30)
    if not isinstance(entries, list):
        raise ValueError("entries must be a list")
    if not entries:
        return None

    best = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("each entry must be a dict")
        arch = _integer(entry.get("arch"), "arch")
        version = _integer(entry.get("ptx_ver"), "ptx_ver")
        if arch == 0:
            kind = "arch0"
        elif arch == target_sm:
            kind = "exact"
        elif arch < target_sm:
            kind = "below"
        else:
            kind = "above"
        rank = (-arch if kind == "above" else arch, version)
        if kind not in best or rank > best[kind][0]:
            best[kind] = (rank, entry)

    for kind in ("exact", "below", "above", "arch0"):
        if kind in best:
            chosen = best[kind][1]
            break
    else:
        # Defensive C++ fallback. Every valid non-empty input fills a bucket.
        kind, chosen = "fallback_first", entries[0]
    return {
        "entry": deepcopy(chosen),
        "selected_arch": int(chosen["arch"]),
        "requested_target_sm": target_sm,
        "is_exact": chosen["arch"] == target_sm,
        "match_kind": kind,
    }


# A directive inside a comment or .file string cannot describe the module.
_HIDDEN = re.compile(r'//[^\r\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*"', re.DOTALL)
_VERSION = re.compile(r"(?<!\S)\.version[ \t]+([0-9]+)\.([0-9]+)(?=[\s;\0]|\Z)")
_TARGET = re.compile(r"(?<!\S)\.target(?=[\s,;\0]|\Z)")
_SM = re.compile(r"[ \t]+(sm_([0-9]+))(?=[\s,;\0]|\Z)")


def _mask_ptx(match: re.Match) -> str:
    text = match.group()
    if text.startswith('"'):
        return '""'
    return "\n" if "\n" in text or "\r" in text else " "


def parse_ptx_metadata(ptx_text: str) -> dict:
    """Read the first version and only the first operand of the first .target.

    Preserve numeric spelling in version_text and the sm_ prefix in target_text.
    Invalid or missing fields are independently unavailable.
    """
    if not isinstance(ptx_text, str):
        raise ValueError("ptx_text must be a str")
    text = _HIDDEN.sub(_mask_ptx, ptx_text.removeprefix("\ufeff"))
    version = _VERSION.search(text)
    directive = _TARGET.search(text)
    target = _SM.match(text, directive.end()) if directive else None
    ptx_version = version_text = target_arch = target_text = None
    if version:
        try:
            ptx_version = int(version[1]) * 10 + int(version[2])
            version_text = f"{version[1]}.{version[2]}"
        except ValueError:  # Decimal input exceeds Python's conversion limit.
            pass
    if target:
        try:
            target_arch = int(target[2])
            target_text = target[1]
        except ValueError:
            pass
    return {
        "ptx_version": ptx_version,
        "version_text": version_text,
        "target_arch": target_arch,
        "target_text": target_text,
    }


def _validate_target(value, name: str) -> None:
    if _integer(value, name) not in SUPPORTED_TARGET_SM:
        raise ValueError(f"unsupported {name}")


def _validate_rules(rules: list[dict]) -> None:
    if not isinstance(rules, list):
        raise ValueError("rules must be a list")
    seen = set()
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("each rule must be a dict")
        rule_id = rule.get("id")
        if not isinstance(rule_id, str) or not rule_id or rule_id in seen:
            raise ValueError("rule id must be a unique non-empty str")
        seen.add(rule_id)
        _validate_target(rule.get("target_sm"), "rule target_sm")
        if not isinstance(rule.get("enabled", True), bool):
            raise ValueError("enabled must be a bool")
        for key in ("match_library", "module_sha256_prefix"):
            if not isinstance(rule.get(key, ""), str):
                raise ValueError(f"{key} must be a str")


def resolve_module_target(
    *,
    explicit_target_sm=None,
    user_env_target_sm=None,
    tls_target_sm=None,
    rules=None,
    module_library="",
    module_sha256="",
    default_policy_target_sm=None,
    device_cc_sm=86,
    legacy_auto_profile_sm=None,
) -> dict:
    """Resolve explicit_arg > user_env > tls_context > module_rule > policy_default.

    Validate all non-None candidates, the required device CC and every rule
    target (even disabled or shadowed ones) before selection. Invalid inputs
    raise ValueError. None and [] enable no rules. As in module_target_sm_policy,
    matched_rule_id records the first matching rule even under an override.

    Unlike its device_cc_fallback, legacy_fallback first uses a supplied
    legacy_auto_profile_sm to preserve the existing process profiles, then
    device_cc_sm. Supply a profile only if the legacy CC policy would apply it
    (no explicit CC or unified profile). Never infer a profile from the library.
    """
    overrides = (
        ("explicit_arg", explicit_target_sm),
        ("user_env", user_env_target_sm),
        ("tls_context", tls_target_sm),
    )
    _validate_target(device_cc_sm, "device_cc_sm")
    for name, value in overrides + (
        ("policy_default", default_policy_target_sm),
        ("legacy_auto_profile_sm", legacy_auto_profile_sm),
    ):
        if value is not None:
            _validate_target(value, name)
    if not isinstance(module_library, str) or not isinstance(module_sha256, str):
        raise ValueError("module_library and module_sha256 must be strings")
    if rules is None:
        rules = []
    _validate_rules(rules)

    library, digest = module_library.lower(), module_sha256.lower()
    matched_id = matched_target = None
    for rule in rules:
        if (rule.get("enabled", True)
                and rule.get("match_library", "").lower() in library
                and digest.startswith(rule.get("module_sha256_prefix", "").lower())):
            matched_id, matched_target = rule["id"], rule["target_sm"]
            break

    fallback = legacy_auto_profile_sm if legacy_auto_profile_sm is not None else device_cc_sm
    candidates = overrides + (
        (f"module_rule:{matched_id}", matched_target),
        ("policy_default", default_policy_target_sm),
        ("legacy_fallback", fallback),
    )
    source, selected = next((name, sm) for name, sm in candidates if sm is not None)
    return {
        "selected_target_sm": int(selected),
        "source": source,
        "device_cc_sm": int(device_cc_sm),
        "matched_rule_id": matched_id,
    }


def function_attribute_read(attrib: int, info: dict) -> dict:
    """Model strict get semantics. Missing measurements give NOT_SUPPORTED."""
    if not isinstance(info, dict):
        raise ValueError("info must be a dict")
    if isinstance(attrib, bool) or not isinstance(attrib, int) or not 0 <= attrib <= 9:
        return {"ok": False, "error_code": 1, "value": None}
    values = (
        info.get("max_threads"),
        info.get("static_slm"),
        0,
        info.get("local_bytes"),
        info.get("num_regs"),
        info.get("ptx_version"),
        info.get("binary_version", info.get("selected_ptx_arch")),
        0,
        info.get("max_dynamic_smem"),
        info.get("carveout"),
    )
    value = values[attrib]
    if value is None:
        return {"ok": False, "error_code": 801, "value": None}
    return {"ok": True, "error_code": 0, "value": value}
