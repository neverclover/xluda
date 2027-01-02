"""CPU reference for module target resolution, fatbin selection and function data.

Inputs are snapshots supplied by the caller. No process, environment, driver or
thread state is read. The fatbin ranking arch can differ from the PTX directive.

Use resolve_target_from_snapshot, parse_ptx_meta_fields, function_attribute_read_v1
and validate_*_spec for the C++ contract. The earlier policy, text and strict
measurement helpers remain available to callers of the original model.
"""

import re
from copy import deepcopy


SUPPORTED_TARGET_SM = (61, 70, 75, 80, 86, 87, 89, 90)
MATCH_KIND_CODES = {"exact": 1, "below": 2, "above": 3, "arch0": 4, "fallback_first": 5}
_INT32_MAX = (1 << 31) - 1
_UINT32_MAX = (1 << 32) - 1


def design_schema_version() -> str:
    return "p13b-v1"


def _integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be a non-bool int >= {minimum}")
    return int(value)


def _bounded(value, name: str, minimum: int, maximum: int) -> int:
    value = _integer(value, name, minimum)
    if value > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return value


def resolve_target_from_snapshot(
    explicit_sm, has_explicit, env_sm, has_env, tls_sm, has_tls, cc_sm,
) -> tuple[int, int]:
    """Model a770_target_resolve_sm_pure. ValueError maps to status 1, no writes.

    Flags are plain integer bits. Validate both active bounded inputs before
    arbitration. Parsed env and positive effective CC bypass the policy table
    and the 30..120 check. Inactive explicit and TLS slots are ignored.
    """
    for flag in (has_explicit, has_env, has_tls):
        if type(flag) is not int or flag not in (0, 1):
            raise ValueError("presence flags must be integer 0 or 1")
    if isinstance(env_sm, bool) or not isinstance(env_sm, int):
        raise ValueError("env_sm must be a non-bool int")
    cc_sm = _integer(cc_sm, "cc_sm", 1)
    if has_explicit:
        explicit_sm = _bounded(explicit_sm, "explicit_sm", 30, 120)
    if has_tls:
        tls_sm = _bounded(tls_sm, "tls_sm", 30, 120)
    if has_explicit:
        return explicit_sm, 1
    if has_env:
        return int(env_sm), 2
    if has_tls:
        return tls_sm, 3
    return cc_sm, 4


def select_ptx_entry(entries: list[dict], target_sm: int) -> dict | None:
    """Mirror select_best_ptx_entry. A tie keeps the first input, ignoring id.

    selected_arch is the ranking field entry_arch. Get the text architecture
    separately from parse_ptx_meta_fields(entry_text)[1]. MATCH_KIND_CODES maps
    match_kind to a770_test_select_ptx_entry_v1, whose empty result is (-1, 0).
    """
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


def _visible_ptx(ptx_text: str) -> str:
    if not isinstance(ptx_text, str):
        raise ValueError("ptx_text must be a str")
    return _HIDDEN.sub(_mask_ptx, ptx_text.removeprefix("\ufeff").partition("\0")[0])


def parse_ptx_metadata(ptx_text: str) -> dict:
    """Original strict text API, requiring a complete version and sm_N token.

    Preserve numeric spelling in version_text and the sm_ prefix in target_text.
    Invalid or missing fields are independently unavailable.
    """
    text = _visible_ptx(ptx_text)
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


_VERSION_DIRECTIVE = re.compile(r"(?<!\S)\.version(?=[\s,;]|\Z)")
_VERSION_FIELDS = re.compile(r"[ \t]+([0-9]+)(?:\.([0-9]*))?")
_TARGET_PREFIX = re.compile(r"[ \t]+sm_([0-9]+)")


def _decimal_field(digits: str) -> int:
    # Reject oversized fields before conversion, including on very long lines.
    digits = digits.lstrip("0") or "0"
    return int(digits) if len(digits) <= 10 else _INT32_MAX + 1


def parse_ptx_meta_fields(ptx_text: str) -> tuple[int, int]:
    """Model a770_ptx_parse_metadata on the selected PTX body.

    Ignore comments, quoted strings and bytes after NUL. Use the first visible
    directive of each kind. As in fatbin_parser.cpp, major*10+minor gives 85
    for 8.5 and 102 for 10.02. Missing minor means zero. The first same-line
    target operand must start with sm_ within 64 bytes of .target. Its decimal
    prefix gives 90 for sm_90a. Missing or unrepresentable int32 fields give 0.
    """
    text = _visible_ptx(ptx_text)
    version = arch = 0
    directive = _VERSION_DIRECTIVE.search(text)
    if directive:
        fields = _VERSION_FIELDS.match(text, directive.end())
        if fields:
            version = _decimal_field(fields[1]) * 10 + _decimal_field(fields[2] or "")
    directive = _TARGET.search(text)
    if directive:
        operand = _TARGET_PREFIX.match(text, directive.end())
        if operand and operand.start(1) - len("sm_") - directive.start() <= 64:
            arch = _decimal_field(operand[1])
    return (version if version <= _INT32_MAX else 0, arch if arch <= _INT32_MAX else 0)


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

    This is the original eight-target policy model. C++ v1 has no rules or
    policy default. Use resolve_target_from_snapshot for its four sources.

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
    """Original strict measurements API. local_bytes already includes spill.

    A missing measurement gives 801, an invalid int or range gives 1.
    Use function_attribute_read_v1 for cuFuncGetAttribute's compatibility values.
    """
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
    low, high = (-1, 100) if attrib == 9 else (0, _INT32_MAX)
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        return {"ok": False, "error_code": 1, "value": None}
    return {"ok": True, "error_code": 0, "value": value}


def function_attribute_read_v1(attrib: int, info: dict) -> dict:
    """cuFuncGetAttribute after handle validation and any required compilation.

    Use NvcudaFunction field names and the module's selected_ptx_version.
    Model the Windows uint32 sum and int cast for private plus spill bytes.
    """
    if not isinstance(info, dict):
        raise ValueError("info must be a dict")
    if isinstance(attrib, bool) or not isinstance(attrib, int) or not 0 <= attrib <= 9:
        return {"ok": False, "error_code": 1, "value": None}

    def field(key):
        return _bounded(info.get(key, 0), key, 0, _UINT32_MAX)

    if attrib == 0:
        value = field("max_wg_size") or 1024
    elif attrib == 1:
        value = field("local_mem_bytes")
    elif attrib == 3:
        value = field("private_mem_bytes") + field("spill_mem_bytes")
    elif attrib == 5:
        value = field("selected_ptx_version") or 80
    elif attrib == 8:
        value = field("max_dynamic_smem")
    elif attrib == 9:
        value = _bounded(info.get("preferred_smem_carveout", -1), "carveout", -1, 100)
    else:
        value = {2: 0, 4: 32, 6: 86, 7: 0}[attrib]
    value &= _UINT32_MAX
    if value > _INT32_MAX:
        value -= 1 << 32
    return {"ok": True, "error_code": 0, "value": value}


def validate_slm_spec(static_slm: int, dyn_smem: int, max_dynamic_smem: int, hw_slm: int) -> int:
    """a770_target_validate_launch_slm_pure with uint32 inputs and widened sum."""
    for name, value in (("static_slm", static_slm), ("dyn_smem", dyn_smem),
                        ("max_dynamic_smem", max_dynamic_smem), ("hw_slm", hw_slm)):
        _bounded(value, name, 0, _UINT32_MAX)
    return int(static_slm > hw_slm or dyn_smem > max_dynamic_smem or static_slm + dyn_smem > hw_slm)


def validate_launch_attrs_spec(
    items: list[dict] | None, num_attrs: int, hint_out: list[int] | None = None,
) -> int:
    """Model a770_inline_validate_launch_attrs and its two-argument pure export.

    The first num_attrs rows describe 72-byte records. Bad Python types,
    including bool or non-int ids, and unencodable values raise ValueError.
    Only success writes hint_out[0] (appending if empty), even for count zero.
    Hint ids are {1, 8, 14}. A trivial cluster is equivalent and counts as zero.
    Any error, including 1 or 801 after earlier hints, leaves hint_out intact.
    """
    num_attrs = _integer(num_attrs, "num_attrs")
    if hint_out is not None and not isinstance(hint_out, list):
        raise ValueError("hint_out must be a list or None")
    if items is not None and not isinstance(items, list):
        raise ValueError("items must be a list or None")
    if num_attrs == 0:
        if hint_out is not None:
            hint_out[:1] = [0]
        return 0
    if num_attrs > 32 or items is None:
        return 1
    if len(items) < num_attrs:
        raise ValueError("too few launch attribute records")

    hints = 0
    for i in range(num_attrs):
        item = items[i]
        if not isinstance(item, dict):
            raise ValueError("each launch attribute must be a dict")
        kind = item.get("id")
        if isinstance(kind, bool) or not isinstance(kind, int):
            raise ValueError("id must be a non-bool int")
        i0 = _bounded(item.get("i0", 0), "i0", -(1 << 31), _INT32_MAX)
        xyz = tuple(_bounded(item.get(key, 0), key, 0, _UINT32_MAX) for key in ("u0", "u1", "u2"))
        if kind == 0:
            continue
        if kind in (1, 8, 14):
            if kind == 14 and not -1 <= i0 <= 100:
                return 1
            hints += 1
        elif kind == 4:
            if 0 in xyz:
                return 1
            if xyz != (1, 1, 1):
                return 801
        elif 0 <= kind <= 14:
            return 801
        else:
            return 1

    if hint_out is not None:
        hint_out[:1] = [hints]
    return 0
