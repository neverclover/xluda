"""Check PTX metadata against XLUDA's A770 sm_86 compatibility policy.

This offline gate implements ROADMAP.md Principle 1 (default sm_86 identity)
and Principle 5 (explicit unsupported diagnostics). Callers supply the PTX
.version, individual .target names and feature tags decoded from instructions.
The gate does no PTX scanning, compilation or device probing.

Public API
    parse_version_tuple(s: str) -> tuple[int, int]
        Parse two decimal components, so 8.10 compares greater than 8.9.
    parse_sm_target(t: str) -> int
        Accept sm_N and compute_N. Optional a/f suffixes use the base SM
        number. Callers must still tag architecture-specific instructions.
    check_ptx_compatibility(*, version: str | tuple[int, int],
        targets: Iterable[str], feature_tags: Iterable[str] = (),
        max_ptx_isa_version: tuple[int, int] = (9, 0),
        feature_rules: dict | None = None,
        unknown_feature_policy: str = "reject") -> dict

The configurable ISA ceiling (9, 0) describes frontend parsing capacity.
Hardware checks independently require at least one target, every target
at or below SM 86, and each feature supported on the device. Versions below
7.0 produce a warning. Unknown tags reject unless explicitly set to "warn".
An explicit feature_rules dict replaces the whole policy, including when empty.
Each entry needs a positive integer min_sm and a class in SUPPORT_CLASSES.

PTX mma.sync for f16/bf16 uses Tier 2 software loops. Native XMX dpas is a
separate direct ESIMD path. dp4a and ordinary SM80 mbarrier conservatively
use Tier 2 pending host/compiler review. Tag cluster operations (including
cluster mbarrier) as thread_block_cluster. The PTX FP8 MMA instruction gate
is independent of the PyTorch _scaled_mm shim's BF16 emulation.

Pass each target separately. For example, a module using only mma.sync
can run via emulation with either of these compatible targets.

    >>> targets = ["compute_86", "sm_80"]
    >>> mma = "tensor_core_mma_sync_f16"
    >>> result = check_ptx_compatibility(version="8.5", targets=targets, feature_tags=[mma])
    >>> result["targets_sm"], result["ok"], result["decision"]
    ([86, 80], True, 'pass_tier2_emulated')

ok grants permission to compile or execute under this policy. A compatible
module without Tier 2 features receives "pass_native". Any blocking reason
yields "reject". Even on rejection, tier2_features and warnings describe
all requested emulation paths. Diagnostics and Tier 2 tags are sorted and
unique, so feature order does not change the result. targets_sm preserves
input order and duplicates. version_parsed contains [major, minor] and
device_sm identifies the device.

    >>> blocked = check_ptx_compatibility(
    ...     version="8.5", targets=targets, feature_tags=["fp8_e4m3_e5m2_mma", mma])
    >>> blocked["ok"], blocked["decision"], blocked["tier2_features"]
    (False, 'reject', ['tensor_core_mma_sync_f16'])

Malformed versions, targets, tags and policies raise ValueError. targets
and feature_tags accept iterables of strings, including generators and
indexed sequences. Scalar strings and non-iterables raise TypeError. Empty
targets produce a missing_target rejection alongside other diagnostics.

Run the full offline CPU suite from the repository root with
    python -B -m unittest discover -s tests/runtime_reliability -p "test_ptx_sm86_gates.py" -v
Append -k TestPtxSm86Boundaries to run only the boundary and permutation
tests. Run these examples with python -B -m doctest tools/ptx_sm86_gates.py.
"""

import re
from collections.abc import Iterable

DEVICE_SM = 86
DEVICE_COMPUTE_CAP = "8.6"
MAX_SUPPORTED_PTX_ISA_VERSION = (9, 0)

SUPPORT_CLASSES = frozenset({"native", "tier2_emulated", "unsupported_on_sm86"})
FEATURE_RULES = {
    "fp16_basic": {
        "min_sm": 70,
        "support_class": "native",
        "note": "Basic FP16 arithmetic",
    },
    "bf16_arith": {
        "min_sm": 80,
        "support_class": "native",
        "note": "BF16 arithmetic on A770",
    },
    "tensor_core_mma_sync_f16": {
        "min_sm": 80,
        "support_class": "tier2_emulated",
        "note": (
            "PTX mma.sync currently lowered via software-emulated loops "
            "(Tier 2), not native XMX dpas"
        ),
    },
    "int8_dp4a": {
        "min_sm": 61,
        "support_class": "tier2_emulated",
        "note": "Conservative dp4a classification pending native lowering review",
    },
    "fp8_e4m3_e5m2_mma": {
        "min_sm": 89,
        "support_class": "unsupported_on_sm86",
        "note": "FP8 E4M3/E5M2 MMA instructions require SM 89 or later",
    },
    "wgmma_hopper": {
        "min_sm": 90,
        "support_class": "unsupported_on_sm86",
        "note": "Hopper warpgroup wgmma.mma_async",
    },
    "thread_block_cluster": {
        "min_sm": 90,
        "support_class": "unsupported_on_sm86",
        "note": "Thread block clusters, mapa and cluster-scoped barriers",
    },
    "cp_async_bulk_tma": {
        "min_sm": 90,
        "support_class": "unsupported_on_sm86",
        "note": "Hopper cp.async.bulk and tensor memory accelerator transfers",
    },
    "cp_async_sm80": {
        "min_sm": 80,
        "support_class": "native",
        "note": "Ordinary cp.async.cg.shared.global copies",
    },
    "mbarrier_sm80": {
        "min_sm": 80,
        "support_class": "tier2_emulated",
        "note": "Non-bulk mbarrier.init/arrive requires host and compiler path review",
    },
}


def parse_version_tuple(s: str) -> tuple[int, int]:
    """Parse an entire PTX major.minor value into integers."""
    if isinstance(s, str):
        match = re.fullmatch(r"(\d+)\.(\d+)", s, re.ASCII)
        if match:
            return int(match[1]), int(match[2])
    raise ValueError(f"Expected PTX version in major.minor form, got {s!r}")


def parse_sm_target(t: str) -> int:
    """Return the base SM number of one target, ignoring an a/f suffix."""
    if isinstance(t, str):
        match = re.fullmatch(r"(?:sm|compute)_(\d+)[af]?", t, re.ASCII)
        if match:
            return int(match[1])
    raise ValueError(f"Expected sm_N or compute_N with optional a/f suffix, got {t!r}")


def _validate_version(value: tuple[int, int], name: str) -> None:
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(type(part) is not int or part < 0 for part in value)
    ):
        raise ValueError(f"{name} must be a pair of nonnegative integers, got {value!r}")


def _validate_rules(rules: dict) -> None:
    if not isinstance(rules, dict):
        raise ValueError("feature_rules must be a dict keyed by feature tag")
    for tag, rule in rules.items():
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"Invalid feature_rules tag {tag!r}")
        if not isinstance(rule, dict):
            raise ValueError(f"Rule for {tag!r} must be a dict")
        min_sm = rule.get("min_sm")
        if type(min_sm) is not int or min_sm <= 0:
            raise ValueError(f"Rule for {tag!r} requires a positive integer min_sm")
        support = rule.get("support_class")
        if not isinstance(support, str) or support not in SUPPORT_CLASSES:
            raise ValueError(f"Invalid support_class for {tag!r} (got {support!r})")


_validate_rules(FEATURE_RULES)


def _strings(values: Iterable[str], name: str) -> Iterable[str]:
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable of separate strings")
    # iter() also accepts indexed sequences that implement only __getitem__.
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise TypeError(f"{name} must be iterable") from exc
    for value in iterator:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Expected a nonempty string in {name}, got {value!r}")
        yield value


def check_ptx_compatibility(
    *,
    version: str | tuple[int, int],
    targets: Iterable[str],
    feature_tags: Iterable[str] = (),
    max_ptx_isa_version: tuple[int, int] = MAX_SUPPORTED_PTX_ISA_VERSION,
    feature_rules: dict | None = None,
    unknown_feature_policy: str = "reject",
) -> dict:
    """Collect all frontend, target and feature diagnostics for one PTX module."""
    if unknown_feature_policy not in ("reject", "warn"):
        raise ValueError("unknown_feature_policy must be 'reject' or 'warn'")
    rules = FEATURE_RULES
    if feature_rules is not None:
        _validate_rules(feature_rules)
        rules = feature_rules

    parsed = parse_version_tuple(version) if isinstance(version, str) else version
    _validate_version(parsed, "version")
    _validate_version(max_ptx_isa_version, "max_ptx_isa_version")
    reasons: set[str] = set()
    warnings: set[str] = set()
    tier2_features: set[str] = set()
    if parsed > max_ptx_isa_version:
        reasons.add("ptx_isa_version_above_frontend_limit")
    if parsed < (7, 0):
        warnings.add("very_old_ptx_isa_version")

    targets_sm = []
    for target in _strings(targets, "targets"):
        sm = parse_sm_target(target)
        targets_sm.append(sm)
        if sm > DEVICE_SM:
            reasons.add(f"target_sm_above_device_sm86:{target}")
    if not targets_sm:
        reasons.add("missing_target")

    for tag in _strings(feature_tags, "feature_tags"):
        if tag not in rules:
            diagnostics = reasons if unknown_feature_policy == "reject" else warnings
            diagnostics.add(f"unknown_feature_tag:{tag}")
            continue

        rule = rules[tag]
        if rule["min_sm"] > DEVICE_SM:
            reasons.add(f"feature_requires_higher_sm:{tag}")
        if rule["support_class"] == "unsupported_on_sm86":
            reasons.add(f"unsupported_feature_on_sm86:{tag}")
        elif rule["support_class"] == "tier2_emulated":
            tier2_features.add(tag)
            warnings.add(f"tier2_emulation_not_native:{tag}")

    if reasons:
        decision = "reject"
    elif tier2_features:
        decision = "pass_tier2_emulated"
    else:
        decision = "pass_native"
    return {
        "ok": decision != "reject",
        "decision": decision,
        "reasons": sorted(reasons),
        "warnings": sorted(warnings),
        "tier2_features": sorted(tier2_features),
        "device_sm": DEVICE_SM,
        "version_parsed": list(parsed),
        "targets_sm": targets_sm,
    }
