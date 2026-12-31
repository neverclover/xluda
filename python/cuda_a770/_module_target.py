"""Resolve and audit per-module PTX targets (ROADMAP Phase 1, P1.3b).

device_compute_cap() -> tuple[int, int] always returns (8, 6). A module's
compilation target never changes the reported device capability. This module
does no device I/O, process detection, implicit environment access or TLS mutation.

* parse_sm_value(v: int | str) -> int accepts an integer or a decimal string
  with an optional sm_ or compute_ prefix. Surrounding whitespace and leading
  zeros are allowed. Only 80, 86 and 89 are valid targets.
* ModuleTargetRule(rule_id, module_sha256=None, symbol_prefix=None,
  target_sm=86, issue_ref="", enabled=True) describes a reviewed exception.
  Supply at least one selector and preferably an issue_ref for review.
  A SHA is exactly 64 hex digits, normalized to lowercase. Prefix matching
  is literal and case-sensitive. A symbol equal to the prefix matches.
  When both selectors are present, both must match (AND). Enabled rules
  for one SHA must agree on the target.
* ModuleTargetPolicy(rules=(), *, env=None) snapshots the rules and reads
  the switch only from the supplied mapping. Pass env=os.environ explicitly
  to opt in to the process setting. CUDA_A770_MODULE_TARGET_DISABLE values
  1, true, on and yes (case-insensitive) force 86 even over explicit_sm.
* policy.resolve_target_sm(*, module_sha256=None, kernel_symbol=None,
  explicit_sm=None, exe_name=None) -> dict returns a JSON-ready decision with its
  source, rule ID, input identifiers and device capability. Pass the caller's
  RAII/TLS target as explicit_sm. With the switch off, priority is explicit
  target, SHA rules (including any required prefix), prefix-only rules, then
  86. For identical or overlapping prefixes within a group, the first
  matching enabled rule in declaration order wins. Empty lookup identifiers
  do not match. exe_name is recorded solely for diagnostics.
* audit_policy_report(decisions: Iterable[dict]) -> dict counts sources,
  lists non-86 decisions in input order and checks that all device
  capabilities are [8, 6].

Invalid targets, selectors and SHA conflicts raise ValueError. Other type
errors raise TypeError. Missing decision fields raise KeyError. The switch
bypasses explicit target parsing, but audit identifiers must still be valid.

Threads can share a policy for read-only lookups. Each call returns its own
decision dict and device capability list. For example,

>>> rule = ModuleTargetRule("reviewed", symbol_prefix="_ZN", target_sm=80)
>>> policy = ModuleTargetPolicy([rule])
>>> policy.resolve_target_sm(kernel_symbol="_ZN")["source"]
'rule_symbol:reviewed'
>>> policy.resolve_target_sm(kernel_symbol="_ZN", explicit_sm=" sm_89 ")["target_sm"]
89

Run the CPU-only suite from the repository root with
python -B -m unittest discover -s tests/runtime_reliability -p "test_module_target.py" -v
Append -k ModuleTargetBoundaryTests to run just the boundary and 32-thread tests.
"""

import re
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Final


UNIFIED_DEFAULT_SM: Final = 86
DEVICE_COMPUTE_CAP: Final = (8, 6)
ALLOWED_MODULE_TARGET_SMS: Final = frozenset({80, 86, 89})
_SM_WIDTH: Final = len(str(max(ALLOWED_MODULE_TARGET_SMS)))


def device_compute_cap() -> tuple[int, int]:
    """Return the fixed device capability independently of module policy."""
    return DEVICE_COMPUTE_CAP


def parse_sm_value(v: int | str) -> int:
    """Normalize an allowed PTX target or raise ValueError."""
    if isinstance(v, str):
        match = re.fullmatch(r"(?:sm_|compute_)?(\d+)", v.strip())
        if match is None:
            raise ValueError(f"invalid target_sm format: {v!r}")
        digits = match.group(1)
        # Bound the conversion even for padding longer than Python's int limit.
        # Check all excess digits so an unsupported target cannot be truncated.
        if len(digits) > _SM_WIDTH:
            if any(int(digit) for digit in digits[:-_SM_WIDTH]):
                raise ValueError("target_sm exceeds the allowed range")
            digits = digits[-_SM_WIDTH:]
        v = int(digits)
    if (
        isinstance(v, bool)
        or not isinstance(v, int)
        or v not in ALLOWED_MODULE_TARGET_SMS
    ):
        raise ValueError(f"target_sm must be 80, 86 or 89, got {v!r}")
    return v


def _normalize_sha256(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", value):
        raise ValueError("module_sha256 must contain exactly 64 hexadecimal digits")
    return value.lower()


@dataclass(frozen=True)
class ModuleTargetRule:
    """A reviewed target override. Include issue_ref when available."""

    rule_id: str
    module_sha256: str | None = None
    symbol_prefix: str | None = None
    target_sm: int = UNIFIED_DEFAULT_SM
    issue_ref: str = ""
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("rule_id must be a nonempty string")
        if self.module_sha256 is None and self.symbol_prefix is None:
            raise ValueError("a rule requires module_sha256 or symbol_prefix")
        if self.module_sha256 is not None:
            sha = _normalize_sha256(self.module_sha256)
            object.__setattr__(self, "module_sha256", sha)
        if self.symbol_prefix is not None and (
            not isinstance(self.symbol_prefix, str) or not self.symbol_prefix.strip()
        ):
            raise ValueError("symbol_prefix must be a nonempty string")
        if not isinstance(self.issue_ref, str):
            raise TypeError("issue_ref must be a string")
        if not isinstance(self.enabled, bool):
            raise TypeError("enabled must be a boolean")
        object.__setattr__(self, "target_sm", parse_sm_value(self.target_sm))


class ModuleTargetPolicy:
    """Resolve caller-provided context against an ordered copy of reviewed rules."""

    def __init__(
        self,
        rules: Iterable[ModuleTargetRule] = (),
        *,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if env is None:
            env = {}
        if not isinstance(env, Mapping):
            raise TypeError("env must be a mapping or None")
        switch = env.get("CUDA_A770_MODULE_TARGET_DISABLE", "")
        if not isinstance(switch, str):
            raise TypeError("CUDA_A770_MODULE_TARGET_DISABLE must be a string")
        self.disabled = switch.lower() in {"1", "true", "on", "yes"}

        self._rules = list(rules)
        first_by_sha: dict[str, ModuleTargetRule] = {}
        for rule in self._rules:
            if not isinstance(rule, ModuleTargetRule):
                raise TypeError("rules must contain ModuleTargetRule instances")
            if rule.enabled and rule.module_sha256 is not None:
                first = first_by_sha.setdefault(rule.module_sha256, rule)
                if first.target_sm != rule.target_sm:
                    raise ValueError(
                        f"conflicting targets for module_sha256 {rule.module_sha256}: "
                        f"{first.rule_id} requests {first.target_sm}, "
                        f"{rule.rule_id} requests {rule.target_sm}"
                    )

    def _match_rule(
        self, module_sha256: str | None, kernel_symbol: str | None
    ) -> ModuleTargetRule | None:
        if module_sha256:
            for rule in self._rules:
                if not rule.enabled or rule.module_sha256 != module_sha256:
                    continue
                if rule.symbol_prefix is None or (
                    kernel_symbol and kernel_symbol.startswith(rule.symbol_prefix)
                ):
                    return rule

        # A failed SHA constraint must never fall through as a prefix-only match.
        if kernel_symbol:
            for rule in self._rules:
                if (
                    rule.enabled
                    and rule.module_sha256 is None
                    and rule.symbol_prefix is not None
                    and kernel_symbol.startswith(rule.symbol_prefix)
                ):
                    return rule
        return None

    def resolve_target_sm(
        self,
        *,
        module_sha256: str | None = None,
        kernel_symbol: str | None = None,
        explicit_sm: int | str | None = None,
        exe_name: str | None = None,
    ) -> dict:
        """Resolve one target and return a fresh audit record for this call."""
        if module_sha256 is not None and module_sha256 != "":
            module_sha256 = _normalize_sha256(module_sha256)
        if kernel_symbol is not None and not isinstance(kernel_symbol, str):
            raise TypeError("kernel_symbol must be a string or None")
        if exe_name is not None and not isinstance(exe_name, str):
            raise TypeError("exe_name must be a string or None")

        rule = None
        target_sm = UNIFIED_DEFAULT_SM
        if self.disabled:
            source = "kill_switch_default"
        elif explicit_sm is not None:
            target_sm = parse_sm_value(explicit_sm)
            source = "explicit_context"
        else:
            rule = self._match_rule(module_sha256, kernel_symbol)
            if rule is None:
                source = "unified_default"
            else:
                target_sm = rule.target_sm
                kind = "sha256" if rule.module_sha256 is not None else "symbol"
                source = f"rule_{kind}:{rule.rule_id}"

        return {
            "target_sm": target_sm,
            "source": source,
            "rule_id": rule.rule_id if rule is not None else None,
            "device_compute_cap": list(device_compute_cap()),
            "module_sha256": module_sha256,
            "kernel_symbol": kernel_symbol,
            "exe_name": exe_name,
        }


def audit_policy_report(decisions: Iterable[dict]) -> dict:
    """Summarize decisions in one pass. An empty input has uniform device CC."""
    by_source = Counter()
    exceptions = []
    uniform = True
    expected_cc = list(device_compute_cap())
    for decision in decisions:
        source = decision["source"]
        target_sm = decision["target_sm"]
        if not isinstance(source, str):
            raise TypeError("decision source must be a string")
        if isinstance(target_sm, bool) or not isinstance(target_sm, int):
            raise TypeError("decision target_sm must be an integer")
        by_source[source] += 1
        if decision["device_compute_cap"] != expected_cc:
            uniform = False
        if target_sm != UNIFIED_DEFAULT_SM:
            exceptions.append(
                {
                    "module_sha256": decision["module_sha256"],
                    "kernel_symbol": decision["kernel_symbol"],
                    "target_sm": target_sm,
                    "source": source,
                }
            )
    return {
        "total": sum(by_source.values()),
        "by_source": dict(by_source),
        "non_default_count": len(exceptions),
        "exceptions": exceptions,
        "device_cc_uniform_86": uniform,
    }
