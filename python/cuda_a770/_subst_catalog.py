"""Decide kernel substitutions at the launch boundary (ROADMAP.md Phase 1 P1.2 Track B).

Policy version 1 matches an existing module SHA-256, a full kernel symbol, the
ordered argument ABI and structured shape/stride conditions. The caller supplies
exact ABI kind strings, including any dtype distinctions needed for dispatch.
The catalog never loads modules or launches kernels.

* Predicate(field, op, value, mod=None).evaluate(dims) tests a finite int or
  float (excluding bool). Use eq, le, lt, ge or gt with an integer, mod_eq
  with a remainder and positive modulus, or in with a nonempty tuple or list
  of integers. Lists are frozen as tuples. A missing field fails the predicate.
  Comparisons preserve fractional values. For mod_eq, only whole numbers can
  match an integer remainder, so 1024.0 qualifies for alignment by 16 and
  1024.5 does not. Pass large dimensions as ints to preserve all input bits.
* SubstitutionRule(rule_id, module_hashes, symbol_pattern, arg_layout,
  replacement_entry, predicates=(), min_slack_slm_bytes=0, priority=0,
  allow_wildcard_hash=False) validates a rule. Only explicit opt-in permits
  the "*" hash. Launch digests must always be 64 hex digits. Matching ignores
  hex letter case and the order of the hashes in module_hashes.
  Each ABI triple is (size_bytes, align_bytes, kind).
* SubstitutionCatalog(rules, *, enabled=True, module_hash_salt="") snapshots
  the rules. The salt and min_slack_slm_bytes are reserved metadata in v1.
* catalog.lookup(*, module_sha256, kernel_symbol, arg_layout, dims) returns
  substitute, entry, rule_id, reason and matched_candidates in a dict.
  Candidates follow descending priority then ascending rule_id. Equal top
  targets share the first ID. Different top targets cause an
  ambiguous_rules_conflict listing only the tied candidates. Other reasons
  are matched, no_matching_rule and disabled. Fallbacks have no entry or ID.
* catalog.record_stats(substitute, reason) counts one decision. lookup calls
  it automatically. get_stats() returns a snapshot and reset_stats() zeros
  all counters under the same lock.

Invalid types or values raise TypeError or ValueError before a decision is
counted. A disabled catalog skips input validation and counts a fallback.

For example, given a verified digest and an ABI tuple for a GEMM kernel,
restrict the replacement to aligned, contiguous K dimensions with

    rule = SubstitutionRule(
        "gemm16", (digest,), "gemm", abi, "esimd_gemm16",
        predicates=(Predicate("k", "mod_eq", 0, 16), Predicate("stride_k", "eq", 1)),
    )
    decision = SubstitutionCatalog([rule]).lookup(
        module_sha256=digest, kernel_symbol="gemm", arg_layout=abi,
        dims={"k": 1024, "stride_k": 1},
    )

Run the CPU-only suite from the repository root with
python -B -m unittest discover -s tests/runtime_reliability -p "test_subst_catalog.py" -v
Append -k BoundaryAndStressTests to run just the numeric and digest boundary
checks and the 32-thread stress test (200 lookups per thread).
"""

from __future__ import annotations

import math
import operator
import re
import threading
from collections.abc import Iterable, Mapping, Set
from dataclasses import dataclass

SUBSTITUTION_POLICY_VERSION = 1

_FIELDS = frozenset({
    "m", "n", "k", "batch", "heads", "head_dim", "q_len", "kv_len",
    "stride_m", "stride_n", "stride_k",
})
_COMPARISONS = {
    "eq": operator.eq,
    "le": operator.le,
    "lt": operator.lt,
    "ge": operator.ge,
    "gt": operator.gt,
}
_OPERATORS = frozenset(_COMPARISONS) | {"mod_eq", "in"}
_REASONS = ("matched", "disabled", "no_matching_rule", "ambiguous_rules_conflict")
_MISSING = object()
_Argument = tuple[int, int, str]


@dataclass(frozen=True)
class Predicate:
    """Compare a whitelisted dimension or stride with integer constants."""

    field: str
    op: str
    value: int | tuple[int, ...]
    mod: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or self.field not in _FIELDS:
            raise ValueError(f"unsupported predicate field {self.field!r}")
        if not isinstance(self.op, str) or self.op not in _OPERATORS:
            raise ValueError(f"unsupported predicate op {self.op!r}")

        if self.op == "mod_eq":
            if type(self.mod) is not int or self.mod <= 0:
                raise ValueError("mod_eq requires a positive integer mod")
            if type(self.value) is not int or not 0 <= self.value < self.mod:
                raise ValueError("mod_eq requires an integer value in [0, mod)")
        elif self.mod is not None:
            raise ValueError("only mod_eq accepts mod")
        elif self.op == "in":
            if not isinstance(self.value, (tuple, list)) or not self.value:
                raise ValueError("in requires a nonempty tuple or list")
            if any(type(item) is not int for item in self.value):
                raise ValueError("in requires integer values")
            object.__setattr__(self, "value", tuple(self.value))
        elif type(self.value) is not int:
            raise ValueError(f"{self.op} requires an integer value")

    def evaluate(self, dims: Mapping[str, int | float]) -> bool:
        """Return False for missing data, even when dims has a default factory."""
        if not isinstance(dims, Mapping):
            raise TypeError("dims must be a mapping")
        actual = dims.get(self.field, _MISSING)
        if actual is _MISSING:
            return False
        if type(actual) not in (int, float):
            raise TypeError(f"dims[{self.field!r}] must be an int or float, excluding bool")
        if isinstance(actual, float) and not math.isfinite(actual):
            raise ValueError(f"dims[{self.field!r}] must be finite")
        if self.op == "mod_eq":
            # Float modulo can round a fractional residue or a large integer divisor.
            if isinstance(actual, float):
                if not actual.is_integer():
                    return False
                actual = int(actual)
            return actual % self.mod == self.value
        if self.op == "in":
            return actual in self.value
        return _COMPARISONS[self.op](actual, self.value)


def _require_name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")


def _sha256(digest: str) -> str:
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9A-Fa-f]{64}", digest):
        raise ValueError("module SHA-256 must contain exactly 64 hex digits")
    return digest.lower()


def _validate_layout(layout: tuple[_Argument, ...]) -> None:
    if not isinstance(layout, tuple):
        raise TypeError("arg_layout must be a tuple")
    for index, arg in enumerate(layout):
        if not isinstance(arg, tuple) or len(arg) != 3:
            raise ValueError(f"arg_layout[{index}] must be a (size, align, kind) tuple")
        size, align, kind = arg
        if type(size) is not int or size <= 0:
            raise ValueError(f"arg_layout[{index}] size must be a positive integer")
        if type(align) is not int or align <= 0 or align & (align - 1):
            raise ValueError(f"arg_layout[{index}] align must be a positive power of two")
        if size % align:
            raise ValueError(f"arg_layout[{index}] size must be divisible by align")
        _require_name(f"arg_layout[{index}] kind", kind)


@dataclass(frozen=True)
class SubstitutionRule:
    """One validated substitution from a launch signature to an ESIMD entry."""

    rule_id: str
    module_hashes: tuple[str, ...]
    symbol_pattern: str
    arg_layout: tuple[_Argument, ...]
    replacement_entry: str
    predicates: tuple[Predicate, ...] = ()
    min_slack_slm_bytes: int = 0
    priority: int = 0
    allow_wildcard_hash: bool = False

    def __post_init__(self) -> None:
        _require_name("rule_id", self.rule_id)
        _require_name("replacement_entry", self.replacement_entry)
        if type(self.allow_wildcard_hash) is not bool:
            raise TypeError("allow_wildcard_hash must be a bool")
        if not isinstance(self.module_hashes, tuple) or not self.module_hashes:
            raise ValueError("module_hashes must be a nonempty tuple")
        if "*" in self.module_hashes and not self.allow_wildcard_hash:
            raise ValueError("'*' requires allow_wildcard_hash=True")
        hashes = tuple(h if h == "*" else _sha256(h) for h in self.module_hashes)
        object.__setattr__(self, "module_hashes", hashes)

        _require_name("symbol_pattern", self.symbol_pattern)
        try:
            re.compile(self.symbol_pattern)
        except (re.error, OverflowError) as exc:
            raise ValueError(f"invalid symbol_pattern {self.symbol_pattern!r}") from exc
        _validate_layout(self.arg_layout)
        if not isinstance(self.predicates, tuple) or not all(
            isinstance(predicate, Predicate) for predicate in self.predicates
        ):
            raise TypeError("predicates must be a tuple of Predicate objects")
        if type(self.min_slack_slm_bytes) is not int or self.min_slack_slm_bytes < 0:
            raise ValueError("min_slack_slm_bytes must be a nonnegative integer")
        if type(self.priority) is not int:
            raise TypeError("priority must be an integer")


class SubstitutionCatalog:
    """Resolve all matching rules in deterministic order and count decisions."""

    def __init__(
        self,
        rules: Iterable[SubstitutionRule],
        *,
        enabled: bool = True,
        module_hash_salt: str = "",
    ) -> None:
        if type(enabled) is not bool:
            raise TypeError("enabled must be a bool")
        if not isinstance(module_hash_salt, str):
            raise TypeError("module_hash_salt must be a string")
        self.enabled = enabled
        self.module_hash_salt = module_hash_salt
        snapshot = list(rules)
        if not all(isinstance(rule, SubstitutionRule) for rule in snapshot):
            raise TypeError("rules must contain only SubstitutionRule objects")
        snapshot.sort(key=lambda rule: (-rule.priority, rule.rule_id))
        self._rules = tuple(snapshot)
        self._lock = threading.Lock()
        self.reset_stats()

    def lookup(
        self,
        *,
        module_sha256: str,
        kernel_symbol: str,
        arg_layout: Iterable[_Argument],
        dims: Mapping[str, int | float],
    ) -> dict:
        """Check the entire launch signature before resolving priority ties."""
        if not self.enabled:
            return self._decision("disabled", [])

        digest = _sha256(module_sha256)
        _require_name("kernel_symbol", kernel_symbol)
        if isinstance(arg_layout, (str, bytes, Mapping, Set)):
            raise TypeError("arg_layout must be an ordered iterable of ABI triples")
        layout = tuple(arg_layout)  # Consume a generator once for all candidates.
        _validate_layout(layout)
        if not isinstance(dims, Mapping):
            raise TypeError("dims must be a mapping")

        matches = []
        for rule in self._rules:
            wildcard = rule.allow_wildcard_hash and "*" in rule.module_hashes
            if not wildcard and digest not in rule.module_hashes:
                continue
            if not re.fullmatch(rule.symbol_pattern, kernel_symbol):
                continue
            if layout != rule.arg_layout:
                continue
            if all(predicate.evaluate(dims) for predicate in rule.predicates):
                matches.append(rule)

        if not matches:
            return self._decision("no_matching_rule", [])
        winner = matches[0]
        top = [rule for rule in matches if rule.priority == winner.priority]
        if any(rule.replacement_entry != winner.replacement_entry for rule in top):
            return self._decision("ambiguous_rules_conflict", top)
        return self._decision("matched", matches)

    def _decision(self, reason: str, candidates: list[SubstitutionRule]) -> dict:
        substitute = reason == "matched"
        result = {
            "substitute": substitute,
            "entry": candidates[0].replacement_entry if substitute else None,
            "rule_id": candidates[0].rule_id if substitute else None,
            "reason": reason,
            "matched_candidates": [rule.rule_id for rule in candidates],
        }
        self.record_stats(substitute, reason)
        return result

    def record_stats(self, substitute: bool, reason: str) -> None:
        """Record one complete decision atomically, including conflict fallbacks."""
        if type(substitute) is not bool:
            raise TypeError("substitute must be a bool")
        if reason not in _REASONS:
            raise ValueError(f"unknown decision reason {reason!r}")
        if substitute != (reason == "matched"):
            raise ValueError("substitute must agree with the decision reason")
        with self._lock:
            self._stats["lookups"] += 1
            self._stats["substituted" if substitute else "fallbacks"] += 1
            if reason == "ambiguous_rules_conflict":
                self._stats["conflicts"] += 1

    def get_stats(self) -> dict[str, int]:
        """Return a consistent copy, independent of future updates."""
        with self._lock:
            return self._stats.copy()

    def reset_stats(self) -> None:
        """Reset all counters together."""
        with self._lock:
            self._stats = {"lookups": 0, "substituted": 0, "fallbacks": 0, "conflicts": 0}
