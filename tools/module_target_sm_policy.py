"""Pure-stdlib reference policy for module-level PTX target SM selection.

The reported device compute capability stays independent from a module's JIT
target.  Resolution precedence is fixed from highest to lowest as
``explicit_arg > user_env > tls_context > module_rule > policy_default >
device_cc_fallback``.  Rules are copied and normalized at construction time,
and :meth:`ModuleTargetPolicy.with_rules` returns a new policy.  The context
stack models thread-local nested compilation contexts with explicit logical
thread identifiers so replay is deterministic.

``match_library`` uses a case-insensitive substring match and
``module_sha256_prefix`` uses a case-insensitive hexadecimal prefix match.
Call ``resolve(module_library=..., module_hash=...)`` to obtain the selected
target and its source, then pass that target with the unchanged device CC to
``compute_module_compile_key``.  The CPU test module can be run with
``python -B -m unittest discover -s tests/runtime_reliability -p
\"test_module_target_sm_policy.py\" -v``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


DEFAULT_DEVICE_CC_SM = 86
SUPPORTED_TARGET_SM = (61, 70, 75, 80, 86, 87, 89, 90)


def _validate_int(value: Any, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-bool int")
    return value


def _normalize_allowed_targets(allowed_targets: Any) -> tuple[int, ...]:
    if isinstance(allowed_targets, (str, bytes)):
        raise ValueError("allowed_targets must be an iterable of non-bool ints")
    try:
        values = tuple(allowed_targets)
    except TypeError as exc:
        raise ValueError("allowed_targets must be an iterable of non-bool ints") from exc
    if not values:
        raise ValueError("allowed_targets must not be empty")
    normalized: list[int] = []
    for value in values:
        _validate_int(value, name="allowed target")
        if value not in normalized:
            normalized.append(value)
    return tuple(normalized)


def _validate_target(value: Any, *, name: str, allowed: tuple[int, ...]) -> int:
    value = _validate_int(value, name=name)
    if value not in allowed:
        raise ValueError(f"{name} {value} is not allowed")
    return value


class ModuleTargetPolicy:
    """Immutable first-match-wins rules for choosing a module target SM."""

    __slots__ = ("_rules", "_default_target_sm", "_allowed_targets")

    def __init__(
        self,
        rules: list[dict] | tuple[dict, ...] = (),
        default_target_sm: int | None = None,
        allowed_targets: tuple[int, ...] = SUPPORTED_TARGET_SM,
    ) -> None:
        self._allowed_targets = _normalize_allowed_targets(allowed_targets)
        if default_target_sm is not None:
            default_target_sm = _validate_target(
                default_target_sm,
                name="default_target_sm",
                allowed=self._allowed_targets,
            )
        self._default_target_sm = default_target_sm
        self._rules = self._normalize_rules(rules)

    def _normalize_rules(self, rules: Any) -> tuple[tuple[str, str | None, str | None, int, bool], ...]:
        if not isinstance(rules, (list, tuple)):
            raise ValueError("rules must be a list or tuple")
        normalized: list[tuple[str, str | None, str | None, int, bool]] = []
        seen_ids: set[str] = set()
        for raw_rule in rules:
            if not isinstance(raw_rule, dict):
                raise ValueError("each rule must be a dict")
            rule_id = raw_rule.get("id")
            if not isinstance(rule_id, str) or not rule_id:
                raise ValueError("rule id must be a non-empty str")
            if rule_id in seen_ids:
                raise ValueError(f"duplicate rule id: {rule_id}")
            seen_ids.add(rule_id)

            match_library = raw_rule.get("match_library")
            if match_library is not None and not isinstance(match_library, str):
                raise ValueError("match_library must be a str or None")
            module_prefix = raw_rule.get("module_sha256_prefix")
            if module_prefix is not None and not isinstance(module_prefix, str):
                raise ValueError("module_sha256_prefix must be a str or None")
            target_sm = _validate_target(
                raw_rule.get("target_sm"),
                name="rule target_sm",
                allowed=self._allowed_targets,
            )
            enabled = raw_rule.get("enabled", True)
            if not isinstance(enabled, bool):
                raise ValueError("enabled must be a bool")
            normalized.append((rule_id, match_library, module_prefix, target_sm, enabled))
        return tuple(normalized)

    @property
    def allowed_targets(self) -> tuple[int, ...]:
        return self._allowed_targets

    @property
    def default_target_sm(self) -> int | None:
        return self._default_target_sm

    def with_rules(self, rules: list[dict] | tuple[dict, ...] | dict) -> "ModuleTargetPolicy":
        """Return a new policy containing the current rules followed by ``rules``."""
        if isinstance(rules, dict):
            additions: list[dict] | tuple[dict, ...] = [rules]
        elif isinstance(rules, (list, tuple)):
            additions = rules
        else:
            raise ValueError("rules must be a list, tuple, or dict")
        combined = [
            {
                "id": rule_id,
                "match_library": match_library,
                "module_sha256_prefix": module_prefix,
                "target_sm": target_sm,
                "enabled": enabled,
            }
            for rule_id, match_library, module_prefix, target_sm, enabled in self._rules
        ]
        combined.extend(additions)
        return ModuleTargetPolicy(
            combined,
            default_target_sm=self._default_target_sm,
            allowed_targets=self._allowed_targets,
        )

    def policy_table_snapshot(self) -> tuple:
        """Return a hashable snapshot containing policy settings and rule rows."""
        return (self._allowed_targets, self._default_target_sm, self._rules)

    def resolve(
        self,
        *,
        module_library: str,
        module_hash: str,
        explicit_target_sm: int | None = None,
        tls_stack_target: int | None = None,
        user_env_target_sm: int | None = None,
        device_cc_sm: int = DEFAULT_DEVICE_CC_SM,
    ) -> dict:
        """Resolve a target using explicit, user, TLS, rule, default, device order."""
        if not isinstance(module_library, str):
            raise ValueError("module_library must be a str")
        if not isinstance(module_hash, str) or not module_hash:
            raise ValueError("module_hash must be a non-empty str")
        _validate_int(device_cc_sm, name="device_cc_sm")

        matched_rule_id: str | None = None
        matched_target: int | None = None
        for rule_id, match_library, module_prefix, target_sm, enabled in self._rules:
            if not enabled:
                continue
            if match_library is not None and match_library.lower() not in module_library.lower():
                continue
            if module_prefix is not None and not module_hash.lower().startswith(module_prefix.lower()):
                continue
            matched_rule_id = rule_id
            matched_target = target_sm
            break

        if explicit_target_sm is not None:
            selected = explicit_target_sm
            source = "explicit_arg"
        elif user_env_target_sm is not None:
            selected = user_env_target_sm
            source = "user_env"
        elif tls_stack_target is not None:
            selected = tls_stack_target
            source = "tls_context"
        elif matched_target is not None:
            selected = matched_target
            source = f"module_rule:{matched_rule_id}"
        elif self._default_target_sm is not None:
            selected = self._default_target_sm
            source = "policy_default"
        else:
            selected = device_cc_sm
            source = "device_cc_fallback"

        selected = _validate_target(selected, name="selected_target_sm", allowed=self._allowed_targets)
        return {
            "selected_target_sm": selected,
            "source": source,
            "device_cc_sm": device_cc_sm,
            "matched_rule_id": matched_rule_id,
        }


class TlsTargetContextStack:
    """Deterministic per-logical-thread nested target context stack."""

    __slots__ = ("_allowed_targets", "_stacks", "_active_tokens", "_next_seq")

    def __init__(self, allowed_targets: tuple[int, ...] = SUPPORTED_TARGET_SM) -> None:
        self._allowed_targets = _normalize_allowed_targets(allowed_targets)
        self._stacks: dict[int, list[tuple[int, int, dict[str, int]]]] = {}
        self._active_tokens: dict[int, tuple[int, dict[str, int]]] = {}
        self._next_seq = 0

    def _validate_thread_id(self, thread_id: Any) -> int:
        thread_id = _validate_int(thread_id, name="thread_id")
        if thread_id < 0:
            raise ValueError("thread_id must be non-negative")
        return thread_id

    def push(self, target_sm: int, *, thread_id: int) -> dict:
        target_sm = _validate_target(
            target_sm,
            name="target_sm",
            allowed=self._allowed_targets,
        )
        thread_id = self._validate_thread_id(thread_id)
        self._next_seq += 1
        seq = self._next_seq
        token = {"thread_id": thread_id, "seq": seq}
        self._stacks.setdefault(thread_id, []).append((target_sm, seq, token))
        self._active_tokens[seq] = (thread_id, token)
        return token

    def current(self, *, thread_id: int) -> int | None:
        thread_id = self._validate_thread_id(thread_id)
        stack = self._stacks.get(thread_id)
        return None if not stack else stack[-1][0]

    def pop(self, token: dict, *, thread_id: int) -> None:
        thread_id = self._validate_thread_id(thread_id)
        if not isinstance(token, dict):
            raise ValueError("token must be an active token dict")
        seq = token.get("seq")
        token_thread_id = token.get("thread_id")
        if isinstance(seq, bool) or not isinstance(seq, int):
            raise ValueError("token is invalid or inactive")
        active = self._active_tokens.get(seq)
        if active is None:
            raise ValueError("token is invalid or inactive")
        active_thread_id, issued_token = active
        if issued_token is not token or token_thread_id != thread_id or active_thread_id != thread_id:
            raise ValueError("token does not belong to this thread")
        stack = self._stacks.get(thread_id)
        if not stack or stack[-1][1] != seq:
            raise ValueError("token is not the top of the thread stack")
        stack.pop()
        del self._active_tokens[seq]
        if not stack:
            del self._stacks[thread_id]

    def depth(self, *, thread_id: int) -> int:
        thread_id = self._validate_thread_id(thread_id)
        return len(self._stacks.get(thread_id, ()))

    def active_token_count(self) -> int:
        return len(self._active_tokens)


def compute_module_compile_key(source_sha256: str, device_cc_sm: int, selected_target_sm: int) -> str:
    """Compute a deterministic cache key that includes device CC and target SM."""
    if not isinstance(source_sha256, str):
        raise ValueError("source_sha256 must be a str")
    _validate_int(device_cc_sm, name="device_cc_sm")
    _validate_int(selected_target_sm, name="selected_target_sm")
    payload = json.dumps(
        {"src": source_sha256, "cc": device_cc_sm, "t": selected_target_sm},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(payload).hexdigest()


__all__ = [
    "DEFAULT_DEVICE_CC_SM",
    "SUPPORTED_TARGET_SM",
    "ModuleTargetPolicy",
    "TlsTargetContextStack",
    "compute_module_compile_key",
]
