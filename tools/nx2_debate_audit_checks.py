"""Small stdlib-only checks for the Wave N2 route estimates.

The checker deliberately treats a route as a cost ledger.  Every phase is
validated and summed, while an unexpected top-level field is rejected so a
new positive cost cannot disappear from the public-entry estimate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping


_REQUIRED_ROUTE_KEYS = {
    "route_id",
    "model_kind",
    "layer",
    "metric",
    "baseline_ms",
    "estimated_ms",
    "speedup",
    "phases_ms",
    "assumptions",
}
_ALLOWED_ROUTE_KEYS = frozenset(_REQUIRED_ROUTE_KEYS)


def _finite_number(value, name: str, *, nonnegative: bool = False) -> str | None:
    """Return a readable error for a scalar cost, or ``None`` when valid."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"{name} must be a real number"
    if not math.isfinite(float(value)):
        return f"{name} must be finite"
    if nonnegative and float(value) < 0.0:
        return f"{name} must be non-negative"
    return None


def validate_route_result(route_dict: dict) -> list[str]:
    """Validate one route result and return all discovered errors.

    A valid result returns ``[]``.  The estimate must equal the sum of every
    phase to an absolute tolerance of ``1e-6`` milliseconds.  Unknown
    top-level fields are rejected, including positive numeric cost fields,
    because they would otherwise be silently omitted from the ledger.
    """
    errors: list[str] = []
    if not isinstance(route_dict, dict):
        return ["route result must be a dict"]

    missing = sorted(_REQUIRED_ROUTE_KEYS.difference(route_dict))
    if missing:
        errors.append("missing required keys: " + ", ".join(missing))
    unknown = sorted(set(route_dict).difference(_ALLOWED_ROUTE_KEYS), key=str)
    for key in unknown:
        value = route_dict[key]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if math.isfinite(float(value)) and float(value) > 0.0:
                errors.append(f"unknown positive cost field {key!r} would be unaccounted")
            else:
                errors.append(f"unknown top-level field {key!r}")
        else:
            errors.append(f"unknown top-level field {key!r}")

    route_id = route_dict.get("route_id")
    if not isinstance(route_id, str) or not route_id:
        errors.append("route_id must be a non-empty string")
    if route_dict.get("model_kind") != "estimated_route_model":
        errors.append("model_kind must be 'estimated_route_model'")
    for key in ("layer", "metric"):
        if key in route_dict and (not isinstance(route_dict[key], str) or not route_dict[key]):
            errors.append(f"{key} must be a non-empty string")
    if "assumptions" in route_dict and not isinstance(route_dict["assumptions"], list):
        errors.append("assumptions must be a list")

    for key in ("baseline_ms", "estimated_ms", "speedup"):
        if key in route_dict:
            error = _finite_number(route_dict[key], key, nonnegative=(key != "baseline_ms"))
            if error:
                errors.append(error)
    if "baseline_ms" in route_dict:
        value = route_dict["baseline_ms"]
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value)) and value <= 0:
            errors.append("baseline_ms must be positive")

    phases = route_dict.get("phases_ms")
    phase_sum = None
    if not isinstance(phases, dict):
        errors.append("phases_ms must be a dict")
    else:
        phase_sum = 0.0
        for name, value in phases.items():
            if not isinstance(name, str) or not name:
                errors.append("phases_ms keys must be non-empty strings")
            error = _finite_number(value, f"phases_ms[{name!r}]", nonnegative=True)
            if error:
                errors.append(error)
            else:
                phase_sum += float(value)
        estimated = route_dict.get("estimated_ms")
        if (
            isinstance(estimated, (int, float))
            and not isinstance(estimated, bool)
            and math.isfinite(float(estimated))
            and abs(float(estimated) - phase_sum) > 1e-6
        ):
            errors.append(
                f"estimated_ms {estimated!r} differs from phases_ms sum {phase_sum!r}"
            )
    return errors


def audit_route_set(routes: list[dict]) -> dict:
    """Validate a route list and aggregate errors by route id."""
    errors: dict[str, list[str]] = {}
    if not isinstance(routes, list):
        return {"ok": False, "errors": {"<routes>": ["routes must be a list"]}, "checked_count": 0}
    for index, route in enumerate(routes):
        route_id = route.get("route_id", f"<index:{index}>") if isinstance(route, dict) else f"<index:{index}>"
        key = route_id if isinstance(route_id, str) and route_id else f"<index:{index}>"
        route_errors = validate_route_result(route)
        if key in errors:
            errors[key].append(f"duplicate route_id at index {index}")
        elif route_errors:
            errors[key] = route_errors
    return {"ok": not errors, "errors": errors, "checked_count": len(routes)}


def estimate_public_entry_ms(
    kernel_ms: float,
    prep_ms: float,
    post_ms: float,
    py_dispatch_ms: float,
    fused_prep_kernel_ms: float | None = None,
    replay_overhead_ms: float = 0.0,
) -> float:
    """Estimate public-entry cost without counting the recurrent kernel twice.

    The fused prep term replaces ``prep_ms`` when supplied.  The ordinary
    kernel remains one separate term, so the formula is
    ``kernel + (fused_prep or prep) + post + Python dispatch + replay``.
    """
    values = {
        "kernel_ms": kernel_ms,
        "prep_ms": prep_ms,
        "post_ms": post_ms,
        "py_dispatch_ms": py_dispatch_ms,
        "replay_overhead_ms": replay_overhead_ms,
    }
    if fused_prep_kernel_ms is not None:
        values["fused_prep_kernel_ms"] = fused_prep_kernel_ms
    for name, value in values.items():
        error = _finite_number(value, name, nonnegative=True)
        if error:
            raise ValueError(error)
    prep_term = prep_ms if fused_prep_kernel_ms is None else fused_prep_kernel_ms
    return float(kernel_ms + prep_term + post_ms + py_dispatch_ms + replay_overhead_ms)


__all__ = [
    "audit_route_set",
    "estimate_public_entry_ms",
    "validate_route_result",
]
