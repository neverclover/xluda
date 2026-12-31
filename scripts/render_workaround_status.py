"""Offline backend routing and workaround report for ROADMAP Phase 0, P0.5.

The caller supplies a snapshot normalized from _workarounds decisions,
esimd_l0.get_stats() and get_last_backend_used(). The optional top-level
fields are runtime, routing, esimd_stats, workarounds and probes. Only
explicit attempts, hits and fallbacks count as ESIMD counters. The report
never imports the runtime, runs probes or accesses a device.

From the repository root, render a UTF-8 snapshot and export its summary
with the same input. The example uses Python 3.13.

    import json
    from pathlib import Path
    from scripts.render_workaround_status import (
        load_snapshot_from_files, render_status_panel, summarize_snapshot,
    )
    snapshot = load_snapshot_from_files([Path("snapshot.json")])
    print(render_status_panel(snapshot, width=88))
    print(json.dumps(summarize_snapshot(snapshot), ensure_ascii=False))

Public API
    render_status_panel(snapshot: dict, *, width: int = 88) -> str
        Render plain text sorted by workaround ID and kernel name. Width
        counts terminal columns. Wide and fullwidth characters use two,
        nonspacing and enclosing marks use zero, and other characters use one.
        PENDING (needs_probe=True) takes precedence over ON (armed=True)
        and off (armed=False). Missing states are unknown. Omitted tiers
        display as n/a and omitted sources add no annotation.
        The percentage rounds the exact ratio to one decimal place, with
        ties to even. A missing rate displays as n/a.
        A counter mismatch puts inconsistent_counters both above Runtime
        and in Warnings with the numbers that failed the check.
    summarize_snapshot(snapshot: dict) -> dict
        Return JSON-compatible counts, sorted IDs, warnings and hits/attempts
        as a fraction, or None if unavailable or attempts is zero. Consistency
        is True only for three known, balanced counters. Unknown counters
        have a separate warning from mismatches. Incomplete decisions without
        a confirmed ON or PENDING count as inactive with an explicit warning.
        Missing IDs are excluded from ID lists.
    load_snapshot_from_files(paths: list[Path]) -> dict
        Shallow-merge UTF-8 JSON objects in order. Later top-level keys win.
        Keep successful data and report read, decode and shape errors in the
        reserved _load_errors list of path/error objects. An empty path
        list returns an empty dict without _load_errors.

Missing or null fields are allowed. Invalid types raise TypeError. Negative
counters and widths below 40 raise ValueError. Input snapshots are never
modified. Run the complete CPU-only suite from the repository root with

    python -B -m unittest discover -s tests/runtime_reliability -p "test_render_workaround_status.py" -v

Append -k StatusBoundaryTests to run just the five boundary tests.
"""

import json
import textwrap
import unicodedata
from fractions import Fraction
from pathlib import Path


def _object(value, name: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a dict or None")
    return value


def _counter(data: dict, key: str) -> int | None:
    value = data.get(key)
    if value is not None:
        if type(value) is not int:
            raise TypeError(f"{key} must be an integer or None")
        if value < 0:
            raise ValueError(f"{key} must be non-negative")
    return value


def _flag(data: dict, key: str) -> bool | None:
    value = data.get(key)
    if value is not None and not isinstance(value, bool):
        raise TypeError(f"{key} must be a bool or None")
    return value


def _string(data: dict, key: str) -> str | None:
    value = data.get(key)
    if value is not None and not isinstance(value, str):
        raise TypeError(f"{key} must be a string or None")
    return value if value and value.strip() else None


def _decisions(snapshot: dict) -> list:
    items = snapshot.get("workarounds")
    if items is None:
        return []
    if not isinstance(items, list):
        raise TypeError("workarounds must be a list or None")

    rows = []
    for index, item in enumerate(items):
        item = _object(item, f"workarounds[{index}]")
        identifier = _string(item, "id")
        armed = _flag(item, "armed")
        if _flag(item, "needs_probe"):
            state = "PENDING"
        elif armed is None:
            state = "unknown"
        else:
            state = "ON" if armed else "off"
        tier = _string(item, "tier") or "n/a"
        reason = _string(item, "reason") or "unknown"
        source = _string(item, "source")
        if source:
            reason += f" (source={source})"
        rows.append((identifier, state, tier, reason))
    return sorted(rows, key=lambda row: row[0] or "")


def _analyze(snapshot: dict) -> tuple[dict, list]:
    if not isinstance(snapshot, dict):
        raise TypeError("snapshot must be a dict")
    stats = _object(snapshot.get("esimd_stats"), "esimd_stats")
    attempts = _counter(stats, "attempts")
    hits = _counter(stats, "hits")
    fallbacks = _counter(stats, "fallbacks")
    rate = hits / attempts if attempts and hits is not None else None
    known = None not in (attempts, hits, fallbacks)
    consistent = known and hits + fallbacks == attempts

    warnings = []
    if snapshot.get("_load_errors"):
        warnings.append("load_errors")
    if not known:
        warnings.append("esimd_counters_unknown")
    elif not consistent:
        warnings.append("esimd_counter_mismatch")
    probes = _object(snapshot.get("probes"), "probes")
    if _counter(probes, "pending"):
        warnings.append("probes_pending")

    rows = _decisions(snapshot)
    counts = {"armed": 0, "inactive": 0, "pending_probe": 0, "total": len(rows)}
    active = []
    pending = []
    for identifier, state, _, _ in rows:
        if state == "PENDING":
            counts["pending_probe"] += 1
            if identifier:
                pending.append(identifier)
        elif state == "ON":
            counts["armed"] += 1
            if identifier:
                active.append(identifier)
        else:
            counts["inactive"] += 1
        if (not identifier or state == "unknown") and "incomplete_workaround" not in warnings:
            warnings.append("incomplete_workaround")

    return {
        "esimd_hit_rate": rate,
        "esimd_counters_consistent": consistent,
        "workaround_counts": counts,
        "active_workaround_ids": active,
        "pending_probe_ids": pending,
        "warnings": warnings,
    }, rows


def summarize_snapshot(snapshot: dict) -> dict:
    """Return the machine-readable part of the report."""
    summary, _ = _analyze(snapshot)
    return summary


def _display(value) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, bool):
        return "ON" if value else "off"
    # Keep line breaks and terminal control sequences out of table cells.
    text = str(value)
    if text.isprintable():
        return text
    return "".join(c if c.isprintable() else ascii(c)[1:-1] for c in text)


def _char_width(char: str) -> int:
    if unicodedata.category(char) in ("Mn", "Me"):
        return 0
    return 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1


def _columns(text: str) -> int:
    return len(text) if text.isascii() else sum(map(_char_width, text))


def _wrap(text: str, width: int, prefix: str = "", continuation: str = "") -> list[str]:
    if text.isascii() and prefix.isascii():
        return textwrap.wrap(text, width, initial_indent=prefix,
                             subsequent_indent=continuation, break_on_hyphens=False)

    # textwrap counts code points. For mixed-width lines prefer a word
    # boundary, then split long unspaced runs at the last fitting character.
    lines = []
    start = 0
    while start < len(text):
        remaining = width - _columns(prefix)
        end = last_space = start
        while end < len(text):
            char = text[end]
            if char.isspace():
                last_space = end
            remaining -= _char_width(char)
            if remaining < 0:
                if last_space > start and text[start:last_space].strip():
                    end = last_space
                break
            end += 1
        lines.append(prefix + text[start:end].rstrip())
        prefix = continuation
        start = end
        while start < len(text) and text[start].isspace():
            start += 1
    return lines


def _table(rows: list, width: int) -> list[str]:
    if not rows:
        return ["  n/a"]

    table = [("ID", "STATE", "TIER", "REASON")]
    for identifier, state, tier, reason in rows:
        table.append((_display(identifier), state, _display(tier), _display(reason)))

    # Reserve nine separator characters and seven for STATE. The header
    # still has room for REASON at the minimum width of 40.
    available = width - 16
    id_width = min(max(_columns(row[0]) for row in table), available // 2)
    tier_width = min(max(_columns(row[2]) for row in table), available // 4)
    lines = []
    for identifier, state, tier, reason in table:
        identifier += " " * (id_width - _columns(identifier))
        tier += " " * (tier_width - _columns(tier))
        prefix = f"{identifier} | {state:<7} | {tier} | "
        # Use a hanging paragraph when the last column would be too narrow.
        if width - _columns(prefix) < min(16, _columns(reason)):
            lines.extend(_wrap(prefix.rstrip(), width))
            prefix = "    "
        lines.extend(_wrap(reason, width, prefix, " " * _columns(prefix)))
    return lines


def render_status_panel(snapshot: dict, *, width: int = 88) -> str:
    """Render a deterministic, width-limited report from a partial snapshot."""
    if type(width) is not int:
        raise TypeError("width must be an integer")
    if width < 40:
        raise ValueError("width must be at least 40")

    summary, rows = _analyze(snapshot)
    warnings = summary["warnings"]
    runtime = _object(snapshot.get("runtime"), "runtime")
    routing = _object(snapshot.get("routing"), "routing")
    stats = _object(snapshot.get("esimd_stats"), "esimd_stats")
    probes = _object(snapshot.get("probes"), "probes")
    lines = ["[XLUDA Status]", "=" * width]

    def section(title: str) -> None:
        lines.extend(["", title, "-" * width])

    def write(message: str, *, indent: str = "  ") -> None:
        lines.extend(_wrap(message, width, indent, "    "))

    if "esimd_counter_mismatch" in warnings:
        write("WARNINGS: inconsistent_counters")

    section("Runtime")
    for key in ("torch_version", "cuda_version_str", "device_name", "compute_cap"):
        write(f"{key}: {_display(_string(runtime, key))}")

    section("Routing & ESIMD")
    for key in ("esimd_enabled", "native_launch"):
        write(f"{key}: {_display(_flag(routing, key))}")
    write(f"last_backend_used: {_display(_string(routing, 'last_backend_used'))}")
    for key in ("attempts", "hits", "fallbacks"):
        write(f"{key}: {_display(stats.get(key))}")
    if summary["esimd_hit_rate"] is None:
        write("hit_rate: n/a")
    else:
        # Round the exact ratio once, including decimal ties such as 12.35%.
        rate = Fraction(stats["hits"], stats["attempts"])
        write(f"hit_rate: {rate:.1%}")

    kernels = _object(stats.get("kernels"), "kernels")
    if any(not isinstance(name, str) for name in kernels):
        raise TypeError("kernel names must be strings")
    if kernels:
        write("kernels:")
        for name in sorted(kernels):
            kernel = _object(kernels[name], f"kernels[{name!r}]")
            hits = _display(_counter(kernel, "hits"))
            fallbacks = _display(_counter(kernel, "fallbacks"))
            write(f"{_display(name)}: hits={hits} fallbacks={fallbacks}", indent="    ")

    section("Workarounds")
    cached = _display(_counter(probes, "cached"))
    pending = _display(probes.get("pending"))
    write(f"probes: cached={cached} pending={pending}")
    lines.extend(_table(rows, width))

    section("Warnings")
    if not warnings:
        write("OK: no anomalies detected")
    for code in warnings:
        if code == "esimd_counter_mismatch":
            write(f"inconsistent_counters: hits ({stats['hits']}) + fallbacks "
                  f"({stats['fallbacks']}) != attempts ({stats['attempts']})")
        elif code == "esimd_counters_unknown":
            write(f"{code}: cannot check incomplete counters")
        elif code == "probes_pending":
            write(f"{code}: {pending}")
        elif code == "incomplete_workaround":
            write(f"{code}: unknown ID or state")
        elif code == "load_errors":
            for error in snapshot["_load_errors"]:
                write(f"load_errors: {_display(error['path'])} - {_display(error['error'])}")
    return "\n".join(lines)


def load_snapshot_from_files(paths: list[Path]) -> dict:
    """Read each partial snapshot independently and retain all load failures."""
    if not isinstance(paths, list):
        raise TypeError("paths must be a list of pathlib.Path objects")
    snapshot = {}
    errors = []
    for path in paths:
        if not isinstance(path, Path):
            raise TypeError("paths must contain pathlib.Path objects")
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(data, dict):
                raise ValueError("top-level JSON must be an object")
        except (OSError, ValueError, RecursionError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
        else:
            snapshot.update(data)
    if errors:
        snapshot["_load_errors"] = errors
    return snapshot
