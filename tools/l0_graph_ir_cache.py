"""Persist the logical Level Zero graph needed to rebuild a command list.

The caller supplies .zebin SHA-256 digests and a driver or compiler fingerprint.
No device access, native handles or process addresses enter this format. A new
process can allocate arena_bytes and bind each arena argument at the new base
plus the slot's byte_offset plus the argument's offset.

Schema v1 uses exactly these seven fields. Records reject unknown or repeated
fields, all integers exclude bool, and strings must be encodable as UTF-8.

* schema_version is the integer 1. target_sm is an integer in [80, 120].
  driver_fingerprint is a nonempty string.
* kernel_hashes maps nonempty stem strings to 64 lowercase hex digits each.
  The builder inserts stems in ascending order.
* arena_slots is a list of {slot_id, byte_offset, byte_size, alignment} integer
  records. IDs are unique and nonnegative. Offsets are nonnegative multiples
  of the positive power-of-two alignment. Sizes are positive. Half-open byte
  ranges may touch but cannot overlap. arena_bytes equals the greatest end
  offset or zero for an empty list. Slots are stored in ascending ID order.
* nodes is a nonempty list of {id, stem, gx, args, deps}. IDs are unique
  nonnegative integers, stems must be bound, and gx is a positive integer.
  deps defaults to [] during construction and lists distinct existing IDs
  other than the node itself. Stored dependencies are sorted. Kahn's algorithm
  rejects cycles and emits whole levels in order, sorting each level by ID.
* args is an ordered list. Each {kind, value} holds a scalar_i integer or a
  scalar_f finite float. Build, save and load all apply float() to scalar_f,
  preserving -0.0 and rounding large integers to the nearest representable
  float. An arena argument has kind "arena", a known slot_id and an integer
  offset in [0, slot size). Its optional integer byte_size must be positive
  and fit from that offset. Without byte_size the final byte is addressable.

The runtime supplies the graph and bindings when populating the cache.

    manifest = build_ir_manifest(
        target_sm=sm, driver_fingerprint=driver, kernel_hashes=hashes,
        arena_slots=slots, nodes=commands,
    )
    save_ir_manifest(path, manifest)

On restart, query the current bindings before rebuilding a native command list.

    cached = load_ir_manifest(path)
    status = check_ir_usable(
        cached, current_target_sm=sm, current_driver_fingerprint=driver,
        current_kernel_hashes=hashes,
    )

Only rebuild when status["usable"] is true. Invalid structure takes precedence
over SM, driver and digest-table mismatches, in that order. Invalid data raises
ValueError on build, save or load. validate_ir_manifest returns the first error
or []. save_ir_manifest atomically replaces the file with compact, key-sorted
UTF-8 JSON. canonical_json_bytes encodes its input as supplied. For the digest
of the stored bytes, call manifest_digest on the normalized build result.

Run all CPU tests from the repository root with Python 3.13.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_l0_graph_ir_cache.py" -v

Append -k test_boundary_ for the seeded 200-node DAG, arena and scalar limits,
and concurrent round trips on eight distinct paths.
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re


SCHEMA_VERSION = 1
_DIGEST = re.compile(r"[0-9a-f]{64}")
_MANIFEST_FIELDS = (
    "schema_version", "target_sm", "driver_fingerprint", "kernel_hashes",
    "arena_bytes", "arena_slots", "nodes",
)


def _fields(record, where, required, optional=()):
    if type(record) is not dict:
        raise ValueError(f"{where} must be a dict")
    for key in record:
        if type(key) is not str or (key not in required and key not in optional):
            raise ValueError(f"{where} has an unexpected field")
    for key in required:
        if key not in record:
            raise ValueError(f"{where} is missing {key}")


def _integer(value, where, minimum=0):
    if type(value) is not int:
        raise ValueError(f"{where} must be an integer")
    if minimum is not None and value < minimum:
        raise ValueError(f"{where} must be at least {minimum}")
    return value


def _text(value, where):
    if type(value) is not str or not value:
        raise ValueError(f"{where} must be a nonempty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{where} must be encodable as UTF-8") from exc
    return value


def _kernel_table(hashes):
    if type(hashes) is not dict:
        raise ValueError("kernel_hashes must be a dict")
    for stem, digest in hashes.items():
        _text(stem, "kernel_hashes stem")
        if type(digest) is not str or not _DIGEST.fullmatch(digest):
            raise ValueError("kernel_hashes values must be 64 lowercase hex digits")
    return dict(sorted(hashes.items()))


def _layout(slots):
    if type(slots) is not list:
        raise ValueError("arena_slots must be a list")
    by_id = {}
    for index, slot in enumerate(slots):
        where = f"arena_slots[{index}]"
        _fields(slot, where, ("slot_id", "byte_offset", "byte_size", "alignment"))
        slot_id = _integer(slot["slot_id"], f"{where}.slot_id")
        if slot_id in by_id:
            raise ValueError(f"{where} has a duplicate slot_id")
        start = _integer(slot["byte_offset"], f"{where}.byte_offset")
        _integer(slot["byte_size"], f"{where}.byte_size", 1)
        alignment = _integer(slot["alignment"], f"{where}.alignment", 1)
        if alignment & (alignment - 1):
            raise ValueError(f"{where}.alignment must be a power of two")
        if start % alignment:
            raise ValueError(f"{where}.byte_offset is not aligned")
        by_id[slot_id] = slot.copy()

    end = 0
    for slot in sorted(by_id.values(), key=lambda s: s["byte_offset"]):
        if slot["byte_offset"] < end:
            raise ValueError("arena_slots overlap")
        end = slot["byte_offset"] + slot["byte_size"]
    return by_id, end


def _argument(arg, where, slots):
    # Reject non-string keys before lookup can invoke their equality methods.
    if type(arg) is not dict or any(type(key) is not str for key in arg):
        raise ValueError(f"{where} must be a dict with string keys")
    kind = arg.get("kind")
    if type(kind) is not str:
        raise ValueError(f"{where}.kind must be a string")
    if kind == "arena":
        _fields(arg, where, ("kind", "slot_id", "offset"), ("byte_size",))
        slot_id = _integer(arg["slot_id"], f"{where}.slot_id")
        if slot_id not in slots:
            raise ValueError(f"{where} references an unknown slot_id")
        offset = _integer(arg["offset"], f"{where}.offset")
        size = _integer(arg.get("byte_size", 1), f"{where}.byte_size", 1)
        if offset + size > slots[slot_id]["byte_size"]:
            raise ValueError(f"{where} exceeds the arena slot bounds")
        return arg.copy()

    if kind not in ("scalar_i", "scalar_f"):
        raise ValueError(f"{where} has an unknown kind")
    _fields(arg, where, ("kind", "value"))
    value = arg["value"]
    if kind == "scalar_i":
        _integer(value, f"{where}.value", minimum=None)
    else:
        if type(value) is not int and type(value) is not float:
            raise ValueError(f"{where}.value must be an integer or float")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{where}.value overflows float") from exc
        if not math.isfinite(value):
            raise ValueError(f"{where}.value must be finite")
    return {"kind": kind, "value": value}


def _node_table(nodes, hashes, slots):
    if type(nodes) is not list or not nodes:
        raise ValueError("nodes must be a nonempty list")
    by_id = {}
    for index, node in enumerate(nodes):
        where = f"nodes[{index}]"
        _fields(node, where, ("id", "stem", "gx", "args"), ("deps",))
        node_id = _integer(node["id"], f"{where}.id")
        if node_id in by_id:
            raise ValueError(f"{where} has a duplicate id")
        stem = _text(node["stem"], f"{where}.stem")
        if stem not in hashes:
            raise ValueError(f"{where} references an unknown kernel stem")
        gx = _integer(node["gx"], f"{where}.gx", 1)
        if type(node["args"]) is not list:
            raise ValueError(f"{where}.args must be a list")
        args = [
            _argument(arg, f"{where}.args[{i}]", slots)
            for i, arg in enumerate(node["args"])
        ]
        deps = node.get("deps", [])
        if type(deps) is not list:
            raise ValueError(f"{where}.deps must be a list")
        seen = set()
        for dep in deps:
            _integer(dep, f"{where}.deps entry")
            if dep == node_id:
                raise ValueError(f"{where} has a self-dependency")
            if dep in seen:
                raise ValueError(f"{where} has a duplicate dependency")
            seen.add(dep)
        by_id[node_id] = {
            "id": node_id, "stem": stem, "gx": gx, "args": args, "deps": sorted(seen),
        }
    return by_id


def _topological_order(by_id):
    successors = {i: [] for i in by_id}
    remaining = {}
    for node_id, node in by_id.items():
        remaining[node_id] = len(node["deps"])
        for dep in node["deps"]:
            if dep not in by_id:
                raise ValueError("nodes contain an unknown dependency")
            successors[dep].append(node_id)

    ready = [i for i in by_id if remaining[i] == 0]
    ordered = []
    while ready:
        # Defer newly ready nodes even if their IDs precede the current level.
        level, ready = sorted(ready), []
        for node_id in level:
            ordered.append(by_id[node_id])
            for child in successors[node_id]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    ready.append(child)
    if len(ordered) != len(by_id):
        raise ValueError("cycle in node dependencies")
    return ordered


def build_ir_manifest(
    *, target_sm: int, driver_fingerprint: str, kernel_hashes: dict,
    arena_slots: list, nodes: list,
) -> dict:
    """Check a graph and return a normalized snapshot with fresh containers."""
    if _integer(target_sm, "target_sm", 80) > 120:
        raise ValueError("target_sm must be at most 120")
    _text(driver_fingerprint, "driver_fingerprint")
    hashes = _kernel_table(kernel_hashes)
    slots, arena_bytes = _layout(arena_slots)
    commands = _node_table(nodes, hashes, slots)
    return {
        "schema_version": SCHEMA_VERSION,
        "target_sm": target_sm,
        "driver_fingerprint": driver_fingerprint,
        "kernel_hashes": hashes,
        "arena_bytes": arena_bytes,
        "arena_slots": [slots[i] for i in sorted(slots)],
        "nodes": _topological_order(commands),
    }


def _validated_snapshot(m) -> dict:
    """Validate the stored layout and return the builder's normalized copy."""
    _fields(m, "manifest", _MANIFEST_FIELDS)
    if _integer(m["schema_version"], "schema_version") != SCHEMA_VERSION:
        raise ValueError("unsupported schema_version")
    _integer(m["arena_bytes"], "arena_bytes")
    rebuilt = build_ir_manifest(
        target_sm=m["target_sm"], driver_fingerprint=m["driver_fingerprint"],
        kernel_hashes=m["kernel_hashes"], arena_slots=m["arena_slots"], nodes=m["nodes"],
    )
    if m["arena_bytes"] != rebuilt["arena_bytes"]:
        raise ValueError("arena_bytes does not match the arena layout")
    if m["arena_slots"] != rebuilt["arena_slots"]:
        raise ValueError("arena_slots must be in slot_id order")
    # Compare scheduling fields separately from arguments. Converting a scalar_f
    # integer to float may change its numeric value without changing the DAG.
    for node, expected in zip(m["nodes"], rebuilt["nodes"], strict=True):
        if node["id"] != expected["id"]:
            raise ValueError("stored nodes must be in level order")
        if node.get("deps") != expected["deps"]:
            raise ValueError("stored nodes require sorted deps lists")
    return rebuilt


def validate_ir_manifest(m) -> list[str]:
    """Return an empty list on success or a diagnostic for any malformed input."""
    try:
        _validated_snapshot(m)
    except Exception as exc:
        return [str(exc) or type(exc).__name__]
    return []


def check_ir_usable(
    m, *, current_driver_fingerprint: str, current_target_sm: int,
    current_kernel_hashes: dict,
) -> dict:
    """Check format first, then compare exact runtime bindings in priority order."""
    errors = validate_ir_manifest(m)
    if errors:
        reason = "invalid_manifest"
    elif m["target_sm"] != current_target_sm:
        reason = "target_sm_mismatch"
    elif m["driver_fingerprint"] != current_driver_fingerprint:
        reason = "driver_fingerprint_mismatch"
    elif m["kernel_hashes"] != current_kernel_hashes:
        reason = "kernel_hash_mismatch"
    else:
        reason = None
    return {"usable": reason is None, "reason": reason, "errors": errors}


def canonical_json_bytes(m) -> bytes:
    """Encode a JSON dictionary deterministically, independent of key order."""
    if not isinstance(m, dict):
        raise ValueError("expected a JSON dictionary")
    try:
        return json.dumps(
            m, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        ).encode("utf-8")
    except (TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("cannot encode JSON dictionary") from exc


def manifest_digest(m) -> str:
    return hashlib.sha256(canonical_json_bytes(m)).hexdigest()


def save_ir_manifest(path, m) -> None:
    """Validate and encode before touching the destination, then publish atomically."""
    data = canonical_json_bytes(_validated_snapshot(m))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


def _unique_object(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("duplicate JSON field in manifest")
    return record


def load_ir_manifest(path) -> dict:
    """Read a UTF-8 manifest, propagating filesystem errors and rejecting bad data."""
    try:
        manifest = json.loads(
            Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
        )
    except RecursionError as exc:
        raise ValueError("manifest JSON is too deeply nested") from exc
    return _validated_snapshot(manifest)
