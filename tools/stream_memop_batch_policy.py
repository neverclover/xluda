"""CPU reference model for ordered CUDA-style stream memory operations.

Memory is a private copy of an address-to-integer mapping. A write replaces
one entry. A wait reads the low 32 or 64 bits at its address, defaulting to
zero without inserting an entry. FLUSH (wait flags bit 0) is accepted as
metadata because every stream sees the same memory. Masks are available
only through evaluate_condition().

Use validate_op(op) or validate_batch(ops) to check inputs without running
them. Operation fields have string names. Conditions are case-sensitive
and must be eq, neq, lte or gte. Addresses are non-negative byte offsets
aligned to 4 bytes for 32-bit operations and 8 bytes for 64-bit operations.
Address zero is valid for both widths.

simulate_batch validates the entire batch before execution. A failed wait
blocks every subsequent operation, so one check suffices to detect a stall.
Steps count attempts, including that final check. max_steps is validated for
callers that supply a polling budget, but this model never polls.

>>> write = {"type": "write32", "addr": 4, "value": 7}
>>> wait = {"type": "wait32", "addr": 4, "value": 7, "cond": "eq"}
>>> simulate_batch({}, [write, wait])["ok"]
True
>>> simulate_batch({}, [wait, write])["timed_out"]
True

In simulate_interleaved each (stream, index) schedules exactly one attempt.
The index must equal the stream's completed count. A suspended stream keeps
its wait index and can only retry that same index. A failed retry consumes
the schedule entry as a no-op. A successful retry consumes the entry to
complete just the wait, advancing by one. A write alone never wakes a stream.

>>> streams = {"A": [wait, write], "B": [write]}
>>> schedule = [("A", 0), ("A", 0), ("B", 0), ("A", 0), ("A", 1)]
>>> simulate_interleaved({}, streams, schedule)["executed_total"]
3

Run the CPU tests from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_stream_memop_batch_policy.py" -v

The tests use a fixed seed to reproduce 512 batches of mixed-width writes
and waits. They also check partial progress across streams and rejection
of an invalid final operation in a full 1024-operation batch.
"""

import operator
from copy import deepcopy


CONDITION_FLAGS = {"eq": 1, "neq": 2, "lte": 3, "gte": 4}
_COMPARE = {"eq": operator.eq, "neq": operator.ne, "lte": operator.le, "gte": operator.ge}
_WIDTH = {"write32": 32, "write64": 64, "wait32": 32, "wait64": 64}
_WRITE_FIELDS = {"type", "addr", "value", "flags"}
_WAIT_FIELDS = _WRITE_FIELDS | {"cond"}
_FLUSH = 1
_UINT32_MAX = 0xFFFFFFFF


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_unsigned(value: object, bits: int) -> bool:
    return _is_int(value) and 0 <= value < (1 << bits)


def _require_positive(name: str, value: int) -> None:
    if not _is_int(value) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def _valid_condition(cond: object) -> bool:
    return isinstance(cond, str) and cond in CONDITION_FLAGS


def evaluate_condition(
    current_value: int, cond: str, compare_value: int, mask: int | None = None
) -> bool:
    """Compare two unsigned 32-bit values after masking both operands."""
    if not _valid_condition(cond):
        raise ValueError("cond must be eq, neq, lte or gte")
    if mask is None:
        mask = _UINT32_MAX
    for name, value in (
        ("current_value", current_value),
        ("compare_value", compare_value),
        ("mask", mask),
    ):
        if not _is_unsigned(value, 32):
            raise ValueError(f"{name} must be an unsigned 32-bit integer")
    return _COMPARE[cond](current_value & mask, compare_value & mask)


def validate_op(op: dict) -> list[str]:
    """Report invalid fields in a single write or wait, without changing it."""
    if not isinstance(op, dict):
        return ["op must be a dict"]
    kind = op.get("type")
    if not isinstance(kind, str) or kind not in _WIDTH:
        return ["type must be write32, write64, wait32 or wait64"]

    bits = _WIDTH[kind]
    alignment = bits // 8
    is_wait = kind.startswith("wait")
    allowed = _WAIT_FIELDS if is_wait else _WRITE_FIELDS
    errors = []
    for field in op:
        if not isinstance(field, str):
            errors.append("field names must be strings")
        elif field not in allowed:
            errors.append(f"unexpected field {field!r}")

    addr = op.get("addr")
    if not _is_int(addr) or addr < 0:
        errors.append("addr must be a non-negative integer")
    elif addr % alignment:
        errors.append(f"addr requires {alignment}-byte alignment")

    if not _is_unsigned(op.get("value"), bits):
        errors.append(f"value must be an unsigned {bits}-bit integer")
    if is_wait and not _valid_condition(op.get("cond")):
        errors.append("cond must be eq, neq, lte or gte")

    flags = op.get("flags", 0)
    if not _is_unsigned(flags, 32):
        errors.append("flags must be an unsigned 32-bit integer")
    elif is_wait and flags & ~_FLUSH:
        errors.append("wait flags may only contain FLUSH (bit 0)")
    elif not is_wait and flags:
        errors.append("write flags must be zero")
    return errors


def validate_batch(ops: list[dict], max_ops: int = 1024) -> list[str]:
    """Check batch size first and report all operation errors in index order."""
    _require_positive("max_ops", max_ops)
    if not isinstance(ops, list):
        return ["ops must be a list"]
    if not ops:
        return ["CUDA_ERROR_INVALID_VALUE: empty batch"]
    if len(ops) > max_ops:
        return [f"batch exceeds max_ops ({max_ops})"]
    return [
        f"[{index}] {error}"
        for index, op in enumerate(ops)
        for error in validate_op(op)
    ]


def _attempt(memory: dict[int, int], op: dict) -> bool:
    """Attempt one validated operation. Only an unsatisfied wait returns False."""
    kind, addr, value = op["type"], op["addr"], op["value"]
    if kind.startswith("write"):
        memory[addr] = value & _UINT32_MAX if kind == "write32" else value
        return True
    mask = (1 << _WIDTH[kind]) - 1
    current = memory.get(addr, 0) & mask
    return _COMPARE[op["cond"]](current, value)


def simulate_batch(
    initial_memory: dict[int, int], ops: list[dict], *, max_steps: int = 100000
) -> dict:
    """Run a valid batch in order, preserving completed writes on a blocked wait."""
    _require_positive("max_steps", max_steps)
    errors = validate_batch(ops)
    memory = deepcopy(initial_memory)
    executed = steps = 0
    error_index = -1
    timed_out = False
    if errors:
        if errors[0].startswith("["):
            error_index = int(errors[0][1:errors[0].index("]")])
    else:
        for index, op in enumerate(ops):
            steps += 1
            if not _attempt(memory, op):
                error_index = index
                errors = [f"blocked_wait_at_index_{index}"]
                timed_out = True
                break
            executed += 1
    return {
        "ok": not errors,
        "executed_ops": executed,
        "error_index": error_index,
        "errors": errors,
        "memory": memory,
        "steps": steps,
        "timed_out": timed_out,
    }


def simulate_interleaved(
    initial_memory: dict[int, int],
    streams_ops: dict[str, list[dict]],
    schedule: list[tuple[str, int]],
) -> dict:
    """Run explicit attempts in stream order, raising ValueError on an illegal schedule.

    A suspended stream must retry its wait at the same index. The entry is
    a no-op if still blocked, otherwise it completes only that wait. With A
    waiting at index 0 for B's write, [("A", 0), ("B", 0), ("A", 0)]
    completes both operations. Scheduling ("A", 1) before the retry is illegal.
    """
    if not isinstance(streams_ops, dict) or any(
        not isinstance(name, str) or not isinstance(ops, list)
        for name, ops in streams_ops.items()
    ):
        raise ValueError("streams_ops must map stream names to operation lists")
    if not isinstance(schedule, list):
        raise ValueError("schedule must be a list")

    memory = deepcopy(initial_memory)
    next_index = {name: 0 for name in streams_ops}
    waiting_on = {}

    def result() -> dict:
        remaining = {name: len(ops) - next_index[name] for name, ops in streams_ops.items()}
        completed = not any(remaining.values())
        return {
            "ok": completed,
            "all_streams_completed": completed,
            "remaining_ops": remaining,
            "waiting_streams": sorted(waiting_on),
            "memory": memory,
            "executed_total": sum(next_index.values()),
        }

    if any(validate_op(op) for ops in streams_ops.values() for op in ops):
        return result()

    for entry in schedule:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise ValueError("schedule entries must be (stream, index) pairs")
        name, index = entry
        if not isinstance(name, str) or name not in streams_ops:
            raise ValueError(f"unknown stream {name!r}")
        ops = streams_ops[name]
        if not _is_int(index) or not 0 <= index < len(ops):
            raise ValueError(f"invalid index for stream {name!r}")
        expected = waiting_on.get(name, next_index[name])
        if index != expected:
            raise ValueError(f"stream {name!r} expected index {expected}, got {index}")

        if _attempt(memory, ops[index]):
            waiting_on.pop(name, None)
            next_index[name] += 1
        else:
            waiting_on[name] = index

    return result()
