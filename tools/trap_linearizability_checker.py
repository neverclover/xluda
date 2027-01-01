"""Check a bounded concurrent history against one fresh TrapContextModel.

Use plain operation dictionaries. The list may be in any order. For example,
the sync below can take effect before the trap at their shared timestamp.

    >>> events = [
    ...     dict(id=8, thread_id=1, op="trap", args={"code": 17},
    ...          start=1, end=3, result=True),
    ...     dict(id=5, thread_id=2, op="sync", args={},
    ...          start=3, end=4, result=0),
    ... ]
    >>> check_preconditions(events)
    []
    >>> is_linearizable(events)["witness_order"]
    [5, 8]

Across threads A must precede B only if A.end < B.start (strictly less).
Equal endpoints allow either order. Each thread issues only one call at a
time. Its closed intervals [start, end] must be disjoint, including at the
endpoints, so increasing start time gives its program order. Point calls
are valid. For example, [-2, -1], [0, 0] and [1, 2] can appear on one
thread. Times, IDs and codes can be negative. Only trap and set_last_error
require args["code"].

Use sync to observe the shared trap flag. A trap updates only its caller's
last-error slot. Another thread can still get its own previous error until
it consumes or replaces that value, or reset_context clears all slots.
Trap returns bool, sync and the two error queries return int, and both
set_last_error and reset_context return None. A recorded result of the wrong
type is a failed observation in the search, even when True == 1 or False == 0.

DFS tries enabled operations in input order on independent model copies.
The completed positions, raw flag and thread slots determine future behavior.
checked_states counts distinct DFS states entered, including the initial
state and a successful terminal state. The default bound of nine operations
limits exponential search. Invalid or oversized histories have ok=False and
no verdict. A completed search with no witness has is_linearizable=False.
The default context_sticky policy reports 710 until reset. Pass
sticky_policy="clear_on_sync" or a nonzero trap_return_code to check other
configurations. Invalid model parameters raise ValueError in both APIs.

Run the CPU tests from the repository root. They include an exhaustive
unsuccessful search with nine overlapping calls and two runs of each of
50 seeded histories to check witness and state-count reproducibility.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_trap_linearizability_checker.py" -v
"""

from copy import deepcopy
from itertools import pairwise
from threading import Lock
from typing import TypedDict

from tools.trap_flag_context_model import TrapContextModel


class Operation(TypedDict):
    id: int
    thread_id: int
    op: str
    args: dict
    start: int
    end: int
    result: object


_OPS = {"trap", "sync", "get_last_error", "peek_last_error", "set_last_error", "reset_context"}


def _history_errors(events: list[dict]) -> list[str]:
    # A proxy can advertise a container via __class__ without supporting
    # iteration or lookup. Check actual inheritance before using the object.
    if not issubclass(type(events), list):
        return ["events must be a list"]

    errors = []
    ids = set()
    intervals = {}
    for i, event in enumerate(events):
        where = f"events[{i}]"
        if not issubclass(type(event), dict):
            errors.append(f"{where} must be a dict")
            continue
        missing = Operation.__required_keys__.difference(event)
        if missing:
            errors.append(f"{where} missing {', '.join(sorted(missing))}")
            continue

        op, args = event["op"], event["args"]
        if type(op) is not str or op not in _OPS:
            errors.append(f"{where}.op is unknown")
        if not issubclass(type(args), dict):
            errors.append(f"{where}.args must be a dict")
        elif op in ("trap", "set_last_error"):
            code = args.get("code")
            if type(code) is not int or (op == "trap" and code == 0):
                errors.append(f"{where}.args.code must be an int and nonzero for trap")

        bad = [k for k in ("id", "thread_id", "start", "end") if type(event[k]) is not int]
        if bad:
            errors.append(f"{where} requires non-bool integers for {', '.join(bad)}")
            continue
        if event["id"] in ids:
            errors.append(f"{where} has a duplicate id")
        ids.add(event["id"])
        start, end = event["start"], event["end"]
        if start > end:
            errors.append(f"{where}.start exceeds end")
        else:
            intervals.setdefault(event["thread_id"], []).append((start, end, i))

    for calls in intervals.values():
        for (_, end, i), (start, _, j) in pairwise(sorted(calls)):
            if end >= start:
                errors.append(f"events[{i}] and events[{j}] overlap on the same thread")
    return errors


def check_preconditions(
    events: list[dict], *, sticky_policy: str = "context_sticky", trap_return_code: int = 710
) -> list[str]:
    """Validate the model configuration and collect structural history errors."""
    TrapContextModel(0, sticky_policy=sticky_policy, trap_return_code=trap_return_code)
    return _history_errors(events)


def _predecessors(events: list[dict]) -> list[int]:
    """Use list positions as bits so IDs need not be dense or positive."""
    masks = []
    for call in events:
        mask = 0
        for i, other in enumerate(events):
            same_thread = other["thread_id"] == call["thread_id"]
            if other["end"] < call["start"] or (same_thread and other["start"] < call["start"]):
                mask |= 1 << i
        masks.append(mask)
    return masks


def _execute(model: TrapContextModel, event: Operation) -> object:
    op, thread = event["op"], event["thread_id"]
    if op == "trap":
        return model.device_trap(event["args"]["code"], thread_id=thread)
    if op == "set_last_error":
        return model.set_last_error(event["args"]["code"], thread_id=thread)
    if op == "reset_context":
        return model.reset_context()
    # Only sync, get_last_error and peek_last_error remain after validation.
    return getattr(model, op)(thread_id=thread)


def is_linearizable(
    events: list[dict],
    *,
    sticky_policy: str = "context_sticky",
    trap_return_code: int = 710,
    max_operations: int = 9,
) -> dict:
    """Return the first matching serial order of IDs, or a precise failure verdict."""
    initial = TrapContextModel(0, sticky_policy=sticky_policy, trap_return_code=trap_return_code)
    if type(max_operations) is not int:
        raise ValueError("max_operations must be an integer")
    error = None
    if issubclass(type(events), list) and len(events) > max_operations:
        error = "history_too_large"
    elif _history_errors(events):
        error = "invalid_history"
    if error:
        return {
            "ok": False, "is_linearizable": None, "witness_order": None,
            "checked_states": 0, "error": error,
        }

    predecessors = _predecessors(events)
    complete = (1 << len(events)) - 1
    visited = set()

    def search(done: int, model: TrapContextModel) -> list[int] | None:
        # Configuration is fixed and the completed operations determine all
        # cumulative counts. A different order can still change flag or slots.
        state = model.snapshot()
        key = (done, state["trap_flag"], tuple(state["thread_last_errors"].items()))
        if key in visited:
            return None
        visited.add(key)
        if done == complete:
            return []

        for i, event in enumerate(events):
            bit = 1 << i
            if done & bit or predecessors[i] & ~done:
                continue
            # The model's lock cannot be deep-copied. Give each private
            # branch its own lock while copying all state, including counters.
            branch = deepcopy(model, {id(model._lock): Lock()})
            actual = _execute(branch, event)
            expected = event["result"]
            if type(actual) is type(expected) and actual == expected:
                suffix = search(done | bit, branch)
                if suffix is not None:
                    return [event["id"], *suffix]
        return None

    witness = search(0, initial)
    return {
        "ok": True,
        "is_linearizable": witness is not None,
        "witness_order": witness,
        "checked_states": len(visited),
        "error": None,
    }
