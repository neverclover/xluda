"""CPU reference model for ROADMAP.md Phase 3 P3.1, Level Zero recording and replay.

Use this deterministic model to compare command list lifetimes with the C++
runtime. It records metadata only and never loads a driver or runs a kernel.
The state sequence for replay is open -> closed -> in_flight -> closed.

CommandListModel(list_id, max_commands=4096) starts open. While open, call
append_kernel(kernel_name, *, grid, group, args_count) or
append_memcpy(size_bytes, dst_id, src_id) to record commands. The limit counts
both kinds. close() seals even an empty list. Closing twice gives already_closed.
execute(*, fence_ticket) submits a closed list. Until complete_fence(fence_ticket)
matches that submission, both appends fail with append_requires_open_state
and close, execute and reset fail with command_list_in_flight. Completion
restores the closed recording for direct replay.

reset() clears an open or closed recording. The first submission of each
recording is new. Subsequent submissions count as replays until reset.
close_count, submit_count, replay_count and reset_count are lifetime totals
of successful operations. The last ticket is historical outside in_flight.

On L0CommandQueueModel(), submit_lists(lists) checks a nonempty iterable for
duplicate objects before checking that every list is closed. Repeating an
object gives duplicate_command_list_in_batch without submitting any list or
consuming a ticket. is_batch_replay is true only if every list is replayed.
The zero-based stream_ordinal records submission order.

Each queue assigns tickets starting at 1000. Multiple batches may be pending.
Call signal_ticket(ticket) on the issuing queue. It counts newly completed
lists, returning zero on repeated signals. Each queue remembers the submission
count of each list in the batch. Even if a list completes directly and another
queue reuses the same ticket number for it, a late signal from the first
queue cannot release the new submission. Calls are serial, with no background
progress or thread synchronization.

For example, a recorded copy can be submitted twice with one close.

    queue = L0CommandQueueModel()
    cl = CommandListModel(0)
    cl.append_memcpy(64, "host", "device")
    cl.close()
    for replay in (False, True):
        batch = queue.submit_lists([cl])
        assert batch["is_batch_replay"] is replay
        queue.signal_ticket(batch["ticket"])

Operations return dictionaries with an ok flag. A rejected transition gives
a reason and the list state, if applicable, without changing the recording
or counters. List IDs, tickets and argument counts are nonnegative integers.
Capacity, byte size and all three dimensions of each grid and group must be
positive integers. Names and buffer IDs are nonempty strings. Invalid field
values (including bool for integers) raise ValueError. Invalid batch member
types raise TypeError.

Run the offline CPU suite from the repository root with
python -B -m unittest discover -s tests/runtime_reliability -p "test_cmdlist_model.py" -v

The suite includes a 1000-step state transition test with seed 31038, byte
comparisons across ten replays and overlapping ticket numbers on two queues.
Append -k test_seeded_1000_step to rerun just the deterministic stress test.
"""

from collections.abc import Iterable


STATE_OPEN = "open"
STATE_CLOSED = "closed"
STATE_IN_FLIGHT = "in_flight"

_Dimensions = tuple[int, int, int] | list[int]


def _check_int(name: str, value: int, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (excluding bool)")


def _check_name(name: str, value: str) -> None:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a nonempty string")


def _copy_dimensions(name: str, values: _Dimensions) -> list[int]:
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError(f"{name} must be a tuple or list of three dimensions")
    for index, value in enumerate(values):
        _check_int(f"{name}[{index}]", value, 1)
    return list(values)


class CommandListModel:
    """A reusable recording protected by one fence while in flight."""

    def __init__(self, list_id: int, max_commands: int = 4096):
        _check_int("list_id", list_id)
        _check_int("max_commands", max_commands, 1)
        self.list_id = list_id
        self.max_commands = max_commands
        self.state = STATE_OPEN
        self.commands: list[dict] = []
        self.close_count = 0
        self.submit_count = 0
        self.replay_count = 0
        self.reset_count = 0
        self._last_ticket: int | None = None
        self._executed_since_reset = False

    def _reject(self, reason: str) -> dict:
        return {"ok": False, "reason": reason, "state": self.state}

    def _append(self, op: str, **fields: object) -> dict:
        index = len(self.commands)
        if index >= self.max_commands:
            return self._reject("command_list_capacity_exceeded")
        self.commands.append({"op": op, "index": index, **fields})
        return {"ok": True, "reason": "appended", "command_count": index + 1}

    def append_kernel(
        self, kernel_name: str, *, grid: _Dimensions, group: _Dimensions, args_count: int
    ) -> dict:
        if self.state != STATE_OPEN:
            return self._reject("append_requires_open_state")
        _check_name("kernel_name", kernel_name)
        _check_int("args_count", args_count)
        return self._append(
            "kernel",
            kernel=kernel_name,
            grid=_copy_dimensions("grid", grid),
            group=_copy_dimensions("group", group),
            args_count=args_count,
        )

    def append_memcpy(self, size_bytes: int, dst_id: str, src_id: str) -> dict:
        if self.state != STATE_OPEN:
            return self._reject("append_requires_open_state")
        _check_int("size_bytes", size_bytes, 1)
        _check_name("dst_id", dst_id)
        _check_name("src_id", src_id)
        return self._append("memcpy", bytes=size_bytes, dst=dst_id, src=src_id)

    def close(self) -> dict:
        if self.state == STATE_IN_FLIGHT:
            return self._reject("command_list_in_flight")
        if self.state == STATE_CLOSED:
            return self._reject("already_closed")
        self.state = STATE_CLOSED
        self.close_count += 1
        return {"ok": True, "reason": "closed", "command_count": len(self.commands)}

    def _submission_error(self) -> dict | None:
        if self.state == STATE_IN_FLIGHT:
            return self._reject("command_list_in_flight")
        if self.state != STATE_CLOSED:
            return self._reject("execute_requires_closed_state")
        return None

    def execute(self, *, fence_ticket: int) -> dict:
        _check_int("fence_ticket", fence_ticket)
        error = self._submission_error()
        if error:
            return error
        self.state = STATE_IN_FLIGHT
        self._last_ticket = fence_ticket
        self.submit_count += 1
        is_replay = self._executed_since_reset
        if is_replay:
            self.replay_count += 1
        self._executed_since_reset = True
        return {
            "ok": True,
            "reason": "submitted",
            "ticket": fence_ticket,
            "is_replay": is_replay,
            "command_count": len(self.commands),
        }

    def complete_fence(self, fence_ticket: int) -> dict:
        _check_int("fence_ticket", fence_ticket)
        if self.state != STATE_IN_FLIGHT:
            return self._reject("not_in_flight")
        if fence_ticket != self._last_ticket:
            return self._reject("fence_ticket_mismatch")
        self.state = STATE_CLOSED
        return {"ok": True, "reason": "completed", "state": self.state}

    def reset(self) -> dict:
        if self.state == STATE_IN_FLIGHT:
            return self._reject("command_list_in_flight")
        self.commands.clear()
        self.state = STATE_OPEN
        self.reset_count += 1
        self._executed_since_reset = False
        return {"ok": True, "reason": "reset_to_open", "command_count": 0}


class L0CommandQueueModel:
    """One ordered submission stream with a shared fence per batch."""

    def __init__(self):
        self.ticket_counter = 1000
        self.tickets: dict[int, dict] = {}
        self._pending: dict[int, list[tuple[CommandListModel, int]]] = {}

    def submit_lists(self, lists: Iterable[CommandListModel]) -> dict:
        # Consume iterators once so preflight and execution see the same objects.
        batch = tuple(lists)
        if not batch:
            return {"ok": False, "reason": "empty_submission_batch"}

        seen: set[int] = set()
        for index, cl in enumerate(batch):
            if not isinstance(cl, CommandListModel):
                raise TypeError(f"lists[{index}] must be a CommandListModel")
            if id(cl) in seen:
                return cl._reject("duplicate_command_list_in_batch")
            seen.add(id(cl))

        for cl in batch:
            error = cl._submission_error()
            if error:
                return error

        ticket = self.ticket_counter
        self.ticket_counter += 1
        is_batch_replay = True
        pending = []
        for cl in batch:
            result = cl.execute(fence_ticket=ticket)
            pending.append((cl, cl.submit_count))
            if not result["is_replay"]:
                is_batch_replay = False

        self._pending[ticket] = pending
        self.tickets[ticket] = {
            "list_ids": [cl.list_id for cl in batch],
            "count": len(batch),
            "done": False,
            "stream_ordinal": len(self.tickets),
        }
        return {
            "ok": True,
            "ticket": ticket,
            "count": len(batch),
            "is_batch_replay": is_batch_replay,
        }

    def signal_ticket(self, ticket: int) -> dict:
        _check_int("ticket", ticket)
        record = self.tickets.get(ticket)
        if record is None:
            return {"ok": False, "reason": "unknown_ticket"}
        if record["done"]:
            return {"ok": True, "already_done": True, "completed_lists": 0}

        completed = 0
        for cl, submission in self._pending[ticket]:
            # Tickets are queue-local. After direct completion, another queue
            # can reuse the number for a later submission of this same list.
            if cl.submit_count == submission and cl.complete_fence(ticket)["ok"]:
                completed += 1
        record["done"] = True
        del self._pending[ticket]
        return {"ok": True, "completed_lists": completed}
