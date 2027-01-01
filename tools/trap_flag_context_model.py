"""CPU reference for reporting a PTX trap through a host-pinned USM flag.

Each context owns one flag. Zero means no pending trap. A device writer
compares the flag with zero and stores its raw nonzero diagnostic code only
if it wins. The host observes the flag at cuCtxSynchronize or
cudaDeviceSynchronize and reports the caller's mapped trap_return_code.
The same model can therefore exercise driver and runtime error mappings.
No device memory or CUDA installation is needed.

Two kinds of state have different lifetimes.

* Every device_trap records the mapped error for its triggering thread,
  including writers that lose the race for the flag. Thread IDs are supplied
  explicitly so a single CPU thread can replay a trace. peek_last_error
  observes one slot. get_last_error consumes only that slot. Clearing a
  thread's last error NEVER clears the context flag. set_last_error models
  an unrelated runtime API writing a slot, with zero meaning clear.
* sync checks the shared flag without writing any thread's last error.
  Under the default context_sticky policy, every thread keeps seeing the
  error until reset_context. Under clear_on_sync, the first failing sync
  clears just the flag and allows a new first writer. A context reset clears
  both the flag and all thread slots while retaining cumulative counts.

Operations on one context run under a lock, including the entire first-writer
decision and each snapshot. Snapshots are detached dictionaries of plain
values. The nested thread_last_errors dictionary holds nonzero slots in
ascending thread ID order. Missing slots read as zero. Context IDs may be
nonempty strings or integers. TrapSystem orders integers numerically before
strings in lexical order and keeps 7 and "7" in separate contexts.
Each valid sync adds one to sync_calls_count on success or error.
device_trap increments trap_event_count and leaves sync_calls_count
unchanged. sync_all calls sync once on each included context and applies
that context's policy.

Both raw trap codes and mapped return codes must be nonzero values of
exact type int. Thread IDs and set_last_error values accept integers
including zero. Negative integers are valid. No integer field accepts
bool. Invalid inputs raise ValueError before any state or counter changes.

Example with an arbitrary host error mapping

    >>> system = TrapSystem(trap_return_code=83)
    >>> a = system.get_context("A")
    >>> b = system.get_context("B")
    >>> a.device_trap(17, thread_id=1)
    True
    >>> a.device_trap(29, thread_id=2)
    False
    >>> a.trap_flag
    17
    >>> a.get_last_error(1)
    83
    >>> a.peek_last_error(1)
    0
    >>> a.sync(thread_id=1)
    83
    >>> system.sync_all()
    {'A': 83, 'B': 0}
    >>> system.reset_all()
    >>> a.sync()
    0

The comparison policy lets a later writer claim the flag after one sync

    >>> ctx = TrapContextModel(0, trap_return_code=83, sticky_policy="clear_on_sync")
    >>> ctx.device_trap(17, thread_id=1)
    True
    >>> ctx.sync(thread_id=2), ctx.sync(thread_id=2)
    (83, 0)
    >>> ctx.peek_last_error(1)
    83
    >>> ctx.device_trap(29, thread_id=2)
    True
    >>> ctx.snapshot()["trap_flag"]
    29

A negative first code survives other writes. The two contexts can use
the same thread ID without sharing a last error.

    >>> system = TrapSystem(trap_return_code=83)
    >>> numeric = system.get_context(7)
    >>> text = system.get_context("7")
    >>> numeric.device_trap(-12, thread_id=16)
    True
    >>> numeric.device_trap(21, thread_id=0)
    False
    >>> numeric.trap_flag, numeric.sync_calls_count
    (-12, 0)
    >>> system.sync_all()
    {7: 83, '7': 0}
    >>> numeric.sync_calls_count, text.sync_calls_count
    (1, 1)
    >>> numeric.get_last_error(16), text.get_last_error(16)
    (83, 0)

Run the examples and the full CPU suite from the repository root

    python -B -X utf8 -m doctest tools/trap_flag_context_model.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_trap_flag_context_model.py" -v

Append -k BoundaryAndStressTests to the unittest command for the boundary
cases and a deterministic replay with 32 thread IDs. The full suite also
tests concurrent calls to device_trap and sync and replays a fixed
2,000-step trace under each policy.
"""

from threading import Lock


# Check the actual type before calling int/str descriptors. A proxy can
# report a different __class__ to isinstance without holding a built-in value.
def _integer(value: int, name: str) -> int:
    """Keep bool out of integer slots, including dictionary lookups."""
    if type(value) is bool or not issubclass(type(value), int):
        raise ValueError(f"{name} must be a non-bool integer")
    return int.__int__(value)


def _context_id(value: str | int) -> str | int:
    if issubclass(type(value), str):
        # str(value) can format an enum name instead of its underlying text.
        value = str.__str__(value)
        if not value:
            raise ValueError("context_id must be nonempty")
        return value
    return _integer(value, "context_id")


def _check_trap_code(value: int, name: str) -> None:
    if type(value) is not int or value == 0:
        raise ValueError(f"{name} must be a nonzero int")


def _validated_config(trap_return_code: int, sticky_policy: str) -> tuple[int, str]:
    _check_trap_code(trap_return_code, "trap_return_code")
    if issubclass(type(sticky_policy), str):
        policy = str.__str__(sticky_policy)
        if policy in ("context_sticky", "clear_on_sync"):
            return trap_return_code, policy
    raise ValueError("sticky_policy must be 'context_sticky' or 'clear_on_sync'")


class TrapContextModel:
    """One context's device flag, host thread errors and lifetime counters."""

    def __init__(
        self,
        context_id: str | int,
        *,
        trap_return_code: int,
        sticky_policy: str = "context_sticky",
    ) -> None:
        self._context_id = _context_id(context_id)
        self._trap_return_code, self._sticky_policy = _validated_config(
            trap_return_code, sticky_policy
        )
        self._lock = Lock()
        self._trap_flag = 0
        self._last_errors: dict[int, int] = {}
        self._trap_event_count = 0
        self._context_reset_count = 0
        self._sync_calls_count = 0

    @property
    def context_id(self) -> str | int:
        return self._context_id

    @property
    def trap_return_code(self) -> int:
        return self._trap_return_code

    @property
    def sticky_policy(self) -> str:
        return self._sticky_policy

    @property
    def trap_flag(self) -> int:
        """Raw device code, or zero when the flag is clear."""
        with self._lock:
            return self._trap_flag

    @property
    def trap_event_count(self) -> int:
        """Count every valid trap, including unsuccessful flag writes."""
        with self._lock:
            return self._trap_event_count

    @property
    def context_reset_count(self) -> int:
        with self._lock:
            return self._context_reset_count

    @property
    def sync_calls_count(self) -> int:
        with self._lock:
            return self._sync_calls_count

    def device_trap(self, code: int, *, thread_id: int = 0) -> bool:
        """Record a trap and return whether this writer claimed the flag."""
        _check_trap_code(code, "code")
        thread_id = _integer(thread_id, "thread_id")
        with self._lock:
            self._trap_event_count += 1
            self._last_errors[thread_id] = self._trap_return_code
            if self._trap_flag != 0:
                return False
            self._trap_flag = code
            return True

    def sync(self, *, thread_id: int = 0) -> int:
        """Check the context for any caller, leaving all thread slots intact."""
        _integer(thread_id, "thread_id")
        with self._lock:
            self._sync_calls_count += 1
            if self._trap_flag == 0:
                return 0
            if self._sticky_policy == "clear_on_sync":
                self._trap_flag = 0
            return self._trap_return_code

    def get_last_error(self, thread_id: int = 0) -> int:
        """Consume one thread's error. A sticky flag still fails the next sync."""
        thread_id = _integer(thread_id, "thread_id")
        with self._lock:
            return self._last_errors.pop(thread_id, 0)

    def peek_last_error(self, thread_id: int = 0) -> int:
        """Read one thread's error without consuming it."""
        thread_id = _integer(thread_id, "thread_id")
        with self._lock:
            return self._last_errors.get(thread_id, 0)

    def set_last_error(self, code: int, thread_id: int = 0) -> None:
        """Simulate another runtime API updating only its caller's slot."""
        code = _integer(code, "code")
        thread_id = _integer(thread_id, "thread_id")
        with self._lock:
            if code == 0:
                self._last_errors.pop(thread_id, None)
            else:
                self._last_errors[thread_id] = code

    def reset_context(self) -> None:
        """Model cuDevicePrimaryCtxReset while keeping lifetime statistics."""
        with self._lock:
            self._trap_flag = 0
            self._last_errors.clear()
            self._context_reset_count += 1

    def snapshot(self) -> dict:
        """Copy both dictionary levels at one instant. All leaves are immutable."""
        with self._lock:
            return {
                "context_id": self._context_id,
                "trap_flag": self._trap_flag,
                "trap_return_code": self._trap_return_code,
                "sticky_policy": self._sticky_policy,
                "thread_last_errors": dict(sorted(self._last_errors.items())),
                "trap_event_count": self._trap_event_count,
                "context_reset_count": self._context_reset_count,
                "sync_calls_count": self._sync_calls_count,
            }


class TrapSystem:
    """Lazily create independent contexts with the same mapping and policy.

    Bulk operations take a stable list of contexts, then visit each in ID
    order. Each context transition is atomic. Other contexts can still run
    between visits, and newly registered contexts join the next traversal.
    """

    def __init__(
        self,
        *,
        trap_return_code: int,
        sticky_policy: str = "context_sticky",
    ) -> None:
        self._trap_return_code, self._sticky_policy = _validated_config(
            trap_return_code, sticky_policy
        )
        self._contexts: dict[str | int, TrapContextModel] = {}
        self._lock = Lock()

    def get_context(self, context_id: str | int) -> TrapContextModel:
        """Return the same instance for an ID, including after a reset."""
        # Validate before lookup because True and 1 compare equal in a dict.
        context_id = _context_id(context_id)
        with self._lock:
            if context_id not in self._contexts:
                self._contexts[context_id] = TrapContextModel(
                    context_id,
                    trap_return_code=self._trap_return_code,
                    sticky_policy=self._sticky_policy,
                )
            return self._contexts[context_id]

    def _ordered_contexts(self) -> list[TrapContextModel]:
        with self._lock:
            return sorted(
                self._contexts.values(),
                key=lambda ctx: (isinstance(ctx.context_id, str), ctx.context_id),
            )

    def context_ids(self) -> list[str | int]:
        """Return integer IDs in numeric order, then strings in lexical order."""
        return [ctx.context_id for ctx in self._ordered_contexts()]

    def sync_all(self) -> dict[str | int, int]:
        """Sync once per context, advancing each sync_calls_count by one."""
        return {ctx.context_id: ctx.sync() for ctx in self._ordered_contexts()}

    def reset_all(self) -> None:
        """Reset every registered context in place, preserving its history."""
        for ctx in self._ordered_contexts():
            ctx.reset_context()
