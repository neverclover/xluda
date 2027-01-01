"""Deterministic weighted sliding windows for nonempty string keys.

All times are caller-supplied integer milliseconds. Each key has its own
clock, initially None. An allow call may repeat the last accepted timestamp
or move forward. Invalid inputs and clock rollbacks raise ValueError before
any state change.

The active window is (now_ms - window_ms, now_ms]. With window_ms=100,
an event at t=0 counts at t=99 and expires exactly at t=100. Acceptance
commits the pruned log plus the new event and advances the key's clock.
Counters count requests regardless of weight. A valid rejection increments
only rejected_count, preserving even the expired entries in the stored log.
The returned weights and event count always describe the active window.
The stored weight includes all retained entries. Each admission subtracts
the expired prefix and adds the incoming cost. A burst that fits without
expiring entries takes amortized constant time per admission.

For a rejected request, the earliest retry is when the oldest prefix with
enough weight expires. Its final event at t expires at t + window_ms.
The delay assumes no intervening admissions. A cost above the limit can
never fit and returns retry_after_ms=None. Successful calls return zero.

inspect filters the retained log at any nonnegative timestamp, without
advancing the clock or recovering entries pruned by prior admissions.
stats reports stored counts. Reading an unknown key leaves it unregistered.
reset removes the log, counters and clock for one key.

    >>> limiter = SlidingWindowLimiter(window_ms=100, limit=3)
    >>> limiter.allow("api", cost=2, now_ms=0)["remaining_weight"]
    1
    >>> limiter.allow("api", cost=2, now_ms=99)["retry_after_ms"]
    1
    >>> limiter.allow("api", cost=2, now_ms=100)["allowed"]
    True
    >>> limiter.inspect("api", now_ms=200)["used_weight"]
    0
    >>> limiter.stats(None)["api"]["window_events_stored"]
    1
    >>> limiter.reset("api")
    >>> limiter.allow("api", now_ms=0)["allowed"]
    True

Run the examples and all limiter tests from the repository root (CPU only).
The suite includes a 2,000-step replay against a per-millisecond model and
an 8,192-request burst at one timestamp.

    python -B -m doctest tools/sliding_window_limiter.py
    python -B tests/runtime_reliability/test_sliding_window_limiter.py -v
"""

from dataclasses import dataclass, field


def _check_int(name: str, value: object, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _check_key(key: str) -> None:
    if not isinstance(key, str) or not key:
        raise ValueError("key must be a nonempty string")


@dataclass
class _KeyState:
    events: list[tuple[int, int]] = field(default_factory=list)
    stored_weight: int = 0
    accepted_count: int = 0
    rejected_count: int = 0
    last_now_ms: int | None = None
    last_decision: dict | None = None

    def snapshot(self) -> dict:
        return {
            "accepted_count": self.accepted_count,
            "rejected_count": self.rejected_count,
            "window_events_stored": len(self.events),
            "last_now_ms": self.last_now_ms,
        }


class SlidingWindowLimiter:
    """Limit the sum of accepted costs independently for each key."""

    def __init__(self, *, window_ms: int, limit: int) -> None:
        _check_int("window_ms", window_ms, 1)
        _check_int("limit", limit, 1)
        self.window_ms = window_ms
        self.limit = limit
        self._states: dict[str, _KeyState] = {}

    def allow(self, key: str, cost: int = 1, now_ms: int | None = None) -> dict:
        """Decide one request. now_ms is required, positionally or by keyword."""
        _check_key(key)
        _check_int("cost", cost, 1)
        _check_int("now_ms", now_ms, 0)
        state = self._states.get(key)
        if state is None:
            state = _KeyState()
            self._states[key] = state
        elif state.last_now_ms is not None and now_ms < state.last_now_ms:
            raise ValueError("now_ms precedes the last acceptance for this key")

        # The clock check guarantees there are no future entries. Discount
        # expired weights locally until we know the request can be admitted.
        events = state.events
        cutoff = now_ms - self.window_ms
        used = state.stored_weight
        expired = 0
        for timestamp, weight in events:
            if timestamp > cutoff:
                break
            used -= weight
            expired += 1

        excess = used + cost - self.limit
        allowed = excess <= 0
        if allowed:
            if expired:
                del events[:expired]
            events.append((now_ms, cost))
            used += cost
            state.stored_weight = used
            state.last_now_ms = now_ms
            state.accepted_count += 1
            window_count = len(events)
            retry_after_ms = 0
        else:
            state.rejected_count += 1
            window_count = len(events) - expired
            retry_after_ms = None
            if cost <= self.limit:
                for index in range(expired, len(events)):
                    timestamp, weight = events[index]
                    excess -= weight
                    if excess <= 0:
                        retry_after_ms = timestamp + self.window_ms - now_ms
                        break

        decision = {
            "allowed": allowed,
            "key": key,
            "cost": cost,
            "now_ms": now_ms,
            "used_weight": used,
            "remaining_weight": self.limit - used,
            "retry_after_ms": retry_after_ms,
            "window_count": window_count,
        }
        if allowed:
            state.last_decision = decision.copy()
        return decision

    def inspect(self, key: str, *, now_ms: int) -> dict:
        """Preview the window without registering the key or committing a prune."""
        _check_key(key)
        _check_int("now_ms", now_ms, 0)
        state = self._states.get(key)
        cutoff = now_ms - self.window_ms
        used = count = 0
        if state is not None:
            for timestamp, weight in state.events:
                if cutoff < timestamp <= now_ms:
                    used += weight
                    count += 1
        return {
            "used_weight": used,
            "remaining_weight": self.limit - used,
            "window_count": count,
            "limit": self.limit,
            "window_ms": self.window_ms,
        }

    def stats(self, key: str | None = None) -> dict:
        """Return a snapshot for one key or a mapping for all registered keys."""
        if key is None:
            return {name: state.snapshot() for name, state in self._states.items()}
        _check_key(key)
        state = self._states.get(key)
        return (state if state is not None else _KeyState()).snapshot()

    def reset(self, key: str) -> None:
        """Forget one key, if present."""
        _check_key(key)
        self._states.pop(key, None)
