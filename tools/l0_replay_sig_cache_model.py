"""CPU reference model for DecodeChainExecutor-style Level Zero replay.

The executor can fall back from command list replay to direct L0 dispatch
and then to the legacy launcher. This model studies the replay tier alone.
Signatures represent values, so the model never allocates or pins buffers.

One global LRU holds at most max_graphs slots across all streams. A slot is
identified by (stream_key, struct_sig), where struct_sig describes topology
such as queue, layer count and dtype. A missing slot requires a new recording.
Within a slot, only the most recent ptr_sig (e.g. input, output and weights)
is bound. An identical binding is a hit. A changed binding costs a rebind
and retains the graph ID. Alternating output addresses thus pay a rebind
on every switch. In the three-field submit result, action == "record" is
the indicator that a handle was created.

Each successful submit refreshes recency and needs its own complete call.
Capacity eviction closes the least recently submitted slot with zero work
in flight. Busy slots are skipped, never queued for later eviction. If none
is ready, a miss at capacity fails without changing any state. Only capacity
replacements count as evictions.

invalidate_struct returns True on the first request for a resident graph.
It closes a ready handle immediately or marks a busy one pending until its
last complete call. An absent or already pending slot returns False. While
pending, the slot occupies capacity and submit for that (stream_key, struct_sig)
raises ValueError("slot pending invalidate") for any valid pointer binding.
Rejection leaves recency, counters and bindings unchanged. Once the last
reference is released, the next submit for that key records a fresh graph ID.

Example with a changing output pointer

    >>> cache = ReplayCacheModel(max_graphs=2)
    >>> for output in (102, 102, 103):
    ...     result = cache.submit(7, (7, 32, 1), (101, output, 104))
    ...     print(result["action"], result["graph_id"])
    ...     cache.complete(result["graph_id"])
    record 1
    hit 1
    rebind 1
    >>> cache.invalidate_struct(7, (7, 32, 1))
    True
    >>> cache.closed_graph_ids
    [1]

Invalidating a graph with outstanding work

    >>> graph = cache.submit(7, (7, 32, 1), (101, 102, 104))
    >>> cache.invalidate_struct(7, (7, 32, 1))
    True
    >>> cache.invalidate_struct(7, (7, 32, 1))
    False
    >>> cache.submit(7, (7, 32, 1), (101, 103, 104))
    Traceback (most recent call last):
        ...
    ValueError: slot pending invalidate
    >>> cache.complete(graph["graph_id"])
    >>> cache.closed_graph_ids
    [1, 2]

Run the full CPU suite from the repository root with Python 3.13

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_l0_replay_sig_cache_model.py" -v

Append -k ReplayCacheBoundaryTests to run only the boundary and stress tests.
Check the examples with python -B -X utf8 -m doctest tools/l0_replay_sig_cache_model.py.
"""

from collections import OrderedDict
from dataclasses import dataclass


def _check_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a non-boolean integer")


def _check_signature(name, value):
    if not isinstance(value, tuple) or not value:
        raise ValueError(f"{name} must be a nonempty tuple")
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError(f"{name} must contain only hashable values") from exc


def _slot_key(stream_key, struct_sig):
    _check_int("stream_key", stream_key)
    _check_signature("struct_sig", struct_sig)
    return stream_key, struct_sig


def _snapshot_value(value):
    if isinstance(value, tuple):
        return [_snapshot_value(item) for item in value]
    if value is None or isinstance(value, (int, float, str)):
        return value
    return repr(value)


@dataclass(slots=True)
class _Slot:
    graph_id: int
    last_ptr_sig: tuple
    in_flight: int = 0
    hits: int = 0
    rebinds: int = 0
    records: int = 1

    @property
    def state(self) -> str:
        return "in_flight" if self.in_flight else "ready"


class ReplayCacheModel:
    """Model one ordered trace of submissions, completions and invalidations."""

    def __init__(self, max_graphs: int = 32):
        _check_int("max_graphs", max_graphs)
        if max_graphs <= 0:
            raise ValueError("max_graphs must be positive")
        self.max_graphs = max_graphs
        self._cache: OrderedDict[tuple[int, tuple], _Slot] = OrderedDict()
        self._key_by_id: dict[int, tuple[int, tuple]] = {}
        self.pending_invalidate: set[int] = set()
        self.closed_graph_ids: list[int] = []
        self._records_total = 0
        self._hits_total = 0
        self._rebinds_total = 0
        self._evictions_total = 0

    def _close(self, key) -> int:
        slot = self._cache[key]
        assert slot.state == "ready"
        del self._cache[key]
        del self._key_by_id[slot.graph_id]
        self.pending_invalidate.discard(slot.graph_id)
        self.closed_graph_ids.append(slot.graph_id)
        return slot.graph_id

    def _evict_oldest_ready(self) -> int:
        for key, slot in self._cache.items():
            if slot.state == "ready":
                evicted = self._close(key)
                self._evictions_total += 1
                return evicted
        raise RuntimeError("all cache slots in flight")

    def submit(self, stream_key: int, struct_sig: tuple, ptr_sig: tuple) -> dict:
        """Acquire one in-flight reference and report the binding action."""
        key = _slot_key(stream_key, struct_sig)
        _check_signature("ptr_sig", ptr_sig)
        slot = self._cache.get(key)
        evicted = None
        if slot is None:
            if len(self._cache) >= self.max_graphs:
                evicted = self._evict_oldest_ready()
            # Exactly one new ID per recording, including after invalidation.
            self._records_total += 1
            slot = _Slot(self._records_total, ptr_sig)
            self._cache[key] = slot
            self._key_by_id[slot.graph_id] = key
            action = "record"
        else:
            if slot.graph_id in self.pending_invalidate:
                raise ValueError("slot pending invalidate")
            self._cache.move_to_end(key)
            if slot.last_ptr_sig == ptr_sig:
                slot.hits += 1
                self._hits_total += 1
                action = "hit"
            else:
                slot.last_ptr_sig = ptr_sig
                slot.rebinds += 1
                self._rebinds_total += 1
                action = "rebind"
        slot.in_flight += 1
        return {"action": action, "graph_id": slot.graph_id, "evicted_graph_id": evicted}

    def complete(self, graph_id: int) -> None:
        """Release a single reference without refreshing LRU order."""
        _check_int("graph_id", graph_id)
        key = self._key_by_id.get(graph_id)
        if key is None:
            raise ValueError("unknown graph_id")
        slot = self._cache[key]
        if slot.in_flight == 0:
            raise ValueError("no outstanding submission for graph_id")
        slot.in_flight -= 1
        if slot.in_flight == 0 and graph_id in self.pending_invalidate:
            self._close(key)

    def invalidate_struct(self, stream_key: int, struct_sig: tuple) -> bool:
        """Return True only when this call initiates or performs a close."""
        key = _slot_key(stream_key, struct_sig)
        slot = self._cache.get(key)
        if slot is None or slot.graph_id in self.pending_invalidate:
            return False
        if slot.in_flight:
            self.pending_invalidate.add(slot.graph_id)
        else:
            self._close(key)
        return True

    def stats(self) -> dict:
        """Return lifetime action counts and current handle and reference counts."""
        return {
            "records_total": self._records_total,
            "hits_total": self._hits_total,
            "rebinds_total": self._rebinds_total,
            "evictions_total": self._evictions_total,
            "closed_handles_count": len(self.closed_graph_ids),
            "open_slots": len(self._cache),
            "in_flight_total": sum(slot.in_flight for slot in self._cache.values()),
            "pending_invalidate_count": len(self.pending_invalidate),
        }

    def cache_snapshot(self) -> list:
        """Copy slots from MRU to LRU, using lists for tuples and repr for opaque values."""
        return [
            {
                "stream_key": stream,
                "struct_sig": _snapshot_value(struct),
                "graph_id": slot.graph_id,
                "in_flight": slot.in_flight,
                "ptr_sig": _snapshot_value(slot.last_ptr_sig),
            }
            for (stream, struct), slot in reversed(self._cache.items())
        ]
