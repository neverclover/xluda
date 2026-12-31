"""Deterministic, CPU-only reference for the NVRTC PTX cache.

This model covers ROADMAP.md Phase 0 P0.8 and Phase 6 item 5. Replay the same
accesses as src/nvrtc/nvrtc.cpp to compare bounded LRU eviction with its
256-entry whole-cache flush. The model uses no compiler or wall clock.

NVRTCCacheModel(capacity=192, low_water=128) requires 1 <= low_water < capacity.
Each successful lookup and each put advances the sequence number once and
makes the key most recently used (MRU). A miss only increments misses.

* get(key: str, size_hint: int | None = None) -> tuple[object, bool] returns
  (value, True) even for a cached None, or (None, False) on a miss. A hit
  accepts a nonnegative size hint, but only put changes the recorded size.
  Misses ignore the hint.
* put(key: str, value: object, size_bytes: int = 0) -> dict inserts or replaces
  a value, then reports inserted_or_updated, evicted_keys (oldest first),
  evicted_count and trigger (none, count, bytes or count_and_bytes).
* set_byte_budget(max_total_bytes: int | None) -> list[str] applies a positive
  budget immediately, returning evicted keys in order. None disables it.
* len(model) counts residents. keys_mru_to_lru() -> list[str] snapshots their
  order. stats() -> dict returns an independent snapshot of size, total_bytes,
  hits, misses, evictions, full_clears (always zero) and hit_rate (zero before
  the first get). Evictions include both puts and immediate budget trims.
* replay_trace(operations: list[dict], capacity=192, low_water=128) -> dict
  executes get records with op and key, and put records with an additional
  value and optional size (default 0). It extends the stats with ordered
  all_evicted_keys (including repetitions) and final_keys_mru_to_lru.

Check both limits after a write, including replacements. A count strictly
above capacity triggers eviction to at most low_water entries. Bytes strictly
above the budget trigger eviction to at most floor(budget * low_water /
capacity) bytes. If both trigger, satisfy both targets. Pop one LRU entry
at a time, even when an oversized write must itself be evicted.

Numeric arguments require integers excluding bool and raise ValueError on
invalid types or ranges. All strings are valid keys, including the empty
string. Non-string keys and malformed container types raise TypeError.
Required trace fields must be present even in a defaultdict. Missing fields
raise KeyError and unknown ops raise ValueError.

For example, lower the budget below the size of a cached entry, then disable
the budget before the next write.

    >>> cache = NVRTCCacheModel(capacity=2, low_water=1)
    >>> cache.put("kernel", None, 4)["trigger"]
    'none'
    >>> cache.get("kernel")
    (None, True)
    >>> cache.set_byte_budget(3)
    ['kernel']
    >>> cache.set_byte_budget(None)
    []
    >>> replay_trace([{"op": "put", "key": "", "value": None},
    ...               {"op": "get", "key": ""}])["hits"]
    1

Run the examples and the full CPU-only policy suite from the repository root.

    python -B -m doctest tools/nvrtc_cache_policy.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_nvrtc_cache_policy.py" -v
"""

from collections import OrderedDict


DEFAULT_CAPACITY = 192
DEFAULT_LOW_WATER = 128


def _require_int(name: str, value: int, minimum: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (excluding bool)")


def _require_key(key: str) -> None:
    if not isinstance(key, str):
        raise TypeError("cache key must be a string")


class NVRTCCacheModel:
    """Single ordered stream of cache accesses, with the LRU entry first."""

    def __init__(
        self, capacity: int = DEFAULT_CAPACITY, low_water: int = DEFAULT_LOW_WATER
    ) -> None:
        _require_int("capacity", capacity, 2)
        _require_int("low_water", low_water, 1)
        if low_water >= capacity:
            raise ValueError("low_water must be strictly less than capacity")

        self.capacity = capacity
        self.low_water = low_water
        self.max_total_bytes: int | None = None
        self._entries: OrderedDict[str, tuple[object, int, int]] = OrderedDict()
        self._clock = 0
        self.total_bytes = 0
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._entries)

    @property
    def full_clears(self) -> int:
        """Read-only metric for comparison with the whole-cache flush policy."""
        return 0

    @property
    def byte_low_water(self) -> int | None:
        if self.max_total_bytes is None:
            return None
        return self.max_total_bytes * self.low_water // self.capacity

    def _record_mru(self, key: str, value: object, size_bytes: int) -> None:
        self._clock += 1
        self._entries[key] = (value, size_bytes, self._clock)
        self._entries.move_to_end(key)

    def get(self, key: str, size_hint: int | None = None) -> tuple[object, bool]:
        _require_key(key)
        if key not in self._entries:
            self.misses += 1
            return None, False

        if size_hint is not None:
            _require_int("size_hint", size_hint, 0)
        value, size, _ = self._entries[key]
        self._record_mru(key, value, size)
        self.hits += 1
        return value, True

    def put(self, key: str, value: object, size_bytes: int = 0) -> dict:
        _require_key(key)
        _require_int("size_bytes", size_bytes, 0)
        if key in self._entries:
            self.total_bytes -= self._entries[key][1]
        self._record_mru(key, value, size_bytes)
        self.total_bytes += size_bytes
        trigger, evicted = self._trim()
        return {
            "inserted_or_updated": True,
            "evicted_keys": evicted,
            "evicted_count": len(evicted),
            "trigger": trigger,
        }

    def set_byte_budget(self, max_total_bytes: int | None) -> list[str]:
        if max_total_bytes is not None:
            _require_int("max_total_bytes", max_total_bytes, 1)
        self.max_total_bytes = max_total_bytes
        _, evicted = self._trim()
        return evicted

    def _trim(self) -> tuple[str, list[str]]:
        # Keep the original triggers until their low-water targets are met.
        over_count = len(self) > self.capacity
        over_bytes = (
            self.max_total_bytes is not None and self.total_bytes > self.max_total_bytes
        )
        if not over_count and not over_bytes:
            return "none", []

        if over_count and over_bytes:
            trigger = "count_and_bytes"
        else:
            trigger = "count" if over_count else "bytes"

        byte_target = self.byte_low_water if over_bytes else None
        evicted = []
        while (over_count and len(self) > self.low_water) or (
            byte_target is not None and self.total_bytes > byte_target
        ):
            key, (_, size, _) = self._entries.popitem(last=False)
            self.total_bytes -= size
            evicted.append(key)
        self.evictions += len(evicted)
        return trigger, evicted

    def stats(self) -> dict:
        accesses = self.hits + self.misses
        return {
            "size": len(self),
            "total_bytes": self.total_bytes,
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "full_clears": self.full_clears,
            "hit_rate": self.hits / accesses if accesses else 0.0,
        }

    def keys_mru_to_lru(self) -> list[str]:
        return list(reversed(self._entries))


def replay_trace(
    operations: list[dict],
    capacity: int = DEFAULT_CAPACITY,
    low_water: int = DEFAULT_LOW_WATER,
) -> dict:
    """Run one trace in a fresh cache, preserving the order of all evictions."""
    if not isinstance(operations, list):
        raise TypeError("operations must be a list of dictionaries")

    model = NVRTCCacheModel(capacity, low_water)
    evicted = []
    for index, record in enumerate(operations):
        if not isinstance(record, dict):
            raise TypeError(f"operations[{index}] must be a dictionary")
        # Subclass lookups can create missing fields (e.g. defaultdict).
        # Read only stored fields without copying ordinary trace dictionaries.
        if type(record) is not dict:
            record = dict(record)
        try:
            op = record["op"]
            if op == "get":
                model.get(record["key"])
            elif op == "put":
                report = model.put(record["key"], record["value"], record.get("size", 0))
                evicted.extend(report["evicted_keys"])
            else:
                raise ValueError(f"unknown op {op!r}")
        except KeyError as exc:
            raise KeyError(f"operations[{index}] is missing {exc}") from exc
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"operations[{index}]: {exc}") from exc

    return {
        **model.stats(),
        "all_evicted_keys": evicted,
        "final_keys_mru_to_lru": model.keys_mru_to_lru(),
    }
