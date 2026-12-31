"""CPU-only reference model for ROADMAP.md P3.3, stream-ordered memory pools.

StreamPoolModel(release_threshold=DEFAULT_RELEASE_THRESHOLD) models one pool.
Sizes and thresholds are bytes. Stream IDs can be any stable hashable values.
The model tracks ordering and accounting without allocating device memory.

Each successful allocation, free, event record or wait ticks its stream s and
sets known[s][s] to clock[s]. Events and frees copy the stream's vector at
that instant. A wait merges the recorded vector by component-wise maximum,
including dependencies learned from earlier waits. A block freed on f can be
reused immediately on f by FIFO ordering. Another stream s can reuse it iff
known[s].get(f, 0) >= release_vector[f]. An event recorded before the free
therefore cannot authorize reuse, even if the wait happens after the free.

Public operations

* malloc(size, on_stream) returns block_id, reused, size and stream. Only
  exact sizes match. The lowest eligible ID wins. New IDs start at 1 and
  increase even across trims.
* free(block_id, on_stream) caches a live block on the freeing stream and
  returns ok=True with reason freed. The caller orders its last use before
  free. Unknown or already freed IDs return ok=False with reason
  invalid_block_or_already_freed.
* record_event(event_id, on_stream) replaces the event snapshot and returns
  None. Prior waits keep their observed versions.
* wait_event(on_stream, event_id) merges the latest snapshot and returns
  ok=True with reason event_waited. An unrecorded ID returns ok=False with
  reason event_not_recorded. Neither failed free nor failed wait changes clocks.
* trim(target_bytes=None, on_stream_for_trim="default") models an explicit
  reclamation point. It keeps up to target_bytes, defaulting to the pool's
  threshold (initially zero). An explicit target applies to this call only.
  Releasing whole blocks in ascending ID order can leave fewer bytes than
  the target. The result reports released IDs and bytes, remaining free
  bytes and blocks, and the pool threshold.
  The stream argument is informational. Trimming creates no stream ordering.
* set_release_threshold(value, on_stream_for_trim="default") sets the cap
  and immediately returns the result of trim().
* stats() reports live and free counts and bytes, the threshold, and
  cumulative successful and reused allocation counts.

Sizes must be positive integers. Event IDs, thresholds and explicit trim
targets must be nonnegative integers. Invalid values, including bool, raise
ValueError before any state change.

Example showing a cross-stream handoff and a one-time cache flush

    >>> pool = StreamPoolModel(release_threshold=4096)
    >>> block = pool.malloc(1024, "producer")
    >>> pool.free(block["block_id"], "producer")["ok"]
    True
    >>> pool.record_event(1, "producer")
    >>> pool.wait_event("consumer", 1)["ok"]
    True
    >>> next_block = pool.malloc(1024, "consumer")
    >>> next_block["reused"] and next_block["block_id"] == block["block_id"]
    True
    >>> pool.free(next_block["block_id"], "consumer")["ok"]
    True
    >>> pool.trim(target_bytes=0)["released_bytes"]
    1024
    >>> pool.stats()["release_threshold"]
    4096

Run the example and the full CPU test suite from the repository root

    python -B -m doctest tools/mempool_policy_model.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_mempool_policy_model.py" -v

Append -k TestStreamPoolBoundaries to the unittest command to run only the
boundary cases and the 1,000-step multistream test with fixed seed 2027.
"""

from collections.abc import Hashable


DEFAULT_RELEASE_THRESHOLD = 0


def _check_integer(name: str, value: int, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum} (bool is invalid)")


class StreamPoolModel:
    """Model exact-size reuse across streams and whole-block cache trimming."""

    def __init__(self, release_threshold: int = DEFAULT_RELEASE_THRESHOLD):
        _check_integer("release_threshold", release_threshold)
        self.release_threshold = release_threshold
        self.live_blocks: dict[int, dict] = {}
        self.free_pool: dict[int, dict] = {}
        self.clock: dict[Hashable, int] = {}
        self.known: dict[Hashable, dict[Hashable, int]] = {}
        self.events: dict[int, dict[Hashable, int]] = {}
        self._next_block_id = 1
        self.total_allocations = 0
        self.reused_allocations = 0

    def _tick(self, stream: Hashable) -> None:
        self.clock[stream] = self.clock.get(stream, 0) + 1
        self.known.setdefault(stream, {})[stream] = self.clock[stream]

    def record_event(self, event_id: int, on_stream: Hashable) -> None:
        _check_integer("event_id", event_id)
        self._tick(on_stream)
        self.events[event_id] = self.known[on_stream].copy()

    def wait_event(self, on_stream: Hashable, event_id: int) -> dict:
        _check_integer("event_id", event_id)
        if event_id not in self.events:
            return {"ok": False, "reason": "event_not_recorded"}

        self._tick(on_stream)
        known = self.known[on_stream]
        for stream, version in self.events[event_id].items():
            known[stream] = max(known.get(stream, 0), version)
        known[on_stream] = self.clock[on_stream]
        return {"ok": True, "reason": "event_waited"}

    def _can_reuse(self, block: dict, stream: Hashable) -> bool:
        source = block["last_free_stream"]
        return (
            stream == source
            or self.known[stream].get(source, 0) >= block["release_vector"][source]
        )

    def malloc(self, size: int, on_stream: Hashable) -> dict:
        _check_integer("size", size, minimum=1)
        self._tick(on_stream)
        candidates = (
            bid
            for bid, block in self.free_pool.items()
            if block["size"] == size and self._can_reuse(block, on_stream)
        )
        block_id = min(candidates, default=None)
        reused = block_id is not None
        if block_id is None:
            block_id = self._next_block_id
            self._next_block_id += 1
        else:
            del self.free_pool[block_id]
            self.reused_allocations += 1

        self.live_blocks[block_id] = {
            "size": size,
            "alloc_stream": on_stream,
            "freed": False,
            "free_stream": None,
            "free_seq": 0,
        }
        self.total_allocations += 1
        return {
            "block_id": block_id,
            "reused": reused,
            "size": size,
            "stream": on_stream,
        }

    def free(self, block_id: int, on_stream: Hashable) -> dict:
        if (
            isinstance(block_id, bool)
            or not isinstance(block_id, int)
            or block_id not in self.live_blocks
        ):
            return {"ok": False, "reason": "invalid_block_or_already_freed"}

        self._tick(on_stream)
        block = self.live_blocks.pop(block_id)
        self.free_pool[block_id] = {
            "size": block["size"],
            "last_free_stream": on_stream,
            "release_vector": self.known[on_stream].copy(),
        }
        return {"ok": True, "reason": "freed"}

    def _free_bytes(self) -> int:
        return sum(block["size"] for block in self.free_pool.values())

    def trim(
        self, target_bytes: int | None = None, on_stream_for_trim: Hashable = "default"
    ) -> dict:
        if target_bytes is None:
            target_bytes = self.release_threshold
        else:
            _check_integer("target_bytes", target_bytes)

        free_bytes = self._free_bytes()
        to_release = max(0, free_bytes - target_bytes)
        released_bytes = 0
        released_ids = []
        if to_release:
            for block_id in sorted(self.free_pool):
                released_bytes += self.free_pool.pop(block_id)["size"]
                released_ids.append(block_id)
                if released_bytes >= to_release:
                    break

        return {
            "released_bytes": released_bytes,
            "released_block_ids": released_ids,
            "remaining_free_bytes": free_bytes - released_bytes,
            "remaining_free_blocks": len(self.free_pool),
            "release_threshold": self.release_threshold,
        }

    def set_release_threshold(
        self, value: int, on_stream_for_trim: Hashable = "default"
    ) -> dict:
        _check_integer("release_threshold", value)
        self.release_threshold = value
        return self.trim(on_stream_for_trim=on_stream_for_trim)

    def stats(self) -> dict:
        return {
            "live_blocks": len(self.live_blocks),
            "live_bytes": sum(block["size"] for block in self.live_blocks.values()),
            "free_blocks": len(self.free_pool),
            "free_bytes": self._free_bytes(),
            "release_threshold": self.release_threshold,
            "total_allocations": self.total_allocations,
            "reused_allocations": self.reused_allocations,
        }
