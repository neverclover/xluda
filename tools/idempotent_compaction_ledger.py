"""In-memory reference model for atomic, idempotent batches of integer adds.

Validate the entire batch and hash its canonical JSON before changing anything.
Each new request consumes one sequence number, even for an empty batch. Keep
the first sequence number and digest for every request for the ledger's lifetime.
Only the replay journal and the number of checkpoints are bounded by compaction.

Gap-free replay invariant: for watermark W there is always a checkpoint at
W - 1. The journal contains every transaction from max(1, W) through max_seq
inclusive. For a query at S, take the greatest checkpoint B in [W - 1, S]
and replay all transactions in (B, S]. Sequence 0 has no transaction. At
W = 0 the checkpoint at -1 is empty. Rebuild the new base before pruning.

Pass keep_recent to compact to retain a query window that can only move
forward. The keep_checkpoints budget includes the required base. To limit
full-state copies, space additional checkpoints at least 32 transactions
apart, increasing the spacing as needed to fit the budget. Snapshots report
the current watermark and maximum sequence even for historical queries.

    >>> ledger = CompactingLedger()
    >>> batch = [{"type": "add", "key": "hits", "delta": 3}]
    >>> ledger.apply("first", batch)["seq"]
    1
    >>> ledger.apply("second", [])["seq"]
    2
    >>> ledger.compact(keep_recent=1)["min_queryable_seq"]
    2
    >>> ledger.apply("first", batch)["duplicate"]
    True
    >>> ledger.snapshot_at(2)["state"]
    {'hits': 3}
    >>> for i in range(96):
    ...     _ = ledger.apply(str(i), batch)
    >>> ledger.compact(keep_recent=96, keep_checkpoints=3)["checkpoints_kept"]
    3
    >>> ledger.snapshot_at(40)["state"]
    {'hits': 117}

Run the CPU-only tests from the repository root with Python 3.13. Append
-k test_boundary to the unittest command to run just the boundary tests.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_idempotent_compaction_ledger.py" -v
    python -B -X utf8 -m doctest tools/idempotent_compaction_ledger.py
"""

import copy
import hashlib
import json


_MIN_CHECKPOINT_STRIDE = 32


def _digest(ops: list[dict]) -> str:
    if not isinstance(ops, list):
        raise ValueError("ops must be a list")
    for op in ops:
        if not isinstance(op, dict) or op.get("type") != "add":
            raise ValueError("expected an add operation")
        if not isinstance(op.get("key"), str) or not op["key"]:
            raise ValueError("key must be a nonempty string")
        if type(op.get("delta")) is not int:
            raise ValueError("delta must be an integer")
    try:
        payload = json.dumps(ops, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    except TypeError as exc:
        raise ValueError("ops must be JSON serializable") from exc
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _apply_adds(state: dict[str, int], ops: list[dict]) -> None:
    for op in ops:
        key = op["key"]
        state[key] = state.get(key, 0) + op["delta"]


class CompactingLedger:
    """A sequential ledger with an inclusive, monotone query watermark."""

    def __init__(self) -> None:
        self.state: dict[str, int] = {}
        self.next_seq = 1
        self.journal: dict[int, dict] = {}
        self.processed_requests: dict[str, tuple[int, str]] = {}
        self._min_queryable_seq = 0
        self.checkpoints: dict[int, dict[str, int]] = {-1: {}}

    @property
    def max_seq(self) -> int:
        return self.next_seq - 1

    @property
    def min_queryable_seq(self) -> int:
        return self._min_queryable_seq

    def apply(self, request_id: str, ops: list[dict]) -> dict:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        digest = _digest(ops)
        previous = self.processed_requests.get(request_id)
        if previous is not None:
            seq, original_digest = previous
            if digest != original_digest:
                raise ValueError("idempotency payload conflict")
        else:
            seq = self.next_seq
            batch = copy.deepcopy(ops)
            _apply_adds(self.state, batch)
            self.journal[seq] = {"request_id": request_id, "ops": batch}
            self.processed_requests[request_id] = (seq, digest)
            self.next_seq += 1
        return {
            "applied": previous is None,
            "duplicate": previous is not None,
            "seq": seq,
            "request_id": request_id,
            "current_max_seq": self.max_seq,
        }

    def _replay(self, base: int, base_state: dict[str, int], seq: int) -> dict[str, int]:
        # Keys and values are immutable, so a fresh dict fully isolates the state.
        state = base_state.copy()
        for s in range(max(1, base + 1), seq + 1):
            _apply_adds(state, self.journal[s]["ops"])
        return state

    def _state_at(self, seq: int) -> dict[str, int]:
        """Internal callers can also request the base just below the watermark."""
        floor = self.min_queryable_seq - 1
        base = max(s for s in self.checkpoints if floor <= s <= seq)
        return self._replay(base, self.checkpoints[base], seq)

    def _build_checkpoints(self, base: int, budget: int) -> dict[int, dict[str, int]]:
        """Build successive snapshots in one forward pass over the retained prefix."""
        points = {base: self._state_at(base)}
        origin = max(0, base)
        count = self.max_seq - origin
        stride = max(_MIN_CHECKPOINT_STRIDE, (count + budget - 1) // budget)
        previous = base
        for seq in range(origin + stride, self.max_seq, stride):
            points[seq] = self._replay(previous, points[previous], seq)
            previous = seq
        return points

    def snapshot_at(self, seq: int) -> dict:
        if type(seq) is not int or not 0 <= seq <= self.max_seq:
            raise ValueError("seq out of range")
        if seq < self.min_queryable_seq:
            raise ValueError("seq before compaction watermark")
        return {
            "seq": seq,
            "state": self._state_at(seq),
            "min_queryable_seq": self.min_queryable_seq,
            "max_seq": self.max_seq,
        }

    def compact(self, keep_recent: int, keep_checkpoints: int = 2) -> dict:
        """Advance the watermark and rebuild at most keep_checkpoints snapshots."""
        if type(keep_recent) is not int or keep_recent < 1:
            raise ValueError("keep_recent must be a positive integer")
        if type(keep_checkpoints) is not int or keep_checkpoints < 1:
            raise ValueError("keep_checkpoints must be a positive integer")

        latest = self.max_seq
        if latest:
            new_min = max(self.min_queryable_seq, latest - keep_recent + 1)
            self.checkpoints = self._build_checkpoints(new_min - 1, keep_checkpoints)
            for s in range(max(1, self.min_queryable_seq), new_min):
                del self.journal[s]
            self._min_queryable_seq = new_min
        return {
            "compacted": latest > 0,
            "min_queryable_seq": self.min_queryable_seq,
            "max_seq": latest,
            "journal_entries_kept": len(self.journal),
            "checkpoints_kept": len(self.checkpoints),
        }
