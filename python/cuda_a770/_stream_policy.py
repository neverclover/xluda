"""CPU-only CUDA stream policy for ROADMAP Phase 3 P3.2 (multi-queue execution).

Use StreamSpec(stream_id, kind, non_blocking=False, priority=0) to describe
one stream. Its ID is a nonempty string or a nonnegative integer. The kind
is STREAM_KIND_LEGACY_DEFAULT, STREAM_KIND_PER_THREAD_DEFAULT or
STREAM_KIND_EXPLICIT. Even for IDs 0, 1 and 2, only the kind selects default
stream semantics. CUDA_STREAM_DEFAULT (0) and CUDA_STREAM_NON_BLOCKING (1)
are creation flags. Both default kinds require non_blocking=False.

is_default_stream(s) -> bool checks the kind. is_blocking_stream(s) -> bool
returns the negation of s.non_blocking.
effective_priority(s, priority_range=(-5, 0)) -> int clamps the requested
integer priority to the inclusive bounds. Smaller numbers mean higher
priority. Priority does not impose execution dependencies.

streams_implicitly_sync(s1, s2) -> tuple[bool, str] returns (ordered, reason_code).
Equal IDs and kinds identify the same ordered stream. The legacy default synchronizes
with blocking streams. This model assumes a single host thread and applies
the same rule to its per-thread default, including explicit blocking streams.
The legacy rule takes precedence when comparing the two default kinds.
Distinct explicit streams are independent even when BOTH are blocking.
The non_blocking flag only controls implicit synchronization with defaults.

event_cross_stream_order(record_stream, wait_stream) -> dict returns
ordered=True and edge=[record_id, wait_id], even for non-blocking streams.

plan_command_batch(streams, ops) -> list[list[str]] takes (op_id, stream_id_key)
pairs in launch order. Each launch follows the last on its own stream and the last
on each other stream that implicitly synchronizes with it. Thus a default
launch waits for earlier blocking work, and later blocking work waits for
the default. The result is a list of earliest execution layers, each sorted
by operation ID. Events are modeled separately. No GPU work is submitted.

The planner validates unique stream IDs before processing any operations,
even for an empty batch. With valid streams, empty ops return []. Operation
IDs must be unique strings. Keys match stream IDs directly, with no conversion
between strings and integers. Each call starts with no prior launches and
leaves the inputs unchanged.
TypeError indicates an invalid argument type, including bool as an integer.
ValueError indicates an invalid value, unknown kind or stream ID, duplicate
ID, or malformed priority range (expected an ordered pair of integers).

In this example D1 waits for A1, and A2 waits for D1. N1 can run alongside
A1 even though it was issued last. An event can still order D1 before N1.

    >>> a = StreamSpec("A", STREAM_KIND_EXPLICIT, priority=-5)
    >>> d = StreamSpec("D", STREAM_KIND_LEGACY_DEFAULT)
    >>> n = StreamSpec("N", STREAM_KIND_EXPLICIT, non_blocking=True)
    >>> effective_priority(a)
    -5
    >>> ops = [("A1", "A"), ("D1", "D"), ("A2", "A"), ("N1", "N")]
    >>> plan_command_batch([a, d, n], ops)
    [['A1', 'N1'], ['D1'], ['A2']]
    >>> event_cross_stream_order(d, n)["edge"]
    ['D', 'N']

Run the example and full stream policy suite offline from the repository root.
Both commands use the standard library and bypass package initialization.

    python -B -m doctest python/cuda_a770/_stream_policy.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_stream_policy.py" -v
"""

from __future__ import annotations

from dataclasses import dataclass


CUDA_STREAM_DEFAULT = 0
CUDA_STREAM_NON_BLOCKING = 0x1
STREAM_KIND_LEGACY_DEFAULT = "legacy_default"
STREAM_KIND_PER_THREAD_DEFAULT = "per_thread_default"
STREAM_KIND_EXPLICIT = "explicit"
DEFAULT_PRIORITY_RANGE = (-5, 0)

_DEFAULT_KINDS = (STREAM_KIND_LEGACY_DEFAULT, STREAM_KIND_PER_THREAD_DEFAULT)
_STREAM_KINDS = (*_DEFAULT_KINDS, STREAM_KIND_EXPLICIT)


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_stream_id(value: str | int) -> None:
    if isinstance(value, str):
        if not value:
            raise ValueError("stream_id must not be empty")
    elif not _is_integer(value):
        raise TypeError("stream_id must be a string or an integer, excluding bool")
    elif value < 0:
        raise ValueError("integer stream_id must be nonnegative")


@dataclass(frozen=True)
class StreamSpec:
    """Immutable stream identity, creation flag and requested priority."""

    stream_id: str | int
    kind: str
    non_blocking: bool = False
    priority: int = 0

    def __post_init__(self) -> None:
        _validate_stream_id(self.stream_id)
        if not isinstance(self.kind, str) or self.kind not in _STREAM_KINDS:
            raise ValueError(f"unknown stream kind {self.kind!r}")
        if not isinstance(self.non_blocking, bool):
            raise TypeError("non_blocking must be a bool")
        if self.kind in _DEFAULT_KINDS and self.non_blocking:
            raise ValueError(f"{self.kind} requires non_blocking=False")
        if not _is_integer(self.priority):
            raise TypeError("priority must be an integer, excluding bool")


def _require_stream(value: object, name: str) -> None:
    if not isinstance(value, StreamSpec):
        raise TypeError(f"{name} must be a StreamSpec")


def is_default_stream(s: StreamSpec) -> bool:
    """Identify either default kind without interpreting a raw handle."""
    _require_stream(s, "s")
    return s.kind in _DEFAULT_KINDS


def is_blocking_stream(s: StreamSpec) -> bool:
    """Return whether the stream participates in default-stream ordering."""
    _require_stream(s, "s")
    return not s.non_blocking


def effective_priority(
    s: StreamSpec, priority_range: tuple[int, int] = DEFAULT_PRIORITY_RANGE
) -> int:
    """Clamp the requested priority without modifying the stream."""
    _require_stream(s, "s")
    if (
        not isinstance(priority_range, tuple)
        or len(priority_range) != 2
        or not all(_is_integer(bound) for bound in priority_range)
    ):
        raise ValueError("priority_range must be a tuple of two integers (no bool)")
    lo, hi = priority_range
    if lo > hi:
        raise ValueError("priority_range requires lo <= hi")
    return min(hi, max(lo, s.priority))


def streams_implicitly_sync(s1: StreamSpec, s2: StreamSpec) -> tuple[bool, str]:
    """Explain whether launch order alone orders this pair in one thread."""
    _require_stream(s1, "s1")
    _require_stream(s2, "s2")
    if s1.stream_id == s2.stream_id and s1.kind == s2.kind:
        return True, "same_stream"

    # Check legacy first so the reason is symmetric for mixed defaults.
    for kind in _DEFAULT_KINDS:
        if s1.kind == kind:
            other = s2
        elif s2.kind == kind:
            other = s1
        else:
            continue
        if other.non_blocking:
            return False, f"{kind}_exempt_non_blocking"
        return True, f"{kind}_syncs_blocking_stream"

    return False, "independent_explicit_streams"


def event_cross_stream_order(
    record_stream: StreamSpec, wait_stream: StreamSpec
) -> dict:
    """Describe the directed dependency established by an event record/wait."""
    _require_stream(record_stream, "record_stream")
    _require_stream(wait_stream, "wait_stream")
    return {
        "ordered": True,
        "mechanism": "event_dependency",
        "edge": [record_stream.stream_id, wait_stream.stream_id],
        "default_stream_rule_applies": False,
        "note": "event_record_wait_orders_regardless_of_non_blocking_flag",
    }


def plan_command_batch(
    streams: list[StreamSpec], ops: list[tuple[str, str]]
) -> list[list[str]]:
    """Layer launches by same-stream and implicit default-stream dependencies.

    For each (op_id, stream_id_key), use the last issued operation on every
    synchronizing stream, including the current one. Earlier operations on
    each such stream are already ordered transitively. All edges point forward
    in launch order, so this is a topological traversal. An operation starts
    one layer after its latest predecessor, or in layer zero if it has none.
    """
    if not isinstance(streams, list) or not isinstance(ops, list):
        raise TypeError("streams and ops must be lists")

    by_id: dict[str | int, StreamSpec] = {}
    for index, stream in enumerate(streams):
        _require_stream(stream, f"streams[{index}]")
        if stream.stream_id in by_id:
            raise ValueError(f"duplicate stream_id {stream.stream_id!r}")
        by_id[stream.stream_id] = stream

    last_op_on_stream: dict[str | int, str] = {}
    layer_of: dict[str, int] = {}
    layers: list[list[str]] = []
    for index, op in enumerate(ops):
        if not isinstance(op, tuple):
            raise TypeError(f"ops[{index}] must be a tuple")
        if len(op) != 2:
            raise ValueError(f"ops[{index}] must contain (op_id, stream_id_key)")
        op_id, key = op
        if not isinstance(op_id, str):
            raise TypeError(f"ops[{index}] requires a string op_id")
        if op_id in layer_of:
            raise ValueError(f"duplicate op_id {op_id!r}")
        _validate_stream_id(key)
        if key not in by_id:
            raise ValueError(f"unknown stream_id {key!r} for operation {op_id!r}")

        current = by_id[key]
        layer = 0
        for other_key, previous in last_op_on_stream.items():
            other = by_id[other_key]
            if other_key == key or streams_implicitly_sync(other, current)[0]:
                layer = max(layer, layer_of[previous] + 1)

        if layer == len(layers):
            layers.append([])
        layers[layer].append(op_id)
        layer_of[op_id] = layer
        last_op_on_stream[key] = op_id

    for layer_ops in layers:
        layer_ops.sort()
    return layers
