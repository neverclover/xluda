"""In-memory, fixed-size trace records and CRC32 snapshots for CPU diagnostics.

    >>> ring = TraceRing(4)
    >>> event = dict(event_kind=1, flags=0, stream_id=2, kernel_id=3,
    ...              timestamp_ns=400, status_code=0, aux_code=-1)
    >>> ring.push(event)
    0
    >>> restored = TraceRing.load_snapshot(ring.export_snapshot())
    >>> restored.iter_records(since_seq=0) == [dict(seq=0, **event)]
    True
    >>> restored.push(event)
    1
    >>> block = b"".join(pack_record(row) for row in restored.iter_records())
    >>> unpack_record(memoryview(block)[RECORD_BYTES:])["seq"]
    1
    >>> restored.clear()
    >>> restored.push(event)
    0

Run the CPU-only tests from the repository root with Python 3.13.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_trace_ring_codec.py" -v
    python -B -X utf8 -m doctest tools/trace_ring_codec.py

Append -k TraceRingBoundaryTests to the unittest command to run the boundary
cases, including 50 repeatable push/clear sequences checked against a list.

Each slot holds one 48-byte little-endian record. pack_record ignores extra
keys. unpack_record accepts bytes, bytearray and memoryview slices, including
strided byte views. push ignores any supplied seq and advances its own sequence
only on success. clear resets the sequence and counters without erasing slots.
The ring allocates its bytearray once and performs no file I/O. Callers sharing
a ring between threads must serialize access, including snapshot export.

Version 1 uses a 20-byte header. The <4sHHQ fields (magic, version, record
size, count) occupy 16 bytes, followed by four reserved zero bytes. Live
records follow in increasing seq order. A little-endian uint32 CRC32 covers
the entire header and all records. An empty snapshot occupies 24 bytes.

On restore, total_pushed and next_seq are one past the last seq, or zero
for an empty snapshot. Older history and any gaps count as dropped records.
Restoring into a larger ring preserves that count until new writes overwrite
live records. The default capacity is twice the live count, with a minimum
of 16 and a maximum of 10,000,000. After the last uint64 seq, push raises
ValueError until clear resets the ring.
"""

import struct
import zlib


RECORD_STRUCT = struct.Struct("<QIIQQQii")
RECORD_BYTES = RECORD_STRUCT.size
_U64 = (0, 1 << 64)
_U32 = (0, 1 << 32)
_I32 = (-(1 << 31), 1 << 31)
_FIELD_BOUNDS = {
    "seq": _U64,
    "event_kind": _U32,
    "flags": _U32,
    "stream_id": _U64,
    "kernel_id": _U64,
    "timestamp_ns": _U64,
    "status_code": _I32,
    "aux_code": _I32,
}
FIELD_NAMES = tuple(_FIELD_BOUNDS)

SNAPSHOT_MAGIC = b"XLTR"
SNAPSHOT_VERSION = 1
SNAPSHOT_HEADER_STRUCT = struct.Struct("<4sHHQ")
_RESERVED = bytes(4)
SNAPSHOT_HEADER_BYTES = SNAPSHOT_HEADER_STRUCT.size + len(_RESERVED)
_CRC_STRUCT = struct.Struct("<I")
_MAX_CAPACITY = 10_000_000


def pack_record(rec: dict) -> bytes:
    """Validate all eight integer fields and pack them, ignoring extra keys."""
    if not isinstance(rec, dict):
        raise ValueError("record must be a dict")
    values = []
    for name, (lower, upper) in _FIELD_BOUNDS.items():
        value = rec.get(name)
        if type(value) is not int or not lower <= value < upper:
            raise ValueError(f"{name} must be present and an in-range integer")
        values.append(value)
    return RECORD_STRUCT.pack(*values)


def unpack_record(data: bytes | bytearray | memoryview) -> dict:
    """Decode exactly one record, including from a strided byte view."""
    if isinstance(data, memoryview):
        # Scalar views have no len(). For typed views len() counts elements.
        if data.ndim == 0 or len(data) != RECORD_BYTES or data.nbytes != RECORD_BYTES:
            raise ValueError("expected a byte view of one record")
        if not data.c_contiguous:
            data = data.tobytes()
    elif not isinstance(data, (bytes, bytearray)) or len(data) != RECORD_BYTES:
        raise ValueError("expected exactly one 48-byte record")
    return dict(zip(FIELD_NAMES, RECORD_STRUCT.unpack(data)))


def _check_capacity(capacity: int) -> None:
    if type(capacity) is not int or not 1 <= capacity <= _MAX_CAPACITY:
        raise ValueError("capacity_records must be an integer from 1 to 10,000,000")


class TraceRing:
    """A fixed-capacity trace ring that overwrites the oldest live record."""

    def __init__(self, capacity_records: int):
        _check_capacity(capacity_records)
        self._capacity_records = capacity_records
        self._buf = bytearray(capacity_records * RECORD_BYTES)
        self.clear()

    def clear(self) -> None:
        """Reset all counters without reallocating or erasing the slots."""
        self._next_seq = 0
        self._total_pushed = 0
        self._dropped = 0

    def __len__(self) -> int:
        # Restored history may include gaps even when the ring has free slots.
        return self._total_pushed - self._dropped

    def push(self, fields: dict) -> int:
        """Append a validated record and return its seq, ignoring any input seq."""
        if not isinstance(fields, dict):
            raise ValueError("fields must be a dict")
        seq = self._next_seq
        packed = pack_record({**fields, "seq": seq})
        offset = (self._total_pushed % self._capacity_records) * RECORD_BYTES
        self._buf[offset:offset + RECORD_BYTES] = packed
        self._total_pushed += 1
        self._next_seq += 1
        self._dropped = max(self._dropped, self._total_pushed - self._capacity_records)
        return seq

    def stats(self) -> dict:
        """Return current counts, including any history inferred at restore."""
        return {
            "capacity_records": self._capacity_records,
            "alive_records": len(self),
            "total_pushed": self._total_pushed,
            "dropped_records": self._dropped,
            "next_seq": self._next_seq,
            "buffer_bytes": len(self._buf),
        }

    def _live_spans(self):
        """Yield the live slots in order as at most two contiguous byte views."""
        # The logical start is total_pushed - len(self), equal to _dropped.
        start = (self._dropped % self._capacity_records) * RECORD_BYTES
        size = len(self) * RECORD_BYTES
        view = memoryview(self._buf)
        first = view[start:start + size]
        yield first
        if len(first) < size:
            yield view[:size - len(first)]

    def iter_records(self, *, since_seq: int | None = None) -> list[dict]:
        """Return oldest first, clipping an inclusive since_seq to live history."""
        if since_seq is not None and (type(since_seq) is not int or since_seq < 0):
            raise ValueError("since_seq must be a nonnegative integer or None")
        return [
            dict(zip(FIELD_NAMES, values))
            for span in self._live_spans()
            for values in RECORD_STRUCT.iter_unpack(span)
            if since_seq is None or values[0] >= since_seq
        ]

    def export_snapshot(self) -> bytes:
        """Copy the header, live slots and trailing CRC32 into immutable bytes."""
        header = SNAPSHOT_HEADER_STRUCT.pack(
            SNAPSHOT_MAGIC, SNAPSHOT_VERSION, RECORD_BYTES, len(self)
        ) + _RESERVED
        chunks = (header, *self._live_spans())
        crc = 0
        for chunk in chunks:
            crc = zlib.crc32(chunk, crc)
        return b"".join((*chunks, _CRC_STRUCT.pack(crc & 0xFFFFFFFF)))

    @classmethod
    def load_snapshot(cls, data: bytes, *, capacity_records: int | None = None) -> "TraceRing":
        """Validate the complete snapshot before allocating and restoring slots."""
        overhead = SNAPSHOT_HEADER_BYTES + _CRC_STRUCT.size
        if not isinstance(data, bytes) or len(data) < overhead:
            raise ValueError("expected snapshot bytes with a complete header and CRC32")
        magic, version, size, count = SNAPSHOT_HEADER_STRUCT.unpack_from(data)
        if magic != SNAPSHOT_MAGIC or version != SNAPSHOT_VERSION or size != RECORD_BYTES:
            raise ValueError("invalid snapshot magic, version or record size")
        if data[SNAPSHOT_HEADER_STRUCT.size:SNAPSHOT_HEADER_BYTES] != _RESERVED:
            raise ValueError("reserved header bytes must be zero")
        if len(data) != overhead + count * RECORD_BYTES:
            raise ValueError("snapshot length does not match record count")
        if capacity_records is None:
            capacity_records = min(_MAX_CAPACITY, max(16, count * 2))
        _check_capacity(capacity_records)
        if capacity_records < count:
            raise ValueError("capacity_records is smaller than the live record count")

        view = memoryview(data)
        expected_crc, = _CRC_STRUCT.unpack_from(view, -_CRC_STRUCT.size)
        if (zlib.crc32(view[:-_CRC_STRUCT.size]) & 0xFFFFFFFF) != expected_crc:
            raise ValueError("snapshot CRC32 mismatch")
        body = view[SNAPSHOT_HEADER_BYTES:-_CRC_STRUCT.size]
        last_seq = -1
        for values in RECORD_STRUCT.iter_unpack(body):
            if values[0] <= last_seq:
                raise ValueError("snapshot seq must be strictly increasing")
            last_seq = values[0]

        ring = cls(capacity_records)
        ring._next_seq = ring._total_pushed = last_seq + 1
        ring._dropped = ring._total_pushed - count
        # Place the last record immediately before the next physical write slot.
        offset = 0
        for span in ring._live_spans():
            span[:] = body[offset:offset + len(span)]
            offset += len(span)
        return ring
