"""CPU-only tests for fixed-size trace records, ring rotation and snapshots."""

import importlib.util
from pathlib import Path
from random import Random
import struct
import unittest
import zlib


TOOL = Path(__file__).resolve().parents[2] / "tools/trace_ring_codec.py"
spec = importlib.util.spec_from_file_location("trace_ring_codec", TOOL)
codec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(codec)
TraceRing = codec.TraceRing

NAMES = (
    "seq", "event_kind", "flags", "stream_id", "kernel_id", "timestamp_ns",
    "status_code", "aux_code",
)
U64_MAX = (1 << 64) - 1
U32_MAX = (1 << 32) - 1
I32_MIN = -(1 << 31)
I32_MAX = (1 << 31) - 1
BAD_NUMBERS = (True, False, 1.0, float("nan"), float("inf"), -float("inf"), "1")


def event(i=0):
    return dict(event_kind=1, flags=2, stream_id=3, kernel_id=4 + i,
                timestamp_ns=100 + i, status_code=-i, aux_code=i)


def record(i):
    return dict(seq=i, **event(i))


def filled(capacity, count):
    ring = TraceRing(capacity)
    for i in range(count):
        ring.push(event(i))
    return ring


def with_crc(payload):
    return payload + struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF)


def snapshot(*rows):
    """Build wire bytes independently of the production codec."""
    header = struct.pack("<4sHHQ4x", b"XLTR", 1, 48, len(rows))
    body = b"".join(struct.pack("<QIIQQQii", *(r[k] for k in NAMES)) for r in rows)
    return with_crc(header + body)


class RecordTests(unittest.TestCase):
    def test_record_layout_and_extremes(self):
        self.assertEqual(codec.RECORD_BYTES, 48)
        self.assertEqual(codec.RECORD_STRUCT.format, "<QIIQQQii")
        self.assertEqual(codec.FIELD_NAMES, NAMES)
        for values in (
            (0,) * 8,
            (U64_MAX, U32_MAX, 0, U64_MAX, 0, U64_MAX, I32_MIN, I32_MAX),
            (0, 0, U32_MAX, 0, U64_MAX, 0, I32_MAX, I32_MIN),
        ):
            row = dict(zip(NAMES, values))
            packed = codec.pack_record(dict(row, extra=42))
            self.assertIsInstance(packed, bytes)
            self.assertEqual(len(packed), 48)
            self.assertEqual(packed, struct.pack("<QIIQQQii", *values))
            decoded = codec.unpack_record(packed)
            self.assertEqual(tuple(decoded), NAMES)
            self.assertEqual(decoded, row)
            self.assertTrue(all(type(x) is int for x in decoded.values()))

    def test_every_field_is_required_and_range_checked(self):
        for name in NAMES:
            row = record(1)
            del row[name]
            with self.subTest(missing=name), self.assertRaises(ValueError):
                codec.pack_record(row)
            low, high = 0, U64_MAX
            if name in ("event_kind", "flags"):
                high = U32_MAX
            if name in ("status_code", "aux_code"):
                low, high = I32_MIN, I32_MAX
            for invalid in (low - 1, high + 1, None, *BAD_NUMBERS):
                with self.subTest(name=name, value=invalid), self.assertRaises(ValueError):
                    codec.pack_record({**row, name: invalid})
        for invalid in (None, 1, [], list(record(1).items())):
            with self.assertRaises(ValueError):
                codec.pack_record(invalid)

    def test_unpack_bytearray_and_memoryview_slices(self):
        data = codec.pack_record(record(17))
        interleaved = bytearray(96)
        interleaved[::2] = data
        for source in (bytearray(data), memoryview(b"a" + data + b"b")[1:49],
                       memoryview(interleaved)[::2]):
            self.assertEqual(codec.unpack_record(source), record(17))

    def test_unpack_rejects_incorrect_lengths_and_types(self):
        for data in (b"", bytes(47), bytearray(49), memoryview(bytes(96)).cast("H"),
                     [0] * 48, "x" * 48, None):
            with self.assertRaises(ValueError):
                codec.unpack_record(data)


class TraceRingTests(unittest.TestCase):
    def test_capacity_and_since_seq_validation(self):
        for invalid in (-1, 0, 10_000_001, None, *BAD_NUMBERS):
            with self.assertRaises(ValueError):
                TraceRing(invalid)
        ring = TraceRing(1)
        for invalid in (-1, *BAD_NUMBERS):
            with self.assertRaises(ValueError):
                ring.iter_records(since_seq=invalid)
        self.assertEqual(ring.iter_records(since_seq=None), [])

    def test_push_assigns_seq_without_mutating_input(self):
        ring = TraceRing(1)
        fields = dict(event(0), seq=False, extra=99)
        original = fields.copy()
        self.assertEqual(ring.push(fields), 0)
        self.assertEqual(fields, original)
        self.assertEqual(ring.iter_records(), [record(0)])
        self.assertEqual(ring.push(dict(event(1), seq=U64_MAX)), 1)
        self.assertEqual(ring.iter_records(), [record(1)])
        self.assertEqual(ring.stats()["dropped_records"], 1)

    def test_failed_push_is_atomic_even_when_full(self):
        ring = filled(3, 5)
        before_stats = ring.stats()
        before_bytes = bytes(ring._buf)
        invalid = [None, list(event().items()), {}, dict(event(), flags=1 << 32),
                   dict(event(), kernel_id=-1), dict(event(), status_code=I32_MIN - 1)]
        for name in NAMES[1:]:
            partial = event()
            del partial[name]
            invalid.append(partial)
            invalid.extend({**partial, name: x} for x in (None, *BAD_NUMBERS))
        for fields in invalid:
            with self.subTest(fields=fields):
                with self.assertRaises(ValueError):
                    ring.push(fields)
                self.assertEqual(ring.stats(), before_stats)
                self.assertEqual(bytes(ring._buf), before_bytes)
        self.assertEqual(ring.push(event(5)), 5)
        self.assertEqual(ring.iter_records(), [record(i) for i in (3, 4, 5)])

    def test_overwrite_counts_and_inclusive_filter(self):
        ring = filled(4, 10)
        self.assertEqual(len(ring), 4)
        stats = ring.stats()
        self.assertEqual(stats, dict(capacity_records=4, alive_records=4, total_pushed=10,
                                     dropped_records=6, next_seq=10, buffer_bytes=192))
        accounted = stats["alive_records"] + stats["dropped_records"]
        self.assertEqual(accounted, stats["total_pushed"])
        self.assertEqual([r["seq"] for r in ring.iter_records()], [6, 7, 8, 9])
        for since, seqs in ((0, [6, 7, 8, 9]), (8, [8, 9]), (100, [])):
            self.assertEqual(ring.iter_records(since_seq=since), [record(i) for i in seqs])
        for slot, seq in enumerate((8, 9, 6, 7)):
            packed = ring._buf[slot * 48:(slot + 1) * 48]
            self.assertEqual(codec.unpack_record(packed), record(seq))

    def test_buffer_reuse_and_logical_clear(self):
        ring = TraceRing(5)
        initial = ring.stats()
        buf = ring._buf
        self.assertIsInstance(buf, bytearray)
        self.assertEqual(len(buf), 5 * 48)
        for i in range(75):
            self.assertEqual(ring.push(event(i)), i)
            self.assertIs(ring._buf, buf)
        ring.clear()
        self.assertIs(ring._buf, buf)
        self.assertEqual(ring.stats(), initial)
        self.assertEqual(len(ring), 0)
        self.assertEqual(ring.iter_records(), [])
        self.assertEqual(ring.export_snapshot(), snapshot())
        self.assertEqual(ring.push(event()), 0)
        self.assertEqual(ring.iter_records(), [record(0)])

    def test_one_hundred_thousand_pushes(self):
        ring = filled(256, 100_000)
        self.assertEqual(ring.stats(), dict(capacity_records=256, alive_records=256,
                                             total_pushed=100_000, dropped_records=99_744,
                                             next_seq=100_000, buffer_bytes=256 * 48))
        rows = ring.iter_records()
        self.assertEqual(len(rows), 256)
        self.assertEqual((rows[0]["seq"], rows[-1]["seq"]), (99_744, 99_999))


class SnapshotTests(unittest.TestCase):
    def test_wire_header_body_crc_and_immutable_export(self):
        self.assertEqual(codec.SNAPSHOT_HEADER_STRUCT.format, "<4sHHQ")
        self.assertEqual(codec.SNAPSHOT_HEADER_BYTES, 20)
        self.assertEqual(codec.SNAPSHOT_MAGIC, b"XLTR")
        self.assertEqual(codec.SNAPSHOT_VERSION, 1)
        ring = filled(3, 8)
        data = ring.export_snapshot()
        self.assertIsInstance(data, bytes)
        self.assertEqual(len(data), 20 + 3 * 48 + 4)
        self.assertEqual(struct.unpack_from("<4sHHQ", data), (b"XLTR", 1, 48, 3))
        crc = struct.unpack_from("<I", data, -4)[0]
        self.assertEqual(crc, zlib.crc32(data[:-4]) & 0xFFFFFFFF)
        ring.push(event(8))
        self.assertEqual(data, snapshot(record(5), record(6), record(7)))

    def test_empty_partial_full_and_wrapped_round_trip(self):
        for capacity, pushed in ((4, 0), (7, 6), (10, 10), (7, 100)):
            with self.subTest(capacity=capacity, pushed=pushed):
                ring = filled(capacity, pushed)
                data = ring.export_snapshot()
                self.assertEqual(len(data), 24 + 48 * len(ring))
                restored = TraceRing.load_snapshot(data)
                self.assertEqual(restored.export_snapshot(), data)
                self.assertEqual(restored.iter_records(), ring.iter_records())
                self.assertEqual(restored.stats()["capacity_records"], max(16, 2 * len(ring)))
                self.assertEqual(restored.stats()["dropped_records"], pushed - len(ring))
                self.assertEqual(restored.push(event(pushed)), pushed)
                self.assertEqual(ring.push(event(pushed)), pushed)
                self.assertEqual(restored.iter_records()[-1], record(pushed))

    def test_same_capacity_restore_continues_rotation(self):
        ring = filled(7, 100)
        restored = TraceRing.load_snapshot(ring.export_snapshot(), capacity_records=7)
        for i in range(100, 120):
            self.assertEqual(restored.push(event(i)), ring.push(event(i)))
            self.assertEqual(restored.stats(), ring.stats())
            self.assertEqual(restored.export_snapshot(), ring.export_snapshot())

    def test_gaps_and_larger_capacity_keep_only_real_records(self):
        rows = [record(i) for i in (3, 8, 12)]
        data = snapshot(*rows)
        ring = TraceRing.load_snapshot(data, capacity_records=4)
        self.assertEqual(ring.export_snapshot(), data)
        self.assertEqual(len(ring), 3)
        self.assertEqual(ring.stats()["total_pushed"], 13)
        self.assertEqual(ring.stats()["dropped_records"], 10)
        self.assertEqual(ring.iter_records(since_seq=5), rows[1:])
        for seq in range(13, 23):
            self.assertEqual(ring.push(event(seq)), seq)
            rows = (rows + [record(seq)])[-4:]
            self.assertEqual(ring.iter_records(), rows)
            self.assertEqual(ring.stats()["dropped_records"], seq + 1 - len(rows))
            self.assertEqual(ring.export_snapshot(), snapshot(*rows))

    def test_maximum_seq_cannot_wrap_or_change_state(self):
        data = snapshot(dict(event(), seq=U64_MAX))
        ring = TraceRing.load_snapshot(data, capacity_records=1)
        before = ring.stats()
        self.assertEqual(before["next_seq"], 1 << 64)
        with self.assertRaises(ValueError):
            ring.push(event())
        self.assertEqual(ring.stats(), before)
        self.assertEqual(ring.export_snapshot(), data)
        ring.clear()
        self.assertEqual(ring.push(event()), 0)

    def test_corrupt_truncated_and_extended_snapshots(self):
        data = filled(3, 5).export_snapshot()
        mid = len(data) // 2
        flipped = data[:mid] + bytes([data[mid] ^ 1]) + data[mid + 1:]
        for invalid in (flipped, data[:-1], data + b"x", data[:23], b"",
                        data[:-1] + bytes([data[-1] ^ 1]), None):
            with self.assertRaises(ValueError):
                TraceRing.load_snapshot(invalid)
        self.assertEqual(data, snapshot(record(2), record(3), record(4)))

    def test_invalid_header_rejected_even_with_correct_crc(self):
        data = filled(3, 3).export_snapshot()
        patches = (
            (0, b"Y"),
            (4, struct.pack("<H", 2)),
            (6, struct.pack("<H", 56)),
            (8, struct.pack("<Q", 4)),
            (8, struct.pack("<Q", U64_MAX)),
            (16, b"x"),
        )
        for offset, patch in patches:
            changed = data[:offset] + patch + data[offset + len(patch):]
            for invalid in (changed, with_crc(changed[:-4])):
                with self.subTest(offset=offset), self.assertRaises(ValueError):
                    TraceRing.load_snapshot(invalid)
        self.assertEqual(data, snapshot(record(0), record(1), record(2)))

    def test_reordered_and_duplicate_seq_rejected_with_correct_crc(self):
        data = filled(2, 4).export_snapshot()
        header, first, second = data[:20], data[20:68], data[68:-4]
        for body in (second + first, first + first):
            with self.assertRaises(ValueError):
                TraceRing.load_snapshot(with_crc(header + body))

    def test_restore_capacity_bounds(self):
        data = filled(3, 3).export_snapshot()
        for capacity in (2, 0, -1, 10_000_001, *BAD_NUMBERS):
            with self.subTest(capacity=capacity), self.assertRaises(ValueError):
                TraceRing.load_snapshot(data, capacity_records=capacity)
        with self.assertRaises(ValueError):
            TraceRing.load_snapshot(snapshot(), capacity_records=0)
        empty = TraceRing.load_snapshot(snapshot(), capacity_records=1)
        self.assertEqual(empty.stats()["capacity_records"], 1)


class TraceRingBoundaryTests(unittest.TestCase):
    def test_unpack_slices_of_adjacent_packed_records(self):
        rows = [record(17), record(29), record(41)]
        body = b"".join(codec.pack_record(row) for row in rows)
        view = memoryview(b"pre" + body + b"post")[3:-4]
        for index, row in enumerate(rows):
            start = index * 48
            self.assertEqual(codec.unpack_record(view[start:start + 48]), row)
        reversed_body = memoryview(body[::-1])
        self.assertEqual(codec.unpack_record(reversed_body[95:47:-1]), rows[1])
        for short in (view[1:48], view[-47:], view[::4]):
            with self.assertRaises(ValueError):
                codec.unpack_record(short)

    def test_scalar_memoryview_is_an_invalid_record(self):
        scalar = memoryview(b"x").cast("B", shape=())
        with self.assertRaises(ValueError):
            codec.unpack_record(scalar)

    def test_extra_keys_cannot_substitute_for_a_required_field(self):
        row = record(7)
        extended = dict(row, metadata=object(), unused=None)
        self.assertEqual(codec.pack_record(extended), codec.pack_record(row))
        for name in NAMES:
            incomplete = extended.copy()
            incomplete[name.upper()] = incomplete.pop(name)
            with self.subTest(missing=name), self.assertRaises(ValueError):
                codec.pack_record(incomplete)

    def test_capacity_one_overwrites_and_restores_every_push(self):
        ring = TraceRing(1)
        for seq in range(128):
            self.assertEqual(ring.push(event(seq)), seq)
            self.assertEqual(len(ring), 1)
            self.assertEqual(ring.iter_records(), [record(seq)])
            self.assertEqual(ring.stats(), dict(
                capacity_records=1, alive_records=1, total_pushed=seq + 1,
                dropped_records=seq, next_seq=seq + 1, buffer_bytes=48,
            ))
            data = ring.export_snapshot()
            self.assertEqual(data, snapshot(record(seq)))
            restored = TraceRing.load_snapshot(data, capacity_records=1)
            self.assertEqual(restored.export_snapshot(), data)
            self.assertEqual(restored.stats(), ring.stats())
            self.assertEqual(restored.push(event(seq + 1)), seq + 1)
            self.assertEqual(restored.iter_records(), [record(seq + 1)])

    def test_clear_resets_restored_history_and_round_trips_new_records(self):
        ring = TraceRing.load_snapshot(snapshot(record(5), record(19)), capacity_records=3)
        ring.clear()
        self.assertEqual(ring.stats(), dict(
            capacity_records=3, alive_records=0, total_pushed=0,
            dropped_records=0, next_seq=0, buffer_bytes=144,
        ))
        self.assertEqual(ring.export_snapshot(), snapshot())
        self.assertEqual(ring.push(event(70)), 0)
        self.assertEqual(ring.push(event(71)), 1)
        expected = [dict(seq=0, **event(70)), dict(seq=1, **event(71))]
        data = ring.export_snapshot()
        self.assertEqual(data, snapshot(*expected))
        restored = TraceRing.load_snapshot(data, capacity_records=3)
        self.assertEqual(restored.stats(), ring.stats())
        self.assertEqual(restored.iter_records(), expected)
        self.assertEqual(restored.export_snapshot(), data)
        self.assertEqual(restored.push(event(72)), 2)

    def test_random_push_and_clear_against_list_model(self):
        steps = 240
        for seed in range(50):
            rng = Random(seed)
            capacity = rng.randint(1, 32)
            clear_steps = rng.sample(range(steps), rng.randint(1, 20))
            ring = TraceRing(capacity)
            live = []
            total = dropped = 0
            for step in range(steps):
                with self.subTest(seed=seed, step=step, capacity=capacity):
                    if step in clear_steps:
                        ring.clear()
                        live.clear()
                        total = dropped = 0
                    else:
                        fields = event(rng.randrange(1_000_000))
                        live.append(dict(seq=total, **fields))
                        self.assertEqual(ring.push(fields), total)
                        total += 1
                        if len(live) > capacity:
                            live.pop(0)
                            dropped += 1
                    rows = ring.iter_records()
                    self.assertEqual([r["seq"] for r in rows], [r["seq"] for r in live])
                    self.assertEqual(rows, live)
                    self.assertEqual(len(ring), len(live))
                    self.assertEqual(ring.stats(), dict(
                        capacity_records=capacity, alive_records=len(live),
                        total_pushed=total, dropped_records=dropped,
                        next_seq=total, buffer_bytes=capacity * 48,
                    ))


if __name__ == "__main__":
    unittest.main()
