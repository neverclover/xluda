"""CPU-only contract tests for the NVRTC disk cache, without package startup."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import uuid


ROOT = Path(__file__).resolve().parents[2]
TARGET = ROOT / "python/cuda_a770/_nvrtc_disk_cache.py"
spec = importlib.util.spec_from_file_location("_runtime_reliability_nvrtc_disk_cache", TARGET)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

TEMP_ROOT = Path(r"G:\xluda-esimd\tmp\EXT05_NVRTC_DISK_CACHE") if os.name == "nt" else None


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def key(number):
    return f"{number:064x}"


class DiskFingerprintTests(unittest.TestCase):
    def setUp(self):
        self.inputs = dict(
            source='  const  char* s = "x  // y" ; // ignore\r\n',
            headers={"Z.h": "中文\n", r"Inc\A.h": "#define A 1"},
            options=["-Ione", "-Itwo", "-DZ=2", "-DA=1"],
            clang_fingerprint="clang 19",
            libdevice_sha256=digest("libdevice"),
        )
        self.baseline = self.compute()

    def compute(self, **changes):
        return mod.compute_disk_key(**{**self.inputs, **changes})

    def test_canonical_payload_and_sm_spellings(self):
        expected = {
            "fmt": 1,
            "source_norm": 'const char* s = "x  // y";',
            "headers_norm": [["inc/a.h", digest("#define A 1")], ["z.h", digest("中文\n")]],
            "options_norm": ["-Ione", "-Itwo", "-DA=1", "-DZ=2"],
            "clang_fingerprint": "clang 19",
            "libdevice_sha256": digest("libdevice"),
            "target_sm": "sm_86",
        }
        self.assertEqual(mod.CACHE_MAGIC_VERSION, 1)
        self.assertRegex(self.baseline, r"^[0-9a-f]{64}$")
        encoded = json.dumps(expected, sort_keys=True, separators=(",", ":"))
        self.assertEqual(self.baseline, digest(encoded))
        for sm in (86, "86", "sm_86", "compute_86"):
            self.assertEqual(self.compute(target_sm=sm), self.baseline)
        self.assertNotEqual(self.compute(target_sm=89), self.baseline)
        self.assertEqual(self.compute(source=expected["source_norm"]), self.baseline)
        self.assertNotEqual(self.compute(source='const char* s = "x // y";'), self.baseline)

    def test_header_names_contents_and_compiler_identity(self):
        headers = {"inc/a.H": "#define A 1", "z.h": "中文\n"}
        self.assertEqual(self.compute(headers=headers), self.baseline)
        self.assertNotEqual(self.compute(headers={**headers, "z.h": "中文\r\n"}), self.baseline)
        renamed = {"inc/a.H": "#define A 1", "b.h": "中文\n"}
        self.assertNotEqual(self.compute(headers=renamed), self.baseline)
        self.assertEqual(self.compute(headers=None), self.compute(headers={}))
        self.assertNotEqual(self.compute(clang_fingerprint="clang 20"), self.baseline)
        self.assertNotEqual(self.compute(libdevice_sha256=digest("updated")), self.baseline)
        for field in ("clang_fingerprint", "libdevice_sha256"):
            for value in ("", "  \t", None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    self.compute(**{field: value})

    def test_include_order_is_significant_and_macro_order_is_not(self):
        swapped = ["-Itwo", "-Ione", "-DZ=2", "-DA=1"]
        self.assertNotEqual(self.compute(options=swapped), self.baseline)
        reordered = iter(["-I", "one", "-Itwo", "-D", "A=1", "-DZ=2"])
        self.assertEqual(self.compute(options=reordered), self.baseline)


class DiskPTXCacheTests(unittest.TestCase):
    def setUp(self):
        if TEMP_ROOT is not None:
            TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(dir=TEMP_ROOT))
        self.addCleanup(shutil.rmtree, root)
        self.directory = root / "cache"
        self.cache = mod.DiskPTXCache(self.directory)

    def path(self, number, suffix):
        return self.directory / (key(number) + suffix)

    def index(self, number):
        return json.loads(self.path(number, ".json").read_bytes())

    def test_lazy_directory_misses_and_validation(self):
        self.assertIsNone(self.cache.get(key(1)))
        self.assertEqual(self.cache.clear(), 0)
        self.assertEqual(self.cache.stats(), {
            "entries": 0, "total_bytes": 0, "max_entries": 512,
            "max_bytes": 128 * 1024 * 1024, "orphan_ptx_files": 0,
        })
        for field, values in (
            ("max_entries", [0, -1, True, 1.0]),
            ("max_bytes", [10, 1023, 1024.0]),
        ):
            for value in values:
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    mod.DiskPTXCache(self.directory, **{field: value})
        for invalid in (
            "../evil", "abc", "a" * 63, "f" * 65, "g" * 64, ".." + "1" * 62,
            "a" * 63 + "/", "b" * 63 + "\\", key(1) + "\n", None, 1,
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self.cache.get(invalid)
                with self.assertRaises(ValueError):
                    self.cache.put(invalid, "ptx")
        for text in ("", None, b"bytes", 3):
            with self.assertRaises(ValueError):
                self.cache.put(key(1), text)
        self.assertFalse(self.directory.exists())

    def test_utf8_round_trip_metadata_and_touch(self):
        text = "// 中文注释\r\n.version 7.8\n.target sm_86\n"
        data = text.encode("utf-8")
        extra = {"size_bytes": -1, "key": "other", "notes": ["试验"]}
        with patch.object(mod, "time") as clock:
            clock.time.return_value = 100
            report = self.cache.put(key(15), text, extra_meta=extra)
            self.assertEqual(report, {
                "key": key(15), "evicted_keys": [], "total_entries": 1,
                "total_bytes": len(data), "oversized_entry": False,
            })
            self.assertEqual(self.path(15, ".ptx").read_bytes(), data)
            before = self.index(15)
            self.assertEqual(before, {
                "magic_version": 1, "key": key(15), "size_bytes": len(data),
                "sha256": digest(text), "created_ts": 100, "last_access_ts": 100,
                "extra_meta": extra,
            })
            clock.time.return_value = 110
            self.assertEqual(self.cache.get(key(15).upper()), text)
            self.assertEqual(self.index(15), {**before, "last_access_ts": 110})
        self.assertIsNone(self.cache.get(key(2)))
        self.assertEqual(self.cache.stats()["total_bytes"], len(data))

    def test_data_tampering_and_missing_file(self):
        self.cache.put(key(1), "abc")
        data = self.path(1, ".ptx")
        data.write_bytes(b"abcd")
        self.assertIsNone(self.cache.get(key(1)))
        self.cache.put(key(1), "abc")
        data.write_bytes(b"abd")
        self.assertIsNone(self.cache.get(key(1)))
        self.cache.put(key(1), "abc")
        meta = self.index(1)
        invalid = b"\xffbc"
        data.write_bytes(invalid)
        meta["sha256"] = hashlib.sha256(invalid).hexdigest()
        self.path(1, ".json").write_bytes(json.dumps(meta).encode())
        self.assertIsNone(self.cache.get(key(1)))
        self.cache.put(key(1), "abc")
        data.unlink()
        self.assertIsNone(self.cache.get(key(1)))

    def test_bad_indexes_are_misses(self):
        self.cache.put(key(1), "x")
        meta = self.index(1)
        index = self.path(1, ".json")
        for bad in (b"\xff", b"{", b"null", b"[]", b"{}"):
            index.write_bytes(bad)
            self.assertIsNone(self.cache.get(key(1)))
        for field, value in (
            ("magic_version", 2), ("magic_version", True), ("key", key(2)),
            ("size_bytes", -1), ("size_bytes", True), ("size_bytes", 1.0),
            ("sha256", digest("y")), ("last_access_ts", "late"),
        ):
            with self.subTest(field=field, value=value):
                index.write_bytes(json.dumps({**meta, field: value}).encode())
                self.assertIsNone(self.cache.get(key(1)))
        self.assertEqual(self.cache.stats()["entries"], 0)

    def test_instances_share_overwrites_and_touch_failure_is_harmless(self):
        peer = mod.DiskPTXCache(self.directory)
        self.cache.put(key(1), "old")
        self.assertEqual(peer.get(key(1)), "old")
        peer.put(key(1), "new")
        self.assertEqual(self.cache.get(key(1)), "new")
        self.cache.put(key(2), "second")
        self.assertEqual(peer.get(key(2)), "second")
        original = self.index(1)
        with patch.object(mod.os, "replace", side_effect=PermissionError):
            self.assertEqual(self.cache.get(key(1)), "new")
        self.assertEqual(self.index(1), original)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])
        self.assertEqual(peer.clear(), 2)
        self.assertIsNone(self.cache.get(key(1)))

    def test_delayed_touch_does_not_restore_an_old_index(self):
        peer = mod.DiskPTXCache(self.directory)
        self.cache.put(key(1), "first")
        fsync = os.fsync

        def overwrite_during_touch(fd):
            fsync(fd)
            with patch.object(mod.os, "fsync", fsync):
                peer.put(key(1), "second")

        with patch.object(mod.os, "fsync", overwrite_during_touch):
            self.assertEqual(self.cache.get(key(1)), "first")
        self.assertEqual(self.cache.get(key(1)), "second")
        self.assertEqual(self.index(1)["sha256"], digest("second"))
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_atomic_order_and_interrupted_overwrite(self):
        self.cache.put(key(1), "old")
        events = []
        replace = os.replace
        fsync = os.fsync

        def flush(fd):
            fsync(fd)
            events.append("sync")

        def interrupt(src, dst):
            self.assertEqual(src.parent, dst.parent)
            self.assertRegex(src.name, r"\.\d+\.\d+\.[0-9a-f]{32}\.tmp$")
            self.assertFalse(self.path(1, ".json").exists())
            events.append(dst.suffix)
            if dst.suffix == ".json":
                self.assertEqual(self.path(1, ".ptx").read_bytes(), b"new")
                raise OSError("interrupted index publication")
            replace(src, dst)

        with patch.object(mod.os, "fsync", flush), patch.object(mod.os, "replace", interrupt):
            with self.assertRaisesRegex(OSError, "interrupted"):
                self.cache.put(key(1), "new")
        self.assertEqual(events, ["sync", ".ptx", "sync", ".json"])
        self.assertIsNone(self.cache.get(key(1)))
        self.assertEqual(self.cache.stats()["orphan_ptx_files"], 1)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])
        self.cache.put(key(2), "next")
        self.assertFalse(self.path(1, ".ptx").exists())

    def test_peer_sweep_between_data_and_index_publication(self):
        peer = mod.DiskPTXCache(self.directory)
        replace = os.replace

        def interleave(src, dst):
            replace(src, dst)
            if dst == self.path(1, ".ptx"):
                self.assertIsNone(peer.get(key(1)))
                peer.put(key(2), "two")
                self.assertTrue(dst.exists())

        with patch.object(mod.os, "replace", interleave):
            result = self.cache.put(key(1), "one")
        self.assertEqual(result["total_entries"], 2)
        self.assertEqual(peer.get(key(1)), "one")
        self.assertEqual(self.cache.get(key(2)), "two")

    def test_stats_is_read_only_and_sweep_is_selective(self):
        self.directory.mkdir()
        orphan = self.path(1, ".ptx")
        old = self.path(2, f".ptx.1.2.{uuid.uuid4().hex}.tmp")
        fresh = self.path(3, f".json.3.4.{uuid.uuid4().hex}.tmp")
        unrelated = self.directory / "work.tmp"
        for path in (orphan, old, fresh, unrelated):
            path.write_bytes(b"untouched")
        yesterday = time.time() - 25 * 3600
        for path in (old, unrelated):
            os.utime(path, (yesterday, yesterday))
        before = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.directory.iterdir()}
        stats = self.cache.stats()
        self.assertEqual(stats["orphan_ptx_files"], 1)
        self.assertEqual(stats["entries"], 0)
        self.assertEqual(stats["total_bytes"], 0)
        after = {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in self.directory.iterdir()}
        self.assertEqual(before, after)
        self.cache.put(key(4), "current")
        self.assertFalse(orphan.exists())
        self.assertFalse(old.exists())
        self.assertTrue(fresh.exists())
        self.assertTrue(unrelated.exists())
        self.assertEqual(self.cache.stats()["orphan_ptx_files"], 0)

    def test_clear_preserves_every_unmanaged_file(self):
        self.cache.put(key(1), "one")
        self.cache.put(key(2), "two")
        self.path(3, ".ptx").write_bytes(b"orphan")
        self.path(4, ".json").write_bytes(b"broken")
        names = [
            "important.txt", "work.ptx", "notes.json", "f" * 63 + ".ptx",
            key(5) + ".json.bak", "keep.tmp",
        ]
        for name in names:
            (self.directory / name).write_bytes(b"important data")
        self.assertEqual(self.cache.clear(), 2)
        self.assertEqual(self.cache.clear(), 0)
        self.assertEqual(self.cache.stats()["entries"], 0)
        self.assertCountEqual([p.name for p in self.directory.iterdir()], names)
        for name in names:
            self.assertEqual((self.directory / name).read_bytes(), b"important data")

    def test_entry_limit_keeps_the_five_most_recent(self):
        cache = mod.DiskPTXCache(self.directory, max_entries=5)
        with patch.object(mod, "time") as clock:
            for n in range(1, 11):
                clock.time.return_value = n
                result = cache.put(key(n), str(n))
                self.assertEqual(result["evicted_keys"], [] if n <= 5 else [key(n - 5)])
                self.assertEqual(result["total_entries"], min(n, 5))
                self.assertLessEqual(cache.stats()["entries"], 5)
        for n in range(1, 11):
            self.assertEqual(cache.get(key(n)), None if n <= 5 else str(n))
            for suffix in (".json", ".ptx"):
                self.assertEqual(self.path(n, suffix).exists(), n > 5)

    def test_byte_limit_counts_utf8_and_uses_access_recency(self):
        cache = mod.DiskPTXCache(self.directory, max_bytes=1024)
        text = "字" * 100  # 300 bytes per entry
        with patch.object(mod, "time") as clock:
            for n in (1, 2, 3):
                clock.time.return_value = n
                cache.put(key(n), text)
            clock.time.return_value = 4
            self.assertEqual(cache.get(key(1)), text)
            clock.time.return_value = 5
            result = cache.put(key(4), text)
            self.assertEqual(result["evicted_keys"], [key(2)])
            self.assertEqual(result["total_entries"], 3)
            self.assertEqual(result["total_bytes"], 900)
            clock.time.return_value = 6
            result = cache.put(key(5), "x" * 724)
        self.assertEqual(result["evicted_keys"], [key(3), key(1)])
        self.assertEqual(result["total_entries"], 2)
        self.assertEqual(result["total_bytes"], 1024)
        self.assertFalse(result["oversized_entry"])
        self.assertEqual(cache.stats()["total_bytes"], 1024)
        self.assertEqual(cache.get(key(4)), text)

    def test_equal_timestamps_and_oversized_insertion(self):
        cache = mod.DiskPTXCache(self.directory, max_entries=2, max_bytes=1024)
        with patch.object(mod, "time") as clock:
            clock.time.return_value = 10
            cache.put(key(8), "eight")
            cache.put(key(4), "four")
            result = cache.put(key(1), "one")
            self.assertEqual(result["evicted_keys"], [key(4)])
            result = cache.put(key(0), "x" * 1025)
        self.assertEqual(result, {
            "key": key(0), "evicted_keys": [key(1), key(8)], "total_entries": 1,
            "total_bytes": 1025, "oversized_entry": True,
        })
        self.assertEqual(cache.get(key(0)), "x" * 1025)
        self.assertEqual(cache.stats()["total_bytes"], 1025)
        self.assertEqual(cache.put(key(2), "small")["evicted_keys"], [key(0)])

    def test_eight_threads_share_fifty_keys(self):
        cache = mod.DiskPTXCache(self.directory, max_entries=32)
        start = threading.Barrier(8)
        texts = [f"// 条目 {n}\n" + str(n) * 1000 for n in range(50)]

        def worker(offset):
            start.wait(timeout=30)
            for n in range(offset, 50, 8):
                report = cache.put(key(n), texts[n])
                self.assertLessEqual(report["total_entries"], 32)
                value = cache.get(key(n))
                if value is not None:
                    self.assertEqual(value, texts[n])

        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(worker, range(8)))
        live = 0
        for n, expected in enumerate(texts):
            value = cache.get(key(n))
            if value is not None:
                self.assertEqual(value, expected)
                live += 1
        self.assertEqual(live, 32)
        self.assertEqual(cache.stats()["entries"], live)
        self.assertEqual(cache.stats()["orphan_ptx_files"], 0)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_boundary_externally_removed_index_is_excluded_from_eviction(self):
        cache = mod.DiskPTXCache(self.directory, max_entries=1, max_bytes=1024)
        cache.put(key(1), "x" * 900)
        self.path(1, ".json").unlink()
        self.assertIsNone(cache.get(key(1)))
        self.assertTrue(self.path(1, ".ptx").exists())
        self.assertEqual(cache.stats()["orphan_ptx_files"], 1)
        self.assertEqual(cache.stats()["entries"], 0)
        self.assertEqual(cache.stats()["total_bytes"], 0)

        report = cache.put(key(2), "y" * 900)
        self.assertEqual(report["evicted_keys"], [])
        self.assertEqual(report["total_entries"], 1)
        self.assertEqual(report["total_bytes"], 900)
        self.assertFalse(self.path(1, ".ptx").exists())
        self.assertEqual(cache.stats()["orphan_ptx_files"], 0)
        self.assertEqual(cache.put(key(3), "new")["evicted_keys"], [key(2)])

    def test_boundary_single_entry_exactly_fills_byte_budget(self):
        cache = mod.DiskPTXCache(self.directory, max_bytes=1024)
        text = "字" * 341 + "\n"
        self.assertEqual(len(text.encode("utf-8")), 1024)
        cache.put(key(1), "old")
        self.assertEqual(cache.put(key(2), text), {
            "key": key(2), "evicted_keys": [key(1)], "total_entries": 1,
            "total_bytes": 1024, "oversized_entry": False,
        })
        self.assertEqual(cache.get(key(2)), text)
        self.assertEqual(cache.stats()["total_bytes"], 1024)
        self.assertIsNone(cache.get(key(1)))

    def test_boundary_concurrent_same_key_publications(self):
        caches = (self.cache, mod.DiskPTXCache(self.directory))
        start = threading.Barrier(2)

        def publish(cache, text):
            start.wait(timeout=30)
            cache.put(key(1), text)

        with ThreadPoolExecutor(max_workers=2) as pool:
            for turn in range(4):
                # Equal byte counts make a mismatched pair detectable only by digest.
                texts = (f"// {turn}\n" + "甲" * 8192, f"// {turn}\n" + "乙" * 8192)
                writes = [
                    pool.submit(publish, cache, texts[(i + turn) % 2])
                    for i, cache in enumerate(caches)
                ]
                for write in writes:
                    write.result()
                data = self.path(1, ".ptx").read_bytes()
                meta = self.index(1)
                self.assertEqual(meta["sha256"], hashlib.sha256(data).hexdigest())
                self.assertEqual(meta["size_bytes"], len(data))
                self.assertEqual(meta["key"], key(1))
                for cache in caches:
                    value = cache.get(key(1))
                    self.assertIn(value, texts)
                    self.assertEqual(value.encode("utf-8"), data)
        self.assertEqual(self.cache.stats()["entries"], 1)
        self.assertEqual(list(self.directory.glob("*.tmp")), [])

    def test_boundary_edited_access_times_override_file_mtimes(self):
        cache = mod.DiskPTXCache(self.directory, max_bytes=1024)
        for n, access in ((1, 300), (2, 100), (3, 200)):
            cache.put(key(n), "x" * 256)
            meta = self.index(n)
            meta["last_access_ts"] = access
            self.path(n, ".json").write_bytes(json.dumps(meta).encode("utf-8"))
            mtime = 1_700_000_000 - access
            for suffix in (".ptx", ".json"):
                os.utime(self.path(n, suffix), (mtime, mtime))

        report = cache.put(key(4), "y" * 768)
        self.assertEqual(report["evicted_keys"], [key(2), key(3)])
        self.assertEqual(report["total_entries"], 2)
        self.assertEqual(report["total_bytes"], 1024)
        self.assertEqual(cache.get(key(1)), "x" * 256)
        self.assertIsNone(cache.get(key(2)))
        self.assertIsNone(cache.get(key(3)))

    def test_boundary_utf8_bom_and_non_ascii_path(self):
        directory = self.directory / "编译 缓存" / "δοκιμή"
        cache = mod.DiskPTXCache(directory)
        text = "\ufeff// 着色器 λ\r\n.version 7.8\n"
        cache.put(key(1), text)
        data = (directory / (key(1) + ".ptx")).read_bytes()
        self.assertEqual(data, text.encode("utf-8"))
        index = directory / (key(1) + ".json")
        # Some Windows editors add a BOM when saving a UTF-8 JSON file.
        index.write_bytes(index.read_text(encoding="utf-8").encode("utf-8-sig"))
        self.assertEqual(cache.get(key(1)), text)
        self.assertEqual(cache.stats()["total_bytes"], len(data))
        self.assertEqual(json.loads(index.read_bytes())["sha256"], digest(text))
        self.assertEqual(cache.clear(), 1)


if __name__ == "__main__":
    unittest.main()
