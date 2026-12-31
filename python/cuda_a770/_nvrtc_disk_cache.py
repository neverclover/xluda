"""Cross-process NVRTC PTX cache for ROADMAP P0.8 and P1.4.

Supply the headers actually used (including embedded and transitive headers),
the Clang executable identity and the full libdevice bitcode digest. Source
and flag equivalence follow _nvrtc_key, including ordered include directories.
The entire compact JSON fingerprint is hashed with SHA-256.

    cache = DiskPTXCache(cache_dir)
    key = compute_disk_key(source=src, headers=headers, options=flags,
                           clang_fingerprint=clang_id, libdevice_sha256=bc_hash)
    ptx = cache.get(key)
    if ptx is None:
        ptx = compile_ptx(src, headers, flags)
        result = cache.put(key, ptx, extra_meta={"compiler": clang_id})

The first put creates the directory. Each file is flushed, fsynced and
published by same-directory os.replace. A writer reserves an empty index
temporary so that another sweep can recognize work in progress. It retires
any previous index, publishes the complete <key>.ptx first and publishes
<key>.json last. An interrupted write can leave unindexed PTX or temporaries.
Sweeps remove orphan PTX and cache temporaries older than 24 hours. Extra
metadata is stored under "extra_meta" to keep integrity fields under cache
control.

Use the same directory for all instances sharing a local cache. In addition
to the instance RLock, a Windows named mutex or POSIX directory lock keeps
both replacements, timestamp updates and eviction in order across processes.
No persistent lock file is needed. Every hit verifies length, SHA-256 and
UTF-8 from disk. A missing or invalid index gives a miss. An optional UTF-8
BOM in JSON is ignored. A BOM in PTX is part of the exact cached bytes.

Directory scans use the index and actual PTX file size for accounting.
Eviction orders older entries by (last_access_ts, key), ignoring filesystem
mtimes. A single PTX exactly at max_bytes fits. A larger insertion survives
alone and sets result["oversized_entry"]. Use stats() for a read-only
snapshot or clear() to remove managed files and count the pairs removed.

Run the CPU-only suite from the repository root with
    python -B -m unittest discover -s tests/runtime_reliability -p test_nvrtc_disk_cache.py -v
Append -k test_boundary_ to run only the five boundary and concurrency cases.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Mapping
from contextlib import ExitStack, contextmanager


if __package__ and __package__ in sys.modules:
    from . import _cache_fingerprint, _nvrtc_key
else:
    # File-based callers can use the pure helpers without running package init.
    import importlib.util

    def _sibling(name):
        spec = importlib.util.spec_from_file_location(
            f"{__name__}.{name}", Path(__file__).with_name(name + ".py")
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module

    _nvrtc_key = _sibling("_nvrtc_key")
    _cache_fingerprint = _sibling("_cache_fingerprint")


CACHE_MAGIC_VERSION = 1
_HEX = re.compile(r"[0-9a-fA-F]{64}")
_FILE = re.compile(r"([0-9a-f]{64})\.(ptx|json)")
_TEMP = re.compile(r"([0-9a-f]{64})\.(ptx|json)\.[0-9]+\.[0-9]+\.[0-9a-f]{32}\.tmp")
_TEMP_LIFETIME = 24 * 60 * 60
_local = threading.local()


def compute_disk_key(
    *,
    source: str,
    headers: Mapping[str, str] | None = None,
    options: Iterable[str] = (),
    clang_fingerprint: str,
    libdevice_sha256: str,
    target_sm: int | str = "sm_86",
) -> str:
    """Return the full lowercase digest of the canonical compilation inputs."""
    if not isinstance(clang_fingerprint, str) or not clang_fingerprint.strip():
        raise ValueError("clang_fingerprint must be a nonblank string")
    if not isinstance(libdevice_sha256, str) or not libdevice_sha256.strip():
        raise ValueError("libdevice_sha256 must be a nonblank string")
    digests = {}
    if headers is not None:
        if not isinstance(headers, Mapping):
            raise TypeError("headers must map header names to text")
        for name, content in headers.items():
            if not isinstance(content, str):
                raise TypeError("header contents must be strings")
            digests[name] = hashlib.sha256(content.encode("utf-8")).hexdigest()

    payload = {
        "fmt": CACHE_MAGIC_VERSION,
        "source_norm": _nvrtc_key.normalize_source_for_key(source),
        "headers_norm": _nvrtc_key._include_pairs(digests),
        "options_norm": _nvrtc_key.normalize_options_for_key(options),
        "clang_fingerprint": clang_fingerprint,
        "libdevice_sha256": libdevice_sha256.lower(),
        "target_sm": _nvrtc_key._architecture(str(target_sm)),
    }
    return _cache_fingerprint.fingerprint_digest(payload)


def _checked_key(key: str) -> str:
    if not isinstance(key, str) or not _HEX.fullmatch(key):
        raise ValueError("key must contain exactly 64 hexadecimal characters")
    return key.lower()


def _read_index(path: Path) -> dict | None:
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(meta, dict):
        return None
    version = meta.get("magic_version")
    size = meta.get("size_bytes")
    digest = meta.get("sha256")
    if (
        type(version) is not int
        or version != CACHE_MAGIC_VERSION
        or meta.get("key") != path.stem
        or type(size) is not int
        or size < 0
        or not isinstance(digest, str)
        or not _HEX.fullmatch(digest)
    ):
        return None
    for field in ("created_ts", "last_access_ts"):
        ts = meta.get(field)
        if type(ts) is not int and not (type(ts) is float and math.isfinite(ts)):
            return None
    return meta


def _encode_index(meta: dict) -> bytes:
    return json.dumps(meta, separators=(",", ":"), allow_nan=False).encode("utf-8")


@contextmanager
def _atomic_writer(path: Path, *, expected_index: dict | None = None):
    """Publish only on success. Skip stale touches if the index has changed."""
    suffix = f".{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}.tmp"
    tmp = path.with_name(path.name + suffix)
    stream = tmp.open("xb")
    try:
        with stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        if expected_index is None or _read_index(path) == expected_index:
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


class DiskPTXCache:
    """A bounded disk LRU with no in-memory copy of cached PTX."""

    def __init__(
        self, cache_dir, *, max_entries: int = 512, max_bytes: int = 128 * 1024 * 1024
    ):
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be an integer >= 1")
        if type(max_bytes) is not int or max_bytes < 1024:
            raise ValueError("max_bytes must be an integer >= 1024")
        self.cache_dir = Path(cache_dir)
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._lock = threading.RLock()

    @contextmanager
    def _locked(self, *, create: bool = False):
        """Serialize the whole directory operation, including read-modify-write."""
        with self._lock, ExitStack() as release:
            if create:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
            directory = self.cache_dir.resolve()
            if os.name == "nt":
                import _winapi

                identity = hashlib.sha256(os.fsencode(os.path.normcase(directory))).hexdigest()
                name = "Local\\cuda_a770_nvrtc_" + identity
                mutex = _winapi.CreateMutexW(0, False, name)
                release.callback(_winapi.CloseHandle, mutex)
                status = _winapi.WaitForSingleObject(mutex, _winapi.INFINITE)
                # An abandoned mutex also grants ownership. Normal integrity
                # checks still apply to anything left by the previous writer.
                if status not in (_winapi.WAIT_OBJECT_0, _winapi.WAIT_ABANDONED_0):
                    raise OSError("failed to acquire NVRTC cache mutex")
                release.callback(_winapi.ReleaseMutex, mutex)
            elif directory.is_dir():
                import fcntl

                # flock on a second open in this thread would block re-entry.
                held = vars(_local).setdefault("held", set())
                if directory not in held:
                    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                    release.callback(os.close, fd)
                    fcntl.flock(fd, fcntl.LOCK_EX)
                    held.add(directory)
                    release.callback(held.remove, directory)
            yield

    def get(self, key: str) -> str | None:
        """Verify a fresh disk snapshot. A failed recency update is harmless."""
        key = _checked_key(key)
        with self._locked():
            index = self.cache_dir / (key + ".json")
            meta = _read_index(index)
            if meta is None:
                return None
            try:
                data = index.with_suffix(".ptx").read_bytes()
                if len(data) != meta["size_bytes"]:
                    return None
                if hashlib.sha256(data).hexdigest() != meta["sha256"]:
                    return None
                text = data.decode("utf-8")
            except (OSError, UnicodeDecodeError):
                return None

            try:
                with _atomic_writer(index, expected_index=meta) as stream:
                    stream.write(_encode_index({**meta, "last_access_ts": time.time()}))
            except (OSError, ValueError, RecursionError):
                pass
            return text

    def put(self, key: str, ptx_text: str, *, extra_meta: dict | None = None) -> dict:
        """Publish PTX and its index, then report LRU removals and occupancy."""
        key = _checked_key(key)
        if not isinstance(ptx_text, str) or not ptx_text:
            raise ValueError("ptx_text must be a nonempty string")
        if extra_meta is not None and not isinstance(extra_meta, dict):
            raise TypeError("extra_meta must be a dictionary")
        data = ptx_text.encode("utf-8")
        with self._locked(create=True):
            now = time.time()
            meta = {
                "magic_version": CACHE_MAGIC_VERSION,
                "key": key,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "created_ts": now,
                "last_access_ts": now,
            }
            if extra_meta is not None:
                meta["extra_meta"] = extra_meta
            encoded = _encode_index(meta)
            index = self.cache_dir / (key + ".json")
            with _atomic_writer(index) as record:
                index.unlink(missing_ok=True)
                with _atomic_writer(index.with_suffix(".ptx")) as output:
                    output.write(data)
                record.write(encoded)
            return self._evict_if_needed(key)

    def _files(self, *, cleanup: bool) -> tuple[dict[str, int], set[str]]:
        """List managed regular files without following links or recursing."""
        sizes = {}
        indexes = set()
        pending = set()
        try:
            directory = os.scandir(self.cache_dir)
        except FileNotFoundError:
            return sizes, indexes
        with directory:
            for item in directory:
                match = _FILE.fullmatch(item.name)
                temporary = _TEMP.fullmatch(item.name) if cleanup else None
                if not (match or temporary) or not item.is_file(follow_symlinks=False):
                    continue
                try:
                    if temporary:
                        age = time.time() - item.stat(follow_symlinks=False).st_mtime
                        if age > _TEMP_LIFETIME:
                            os.unlink(item.path)
                        elif temporary[2] == "json":
                            pending.add(temporary[1])
                    elif match[2] == "json":
                        indexes.add(match[1])
                    else:
                        sizes[match[1]] = item.stat(follow_symlinks=False).st_size
                except FileNotFoundError:
                    continue  # Another process finished a write or eviction.

        if cleanup:
            for key in sizes.keys() - indexes - pending:
                # An index may have appeared during directory enumeration.
                if not (self.cache_dir / (key + ".json")).exists():
                    (self.cache_dir / (key + ".ptx")).unlink(missing_ok=True)
        return sizes, indexes

    def _inventory(self, *, cleanup: bool) -> tuple[list[tuple[float, str, int]], int]:
        sizes, indexes = self._files(cleanup=cleanup)
        entries = []
        for key in sizes.keys() & indexes:
            meta = _read_index(self.cache_dir / (key + ".json"))
            if meta is not None and sizes[key] == meta["size_bytes"]:
                entries.append((meta["last_access_ts"], key, sizes[key]))
        return entries, len(sizes.keys() - indexes)

    def _evict_if_needed(self, keep: str) -> dict:
        entries, _ = self._inventory(cleanup=True)
        total = sum(size for _, _, size in entries)
        evicted = []
        for _, key, size in sorted(entries):
            if len(entries) - len(evicted) <= self.max_entries and total <= self.max_bytes:
                break
            if key == keep:
                continue
            (self.cache_dir / (key + ".json")).unlink(missing_ok=True)
            (self.cache_dir / (key + ".ptx")).unlink(missing_ok=True)
            total -= size
            evicted.append(key)
        return {
            "key": keep,
            "evicted_keys": evicted,
            "total_entries": len(entries) - len(evicted),
            "total_bytes": total,
            "oversized_entry": total > self.max_bytes,
        }

    def stats(self) -> dict:
        """Report indexed PTX and missing-index counts without any cleanup."""
        with self._locked():
            entries, orphans = self._inventory(cleanup=False)
            return {
                "entries": len(entries),
                "total_bytes": sum(size for _, _, size in entries),
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
                "orphan_ptx_files": orphans,
            }

    def clear(self) -> int:
        """Remove managed indexes and data, counting pairs once."""
        with self._locked():
            sizes, indexes = self._files(cleanup=True)
            for key in indexes:
                (self.cache_dir / (key + ".json")).unlink(missing_ok=True)
                if key in sizes:
                    (self.cache_dir / (key + ".ptx")).unlink(missing_ok=True)
            return len(sizes.keys() & indexes)
