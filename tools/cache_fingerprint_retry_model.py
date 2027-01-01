"""CPU-only reference for the P0.8 binary cache, NVRTC LRU and module loader.

Use compute_cache_key for .a770bin lookups. The six JSON fields have the
same names as the arguments, including extra_salt even when it is empty.
Recompiling or relinking the host code alone leaves the key unchanged when
the source, target, compiler and driver fingerprints, schema version and
salt stay fixed. Changing any one of source_sha256, target_sm, compiler_fp,
driver_fp, cache_version or extra_salt changes the key. No timestamp, file
metadata or process state participates. Callers supply the fingerprints.

    >>> source = sha256_hex(b"kernel void example() {}")
    >>> key = compute_cache_key(source, 86, compiler_fp="ocloc 2", driver_fp="umd 1")
    >>> len(key)
    64

BoundedLruCache models NVRTC ptx_cache. A full cache drops evict_count
oldest entries before a new insertion. At the defaults, 192 old entries
survive and the incoming entry brings the size to 193. get promotes hits.
contains only observes membership. None is reserved for a miss, so
put(key, None) raises ValueError. clear preserves cumulative statistics.
Partial eviction preserves the relative order of surviving keys. After
clear, writing a formerly resident key counts as a fresh insertion.

    >>> ptx = BoundedLruCache(capacity=3, evict_count=2)
    >>> for name in "abc":
    ...     ptx.put(name, name.encode())
    >>> ptx.get("a")
    b'a'
    >>> ptx.put("d", b"d")
    >>> ptx.keys_mru_to_lru()
    ['d', 'a']
    >>> ptx.clear()
    >>> ptx.put("a", b"fresh")
    >>> ptx.keys_mru_to_lru(), ptx.stats()["puts"], ptx.stats()["evicted_entries"]
    (['a'], 5, 2)

load_module_with_retry models synchronous zeModuleCreate calls. On a miss
the first successful compilation populates the caller's dict before loading.
On either path, only a recoverable first load failure removes the current
image and triggers one recompilation. This includes a just-compiled image
on a miss. A call makes at most two load attempts. An unlisted first error
or any second error propagates with the last stored image still in place.
An invalid compilation result raises RuntimeError before any write.

Successful calls have the following counts and flags. Each result also
contains ok=True and the handle returned by the successful loader call.

    initial  retry  compile calls  attempts  cache_hit  compiled  invalidated_cache
    hit      no           0           1        True      False         False
    miss     no           1           1        False     True          False
    hit      yes          1           2        True      True          True
    miss     yes          2           2        False     True          True

Invalidation precedes recompilation. If the compiler raises or returns an
invalid image, the rejected entry stays absent. A valid replacement is
visible to the second loader call even if that call ultimately fails.
The second loader call receives the bytes returned by recompilation.
Error codes match by exact integer membership, including the sign. If
the second load returns None, its RuntimeError retains the first
ModuleLoadError as context.

On a hit, replace an incompatible image with one fresh build.

    >>> binaries = {key: b"old"}
    >>> def load(image):
    ...     if image == b"old":
    ...         raise ModuleLoadError(7, "incompatible image")
    ...     return "loaded"
    >>> result = load_module_with_retry(
    ...     binaries, key, lambda: b"new", load, recoverable_codes={7})
    >>> result["attempts"], result["handle"], binaries[key]
    (2, 'loaded', b'new')

On a miss, reject the first build with a negative code and load the second.

    >>> binaries = {}
    >>> images = iter([b"first", b"second"])
    >>> def load_build(image):
    ...     if image == b"first":
    ...         raise ModuleLoadError(-7, "first build rejected")
    ...     return "loaded"
    >>> result = load_module_with_retry(
    ...     binaries, key, lambda: next(images), load_build, recoverable_codes={-7})
    >>> result["cache_hit"], result["attempts"], result["handle"], binaries[key]
    (False, 2, 'loaded', b'second')

Run the examples and full model suite from the repository root with
Python 3.13. Both use only the standard library and run on the CPU.
Append -k retry_loads to the unittest command to isolate the test that
checks which image reaches the second load and the next cache hit.

    python -B -X utf8 -m doctest tools/cache_fingerprint_retry_model.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_cache_fingerprint_retry_model.py" -v
"""

import hashlib
import json
import re
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass


def sha256_hex(data: bytes) -> str:
    """Digest the exact source bytes without text or newline normalization."""
    return hashlib.sha256(data).hexdigest()


def compute_cache_key(
    source_sha256: str,
    target_sm: int,
    *,
    compiler_fp: str,
    driver_fp: str,
    cache_version: int = 2,
    extra_salt: str = "",
) -> str:
    """Return the lowercase SHA-256 digest of the canonical JSON payload.

    Fingerprints are opaque, nonempty strings. Preserve their spelling and
    the salt verbatim. Invalid cache key inputs raise ValueError.
    """
    if not isinstance(source_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", source_sha256):
        raise ValueError("source_sha256 must be 64 lowercase hexadecimal characters")
    if type(target_sm) is not int or not 30 <= target_sm <= 120:
        raise ValueError("target_sm must be an integer from 30 through 120")
    if not isinstance(compiler_fp, str) or not compiler_fp:
        raise ValueError("compiler_fp must be a nonempty string")
    if not isinstance(driver_fp, str) or not driver_fp:
        raise ValueError("driver_fp must be a nonempty string")
    if type(cache_version) is not int or cache_version < 1:
        raise ValueError("cache_version must be a positive integer")
    if not isinstance(extra_salt, str):
        raise ValueError("extra_salt must be a string")

    payload = {
        "source_sha256": source_sha256,
        "target_sm": target_sm,
        "compiler_fp": compiler_fp,
        "driver_fp": driver_fp,
        "cache_version": cache_version,
        "extra_salt": extra_salt,
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return sha256_hex(canonical)


@dataclass(frozen=True)
class FingerprintInputs:
    """Version inputs for testing invalidation independently of GPU discovery."""

    compiler_version: str
    umd_driver_version: str
    ocloc_path_version: str
    cache_version: int = 2

    def fingerprint_tuple(self) -> tuple[str, str, str, int]:
        """Return the compiler, UMD, ocloc path version and schema in that order."""
        return (
            self.compiler_version,
            self.umd_driver_version,
            self.ocloc_path_version,
            self.cache_version,
        )


class BoundedLruCache:
    """Exact entry-count LRU for a single ordered stream of operations.

    The first entry in the internal order is the oldest. A hit or a write
    moves a key to the opposite end. Only a new key can trigger eviction.
    Values may be falsey, but None is reserved for get misses.
    """

    def __init__(self, capacity: int = 256, evict_count: int = 64) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        if type(evict_count) is not int or not 1 <= evict_count <= capacity:
            raise ValueError("evict_count must be an integer from 1 through capacity")
        self.capacity = capacity
        self.evict_count = evict_count
        self._entries: OrderedDict[Hashable, object] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.puts = 0
        self.evictions_events = 0
        self.evicted_entries = 0

    def __len__(self) -> int:
        return len(self._entries)

    def contains(self, key: Hashable) -> bool:
        """Check membership without changing recency or hit/miss counters."""
        return key in self._entries

    def get(self, key: Hashable) -> object | None:
        """Promote a hit to MRU and count the lookup. Return None on a miss."""
        value = self._entries.get(key)
        if value is None:
            self.misses += 1
        else:
            self._entries.move_to_end(key)
            self.hits += 1
        return value

    def put(self, key: Hashable, value: object) -> None:
        """Insert or refresh a value at MRU. Reject None before changing state."""
        if value is None:
            raise ValueError("None is reserved for cache misses")

        if key not in self._entries and len(self) >= self.capacity:
            self.evictions_events += 1
            target = self.capacity - self.evict_count
            while len(self) > target:
                self._entries.popitem(last=False)
                self.evicted_entries += 1

        self._entries[key] = value
        self._entries.move_to_end(key)
        self.puts += 1

    def keys_mru_to_lru(self) -> list[Hashable]:
        """Snapshot the resident keys from most to least recently used."""
        return list(reversed(self._entries))

    def stats(self) -> dict[str, int]:
        """Snapshot cumulative operation counts and current cache dimensions."""
        return {
            "hits": self.hits,
            "misses": self.misses,
            "puts": self.puts,
            "evictions_events": self.evictions_events,
            "evicted_entries": self.evicted_entries,
            "size": len(self),
            "capacity": self.capacity,
            "evict_count": self.evict_count,
        }

    def clear(self) -> None:
        """Drop all entries, preserving statistics and counting no evictions."""
        self._entries.clear()


class ModuleLoadError(Exception):
    """A zeModuleCreate failure with an integer result code."""

    def __init__(self, code: int, msg: str = "zeModuleCreate failed") -> None:
        if type(code) is not int:
            raise ValueError("code must be an integer")
        self.code = code
        super().__init__(msg)


def load_module_with_retry(
    cache: dict,
    cache_key: str,
    compile_fn: Callable[[], bytes],
    loader_fn: Callable[[bytes], object],
    *,
    recoverable_codes: frozenset[int] | set[int] = frozenset(),
) -> dict:
    """Load a cached or fresh image, allowing one selective retry on either path.

    cache_hit records membership on entry. compiled means at least one
    compilation ran. invalidated_cache means the first image was removed
    after a recoverable load error, even if it came from an initial miss.
    attempts counts loader calls only.

    compile_fn must return nonempty bytes. loader_fn must return a non-None
    handle or raise ModuleLoadError. A return value that violates either
    contract raises RuntimeError. Compiler exceptions propagate directly.
    The second load runs inside the first error handler so a second failure
    retains its context and cannot trigger another retry.
    """

    def compile_and_store() -> bytes:
        image = compile_fn()
        if not isinstance(image, bytes) or not image:
            raise RuntimeError("compile_fn must return nonempty bytes")
        cache[cache_key] = image
        return image

    def load_image(image: bytes) -> object:
        handle = loader_fn(image)
        if handle is None:
            raise RuntimeError("loader_fn must return a non-None handle")
        return handle

    cache_hit = cache_key in cache
    image = cache[cache_key] if cache_hit else compile_and_store()
    attempts = 1
    try:
        handle = load_image(image)
    except ModuleLoadError as exc:
        if exc.code not in recoverable_codes:
            raise
        del cache[cache_key]
        image = compile_and_store()
        attempts = 2
        handle = load_image(image)

    return {
        "ok": True,
        "handle": handle,
        "cache_hit": cache_hit,
        "attempts": attempts,
        "compiled": not cache_hit or attempts == 2,
        "invalidated_cache": attempts == 2,
    }
