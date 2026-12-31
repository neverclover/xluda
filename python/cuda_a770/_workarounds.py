"""Decide which workarounds to arm without importing a runtime or applying patches.

Register policies once, then supply the runtime version and optional native probes.
For example, given a caller-provided probe and a private cache directory::

    registry = WorkaroundRegistry()
    registry.register(Workaround("fp8", "2.11", "exact", "CUDA_A770_WORKAROUND_FP8"))
    cache = ProbeCache(cache_dir, {"torch": version, "driver": driver})
    rows = status_table(registry.resolve(version, cache, probe_runner=probe))

The probe returns (native_is_healthy, JSON_detail), a bool and a JSON-compatible
dict. Include all runtime dependencies in the fingerprint and bump probe_version
when the check changes. Only resolve() looks up overrides. The first write creates
the cache directory. A missing directory is a cache miss.

If a probe raises an ordinary exception or returns an invalid result, resolve()
keeps that workaround armed and continues with the other policies. Overlapping
calls share the error for that fingerprint. No exception text or error result is
persisted. The next independent call can retry. KeyboardInterrupt and SystemExit
still propagate.

parse_version returns a comparable VersionKey(sort_key, is_known). Unknown input
sorts below every known release. Local build tags do not affect upstream fixes.
Decision priority, from highest to lowest, with exact override strings::

    condition                           armed   reason                         needs_probe
    override 1, on, force                yes     env_force_on                   no
    override 0, off                      no      env_force_off                  no
    known runtime >= known fix           no      version_fixed_upstream         no
    probe error during resolve           yes     probe_error                    yes
    unknown runtime, failed probe        yes     probe_failed_unknown_version   no
    unknown runtime, healthy probe       yes     conservative_unknown_version   no
    unknown runtime, no result           yes     conservative_unknown_version   yes
    affected, healthy probe              no      probe_healthy                  no
    affected, failed probe               yes     probe_failed                   no
    affected, no result                  yes     probe_pending_conservative     yes

Empty and unrecognized overrides are ignored. A missing or unparseable fix leaves
known runtimes probe-controlled. For unknown runtimes probes provide diagnostics only.

Run the offline CPU tests from the repository root::

    python -B -m unittest discover -s tests/runtime_reliability -p "test_workarounds_registry.py" -v
"""

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Mapping, NamedTuple


class VersionKey(NamedTuple):
    sort_key: tuple
    is_known: bool


_UNKNOWN = VersionKey((), False)
_VERSION = re.compile(
    r"v?(?P<release>[0-9]+(?:\.[0-9]+)*)"
    r"(?:[._-]?(?P<pre>a|b|rc)[._-]?(?P<number>[0-9]+))?"
    r"(?:[._-]?post[._-]?(?P<post>[0-9]+))?"
    r"(?:[._-]?dev[._-]?(?P<dev>[0-9]+))?"
    r"(?:\+[a-z0-9]+(?:[._-][a-z0-9]+)*)?"
)


def parse_version(v: str | None) -> VersionKey:
    """Order numeric releases, a/b/rc, post and dev builds, ignoring local tags."""
    match = _VERSION.fullmatch(v.strip().lower()) if isinstance(v, str) else None
    if not match:
        return _UNKNOWN
    try:
        release = [int(part) for part in match["release"].split(".")]
        number = int(match["number"] or 0)
        post = int(match["post"] or -1)
        dev = int(match["dev"]) if match["dev"] else math.inf
    except ValueError:  # Includes Python's limit on decimal integer length.
        return _UNKNOWN
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    stage = {"a": 0, "b": 1, "rc": 2, None: 3}[match["pre"]]
    if match["dev"] and not match["pre"] and post == -1:
        stage = -1  # A development release precedes even the first alpha.
    return VersionKey((tuple(release), stage, number, post, dev), True)


@dataclass(frozen=True)
class Workaround:
    id: str
    fixed_in_version: str
    tier: str
    env_var: str
    probe_version: int = 1

    def __post_init__(self):
        if self.tier not in ("exact", "emulation"):
            raise ValueError("tier must be exact or emulation")


@dataclass(frozen=True)
class Decision:
    armed: bool
    reason: str
    needs_probe: bool = False


def decide(
    workaround: Workaround,
    runtime_version: str | None,
    *,
    probe_result: bool | None,
    env_override: str | None,
) -> Decision:
    """Apply override, upstream fix, unknown-version policy, then probe health."""
    if env_override in ("1", "on", "force"):
        return Decision(True, "env_force_on")
    if env_override in ("0", "off"):
        return Decision(False, "env_force_off")

    runtime = parse_version(runtime_version)
    fixed = parse_version(workaround.fixed_in_version)
    if runtime.is_known and fixed.is_known and runtime >= fixed:
        return Decision(False, "version_fixed_upstream")
    if not runtime.is_known:
        if probe_result is False:
            return Decision(True, "probe_failed_unknown_version")
        return Decision(True, "conservative_unknown_version", needs_probe=probe_result is None)
    if probe_result is None:
        return Decision(True, "probe_pending_conservative", needs_probe=True)
    if probe_result:
        return Decision(False, "probe_healthy")
    return Decision(True, "probe_failed")


def _canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _snapshot(value: dict) -> dict:
    # Freeze caller-owned containers and normalize tuples and JSON object keys.
    return json.loads(json.dumps(value, allow_nan=False))


def _validate_probe_result(healthy, detail) -> None:
    if type(healthy) is not bool or not isinstance(detail, dict):
        raise TypeError("probe must return a bool and a detail dict")


def _reject_constant(value: str):
    # The standard decoder accepts NaN and infinities by default.
    raise ValueError(f"invalid JSON number: {value}")


class ProbeCache:
    """One JSON record per (workaround_id, probe_version, fingerprint).

    get() returns the full record or None. Capacity and clear_matching() apply
    to the directory across fingerprints. A shared lock covers other instances
    in this process too, including reads during replacement on Windows.
    """

    _lock = threading.Lock()

    def __init__(self, cache_dir, fingerprint: dict, max_entries: int = 128):
        if max_entries < 0:
            raise ValueError("max_entries must be nonnegative")
        self.cache_dir = Path(cache_dir)
        self._fingerprint = _snapshot(fingerprint)
        self.max_entries = max_entries

    def _identity(self, w_id: str, probe_version: int) -> dict:
        return {
            "workaround_id": w_id,
            "probe_version": probe_version,
            "fingerprint": self._fingerprint,
        }

    def _path(self, identity: dict) -> Path:
        digest = hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()
        return self.cache_dir / (digest + ".json")

    @staticmethod
    def _read(path: Path) -> dict:
        try:
            record = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_constant)
        except (OSError, ValueError, RecursionError):
            return {}
        return record if isinstance(record, dict) else {}

    def get(self, w_id: str, probe_version: int) -> dict | None:
        identity = self._identity(w_id, probe_version)
        try:
            with self._lock:
                record = self._read(self._path(identity))
            if type(record.get("healthy")) is not bool or not isinstance(record.get("detail"), dict):
                return None
            ts = record.get("ts")
            if type(ts) not in (int, float) or not math.isfinite(ts):
                return None
            # Compare JSON types too, since Python considers True equal to 1.
            if _canonical({k: record.get(k) for k in identity}) != _canonical(identity):
                return None
            return record
        except (ValueError, TypeError, RecursionError, OverflowError):
            return None

    def _entries(self) -> list[os.DirEntry]:
        # Windows already supplies file types and mtimes in the directory scan.
        try:
            with os.scandir(self.cache_dir) as entries:
                return [
                    entry for entry in entries
                    if re.fullmatch(r"[0-9a-f]{64}\.json", entry.name)
                    and entry.is_file(follow_symlinks=False)
                ]
        except FileNotFoundError:
            return []

    def put(self, w_id: str, probe_version: int, healthy: bool, detail: dict) -> None:
        _validate_probe_result(healthy, detail)
        identity = self._identity(w_id, probe_version)
        path = self._path(identity)
        record = dict(identity, healthy=healthy, detail=detail, ts=time.time())
        data = json.dumps(record, allow_nan=False)
        with self._lock:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.NamedTemporaryFile(
                dir=self.cache_dir, prefix=f".{os.getpid()}.", suffix=".tmp",
                mode="w", encoding="utf-8", delete=False,
            )
            try:
                with tmp:
                    tmp.write(data)
                os.replace(tmp.name, path)
            except BaseException:
                Path(tmp.name).unlink(missing_ok=True)
                raise

            entries = self._entries()
            excess = len(entries) - self.max_entries
            if excess > 0:
                # Keep the just-written entry when timestamps tie.
                entries.sort(key=lambda e: (e.stat().st_mtime_ns, e.name == path.name, e.name))
                for old in entries[:excess]:
                    Path(old).unlink(missing_ok=True)

    def clear_matching(self, w_id: str | None = None) -> None:
        """Remove this ID across fingerprints, or all cache entries if omitted."""
        with self._lock:
            for entry in self._entries():
                path = Path(entry)
                if w_id is None or self._read(path).get("workaround_id") == w_id:
                    path.unlink(missing_ok=True)


_ProbeRunner = Callable[[Workaround], tuple[bool, dict]]


@dataclass
class _Batch:
    users: int = 0
    # Missing means untested. None means the attempt raised or returned invalid data.
    results: dict[str, bool | None] = field(default_factory=dict)


@dataclass
class _Entry:
    workaround: Workaround
    lock: threading.Lock = field(default_factory=threading.Lock)

    def resolve(
        self,
        runtime_version: str | None,
        override: str | None,
        cache: ProbeCache | None,
        runner: _ProbeRunner | None,
        results: dict[str, bool | None],
    ) -> Decision:
        w = self.workaround
        pending = decide(w, runtime_version, probe_result=None, env_override=override)
        if not pending.needs_probe:
            return pending

        with self.lock:
            if w.id not in results:
                record = cache.get(w.id, w.probe_version) if cache is not None else None
                if record is not None:
                    results[w.id] = record["healthy"]
                elif runner is None:
                    return pending
                else:
                    results[w.id] = self._run_probe(runner, cache)
            healthy = results[w.id]

        if healthy is None:
            return Decision(True, "probe_error", needs_probe=True)
        return decide(w, runtime_version, probe_result=healthy, env_override=override)

    def _run_probe(self, runner: _ProbeRunner, cache: ProbeCache | None) -> bool | None:
        w = self.workaround
        try:
            healthy, detail = runner(w)
            _validate_probe_result(healthy, detail)
            detail = _snapshot(detail)
        except Exception:
            # A broken probe supplies no evidence about native health.
            return None
        if cache is not None:
            cache.put(w.id, w.probe_version, healthy, detail)
        return healthy


class WorkaroundRegistry:
    """Resolve a snapshot of registered policies in registration order.

    An explicit fingerprint selects the cache namespace for this call without
    changing the supplied cache. Without disk storage, probe health is reused
    within the registry by fingerprint (defaulting to the runtime version).
    """

    def __init__(self):
        self._entries: dict[str, _Entry] = {}
        self._batches: dict[tuple[Path | None, str], _Batch] = {}
        self._lock = threading.Lock()

    def register(self, w: Workaround) -> None:
        with self._lock:
            if w.id in self._entries:
                raise ValueError(f"duplicate workaround id: {w.id}")
            self._entries[w.id] = _Entry(w)

    @contextmanager
    def _batch(self, cache, fingerprint, runtime_version):
        # Keep results alive across overlapping calls even if the next probe
        # evicts the previous one. Later calls must see disk invalidations.
        if cache is not None:
            key = (cache.cache_dir, _canonical(cache._fingerprint))
        else:
            context = _snapshot(fingerprint) if fingerprint is not None else runtime_version
            key = (None, _canonical(context))
        with self._lock:
            entries = tuple(self._entries.values())
            batch = self._batches.setdefault(key, _Batch())
            batch.users += 1
        try:
            yield entries, batch.results
        finally:
            with self._lock:
                batch.users -= 1
                if batch.users == 0:
                    if cache is None and None in batch.results.values():
                        # Preserve successful in-memory results while allowing retries.
                        batch.results = {k: v for k, v in batch.results.items() if v is not None}
                    if cache is not None or not batch.results:
                        del self._batches[key]

    def resolve(
        self,
        runtime_version: str | None,
        probe_cache: ProbeCache | None = None,
        env: Mapping[str, str] = os.environ,
        probe_runner: _ProbeRunner | None = None,
        fingerprint: dict | None = None,
    ) -> dict[str, Decision]:
        if probe_cache is not None and fingerprint is not None:
            probe_cache = ProbeCache(probe_cache.cache_dir, fingerprint, probe_cache.max_entries)

        decisions = {}
        with self._batch(probe_cache, fingerprint, runtime_version) as (entries, results):
            for entry in entries:
                w = entry.workaround
                decisions[w.id] = entry.resolve(
                    runtime_version, env.get(w.env_var), probe_cache, probe_runner, results
                )
        return decisions


def status_table(decisions: dict[str, Decision]) -> list[dict]:
    """Expose only policy IDs and decision fields, excluding all probe inputs."""
    return [
        {"id": w_id, "armed": d.armed, "reason": d.reason, "needs_probe": d.needs_probe}
        for w_id, d in decisions.items()
    ]
