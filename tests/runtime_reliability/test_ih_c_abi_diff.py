"""Permanent CPU-only ctypes differential tests for the C++ i+h window exports.

Exercises real compiled C++ TrapStateCore, BoundedLru, run_module_load_with_retry, and canonical
cache-key SHA-256 inside cuda_a770_core.dll and cuda_a770_ptx.dll against repository Python oracles.
Pure CPU test hooks: no GPU execution, no SKIP (requires built/deployed DLLs with i+h test exports).
"""
import ctypes as C
import hashlib
import os
from pathlib import Path
import random
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.trap_flag_context_model import TrapContextModel  # noqa: E402
from tools.trap_c_golden_vectors import build_golden_scenarios  # noqa: E402
from tools.cache_fingerprint_retry_model import (  # noqa: E402
    BoundedLruCache,
    ModuleLoadError,
    load_module_with_retry,
)
from tools.cache_c_golden_vectors import (  # noqa: E402
    build_lru_trace_scenarios,
    build_retry_trace_scenarios,
)
from tools.cache_key_canonical_json import compute_canonical_sha256_hex  # noqa: E402


class TrapSnapshot(C.Structure):
    _fields_ = [
        ("trap_flag", C.c_int64), ("trap_return_code", C.c_int64),
        ("clear_on_sync", C.c_int32), ("slot_count", C.c_int32),
        ("trap_event_count", C.c_uint64), ("context_reset_count", C.c_uint64), ("sync_calls_count", C.c_uint64),
        ("slot_tids", C.c_int64 * 256), ("slot_vals", C.c_int64 * 256),
    ]


class LruStats(C.Structure):
    _fields_ = [(n, C.c_uint64) for n in (
        "hits", "misses", "puts", "evictions_events", "evicted_entries", "size", "capacity", "evict_count",
    )]


class KVEntry(C.Structure):
    _fields_ = [("key", C.c_char * 256), ("val", C.c_char * 1024)]


class RetryCfg(C.Structure):
    _fields_ = [
        ("has_initial_key", C.c_int32), ("n_compile_outputs", C.c_int32),
        ("n_loader_steps", C.c_int32), ("n_recoverable", C.c_int32),
        ("n_other_entries", C.c_uint32), ("reserved0", C.c_uint32),
        ("cache_key", C.c_char_p), ("initial_value", C.c_char_p),
        ("compile_outputs", C.POINTER(C.c_char_p)),
        ("loader_is_err", C.POINTER(C.c_int32)),
        ("loader_codes", C.POINTER(C.c_int64)),
        ("recoverable_codes", C.POINTER(C.c_int64)),
        ("other_keys", C.POINTER(C.c_char_p)),
        ("other_vals", C.POINTER(C.c_char_p)),
    ]


class RetryOut(C.Structure):
    _fields_ = [
        ("ok", C.c_int32), ("cache_hit_initial", C.c_int32),
        ("attempts_loader_calls", C.c_int32), ("compile_calls", C.c_int32),
        ("has_error_code", C.c_int32), ("reserved0", C.c_int32),
        ("error_code", C.c_int64), ("n_received", C.c_uint32), ("n_final_entries", C.c_uint32),
        ("received", (C.c_char * 1024) * 16), ("final_entries", KVEntry * 16),
    ]


def _add_dll_dirs_for(dll_path):
    if not hasattr(os, "add_dll_directory"):
        return
    cands = [
        str(Path(dll_path).resolve().parent),
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin",
    ]
    for c in cands:
        if os.path.isdir(c):
            os.add_dll_directory(c)


def _bind_core(lib):
    L = lib
    L.a770_test_trap_create.argtypes = [C.c_int64, C.c_int32, C.POINTER(C.c_void_p)]
    L.a770_test_trap_create.restype = C.c_int32
    L.a770_test_trap_destroy.argtypes = [C.c_void_p]
    L.a770_test_trap_destroy.restype = None
    L.a770_test_trap_inject.argtypes = [C.c_void_p, C.c_int64, C.c_int64, C.POINTER(C.c_int32)]
    L.a770_test_trap_inject.restype = C.c_int32
    for name in ("a770_test_trap_sync", "a770_test_trap_get_last_error", "a770_test_trap_peek_last_error"):
        f = getattr(L, name)
        f.argtypes = [C.c_void_p, C.c_int64, C.POINTER(C.c_int64)]
        f.restype = C.c_int32
    L.a770_test_trap_set_last_error.argtypes = [C.c_void_p, C.c_int64, C.c_int64]
    L.a770_test_trap_set_last_error.restype = C.c_int32
    L.a770_test_trap_reset.argtypes = [C.c_void_p]
    L.a770_test_trap_reset.restype = C.c_int32
    L.a770_test_trap_snapshot.argtypes = [C.c_void_p, C.POINTER(TrapSnapshot)]
    L.a770_test_trap_snapshot.restype = C.c_int32

    L.a770_test_lru_create.argtypes = [C.c_uint32, C.c_uint32, C.POINTER(C.c_void_p)]
    L.a770_test_lru_create.restype = C.c_int32
    L.a770_test_lru_destroy.argtypes = [C.c_void_p]
    L.a770_test_lru_destroy.restype = None
    L.a770_test_lru_contains.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_int32)]
    L.a770_test_lru_contains.restype = C.c_int32
    L.a770_test_lru_get.argtypes = [C.c_void_p, C.c_char_p, C.POINTER(C.c_int32), C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t)]
    L.a770_test_lru_get.restype = C.c_int32
    L.a770_test_lru_put.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
    L.a770_test_lru_put.restype = C.c_int32
    L.a770_test_lru_clear.argtypes = [C.c_void_p]
    L.a770_test_lru_clear.restype = C.c_int32
    L.a770_test_lru_stats.argtypes = [C.c_void_p, C.POINTER(LruStats)]
    L.a770_test_lru_stats.restype = C.c_int32
    L.a770_test_lru_key_at.argtypes = [C.c_void_p, C.c_uint32, C.c_char_p, C.c_size_t, C.POINTER(C.c_size_t)]
    L.a770_test_lru_key_at.restype = C.c_int32

    L.a770_test_run_retry_trace.argtypes = [C.POINTER(RetryCfg), C.POINTER(RetryOut)]
    L.a770_test_run_retry_trace.restype = C.c_int32


def _load_dlls():
    local_app = os.environ.get("LOCALAPPDATA", r"C:\Users\swh\AppData\Local")
    testbed = os.environ.get("CUDA_A770_TESTBED", r"G:\cuda-a770-testbed")
    dirs = []
    if os.environ.get("CUDA_A770_BIN_DIR"):
        dirs.append(Path(os.environ["CUDA_A770_BIN_DIR"]))
    dirs += [
        Path(r"G:\cuda-a770-testbed\build\bin\Release"),
        Path(testbed) / "build" / "bin" / "Release",
        Path(local_app) / "cuda-a770" / "bin",
        ROOT / "build" / "bin" / "Release",
    ]
    seen = set()
    tried = []
    for d in dirs:
        ds = str(d.resolve())
        if ds in seen:
            continue
        seen.add(ds)
        cp, pp = d / "cuda_a770_core.dll", d / "cuda_a770_ptx.dll"
        if not (cp.is_file() and pp.is_file()):
            continue
        try:
            _add_dll_dirs_for(cp)
            lc = C.CDLL(str(cp))
            lp = C.CDLL(str(pp))
            _bind_core(lc)
            lp.a770_ptx_compute_cache_key_sha256.argtypes = [
                C.c_char_p, C.c_int32, C.c_char_p, C.c_char_p, C.c_int32, C.c_char_p, C.c_char_p, C.c_size_t,
            ]
            lp.a770_ptx_compute_cache_key_sha256.restype = C.c_int32
            return lc, lp, ds
        except (OSError, AttributeError) as exc:
            tried.append(f"{ds}: {type(exc).__name__}: {exc}")
    raise AssertionError(f"No i+h-capable core/ptx DLL pair found. Tried: {tried}")


def _oracle_trap_snapshot(m):
    s = m.snapshot()
    tle = s["thread_last_errors"]
    pairs = [[int(k), int(v)] for k, v in (tle.items() if isinstance(tle, dict) else tle) if v != 0]
    pairs.sort(key=lambda kv: kv[0])
    return {
        "trap_flag": s["trap_flag"], "trap_return_code": s["trap_return_code"],
        "sticky_policy": s["sticky_policy"], "thread_last_errors": pairs,
        "trap_event_count": s["trap_event_count"], "context_reset_count": s["context_reset_count"],
        "sync_calls_count": s["sync_calls_count"],
    }


def _dll_trap_snapshot(lib, h):
    s = TrapSnapshot()
    rc = lib.a770_test_trap_snapshot(h, C.byref(s))
    assert rc == 0, rc
    pairs = [[int(s.slot_tids[i]), int(s.slot_vals[i])] for i in range(s.slot_count) if s.slot_vals[i] != 0]
    return {
        "trap_flag": int(s.trap_flag), "trap_return_code": int(s.trap_return_code),
        "sticky_policy": "clear_on_sync" if s.clear_on_sync else "context_sticky",
        "thread_last_errors": pairs,
        "trap_event_count": int(s.trap_event_count), "context_reset_count": int(s.context_reset_count),
        "sync_calls_count": int(s.sync_calls_count),
    }


def _oracle_trap_step(m, op, tid, code):
    if op == "trap":
        try:
            return (int(m.device_trap(code, thread_id=tid)), 0)
        except ValueError:
            return (None, 1)
    if op == "sync":
        return (m.sync(thread_id=tid), 0)
    if op == "get_last_error":
        return (m.get_last_error(tid), 0)
    if op == "peek_last_error":
        return (m.peek_last_error(tid), 0)
    if op == "set_last_error":
        m.set_last_error(code, tid)
        return (None, 0)
    if op == "reset_context":
        m.reset_context()
        return (None, 0)
    raise AssertionError(op)


def _dll_trap_step(lib, h, op, tid, code):
    if op == "trap":
        won = C.c_int32(0)
        rc = lib.a770_test_trap_inject(h, int(code), int(tid), C.byref(won))
        return (int(bool(won.value)) if rc == 0 else None, rc)
    fn_map = {
        "sync": lib.a770_test_trap_sync,
        "get_last_error": lib.a770_test_trap_get_last_error,
        "peek_last_error": lib.a770_test_trap_peek_last_error,
    }
    if op in fn_map:
        out = C.c_int64(0)
        rc = fn_map[op](h, int(tid), C.byref(out))
        return (out.value, rc)
    if op == "set_last_error":
        return (None, lib.a770_test_trap_set_last_error(h, int(code), int(tid)))
    if op == "reset_context":
        return (None, lib.a770_test_trap_reset(h))
    raise AssertionError(op)


def _lru_dll_snapshot(lib, h):
    st = LruStats()
    assert lib.a770_test_lru_stats(h, C.byref(st)) == 0
    keys = []
    for i in range(int(st.size)):
        need = C.c_size_t(0)
        buf = C.create_string_buffer(4096)
        assert lib.a770_test_lru_key_at(h, i, buf, C.sizeof(buf), C.byref(need)) == 0
        keys.append(buf.raw[:need.value].decode("utf-8"))
    return {
        "mru_to_lru": keys,
        "stats": {k: int(getattr(st, k)) for k in ("hits", "misses", "puts", "evictions_events", "evicted_entries", "size", "capacity", "evict_count")},
    }


def _lru_step_pair(lib, ref, h, op, key, val):
    if op == "put":
        ref.put(key, val)
        assert lib.a770_test_lru_put(h, key.encode("utf-8"), val.encode("utf-8")) == 0
    elif op == "get":
        ev = ref.get(key)
        found = C.c_int32(0)
        buf = C.create_string_buffer(16384)
        need = C.c_size_t(0)
        assert lib.a770_test_lru_get(h, key.encode("utf-8"), C.byref(found), buf, C.sizeof(buf), C.byref(need)) == 0
        bv = buf.raw[:need.value].decode("utf-8") if found.value else None
        assert type(bv) is type(ev) and bv == ev, (bv, ev)
    elif op == "contains":
        ev = ref.contains(key)
        out = C.c_int32(0)
        assert lib.a770_test_lru_contains(h, key.encode("utf-8"), C.byref(out)) == 0
        assert type(bool(out.value)) is type(ev) and bool(out.value) == ev
    elif op == "clear":
        ref.clear()
        assert lib.a770_test_lru_clear(h) == 0
    gs = _lru_dll_snapshot(lib, h)
    es = {"mru_to_lru": list(ref.keys_mru_to_lru()), "stats": ref.stats()}
    assert gs == es, f"lru state mismatch op={op}: got={gs} exp={es}"


def _replay_retry(cfg):
    cache = {}
    if cfg["has_initial_key"]:
        cache[cfg["cache_key"]] = cfg["initial_value"].encode("utf-8")
    for k, v in cfg.get("others", []):
        cache[k] = v.encode("utf-8")
    comp_list = list(cfg["compile_outputs"])
    script = list(cfg["loader_script"])
    received = []
    comp_calls = [0]
    key = cfg["cache_key"]

    def compile_fn():
        if comp_calls[0] >= len(comp_list):
            raise ValueError("compile_outputs exhausted")
        v = comp_list[comp_calls[0]].encode("utf-8")
        comp_calls[0] += 1
        return v

    def loader_fn(image):
        received.append(image.decode("utf-8"))
        idx = len(received) - 1
        if idx >= len(script):
            raise ValueError("loader_script exhausted")
        action = script[idx]
        if action is None:
            return "HANDLE_OK"
        code, is_module_err = action
        if is_module_err:
            raise ModuleLoadError(code)
        raise RuntimeError("non-module error")

    cache_hit_initial = key in cache
    out = {"ok": True, "error_code": None, "attempts_loader_calls": 0, "compile_calls": 0,
           "cache_hit_initial": cache_hit_initial, "cache_final": None, "loader_received_inputs": []}
    try:
        load_module_with_retry(cache, key, compile_fn, loader_fn, recoverable_codes=set(cfg["recoverable_codes"]))
    except ModuleLoadError as e:
        out["ok"] = False
        out["error_code"] = e.code
    finally:
        out["attempts_loader_calls"] = len(received)
        out["compile_calls"] = comp_calls[0]
        out["cache_final"] = {k: (v.decode("utf-8") if isinstance(v, bytes) else v) for k, v in cache.items()}
        out["loader_received_inputs"] = list(received)
    return out


def _run_retry_dll(lib, cfg):
    key_b = cfg["cache_key"].encode("utf-8")
    init_b = cfg["initial_value"].encode("utf-8") if cfg["has_initial_key"] else None
    comp_arr = (C.c_char_p * max(1, len(cfg["compile_outputs"])))()
    for i, s in enumerate(cfg["compile_outputs"]):
        comp_arr[i] = s.encode("utf-8")
    n_ls = len(cfg["loader_script"])
    is_err = (C.c_int32 * max(1, n_ls))()
    codes = (C.c_int64 * max(1, n_ls))()
    for i, action in enumerate(cfg["loader_script"]):
        if action is None:
            is_err[i] = 0
            codes[i] = 0
        else:
            is_err[i] = 1
            codes[i] = int(action[0])
    rec = [int(x) for x in cfg["recoverable_codes"]]
    rec_arr = (C.c_int64 * max(1, len(rec)))(*rec)
    others = list(cfg.get("others", []))
    ok_arr = (C.c_char_p * max(1, len(others)))()
    ov_arr = (C.c_char_p * max(1, len(others)))()
    for i, (k, v) in enumerate(others):
        ok_arr[i] = k.encode("utf-8")
        ov_arr[i] = v.encode("utf-8")

    c = RetryCfg()
    c.has_initial_key = int(cfg["has_initial_key"])
    c.n_compile_outputs = len(cfg["compile_outputs"])
    c.n_loader_steps = n_ls
    c.n_recoverable = len(rec)
    c.n_other_entries = len(others)
    c.cache_key = key_b
    c.initial_value = init_b
    c.compile_outputs = comp_arr
    c.loader_is_err = is_err
    c.loader_codes = codes
    c.recoverable_codes = rec_arr
    c.other_keys = ok_arr
    c.other_vals = ov_arr
    out = RetryOut()
    rc = lib.a770_test_run_retry_trace(C.byref(c), C.byref(out))
    assert rc == 0, f"retry harness rc={rc}"
    received = [bytes(out.received[i]).split(b"\x00", 1)[0].decode("utf-8") for i in range(out.n_received)]
    final = {}
    for i in range(out.n_final_entries):
        e = out.final_entries[i]
        final[bytes(e.key).split(b"\x00", 1)[0].decode("utf-8")] = bytes(e.val).split(b"\x00", 1)[0].decode("utf-8")
    return {
        "ok": bool(out.ok), "error_code": int(out.error_code) if out.has_error_code else None,
        "attempts_loader_calls": int(out.attempts_loader_calls), "compile_calls": int(out.compile_calls),
        "cache_hit_initial": bool(out.cache_hit_initial), "cache_final": final, "loader_received_inputs": received,
    }


class TestIhCppAbiDiff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core, cls.ptx, cls.dll_dir = _load_dlls()

    def test_01_abi_struct_layout_and_exports(self):
        self.assertEqual(C.sizeof(TrapSnapshot), 4144)
        self.assertEqual(TrapSnapshot.trap_event_count.offset, 24)
        self.assertEqual(TrapSnapshot.slot_tids.offset, 48)
        self.assertEqual(TrapSnapshot.slot_vals.offset, 2096)
        self.assertEqual(C.sizeof(LruStats), 64)
        self.assertEqual(C.sizeof(KVEntry), 1280)
        self.assertEqual(C.sizeof(RetryCfg), 88)
        self.assertEqual(RetryCfg.cache_key.offset, 24)
        self.assertEqual(RetryCfg.other_vals.offset, 80)
        self.assertEqual(C.sizeof(RetryOut), 36904)
        self.assertEqual(RetryOut.error_code.offset, 24)
        self.assertEqual(RetryOut.received.offset, 40)
        self.assertEqual(RetryOut.final_entries.offset, 16424)
        hdr = (ROOT / "include/cuda_a770/cuda_types.h").read_text(encoding="utf-8")
        self.assertTrue("CUDA_ERROR_ASSERT = 710" in hdr)
        self.assertTrue("cudaErrorAssert" in hdr and "710" in hdr)

    def test_02_all_golden_trap_scenarios_both_policies(self):
        doc = build_golden_scenarios()
        scens = doc["scenarios"] if isinstance(doc, dict) else doc
        self.assertEqual(len(scens), 18)
        for sc in scens:
            for policy in ("context_sticky", "clear_on_sync"):
                m = TrapContextModel(sc["name"], sticky_policy=policy, trap_return_code=sc["trap_return_code"])
                h = C.c_void_p()
                self.assertEqual(self.core.a770_test_trap_create(sc["trap_return_code"], 1 if policy == "clear_on_sync" else 0, C.byref(h)), 0)
                try:
                    for idx, st in enumerate(sc["steps"]):
                        op, tid, code = st["op"], st["thread_id"], st.get("code")
                        ev, ee = _oracle_trap_step(m, op, tid, code)
                        gv, ge = _dll_trap_step(self.core, h, op, tid, code)
                        self.assertEqual(ge == 0, ee == 0, f"{sc['name']}[{idx}] {op} rc={ge} oracle_err={ee}")
                        if ee == 0:
                            self.assertTrue(type(gv) is type(ev) and gv == ev, (sc["name"], idx, op, gv, ev))
                        self.assertEqual(_dll_trap_snapshot(self.core, h), _oracle_trap_snapshot(m))
                finally:
                    self.core.a770_test_trap_destroy(h)

    def _run_random_trap(self, seed, traces):
        rng = random.Random(seed)
        steps = 0
        codes = [-17, -3, -1, 1, 2, 17, 29, 47]
        for t in range(traces):
            trc = rng.choice([-83, -7, -1, 1, 83, 710, 999])
            clear_on = rng.random() < 0.5
            policy = "clear_on_sync" if clear_on else "context_sticky"
            m = TrapContextModel(f"r{t}", sticky_policy=policy, trap_return_code=trc)
            h = C.c_void_p()
            self.assertEqual(self.core.a770_test_trap_create(trc, 1 if clear_on else 0, C.byref(h)), 0)
            try:
                for _ in range(rng.randint(8, 45)):
                    u = rng.random()
                    if u < 0.30:
                        op, tid, code = "trap", rng.choice([0, 1, 2, 3, 4, 42, -1]), rng.choice(codes)
                    elif u < 0.45:
                        op, tid, code = "trap", rng.randint(0, 3), 0
                    elif u < 0.62:
                        op, tid, code = "sync", rng.randint(0, 4), None
                    elif u < 0.76:
                        op, tid, code = "get_last_error", rng.randint(0, 4), None
                    elif u < 0.86:
                        op, tid, code = "peek_last_error", rng.randint(0, 4), None
                    elif u < 0.95:
                        op, tid, code = "set_last_error", rng.randint(0, 4), rng.choice([-7, -1, 0, 5, 83])
                    else:
                        op, tid, code = "reset_context", rng.randint(0, 4), None
                    ev, ee = _oracle_trap_step(m, op, tid, code)
                    gv, ge = _dll_trap_step(self.core, h, op, tid, code)
                    self.assertEqual(ge == 0, ee == 0, f"rand {t} {op} rc={ge}")
                    if ee == 0:
                        self.assertTrue(type(gv) is type(ev) and gv == ev, (t, op, gv, ev))
                    self.assertEqual(_dll_trap_snapshot(self.core, h), _oracle_trap_snapshot(m))
                    steps += 1
            finally:
                self.core.a770_test_trap_destroy(h)
        return steps

    def test_03_random_trap_traces_seed_a(self):
        self.assertGreater(self._run_random_trap(20270103, 200), 3000)

    def test_04_random_trap_traces_seed_b(self):
        self.assertGreater(self._run_random_trap(777123, 200), 3000)

    def test_05_trap_invalid_create_and_code0_no_mutation(self):
        h_bad = C.c_void_p()
        rc = self.core.a770_test_trap_create(0, 0, C.byref(h_bad))
        self.assertTrue(rc != 0 or not h_bad.value)
        if h_bad.value:
            self.core.a770_test_trap_destroy(h_bad)
        m = TrapContextModel("x", trap_return_code=710)
        h = C.c_void_p()
        self.assertEqual(self.core.a770_test_trap_create(710, 0, C.byref(h)), 0)
        try:
            for _ in range(3):
                won = C.c_int32(0)
                brc = self.core.a770_test_trap_inject(h, 0, 1, C.byref(won))
                self.assertNotEqual(brc, 0)
                self.assertEqual(_dll_trap_snapshot(self.core, h), _oracle_trap_snapshot(m))
        finally:
            self.core.a770_test_trap_destroy(h)

    def test_06_lru_golden_scenarios_all_steps(self):
        doc = build_lru_trace_scenarios()
        self.assertEqual(len(doc["scenarios"]), 17)
        for sc in doc["scenarios"]:
            ref = BoundedLruCache(sc["capacity"], sc["evict_count"])
            h = C.c_void_p()
            self.assertEqual(self.core.a770_test_lru_create(sc["capacity"], sc["evict_count"], C.byref(h)), 0)
            try:
                for opd in sc["ops"]:
                    _lru_step_pair(self.core, ref, h, opd["op"], opd["key"], opd.get("value"))
                self.assertEqual(_lru_dll_snapshot(self.core, h)["stats"], sc["final_stats"])
            finally:
                self.core.a770_test_lru_destroy(h)

    def test_07_lru_random_and_empty_values_and_none_reject(self):
        rng = random.Random(4242)
        alpha = ["", "a", "b", "c", "d", "e", "f", "g", "h"]
        vals_pool = ["", "0", "v", "longer_value_text"]
        for _ in range(350):
            cap = rng.randint(1, 10)
            ev = rng.randint(1, cap)
            ref = BoundedLruCache(cap, ev)
            h = C.c_void_p()
            self.assertEqual(self.core.a770_test_lru_create(cap, ev, C.byref(h)), 0)
            try:
                for _s in range(rng.randint(10, 90)):
                    u = rng.random()
                    if u < 0.50:
                        _lru_step_pair(self.core, ref, h, "put", rng.choice(alpha), rng.choice(vals_pool))
                    elif u < 0.72:
                        _lru_step_pair(self.core, ref, h, "get", rng.choice(alpha), None)
                    elif u < 0.86:
                        _lru_step_pair(self.core, ref, h, "contains", rng.choice(alpha), None)
                    elif u < 0.92:
                        _lru_step_pair(self.core, ref, h, "clear", "", None)
                    else:
                        key = rng.choice(alpha)
                        before_ref = {"mru_to_lru": list(ref.keys_mru_to_lru()), "stats": ref.stats()}
                        with self.assertRaises(ValueError):
                            ref.put(key, None)
                        self.assertNotEqual(self.core.a770_test_lru_put(h, key.encode("utf-8"), None), 0)
                        self.assertEqual(_lru_dll_snapshot(self.core, h), before_ref)
            finally:
                self.core.a770_test_lru_destroy(h)

    def test_08_lru_invalid_capacity_rejected(self):
        h = C.c_void_p()
        self.assertNotEqual(self.core.a770_test_lru_create(0, 1, C.byref(h)), 0)
        self.assertNotEqual(self.core.a770_test_lru_create(4, 0, C.byref(h)), 0)
        self.assertNotEqual(self.core.a770_test_lru_create(4, 5, C.byref(h)), 0)

    def test_09_retry_golden_scenarios(self):
        doc = build_retry_trace_scenarios()
        self.assertEqual(len(doc["scenarios"]), 10)
        for sc in doc["scenarios"]:
            script = [None if a == "OK" else (int(a["error_code"]), True) for a in sc["loader_script"]]
            has_main = sc["cache_key"] in sc["initial_cache"]
            cfg = {
                "cache_key": sc["cache_key"], "has_initial_key": has_main,
                "initial_value": sc["initial_cache"][sc["cache_key"]] if has_main else "v1",
                "others": [(k, v) for k, v in sc["initial_cache"].items() if k != sc["cache_key"]],
                "compile_outputs": list(sc["compile_outputs"]), "loader_script": script,
                "recoverable_codes": list(sc["recoverable_codes"]),
            }
            exp = _replay_retry(cfg)
            for k, v in sc["expected"].items():
                self.assertEqual(exp[k], v, f"{sc['name']} field {k}")
            self.assertEqual(_run_retry_dll(self.core, cfg), exp, sc["name"])

    def test_10_retry_random_scenarios(self):
        rng = random.Random(5151)
        pool = [-7, -1, 7, 9, 13]
        for _ in range(300):
            script = [None if rng.random() < 0.45 else (rng.choice(pool), True) for _s in range(2)]
            rec = [c for c in pool if rng.random() < 0.45]
            has_main = rng.random() < 0.5
            cfg = {
                "cache_key": "module", "has_initial_key": has_main,
                "initial_value": "v0_" + str(rng.randint(0, 99)),
                "others": [("other", "keep")] if rng.random() < 0.3 else [],
                "compile_outputs": ["c" + str(i) + "_" + str(rng.randint(0, 9)) for i in range(4)],
                "loader_script": script, "recoverable_codes": rec,
            }
            self.assertEqual(_run_retry_dll(self.core, cfg), _replay_retry(cfg))

    def test_11_canonical_cache_key_ascii_and_utf8(self):
        rng = random.Random(6161)
        ascii_pool = ["" if rng.random() < 0.2 else "".join(rng.choice('abcXYZ019 _-./:"\\') for _ in range(rng.randint(1, 24))) for _ in range(60)]
        extended_pool = ascii_pool + ["ocloc 2026.1-驱动", "日本語\\u0001", "emoji🚀x", "line\nquote\"tab\t", "\x01\x1f"]
        for i in range(1200):
            pool = ascii_pool if i < 600 else extended_pool
            src_sha = hashlib.sha256(rng.randbytes(32)).hexdigest()
            tsm = rng.randint(30, 120)
            cfp = rng.choice(pool) or "compiler:nonempty"
            dfp = rng.choice(pool) or "driver:nonempty"
            cv = rng.choice([1, 2, 3])
            salt = rng.choice(pool)
            exp = compute_canonical_sha256_hex({
                "cache_version": cv, "compiler_fp": cfp, "driver_fp": dfp,
                "extra_salt": salt, "source_sha256": src_sha, "target_sm": tsm,
            })
            buf = C.create_string_buffer(65)
            rc = self.ptx.a770_ptx_compute_cache_key_sha256(
                src_sha.encode("utf-8"), tsm, cfp.encode("utf-8"), dfp.encode("utf-8"), cv, salt.encode("utf-8"), buf, 65,
            )
            self.assertEqual(rc, 0)
            self.assertEqual(buf.value.decode("ascii"), exp)

    def test_12_canonical_cache_key_rejects_bad_params(self):
        src_ok = hashlib.sha256(b"x").hexdigest().encode("ascii")
        buf = C.create_string_buffer(65)
        cases = [
            (b"short", 86, b"c", b"d", 2, b""),
            (src_ok.upper(), 86, b"c", b"d", 2, b""),
            (src_ok, 10, b"c", b"d", 2, b""),
            (src_ok, 121, b"c", b"d", 2, b""),
            (src_ok, 86, b"", b"d", 2, b""),
            (src_ok, 86, b"c", b"", 2, b""),
            (src_ok, 86, b"c", b"d", 0, b""),
        ]
        for args in cases:
            buf2 = C.create_string_buffer(b"sentinel", 65)
            rc = self.ptx.a770_ptx_compute_cache_key_sha256(*args, buf2, 65)
            self.assertEqual(rc, -2, args)
            self.assertEqual(buf2.value, b"")
        self.assertEqual(self.ptx.a770_ptx_compute_cache_key_sha256(src_ok, 86, b"c", b"d", 2, b"", buf, 64), -1)

    def test_13_ocloc_cache_v2_and_tmp_naming_source_guard(self):
        src = (ROOT / "src/ptx/ocloc_compiler.cpp").read_text(encoding="utf-8")
        self.assertTrue("kCacheVersion = 2u" in src)
        self.assertTrue("ocloc_translator_schema:v5" in src)
        self.assertEqual(struct.calcsize("<IIIIQQ"), 32)
        i_save = src.find("static bool save_cache_entry(const std::string& cache_path")
        self.assertGreater(i_save, 0)
        seg = src[i_save:i_save + 2200]
        self.assertTrue("GetCurrentThreadId()" in seg)
        self.assertTrue("MoveFileExA" in seg and "MOVEFILE_REPLACE_EXISTING" in seg)
        self.assertTrue("DeleteFileA" in src)

    def test_14_ocloc_candidate_order_source_guard(self):
        src = (ROOT / "src/ptx/ocloc_compiler.cpp").read_text(encoding="utf-8")
        i = src.find("static bool ensure_ocloc_loaded_locked()")
        self.assertGreater(i, 0)
        seg = src[i:i + 2600]
        p_env = seg.find('env_str("OCLOC_PATH"')
        p_self = seg.find("GetModuleHandleExA(")
        p_hard = seg.find('candidates.emplace_back("C:')
        p_path = seg.find('candidates.emplace_back("ocloc64.dll")')
        self.assertTrue(p_env >= 0 and p_self > p_env and p_hard > p_self and p_path > p_hard, (p_env, p_self, p_hard, p_path))

    def test_15_nvrtc_lru_and_arch_key_source_guard(self):
        src = (ROOT / "src/nvrtc/nvrtc.cpp").read_text(encoding="utf-8")
        self.assertTrue("BoundedLru<std::string, std::string> ptx_cache(256, 64)" in src)
        self.assertTrue("ptx_cache.clear()" not in src)
        i = src.find("bool try_compile_nvrtc_source_clang(")
        self.assertGreater(i, 0)
        seg = src[i:i + 12000]
        self.assertTrue("parse_nvrtc_options_for_clang" in seg and "ptx_cache.try_get" in seg)
        self.assertTrue(seg.index("parse_nvrtc_options_for_clang") < seg.index("ptx_cache.try_get"))
        self.assertTrue("ptx_cache.put(key_hex, ptx)" in seg)
        self.assertTrue("arch_digits" in seg[:seg.index("ptx_cache.try_get")])

    def test_16_nvcuda_retry_and_710_mapping_source_guard(self):
        src = (ROOT / "src/nvcuda/nvcuda.cpp").read_text(encoding="utf-8")
        self.assertTrue("run_module_load_with_retry" in src)
        self.assertTrue("a770_ptx_compile_image_for_target" in src and "a770_ptx_compile_single_entry_for_target" in src)
        self.assertTrue(hasattr(self.ptx, "a770_ptx_compile_image_ex") and hasattr(self.ptx, "a770_ptx_compile_single_entry_ex"))
        self.assertTrue("a770_module_create_from_binary_ex" in src)
        i_map = src.find("CUresult map_core_err(int rc)")
        self.assertGreater(i_map, 0)
        self.assertTrue("case CUDA_ERROR_ASSERT:" in src[i_map:i_map + 1600])
        i_sync = src.find("CUresult cuCtxSynchronize(void)")
        self.assertGreater(i_sync, 0)
        seg_sync = src[i_sync:i_sync + 500]
        self.assertTrue("a770_get_trap_status" in seg_sync and "static_cast<CUresult>(tr)" in seg_sync)

    def test_17_cudart_and_ptx_trap_emitter_source_guard(self):
        ct = (ROOT / "src/cudart/cudart.cpp").read_text(encoding="utf-8")
        self.assertTrue("tl_trap_consumed_epoch" in ct and "CUDA_ERROR_ASSERT" in ct)
        lr = (ROOT / "src/common/l0_runtime.cpp").read_text(encoding="utf-8")
        i_gt = lr.find("A770_CORE_API int a770_get_trap_status(")
        self.assertGreater(i_gt, 0)
        seg_gt = lr[i_gt:i_gt + 900]
        self.assertTrue("observe_device_flag(raw)" in seg_gt and "trap_core.sync(0)" in seg_gt)
        px = (ROOT / "src/ptx/ptx_to_ocl.cpp").read_text(encoding="utf-8")
        self.assertTrue("__global ulong a770_trap_slot_addr_7e3 = 0ul;" in px)
        self.assertTrue('"a770_trap_slot_addr_7e3", "a770_trap_signal_7e3"' in px)
        self.assertTrue('emit_line("a770_trap_signal_7e3(1);");' in px)
        self.assertTrue("a770_trap_signal_7e3(710);" in px)


if __name__ == "__main__":
    unittest.main()
