"""Pure-CPU ctypes differential tests for P1.3b C++ target-SM, TLS, SLM and launch-attr exports.

Calls real C++ pure functions inside cuda_a770_ptx.dll and nvcuda.dll and compares them with
tools/ptx_entry_target_sm_model.py. No GPU initialization, no cuInit, no SKIP.
"""
import ctypes as C
import itertools
import os
from pathlib import Path
import random
import struct
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import ptx_entry_target_sm_model as oracle  # noqa: E402


class ModuleInfoV1(C.Structure):
    _fields_ = [
        ("module_seq", C.c_uint64), ("struct_size", C.c_uint32),
        ("selected_target_sm", C.c_uint32), ("target_sm_source", C.c_uint32),
        ("selected_ptx_version", C.c_uint32), ("selected_ptx_arch", C.c_uint32),
        ("lazy_ptx", C.c_uint32),
    ]


def _add_dll_dirs(dll_dir):
    for d in (
        str(dll_dir),
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin",
    ):
        if os.path.isdir(d) and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(d)


def _load_libraries():
    local_app = os.environ.get("LOCALAPPDATA", r"C:\Users\swh\AppData\Local")
    cands = []
    if os.environ.get("CUDA_A770_P13B_BIN_DIR"):
        cands.append(Path(os.environ["CUDA_A770_P13B_BIN_DIR"]))
    cands += [
        ROOT / "build" / "bin" / "Release",
        Path(r"G:\cuda-a770-testbed\build\bin\Release"),
        Path(local_app) / "cuda-a770" / "bin",
    ]
    if os.environ.get("CUDA_A770_BIN_DIR"):
        cands.append(Path(os.environ["CUDA_A770_BIN_DIR"]))

    tried = []
    seen = set()
    for d in cands:
        ds = str(d.resolve())
        if ds in seen:
            continue
        seen.add(ds)
        p_p = d / "cuda_a770_ptx.dll"
        n_p = d / "nvcuda.dll"
        if not (p_p.is_file() and n_p.is_file()):
            continue
        try:
            _add_dll_dirs(d)
            ptx = C.CDLL(str(p_p))
            nv = C.CDLL(str(n_p))
            for fn in ("a770_test_select_ptx_entry_v1", "a770_ptx_parse_metadata",
                       "a770_fatbin_extract_ptx_for_target", "a770_ptx_compile_image_for_target",
                       "a770_ptx_compile_single_entry_for_target"):
                getattr(ptx, fn)
            for fn in ("a770_target_tls_push", "a770_target_tls_pop", "a770_target_tls_current",
                       "a770_target_resolve_sm_pure", "a770_target_validate_launch_slm_pure",
                       "a770_target_validate_launch_attrs_pure", "a770_nvcuda_module_load_data_for_target",
                       "a770_target_get_module_info_v1", "a770_target_get_stats_v1"):
                getattr(nv, fn)
        except (OSError, AttributeError) as exc:
            tried.append(f"{ds}: {type(exc).__name__}: {exc}")
            continue

        ptx.a770_test_select_ptx_entry_v1.argtypes = [
            C.POINTER(C.c_int32), C.POINTER(C.c_int32), C.c_size_t, C.c_int32,
            C.POINTER(C.c_int64), C.POINTER(C.c_int32),
        ]
        ptx.a770_test_select_ptx_entry_v1.restype = C.c_int32
        ptx.a770_ptx_parse_metadata.argtypes = [
            C.c_void_p, C.c_size_t, C.POINTER(C.c_int32), C.POINTER(C.c_int32),
        ]
        ptx.a770_ptx_parse_metadata.restype = C.c_int32
        ptx.a770_fatbin_extract_ptx.argtypes = [
            C.c_void_p, C.c_size_t, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t),
            C.POINTER(C.c_int), C.c_char_p, C.c_size_t,
        ]
        ptx.a770_fatbin_extract_ptx.restype = C.c_int32
        ptx.a770_fatbin_extract_ptx_for_target.argtypes = [
            C.c_void_p, C.c_size_t, C.c_int32, C.POINTER(C.c_void_p), C.POINTER(C.c_size_t),
            C.POINTER(C.c_int), C.c_char_p, C.c_size_t,
        ]
        ptx.a770_fatbin_extract_ptx_for_target.restype = C.c_int32
        ptx.a770_ptx_free_buffer.argtypes = [C.c_void_p]
        ptx.a770_ptx_free_buffer.restype = None

        nv.a770_target_tls_push.argtypes = [C.c_int32, C.POINTER(C.c_uint64)]
        nv.a770_target_tls_push.restype = C.c_int32
        nv.a770_target_tls_pop.argtypes = [C.c_uint64]
        nv.a770_target_tls_pop.restype = C.c_int32
        nv.a770_target_tls_current.argtypes = [C.POINTER(C.c_int32), C.POINTER(C.c_uint32)]
        nv.a770_target_tls_current.restype = C.c_int32
        nv.a770_target_resolve_sm_pure.argtypes = [
            C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32, C.c_int32,
            C.POINTER(C.c_int32), C.POINTER(C.c_int32),
        ]
        nv.a770_target_resolve_sm_pure.restype = C.c_int32
        nv.a770_target_validate_launch_slm_pure.argtypes = [C.c_uint32] * 4
        nv.a770_target_validate_launch_slm_pure.restype = C.c_int32
        nv.a770_target_validate_launch_attrs_pure.argtypes = [C.c_void_p, C.c_uint32]
        nv.a770_target_validate_launch_attrs_pure.restype = C.c_int32
        nv.a770_target_get_stats_v1.argtypes = [C.POINTER(C.c_uint64), C.c_uint32]
        nv.a770_target_get_stats_v1.restype = C.c_int32
        nv.a770_target_get_module_info_v1.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32]
        nv.a770_target_get_module_info_v1.restype = C.c_int32
        nv.a770_nvcuda_module_load_data_for_target.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int32]
        nv.a770_nvcuda_module_load_data_for_target.restype = C.c_int32
        return ptx, nv, ds
    raise AssertionError(f"No P1.3b-capable ptx/nvcuda DLL pair found. Tried: {tried}")


def _norm_item_and_pack_into(raw, base, it):
    if "u0" in it:
        u0 = int(it["u0"])
        i0_norm = struct.unpack("<i", struct.pack("<I", u0 & 0xFFFFFFFF))[0]
        u1, u2 = int(it.get("u1", 0)), int(it.get("u2", 0))
    else:
        i0_raw = int(it.get("i0", 0))
        i0_norm = i0_raw
        u0 = i0_raw & 0xFFFFFFFF
        u1, u2 = int(it.get("u1", 0)), int(it.get("u2", 0))
    struct.pack_into("<i", raw, base + 0, int(it["id"]))
    struct.pack_into("<III", raw, base + 8, u0, u1, u2)
    norm = {"id": int(it["id"]), "i0": i0_norm, "u0": u0, "u1": u1, "u2": u2}
    return norm


def _pack_attrs(items):
    if items is None:
        return None, None
    n = len(items)
    raw = bytearray(n * 72)
    norms = []
    for idx, it in enumerate(items):
        norms.append(_norm_item_and_pack_into(raw, idx * 72, it))
    arr = (C.c_ubyte * max(1, len(raw)))()
    if raw:
        C.memmove(arr, bytes(raw), len(raw))
    return arr, C.cast(arr, C.c_void_p), norms


class TestP13bCppAbiDiff(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ptx, cls.nv, cls.dll_dir = _load_libraries()

    def test_01_abi_layouts_and_symbols(self):
        self.assertEqual(C.sizeof(ModuleInfoV1), 32)
        self.assertEqual(ModuleInfoV1.module_seq.offset, 0)
        self.assertEqual(ModuleInfoV1.struct_size.offset, 8)
        self.assertEqual(ModuleInfoV1.lazy_ptx.offset, 28)
        attr_cls = oracle_module_attr_struct()
        self.assertEqual(C.sizeof(attr_cls), 72)
        self.assertEqual(attr_cls.val.offset, 8)
        self.assertEqual(len(oracle.SUPPORTED_TARGET_SM), 8)

    def test_02_resolve_snapshot_truth_table_and_ranges(self):
        vals = [30, 50, 52, 60, 72, 86, 120]
        env_vals = [10, 50, 61, 86, 999, -7]
        tls_vals = [30, 61, 87, 120]
        cc_vals = [61, 75, 86, 87]
        checked = 0
        for he, htls, henv in itertools.product((0, 1), (0, 1), (0, 1)):
            for ex in vals:
                for ev in env_vals:
                    for tv in tls_vals:
                        for cc in cc_vals:
                            exp_ok = True
                            try:
                                exp = oracle.resolve_target_from_snapshot(ex, he, ev, henv, tv, htls, cc)
                            except ValueError:
                                exp_ok = False
                                exp = None
                            out_s = C.c_int32(777)
                            out_src = C.c_int32(888)
                            rc = self.nv.a770_target_resolve_sm_pure(
                                ex, he, ev, henv, tv, htls, cc, C.byref(out_s), C.byref(out_src)
                            )
                            self.assertEqual(rc == 0, exp_ok, (ex, he, ev, henv, tv, htls, cc, rc))
                            if exp_ok:
                                self.assertEqual((out_s.value, out_src.value), exp)
                            else:
                                self.assertEqual((out_s.value, out_src.value), (777, 888))
                            checked += 1
        self.assertGreater(checked, 5000)

    def test_03_resolve_invalid_flags_null_and_inactive_slots(self):
        for bad_flag in (-2, -1, 2, 5):
            for pos in range(3):
                flags = [0, 0, 0]
                flags[pos] = bad_flag
                out_s, out_src = C.c_int32(1), C.c_int32(2)
                rc = self.nv.a770_target_resolve_sm_pure(86, flags[0], 86, flags[1], 86, flags[2], 86, C.byref(out_s), C.byref(out_src))
                self.assertEqual(rc, 1)
                self.assertEqual((out_s.value, out_src.value), (1, 2))
        for bad_cc in (0, -1, -86):
            out_s, out_src = C.c_int32(5), C.c_int32(6)
            self.assertEqual(self.nv.a770_target_resolve_sm_pure(86, 0, 0, 0, 86, 0, bad_cc, C.byref(out_s), C.byref(out_src)), 1)
            self.assertEqual((out_s.value, out_src.value), (5, 6))
        self.assertEqual(self.nv.a770_target_resolve_sm_pure(86, 1, 86, 1, 86, 1, 86, None, C.byref(C.c_int32())), 1)
        self.assertEqual(self.nv.a770_target_resolve_sm_pure(86, 1, 86, 1, 86, 1, 86, C.byref(C.c_int32()), None), 1)

        # Inactive explicit/TLS slots are ignored even with out-of-range numbers.
        out_s, out_src = C.c_int32(), C.c_int32()
        self.assertEqual(self.nv.a770_target_resolve_sm_pure(999, 0, 77, 1, 5, 0, 86, C.byref(out_s), C.byref(out_src)), 0)
        self.assertEqual((out_s.value, out_src.value), (77, 2))
        self.assertEqual(oracle.resolve_target_from_snapshot(999, 0, 77, 1, 5, 0, 86), (77, 2))

    def test_04_tls_single_thread_lifo_and_errors(self):
        nv = self.nv
        tok = C.c_uint64(0)
        self.assertEqual(nv.a770_target_tls_current(None, None), 1)
        d = C.c_uint32(99)
        self.assertEqual(nv.a770_target_tls_current(None, C.byref(d)), 0)
        self.assertEqual(d.value, 0)

        self.assertEqual(nv.a770_target_tls_pop(123456789), 1)
        for bad_sm in (0, 29, 121, 1000, -1):
            sentinel = C.c_uint64(424242)
            self.assertEqual(nv.a770_target_tls_push(bad_sm, C.byref(sentinel)), 1)
            self.assertEqual(sentinel.value, 424242)
        self.assertEqual(nv.a770_target_tls_push(86, None), 1)

        toks = []
        for sm in (61, 80, 86, 75, 90):
            t = C.c_uint64(0)
            self.assertEqual(nv.a770_target_tls_push(sm, C.byref(t)), 0)
            self.assertGreater(t.value, 0)
            toks.append(t.value)

        out_s, out_d = C.c_int32(), C.c_uint32()
        self.assertEqual(nv.a770_target_tls_current(C.byref(out_s), C.byref(out_d)), 0)
        self.assertEqual((out_s.value, out_d.value), (90, 5))

        # Out-of-order pop of non-top token must fail without changing stack.
        self.assertEqual(nv.a770_target_tls_pop(toks[0]), 1)
        self.assertEqual(nv.a770_target_tls_pop(0), 1)
        self.assertEqual(nv.a770_target_tls_current(C.byref(out_s), C.byref(out_d)), 0)
        self.assertEqual((out_s.value, out_d.value), (90, 5))

        for i in range(len(toks) - 1, -1, -1):
            self.assertEqual(nv.a770_target_tls_pop(toks[i]), 0)
            # Double pop of just-popped token must fail.
            self.assertEqual(nv.a770_target_tls_pop(toks[i]), 1)
        self.assertEqual(nv.a770_target_tls_current(C.byref(out_s), C.byref(out_d)), 0)
        self.assertEqual((out_s.value, out_d.value), (0, 0))

    def test_05_tls_capacity_64_bound(self):
        nv = self.nv
        toks = []
        for i in range(64):
            t = C.c_uint64()
            self.assertEqual(nv.a770_target_tls_push(30 + (i % 90), C.byref(t)), 0)
            toks.append(t.value)
        extra = C.c_uint64(555)
        self.assertEqual(nv.a770_target_tls_push(86, C.byref(extra)), 1)
        self.assertEqual(extra.value, 555)
        d = C.c_uint32()
        nv.a770_target_tls_current(None, C.byref(d))
        self.assertEqual(d.value, 64)
        for t in reversed(toks):
            self.assertEqual(nv.a770_target_tls_pop(t), 0)
        self.assertEqual(nv.a770_target_tls_pop(toks[0]), 1)
        nv.a770_target_tls_current(None, C.byref(d))
        self.assertEqual(d.value, 0)

    def test_06_tls_multithread_real_os_threads_isolation(self):
        nv = self.nv
        n_threads = 8
        barrier = threading.Barrier(n_threads)
        errors = []
        base_sms = [61, 70, 75, 80, 86, 87, 90, 64]

        def worker(idx):
            try:
                tls_tokens = []
                tls_sms = []
                rng = random.Random(9000 + idx)
                for step in range(40):
                    op = rng.choice(("push", "pop", "push", "pop", "check", "foreign_pop"))
                    if op == "push" and len(tls_sms) < 6:
                        sm = base_sms[idx] + (step % 5)
                        t = C.c_uint64()
                        rc = nv.a770_target_tls_push(sm, C.byref(t))
                        if rc != 0:
                            raise AssertionError(f"push failed rc={rc}")
                        tls_tokens.append(t.value)
                        tls_sms.append(sm)
                    elif op == "pop" and tls_tokens:
                        rc = nv.a770_target_tls_pop(tls_tokens[-1])
                        if rc != 0:
                            raise AssertionError(f"own pop failed rc={rc}")
                        tls_tokens.pop()
                        tls_sms.pop()
                    elif op == "foreign_pop" and tls_tokens:
                        fake = C.c_uint64(tls_tokens[-1] + 1000003)
                        rc = nv.a770_target_tls_pop(fake.value)
                        if rc != 1:
                            raise AssertionError("foreign/wrong token unexpectedly popped")
                    sm_o, d_o = C.c_int32(), C.c_uint32()
                    nv.a770_target_tls_current(C.byref(sm_o), C.byref(d_o))
                    if d_o.value != len(tls_sms) or sm_o.value != (tls_sms[-1] if tls_sms else 0):
                        raise AssertionError(f"thread {idx} stack leaked/corrupted: {sm_o.value},{d_o.value} vs {tls_sms}")
                barrier.wait(timeout=30)
                # Clean up own stack.
                for t in reversed(tls_tokens):
                    if nv.a770_target_tls_pop(t) != 0:
                        raise AssertionError("cleanup pop failed")
                nv.a770_target_tls_current(None, C.byref(d_o))
                if d_o.value != 0:
                    raise AssertionError("final depth nonzero")
            except Exception as exc:
                errors.append(f"thread {idx}: {exc}")
                try:
                    barrier.wait(timeout=10)
                except Exception:
                    pass

        ths = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(timeout=60)
        self.assertEqual(errors, [], errors)
        self.assertTrue(all(not t.is_alive() for t in ths))

    def _select_one_c(self, entries, target_sm):
        n = len(entries)
        archs = (C.c_int32 * max(1, n))()
        vers = (C.c_int32 * max(1, n))()
        for i, e in enumerate(entries):
            archs[i] = e["arch"]
            vers[i] = e["ptx_ver"]
        idx = C.c_int64(-777)
        mk = C.c_int32(-888)
        rc = self.ptx.a770_test_select_ptx_entry_v1(
            archs if n else None, vers if n else None, n, target_sm, C.byref(idx), C.byref(mk)
        )
        return rc, idx.value, mk.value

    def test_07_select_ptx_entry_exhaustive_and_random_vs_oracle(self):
        pool = [
            {"arch": 0, "ptx_ver": 80, "id": "z0"},
            {"arch": 0, "ptx_ver": 85, "id": "z1"},
            {"arch": 80, "ptx_ver": 80, "id": "a"},
            {"arch": 80, "ptx_ver": 85, "id": "b"},
            {"arch": 86, "ptx_ver": 84, "id": "c"},
            {"arch": 90, "ptx_ver": 85, "id": "d"},
        ]
        checked = 0
        for r in (1, 2, 3):
            for perm in itertools.permutations(pool, r):
                for tsm in (61, 80, 86, 95):
                    entries = [dict(e) for e in perm]
                    exp = oracle.select_ptx_entry(entries, tsm)
                    rc, idx, mk = self._select_one_c(entries, tsm)
                    self.assertEqual(rc, 0)
                    self.assertEqual(mk, oracle.MATCH_KIND_CODES[exp["match_kind"]])
                    self.assertEqual(idx >= 0 and idx < len(entries), True)
                    self.assertEqual(entries[idx], exp["entry"])
                    checked += 1

        rng = random.Random(31337)
        for _ in range(6000):
            n = rng.randint(0, 24)
            entries = [{"arch": rng.choice([0, 30, 50, 60, 61, 70, 75, 80, 86, 90, 100]), "ptx_ver": rng.randint(0, 95), "id": i} for i in range(n)]
            tsm = rng.choice([30, 50, 61, 75, 86, 90, 120, 125, 130])
            exp = oracle.select_ptx_entry(entries, tsm)
            rc, idx, mk = self._select_one_c(entries, tsm)
            self.assertEqual(rc, 0)
            if exp is None:
                self.assertEqual((idx, mk), (-1, 0))
            else:
                self.assertEqual(mk, oracle.MATCH_KIND_CODES[exp["match_kind"]], (entries, tsm, exp, idx, mk))
                self.assertEqual(entries[idx], exp["entry"])
            checked += 1
        self.assertGreater(checked, 5000)

    def test_08_select_invalid_args(self):
        a = (C.c_int32 * 2)(80, 86)
        v = (C.c_int32 * 2)(80, 85)
        for bad_t in (0, 10, 29):
            idx, mk = C.c_int64(123), C.c_int32(456)
            rc = self.ptx.a770_test_select_ptx_entry_v1(a, v, 2, bad_t, C.byref(idx), C.byref(mk))
            self.assertNotEqual(rc, 0)
            self.assertEqual((idx.value, mk.value), (123, 456))
        idx, mk = C.c_int64(1), C.c_int32(2)
        self.assertNotEqual(self.ptx.a770_test_select_ptx_entry_v1(None, v, 2, 86, C.byref(idx), C.byref(mk)), 0)
        self.assertNotEqual(self.ptx.a770_test_select_ptx_entry_v1(a, v, 2, 86, None, C.byref(mk)), 0)
        bad_a = (C.c_int32 * 1)(-1)
        self.assertNotEqual(self.ptx.a770_test_select_ptx_entry_v1(bad_a, v, 1, 86, C.byref(idx), C.byref(mk)), 0)
        self.assertNotEqual(self.ptx.a770_test_select_ptx_entry_v1(a, v, 1000001, 86, C.byref(idx), C.byref(mk)), 0)
        self.assertEqual((idx.value, mk.value), (1, 2))

    def _parse_c(self, data):
        buf = C.create_string_buffer(bytes(data), max(1, len(data)))
        out_v, out_a = C.c_int32(-1), C.c_int32(-2)
        rc = self.ptx.a770_ptx_parse_metadata(C.cast(buf, C.c_void_p), len(data), C.byref(out_v), C.byref(out_a))
        self.assertEqual(rc, 0)
        return out_v.value, out_a.value

    def test_09_parse_metadata_curated_vs_oracle(self):
        cases = [
            b".version 8.5\n.target sm_86,debug\n",
            b".version 8.0\r\n.target sm_80\r\n",
            b"\xef\xbb\xbf.version 8.5\n.target sm_90a\n",
            b"// .version 7.5 .target sm_75\n.version 8.4\n.target sm_86\n",
            b"/* .version 7.0\n.target sm_70 */\n.version 8.1\n.target sm_61\n",
            b"/* unclosed block .version 7.0 .target sm_70",
            b"char* s = \".version 9.0 .target sm_90\"; .version 8.3 .target sm_80",
            b"char* s = \"unclosed quote \n .version 9.0\n .target sm_90",
            b".version\n8.5\n.target sm_86\n",
            b".version\t8.5\n.target\tsm_86\n",
            b".version 8\n.target sm_80\n",
            b".version 10.02\n.target sm_100f\n",
            b".version 8.5.1\n.target sm_86\n",
            b".version 8.x\n.target sm_86\n",
            b".target compute_80,sm_86\n.version 8.0\n",
            b".target\n sm_86\n.version 8.0\n",
            b".target" + b" " * 70 + b"sm_86\n.version 8.0\n",
            b".target" + b" " * 50 + b"sm_86\n.version 8.0\n",
            b"foo.version 8.5\nbar.target sm_90\n.version 8.2\n.target sm_75\n",
            b".version 99999999999999999999.0\n.target 0\n",
            b".version 8.99999999999999999999\n",
            b".version 8.5\x00.target sm_90\n",
            b"",
            b"plain text without directives",
            b"prefix .version 8.5\n.target, sm_86\n",
            b".target; sm_86\n.version 8.4;\n",
        ]
        for raw in cases:
            exp = oracle.parse_ptx_meta_fields(raw.decode("utf-8"))
            got = self._parse_c(raw)
            self.assertEqual(got, exp, f"mismatch for {raw!r}: got={got} exp={exp}")

    def test_10_parse_metadata_fuzz_vs_oracle(self):
        rng = random.Random(90210)
        frags = [
            ".version 8.5\n", ".version 8\n", ".version 10.02\n", ".version\n8.5\n", ".version\t8.4;",
            ".target sm_86,debug\n", ".target sm_90a\n", ".target sm_80\n", ".target\nsm_75\n",
            ".target compute_80,sm_86\n", "// .version 1.0 .target sm_10\n", "/* .version 2.0 */",
            "/* multi\nline */\n", '"quoted .version 9.9"', '"esc \\"x"\n', '"unterminated\n',
            "\ufeff", "\x00", "foo", " ", "\r\n", ";", ",", "sm_", "999999999999999999999",
        ]
        for _ in range(3000):
            n = rng.randint(1, 14)
            s = "".join(rng.choice(frags) for _ in range(n))
            exp = oracle.parse_ptx_meta_fields(s)
            got = self._parse_c(s.encode("utf-8"))
            self.assertEqual(got, exp, f"fuzz mismatch s={s!r} got={got} exp={exp}")

        # Null pointer contracts
        buf = C.create_string_buffer(b".version 8.5", 12)
        v, a = C.c_int32(11), C.c_int32(22)
        self.assertEqual(self.ptx.a770_ptx_parse_metadata(None, 10, C.byref(v), C.byref(a)), 1)
        self.assertEqual(self.ptx.a770_ptx_parse_metadata(C.cast(buf, C.c_void_p), 11, None, C.byref(a)), 1)
        self.assertEqual((v.value, a.value), (11, 22))
        self.assertEqual(self.ptx.a770_ptx_parse_metadata(C.cast(buf, C.c_void_p), 0, C.byref(v), C.byref(a)), 0)
        self.assertEqual((v.value, a.value), (0, 0))

    def test_11_validate_slm_random_and_boundary(self):
        vals = [0, 1, 4096, 49152, 65535, 65536, 65537, 69632, (1 << 31), (1 << 32) - 1]
        for s in vals:
            for d in vals:
                for m in vals:
                    for h in vals:
                        exp = oracle.validate_slm_spec(s, d, m, h)
                        got = self.nv.a770_target_validate_launch_slm_pure(s, d, m, h)
                        self.assertEqual(got, exp, (s, d, m, h, got, exp))
        rng = random.Random(2027)
        for _ in range(20000):
            q = [rng.randint(0, (1 << 32) - 1) for _ in range(4)]
            self.assertEqual(self.nv.a770_target_validate_launch_slm_pure(*q), oracle.validate_slm_spec(*q))

    def test_12_validate_launch_attrs_differential_and_hint_atomicity(self):
        rng = random.Random(7777)
        id_pool = [-1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 99]
        i0_pool = [-2, -1, 0, 1, 50, 100, 101]
        xyz_pool = [(0, 1, 1), (1, 1, 1), (2, 1, 1), (1, 0, 1), (4, 2, 2), (0, 0, 0)]

        def one_case(items, num):
            if items is None:
                rc = self.nv.a770_target_validate_launch_attrs_pure(None, num)
                exp = oracle.validate_launch_attrs_spec(None, num, None)
                self.assertEqual(rc, exp, (None, num, rc, exp))
                return
            buf_items = list(items)
            while len(buf_items) < num:
                buf_items.append({"id": 0})
            arr, ptr, norms = _pack_attrs(buf_items)
            rc = self.nv.a770_target_validate_launch_attrs_pure(ptr, num)
            exp = oracle.validate_launch_attrs_spec(norms[:num], num, None)
            self.assertEqual(rc, exp, (items, num, rc, exp))

        # Boundary structures and hint atomicity on Python oracle side.
        for items, num in [
            (None, 0), ([], 0), (None, 1), (None, 33), ([], 1),
            ([{"id": 1}, {"id": 99}], 2),
            ([{"id": 1}, {"id": 14, "i0": 101}], 2),
            ([{"id": 1}, {"id": 2}], 2),
            ([{"id": 1}, {"id": 4, "u0": 2, "u1": 1, "u2": 1}], 2),
            ([{"id": 14, "i0": -1}, {"id": 8, "i0": -5}, {"id": 4, "u0": 1, "u1": 1, "u2": 1}], 3),
        ]:
            one_case(items, num)
            if items is not None and num <= len(items):
                h = [77]
                oracle.validate_launch_attrs_spec(items[:num], num, h)
            elif items is not None and num > len(items) and num <= 32:
                with self.assertRaises(ValueError):
                    oracle.validate_launch_attrs_spec(items, num, None)

        for _ in range(8000):
            n = rng.randint(0, 34)
            items = []
            for _i in range(n):
                it = {"id": rng.choice(id_pool)}
                if rng.random() < 0.5:
                    it["i0"] = rng.choice(i0_pool)
                else:
                    xyz = rng.choice(xyz_pool)
                    it["u0"], it["u1"], it["u2"] = xyz
                items.append(it)
            num = rng.choice([n, max(0, n - 1), n + 1]) if rng.random() < 0.3 else n
            one_case(items, num)

        # Explicit hint_out oracle atomicity invariants (documented contract for C++ inline third arg).
        h = [999]
        rc = oracle.validate_launch_attrs_spec([{"id": 1}, {"id": 2}], 2, h)
        self.assertEqual(rc, 801)
        self.assertEqual(h, [999])
        rc = oracle.validate_launch_attrs_spec([{"id": 1}, {"id": 14, "i0": 500}], 2, h)
        self.assertEqual(rc, 1)
        self.assertEqual(h, [999])
        rc = oracle.validate_launch_attrs_spec([{"id": 1}, {"id": 8}, {"id": 14, "i0": 30}], 3, h)
        self.assertEqual(rc, 0)
        self.assertEqual(h, [3])
        rc = oracle.validate_launch_attrs_spec(None, 0, h)
        self.assertEqual(rc, 0)
        self.assertEqual(h, [0])

        # Direct C buffer probes: num_attrs=0 ignores invalid pointer; null ptr with count>0 rejected; tail ignored.
        self.assertEqual(self.nv.a770_target_validate_launch_attrs_pure(None, 0), 0)
        self.assertEqual(self.nv.a770_target_validate_launch_attrs_pure(None, 1), 1)
        two_rows = [{"id": 2}, {"id": 0}]
        arr, ptr, _n1 = _pack_attrs(two_rows)
        self.assertEqual(self.nv.a770_target_validate_launch_attrs_pure(ptr, 2), 801)
        self.assertEqual(self.nv.a770_target_validate_launch_attrs_pure(ptr, 1), 801)
        second_bad_ignored = [{"id": 1}, {"id": 99}]
        arr2, ptr2, _n2 = _pack_attrs(second_bad_ignored)
        self.assertEqual(self.nv.a770_target_validate_launch_attrs_pure(ptr2, 2), 1)
        self.assertEqual(self.nv.a770_target_validate_launch_attrs_pure(ptr2, 1), 0)

    def test_13_old_and_new_extract_delegate_identical_on_raw_ptx(self):
        ptx = (ROOT / "src/ptx/fatbin_parser.cpp").read_text(encoding="utf-8")
        cnt_select_decl = ptx.count("select_best_ptx_entry(const std::vector<FatbinPtxEntry>& entries)")
        self.assertGreaterEqual(cnt_select_decl, 1)
        src_raw = b".version 8.5\n.target sm_86\n.address_size 64\n.visible .entry k_test() { ret; }\n"
        buf = C.create_string_buffer(src_raw, len(src_raw) + 1)

        p1, n1 = C.c_void_p(), C.c_size_t()
        s1 = C.c_int(0)
        ebuf1 = C.create_string_buffer(512)
        rc1 = self.ptx.a770_fatbin_extract_ptx(buf, len(src_raw), C.byref(p1), C.byref(n1), C.byref(s1), ebuf1, 512)
        self.assertEqual(rc1, 0, ebuf1.value)
        self.assertTrue(p1.value)

        p2, n2 = C.c_void_p(), C.c_size_t()
        s2 = C.c_int(0)
        ebuf2 = C.create_string_buffer(512)
        rc2 = self.ptx.a770_fatbin_extract_ptx_for_target(buf, len(src_raw), 0, C.byref(p2), C.byref(n2), C.byref(s2), ebuf2, 512)
        self.assertEqual(rc2, 0, ebuf2.value)
        self.assertTrue(p2.value)
        try:
            self.assertEqual(n1.value, n2.value)
            self.assertEqual(C.string_at(p1, n1.value), C.string_at(p2, n2.value))
            self.assertEqual(s1.value, s2.value)

            # Explicit target on raw single-entry PTX text selects same sole entry.
            p3, n3 = C.c_void_p(), C.c_size_t()
            rc3 = self.ptx.a770_fatbin_extract_ptx_for_target(buf, len(src_raw), 80, C.byref(p3), C.byref(n3), C.byref(s1), ebuf2, 512)
            self.assertEqual(rc3, 0)
            try:
                self.assertEqual(C.string_at(p3, n3.value), src_raw)
            finally:
                self.ptx.a770_ptx_free_buffer(p3)
        finally:
            self.ptx.a770_ptx_free_buffer(p1)
            self.ptx.a770_ptx_free_buffer(p2)

    def test_14_query_and_loader_invalid_guards_pure_cpu(self):
        nv = self.nv
        out = ModuleInfoV1()
        C.memset(C.byref(out), 0x5A, C.sizeof(out))
        before = bytes(out)
        self.assertEqual(nv.a770_target_get_module_info_v1(None, C.byref(out), 31), 1)
        self.assertEqual(bytes(out), before)
        self.assertEqual(nv.a770_target_get_module_info_v1(None, None, 32), 1)
        self.assertEqual(nv.a770_target_get_module_info_v1(None, C.byref(out), 32), 400)
        self.assertEqual(nv.a770_target_get_module_info_v1(C.c_void_p(0x12345678), C.byref(out), 32), 400)
        self.assertEqual(bytes(out), before)

        arr = (C.c_uint64 * 10)(*([77] * 10))
        self.assertEqual(nv.a770_target_get_stats_v1(None, 8), 1)
        self.assertEqual(nv.a770_target_get_stats_v1(arr, 7), 1)
        self.assertEqual(list(arr), [77] * 10)
        self.assertEqual(nv.a770_target_get_stats_v1(arr, 8), 0)
        self.assertEqual(arr[8], 77)
        self.assertEqual(arr[9], 77)
        for v in arr[:8]:
            self.assertGreaterEqual(v, 0)

        dummy = C.create_string_buffer(b"x", 2)
        for m, im, sz, tsm in [
            (None, dummy, 1, 86), (C.byref(C.c_void_p()), None, 1, 86),
            (C.byref(C.c_void_p()), dummy, 0, 86),
            (C.byref(C.c_void_p()), dummy, 1, 29), (C.byref(C.c_void_p()), dummy, 1, 121),
        ]:
            rc = nv.a770_nvcuda_module_load_data_for_target(m, im, sz, tsm)
            self.assertEqual(rc, 1, (rc, sz, tsm))

    def test_15_source_structure_guards(self):
        oc = (ROOT / "src/ptx/ocloc_compiler.cpp").read_text(encoding="utf-8")
        self.assertEqual(oc.count(": a770::get_effective_ptx_target_sm();"), 2)
        self.assertEqual(oc.count("eff_target_sm, dev, ext, salt_str"), 3)
        self.assertTrue("select_best_ptx_entry(entries, eff_target_sm)" in oc)
        self.assertTrue("a770_ptx_compile_image_for_target(image, image_size, device_name, is_opencl_source,\n                                             extra_options, 0" in oc)
        self.assertTrue("extra_options, 0, out_mod, err_buf, err_buf_size, flags);" in oc)

        nc = (ROOT / "src/nvcuda/nvcuda.cpp").read_text(encoding="utf-8")
        self.assertTrue("mod->selected_target_sm, out_m, ebuf, ecap" in nc)
        self.assertTrue("thread_local TargetSmTls g_target_tls{};" in nc)
        i_get = nc.find("CUresult cuFuncGetAttribute(int* pi, int attrib, CUfunction hfunc) {")
        self.assertGreater(i_get, 0)
        seg_get = nc[i_get:i_get + 1200]
        cond_end = seg_get.index("switch (attrib)")
        cond_txt = seg_get[:cond_end]
        self.assertTrue("attrib == CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES || attrib == CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES" in cond_txt)
        self.assertTrue("PTX_VERSION" not in cond_txt)
        self.assertTrue("NUM_REGS" not in cond_txt)

        l0 = (ROOT / "src/common/l0_runtime.cpp").read_text(encoding="utf-8")
        self.assertTrue("cached_local_mem_bytes" in l0)
        self.assertTrue("k->cached_local_mem_bytes = kprops.localMemSize;" in l0)

        ct = (ROOT / "src/cudart/cudart.cpp").read_text(encoding="utf-8")
        self.assertTrue("sharedMem > 0xFFFFFFFFull" in ct)
        self.assertTrue("a770_inline_validate_launch_attrs(config->attrs, config->numAttrs, nullptr)" in ct)


def oracle_module_attr_struct():
    class Attr(C.Structure):
        _fields_ = [("id", C.c_int32), ("pad", C.c_int32), ("val", C.c_uint64 * 8)]
    return Attr


if __name__ == "__main__":
    unittest.main()
