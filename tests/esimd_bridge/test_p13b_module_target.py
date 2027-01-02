"""On-device A770 driver tests for P1.3b module target_sm, function attrs and launch-Ex guard.

Pure ctypes driver tests on real Arc A770. Zero SKIP (hard failures if GPU/driver missing).
Run under gpu_lock.py. Uses CUDA_A770_BIN_DIR when provided (defaults to INTEG/testbed Release).
"""
import ctypes as C
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import ptx_entry_target_sm_model as oracle  # noqa: E402

CUDA_SUCCESS = 0
CUDA_ERROR_INVALID_VALUE = 1
CUDA_ERROR_NOT_SUPPORTED = 801


class ModuleInfoV1(C.Structure):
    _fields_ = [
        ("module_seq", C.c_uint64), ("struct_size", C.c_uint32),
        ("selected_target_sm", C.c_uint32), ("target_sm_source", C.c_uint32),
        ("selected_ptx_version", C.c_uint32), ("selected_ptx_arch", C.c_uint32),
        ("lazy_ptx", C.c_uint32),
    ]


class LaunchConfig(C.Structure):
    _fields_ = [
        ("gridDimX", C.c_uint32), ("gridDimY", C.c_uint32), ("gridDimZ", C.c_uint32),
        ("blockDimX", C.c_uint32), ("blockDimY", C.c_uint32), ("blockDimZ", C.c_uint32),
        ("sharedMemBytes", C.c_uint32), ("hStream", C.c_void_p),
        ("attrs", C.c_void_p), ("numAttrs", C.c_uint32),
    ]


def make_ptx(n_kernels=1, val_base=4000, version="8.5", target="sm_86"):
    lines = [f".version {version}", f".target {target}", ".address_size 64", ""]
    for k in range(n_kernels):
        lines += [
            f".visible .entry k_{k}(.param .u64 p_out)",
            "{",
            "  .reg .u64 %rd1;",
            "  .reg .u32 %r1;",
            "  ld.param.u64 %rd1, [p_out];",
            f"  mov.u32 %r1, {val_base + k};",
            "  st.global.u32 [%rd1], %r1;",
            "  ret;",
            "}",
            "",
        ]
    return "\n".join(lines).encode("ascii")


def make_attr_records(items):
    import struct
    raw = bytearray(max(1, len(items)) * 72)
    for i, it in enumerate(items):
        base = i * 72
        i0 = int(it.get("i0", 0))
        u0 = int(it["u0"]) if "u0" in it else (i0 & 0xFFFFFFFF)
        u1 = int(it.get("u1", 0))
        u2 = int(it.get("u2", 0))
        struct.pack_into("<i", raw, base + 0, int(it["id"]))
        struct.pack_into("<III", raw, base + 8, u0 & 0xFFFFFFFF, u1 & 0xFFFFFFFF, u2 & 0xFFFFFFFF)
    arr = (C.c_ubyte * len(raw))()
    C.memmove(arr, bytes(raw), len(raw))
    return arr


def add_dll_dirs(d):
    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
    for p in (
        str(d),
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin",
    ):
        if os.path.isdir(p):
            os.add_dll_directory(p)


def resolve_bin_dir():
    env_dir = os.environ.get("CUDA_A770_BIN_DIR")
    cands = [Path(env_dir)] if env_dir else []
    cands += [
        ROOT / "build" / "bin" / "Release",
        Path(r"G:\cuda-a770-testbed\build\bin\Release"),
        Path(os.environ.get("LOCALAPPDATA", r"C:\Users\swh\AppData\Local")) / "cuda-a770" / "bin",
    ]
    for d in cands:
        if d and (d / "nvcuda.dll").is_file():
            add_dll_dirs(d.resolve())
            nv = C.CDLL(str(d / "nvcuda.dll"))
            try:
                getattr(nv, "a770_target_tls_push")
                return d.resolve()
            except AttributeError:
                continue
    raise AssertionError(f"No P1.3b nvcuda.dll found among {[str(x) for x in cands]}")


def bind_nv(bin_dir):
    for d in (
        str(bin_dir),
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin",
    ):
        if os.path.isdir(d):
            os.add_dll_directory(d)
    nv = C.CDLL(str(bin_dir / "nvcuda.dll"))

    def b(name, restype, *argtypes):
        f = getattr(nv, name)
        f.restype = restype
        f.argtypes = list(argtypes)
        return f

    I, U, P, Z, H, V = C.c_int, C.c_uint, C.c_void_p, C.c_size_t, C.c_void_p, C.c_void_p
    api = {
        "cuInit": b("cuInit", I, U),
        "cuDeviceGet": b("cuDeviceGet", I, C.POINTER(C.c_int), C.c_int),
        "cuDevicePrimaryCtxRetain": b("cuDevicePrimaryCtxRetain", I, C.POINTER(H), C.c_int),
        "cuDevicePrimaryCtxRelease_v2": b("cuDevicePrimaryCtxRelease_v2", I, C.c_int),
        "cuCtxSetCurrent": b("cuCtxSetCurrent", I, H),
        "cuCtxGetCurrent": b("cuCtxGetCurrent", I, C.POINTER(H)),
        "cuCtxSynchronize": b("cuCtxSynchronize", I),
        "cuModuleLoadData": b("cuModuleLoadData", I, C.POINTER(H), H),
        "cuModuleUnload": b("cuModuleUnload", I, H),
        "cuModuleGetFunction": b("cuModuleGetFunction", I, C.POINTER(H), H, C.c_char_p),
        "cuLibraryLoadData": b("cuLibraryLoadData", I, C.POINTER(H), H, H, H, U, H, H, U),
        "cuLibraryGetKernel": b("cuLibraryGetKernel", I, C.POINTER(H), H, C.c_char_p),
        "cuLibraryUnload": b("cuLibraryUnload", I, H),
        "cuKernelGetAttribute": b("cuKernelGetAttribute", I, C.POINTER(C.c_int), C.c_int, H, C.c_int),
        "cuKernelSetAttribute": b("cuKernelSetAttribute", I, C.c_int, C.c_int, H, C.c_int),
        "cuFuncGetAttribute": b("cuFuncGetAttribute", I, C.POINTER(C.c_int), C.c_int, H),
        "cuFuncSetAttribute": b("cuFuncSetAttribute", I, H, C.c_int, C.c_int),
        "cuLaunchKernel": b("cuLaunchKernel", I, H, U, U, U, U, U, U, U, H, P, P),
        "cuLaunchKernelEx": b("cuLaunchKernelEx", I, C.POINTER(LaunchConfig), H, P, P),
        "cuMemAlloc_v2": b("cuMemAlloc_v2", I, C.POINTER(C.c_uint64), Z),
        "cuMemFree_v2": b("cuMemFree_v2", I, C.c_uint64),
        "cuMemcpyHtoD_v2": b("cuMemcpyHtoD_v2", I, C.c_uint64, V, Z),
        "cuMemcpyDtoH_v2": b("cuMemcpyDtoH_v2", I, V, C.c_uint64, Z),
        "cuStreamCreate": b("cuStreamCreate", I, C.POINTER(H), U),
        "cuStreamDestroy_v2": b("cuStreamDestroy_v2", I, H),
        "cuStreamBeginCapture_v2": b("cuStreamBeginCapture_v2", I, H, C.c_int),
        "cuStreamEndCapture": b("cuStreamEndCapture", I, H, C.POINTER(H)),
        "cuStreamIsCapturing": b("cuStreamIsCapturing", I, H, C.POINTER(C.c_int)),
        "cuGraphGetNodes": b("cuGraphGetNodes", I, H, C.POINTER(H), C.POINTER(Z)),
        "cuGraphDestroy": b("cuGraphDestroy", I, H),
        "cuGraphInstantiateWithFlags": b("cuGraphInstantiateWithFlags", I, C.POINTER(H), H, U),
        "cuGraphExecDestroy": b("cuGraphExecDestroy", I, H),
        "cuGraphLaunch": b("cuGraphLaunch", I, H, H),
        "cuStreamSynchronize": b("cuStreamSynchronize", I, H),
        "info": b("a770_target_get_module_info_v1", C.c_int, H, C.POINTER(ModuleInfoV1), C.c_uint32),
        "stats": b("a770_target_get_stats_v1", C.c_int, C.POINTER(C.c_uint64), C.c_uint32),
        "tls_push": b("a770_target_tls_push", C.c_int, C.c_int32, C.POINTER(C.c_uint64)),
        "tls_pop": b("a770_target_tls_pop", C.c_int, C.c_uint64),
        "tls_current": b("a770_target_tls_current", C.c_int, C.POINTER(C.c_int32), C.POINTER(C.c_uint32)),
        "load_target": b("a770_nvcuda_module_load_data_for_target", C.c_int, C.POINTER(H), H, Z, C.c_int32),
    }
    return nv, api


def read_stats(api):
    arr = (C.c_uint64 * 8)()
    rc = api["stats"](arr, 8)
    assert rc == 0, rc
    return list(arr)


def load_ptx_mod(api, ptx_bytes, explicit_sm=0):
    buf = C.create_string_buffer(ptx_bytes, len(ptx_bytes) + 1)
    m = C.c_void_p()
    if explicit_sm:
        rc = api["load_target"](C.byref(m), buf, len(ptx_bytes), explicit_sm)
    else:
        rc = api["cuModuleLoadData"](C.byref(m), buf)
    assert rc == 0 and m.value, f"load failed rc={rc}"
    return m, buf


def module_info(api, m):
    info = ModuleInfoV1()
    rc = api["info"](m, C.byref(info), C.sizeof(info))
    assert rc == 0, rc
    return info


def launch_and_read(api, fn, dptr, grid=1, block=32, smem=0, stream=None):
    arg_val = C.c_uint64(dptr)
    arg_ptrs = (C.c_void_p * 1)(C.cast(C.byref(arg_val), C.c_void_p))
    rc = api["cuLaunchKernel"](fn, grid, 1, 1, block, 1, 1, smem, stream, arg_ptrs, None)
    return rc


def read_u32(api, dptr):
    host = (C.c_uint32 * 4)(0)
    rc = api["cuMemcpyDtoH_v2"](host, dptr, 16)
    assert rc == 0, rc
    return host[0]


def reset_u32(api, dptr, val=0xDEADBEEF):
    host = (C.c_uint32 * 4)(val)
    assert api["cuMemcpyHtoD_v2"](dptr, host, 16) == 0
    assert api["cuCtxSynchronize"]() == 0


class TestP13bModuleTargetDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bin_dir = resolve_bin_dir()
        cls.nv, cls.api = bind_nv(cls.bin_dir)
        api = cls.api
        assert api["cuInit"](0) == 0, "cuInit failed (must run on A770, no SKIP allowed)"
        dev = C.c_int(-1)
        assert api["cuDeviceGet"](C.byref(dev), 0) == 0
        cls.dev = dev.value
        ctx = C.c_void_p()
        assert api["cuDevicePrimaryCtxRetain"](C.byref(ctx), cls.dev) == 0
        cls.ctx = ctx
        assert api["cuCtxSetCurrent"](cls.ctx) == 0
        api["cuCtxSynchronize"]()

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "ctx", None):
            cls.api["cuCtxSynchronize"]()
            cls.api["cuCtxSetCurrent"](None)
            cls.api["cuDevicePrimaryCtxRelease_v2"](cls.dev)

    def setUp(self):
        self.api["cuCtxSetCurrent"](self.ctx)

    def alloc_out(self):
        dptr = C.c_uint64(0)
        assert self.api["cuMemAlloc_v2"](C.byref(dptr), 256) == 0
        self.addCleanup(self.api["cuMemFree_v2"], dptr.value)
        reset_u32(self.api, dptr.value)
        return dptr.value

    def load_and_track(self, ptx_bytes, explicit_sm=0):
        m, buf = load_ptx_mod(self.api, ptx_bytes, explicit_sm)
        self.addCleanup(self.api["cuModuleUnload"], m)
        return m

    def test_01_explicit_target_load_and_module_info(self):
        for tsm in (80, 86, 61):
            m = self.load_and_track(make_ptx(1, 4100, "8.5", "sm_86"), explicit_sm=tsm)
            info = module_info(self.api, m)
            self.assertEqual(info.struct_size, 32)
            self.assertEqual(info.selected_target_sm, tsm)
            self.assertEqual(info.target_sm_source, 1)
            self.assertEqual(info.selected_ptx_version, 85)
            self.assertEqual(info.selected_ptx_arch, 86)
            self.assertEqual(info.lazy_ptx, 0)
            self.assertGreater(info.module_seq, 0)
            dptr = self.alloc_out()
            fn = C.c_void_p()
            assert self.api["cuModuleGetFunction"](C.byref(fn), m, b"k_0") == 0
            self.assertEqual(launch_and_read(self.api, fn, dptr), 0)
            assert self.api["cuCtxSynchronize"]() == 0
            self.assertEqual(read_u32(self.api, dptr), 4100)

        for bad in (0 - 1, 29, 121, 1000):
            m = C.c_void_p(123)
            buf = C.create_string_buffer(b".version 8.5\n")
            self.assertEqual(self.api["load_target"](C.byref(m), buf, 15, bad), CUDA_ERROR_INVALID_VALUE)
            self.assertEqual(m.value, 123)

    def test_02_priority_chain_in_clean_subprocesses(self):
        self_script = str(Path(__file__).resolve())
        cases = [
            # (label, env_overrides, child script mode)
            ("default_legacy", {}, "default_legacy"),
            ("tls_beats_cc_fallback", {}, "tls_fallback"),
            ("env_beats_tls", {"CUDA_A770_PTX_TARGET_SM": "75"}, "env_beats_tls"),
            ("explicit_beats_env", {"CUDA_A770_PTX_TARGET_SM": "75"}, "explicit_beats_env"),
            ("invalid_env_falls_to_tls", {"CUDA_A770_PTX_TARGET_SM": "garbage"}, "invalid_env_tls"),
            ("legacy_cc_env_fallback", {"CUDA_A770_COMPUTE_CAP": "75"}, "legacy_cc_env"),
        ]
        for label, overrides, mode in cases:
            env = dict(os.environ)
            env["CUDA_A770_BIN_DIR"] = str(self.bin_dir)
            env.pop("PYTHONHOME", None)
            env["PYTHONPATH"] = str(ROOT / "python")
            env.pop("CUDA_A770_PTX_TARGET_SM", None)
            env.pop("CUDA_A770_COMPUTE_CAP", None)
            env.update(overrides)
            p = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", self_script, "--child-priority", mode],
                env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120,
            )
            self.assertEqual(p.returncode, 0, f"{label} failed:\n{p.stdout[-800:]}\n{p.stderr[-1200:]}")
            lines = [l for l in p.stdout.splitlines() if l.startswith("P13B_PRIORITY_OK ")]
            self.assertEqual(len(lines), 1, p.stdout)
            got = json.loads(lines[0][len("P13B_PRIORITY_OK "):])
            self.assertTrue(got["ok"], (label, got))
            self.assertEqual(got["mode"], mode)

    def test_03_cross_thread_tls_and_lazy_frozen_target_single_compile(self):
        api = self.api
        # Lazy module (6 entries > 4)
        m = self.load_and_track(make_ptx(6, 5000))
        info0 = module_info(api, m)
        self.assertEqual(info0.lazy_ptx, 1)

        # Load a separate module under TLS 61 on this thread, pop TLS, then cross-thread lazy lookup
        tk = C.c_uint64()
        self.assertEqual(api["tls_push"](61, C.byref(tk)), 0)
        m_tls = self.load_and_track(make_ptx(6, 6000))
        self.assertEqual(api["tls_pop"](tk.value), 0)
        info_tls = module_info(api, m_tls)
        self.assertEqual((info_tls.selected_target_sm, info_tls.target_sm_source), (61, 3))

        dptr = self.alloc_out()
        err = []

        def worker_lookup():
            try:
                self.assertEqual(api["cuCtxSetCurrent"](self.ctx), 0)
                t2 = C.c_uint64()
                self.assertEqual(api["tls_push"](80, C.byref(t2)), 0)
                try:
                    fn = C.c_void_p()
                    self.assertEqual(api["cuModuleGetFunction"](C.byref(fn), m_tls, b"k_3"), 0)
                    # Attribute query 5 must not compile lazy kernel:
                    pv = C.c_int(-1)
                    self.assertEqual(api["cuFuncGetAttribute"](C.byref(pv), 5, fn), 0)
                    self.assertEqual(pv.value, 85)
                    rc = launch_and_read(api, fn, dptr, block=32)
                    if rc != 0:
                        raise AssertionError(f"cross-thread lazy launch failed rc={rc}")
                    self.assertEqual(api["cuCtxSynchronize"](), 0)
                finally:
                    self.assertEqual(api["tls_pop"](t2.value), 0)
            except Exception as exc:
                err.append(str(exc))

        st0 = read_stats(api)
        th = threading.Thread(target=worker_lookup)
        th.start()
        th.join(timeout=60)
        self.assertEqual(err, [])
        st1 = read_stats(api)
        self.assertEqual(read_u32(api, dptr), 6003)
        self.assertEqual(st1[2] - st0[2], 1, f"expected 1 lazy compile call, delta={st1[2]-st0[2]}")
        self.assertEqual(st1[3] - st0[3], 1, f"expected 1 lazy compile success, delta={st1[3]-st0[3]}")

        # 4 threads concurrently query first compile of another lazy kernel in m_tls -> exactly 1 compile
        barrier = threading.Barrier(4)
        ferr = []
        fn_target = C.c_void_p()
        self.assertEqual(api["cuModuleGetFunction"](C.byref(fn_target), m_tls, b"k_5"), 0)

        def comp_thread():
            try:
                self.assertEqual(api["cuCtxSetCurrent"](self.ctx), 0)
                barrier.wait(timeout=30)
                val = C.c_int(0)
                self.assertEqual(api["cuFuncGetAttribute"](C.byref(val), 1, fn_target), 0)
            except Exception as exc:
                ferr.append(str(exc))

        s0 = read_stats(api)
        ths = [threading.Thread(target=comp_thread) for _ in range(4)]
        for t in ths:
            t.start()
        for t in ths:
            t.join(timeout=60)
        s1 = read_stats(api)
        self.assertEqual(ferr, [])
        self.assertEqual(s1[2] - s0[2], 1, f"concurrent compile calls delta={s1[2]-s0[2]}")
        self.assertEqual(s1[3] - s0[3], 1, f"concurrent compile success delta={s1[3]-s0[3]}")
        info_after = module_info(api, m_tls)
        self.assertEqual((info_after.selected_target_sm, info_after.target_sm_source), (61, 3))

    def test_04_func_attributes_honesty_and_zero_lazy_storm(self):
        api = self.api
        m = self.load_and_track(make_ptx(5, 7100, version="8.5"), explicit_sm=61)
        info = module_info(api, m)
        self.assertEqual((info.selected_target_sm, info.selected_ptx_version, info.lazy_ptx), (61, 85, 1))

        # Force compile one lazy function via attr 1, keep second function lazy.
        fn = C.c_void_p()
        self.assertEqual(api["cuModuleGetFunction"](C.byref(fn), m, b"k_0"), 0)
        tmp = C.c_int()
        self.assertEqual(api["cuFuncGetAttribute"](C.byref(tmp), 1, fn), 0)

        fn_lazy = C.c_void_p()
        self.assertEqual(api["cuModuleGetFunction"](C.byref(fn_lazy), m, b"k_1"), 0)
        s0 = read_stats(api)
        for attr, expected in [(2, 0), (4, 32), (5, 85), (6, 86), (7, 0), (9, -1)]:
            val = C.c_int(-777)
            self.assertEqual(api["cuFuncGetAttribute"](C.byref(val), attr, fn_lazy), 0, f"attr {attr}")
            self.assertEqual(val.value, expected, f"attr {attr} value {val.value} != {expected}")
        s1 = read_stats(api)
        self.assertEqual(s1[2] - s0[2], 0, "attribute query must not trigger lazy compile")

        # Unknown get does not write *pi and increments stats[4].
        for bad in (-1, 10, 999):
            val = C.c_int(0x5A5A)
            self.assertEqual(api["cuFuncGetAttribute"](C.byref(val), bad, fn_lazy), 1)
            self.assertEqual(val.value, 0x5A5A)
        s2 = read_stats(api)
        self.assertEqual(s2[4] - s1[4], 3)

        # Set on read-only/unknown returns 1 and increments stats[4]; bad values on 9 return 1 WITHOUT stats[4].
        set_bad_attrs = [0, 1, 3, 5, -1, 10]
        for bad in set_bad_attrs:
            self.assertEqual(api["cuFuncSetAttribute"](fn, bad, 1), 1)
        for bad_val in (-2, 101):
            self.assertEqual(api["cuFuncSetAttribute"](fn, 9, bad_val), 1)
        s3 = read_stats(api)
        self.assertEqual(s3[4] - s2[4], len(set_bad_attrs))
        for good in (-1, 0, 50, 100, -1):
            self.assertEqual(api["cuFuncSetAttribute"](fn, 9, good), 0)
            v = C.c_int(-99)
            self.assertEqual(api["cuFuncGetAttribute"](C.byref(v), 9, fn), 0)
            self.assertEqual(v.value, good)

        # CUkernel / CUlibrary consistency & PTX_VERSION on library path.
        lib = C.c_void_p()
        ptx_b = make_ptx(2, 7300, version="8.4")
        pbuf = C.create_string_buffer(ptx_b, len(ptx_b) + 1)
        self.assertEqual(api["cuLibraryLoadData"](C.byref(lib), pbuf, None, None, 0, None, None, 0), 0)
        try:
            k = C.c_void_p()
            self.assertEqual(api["cuLibraryGetKernel"](C.byref(k), lib, b"k_0"), 0)
            self.assertEqual(api["cuKernelSetAttribute"](8, 4096, k, self.dev), 0)
            kv = C.c_int()
            self.assertEqual(api["cuKernelGetAttribute"](C.byref(kv), 8, k, self.dev), 0)
            self.assertEqual(kv.value, 4096)
            self.assertEqual(api["cuKernelGetAttribute"](C.byref(kv), 5, k, self.dev), 0)
            self.assertEqual(kv.value, 84)
            self.assertEqual(api["cuKernelSetAttribute"](4, 32, k, self.dev), 1)
        finally:
            self.assertEqual(api["cuLibraryUnload"](lib), 0)

    def test_05_launch_kernel_ex_attrs_driver_gpu_and_stats(self):
        api = self.api
        m = self.load_and_track(make_ptx(1, 8200))
        fn = C.c_void_p()
        self.assertEqual(api["cuModuleGetFunction"](C.byref(fn), m, b"k_0"), 0)
        dptr = self.alloc_out()
        arg_val = C.c_uint64(dptr)
        arg_ptrs = (C.c_void_p * 1)(C.cast(C.byref(arg_val), C.c_void_p))

        # numAttrs=0 ignores non-null attrs pointer
        cfg0 = LaunchConfig(1, 1, 1, 32, 1, 1, 0, None, C.c_void_p(0x1234), 0)
        self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg0), fn, arg_ptrs, None), 0)
        self.assertEqual(api["cuCtxSynchronize"](), 0)
        self.assertEqual(read_u32(api, dptr), 8200)

        # Allowed hints: ids {1,8,14} -> 3 hints, plus IGNORE and trivial cluster (not hints).
        hint_items = [
            {"id": 0}, {"id": 1}, {"id": 8, "i0": -5},
            {"id": 4, "u0": 1, "u1": 1, "u2": 1}, {"id": 14, "i0": 42},
        ]
        h = []
        expected_hints = oracle.validate_launch_attrs_spec(hint_items, len(hint_items), h)
        self.assertEqual(expected_hints, 0)
        arr = make_attr_records(hint_items)
        cfg_ok = LaunchConfig(1, 1, 1, 32, 1, 1, 0, None, C.cast(arr, C.c_void_p), len(hint_items))
        reset_u32(api, dptr)
        s0 = read_stats(api)
        self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg_ok), fn, arg_ptrs, None), 0)
        self.assertEqual(api["cuCtxSynchronize"](), 0)
        self.assertEqual(read_u32(api, dptr), 8200)
        s1 = read_stats(api)
        self.assertEqual(s1[7] - s0[7], h[0])

        # Rejected lists: exact codes, no GPU write, stats[6]+1 each, stats[7] unchanged.
        rejects = [
            ([{"id": 2, "i0": 1}], 1, 801),
            ([{"id": 4, "u0": 2, "u1": 1, "u2": 1}], 1, 801),
            ([{"id": 4, "u0": 0, "u1": 1, "u2": 1}], 1, 1),
            ([{"id": 6, "i0": 1}], 1, 801),
            ([{"id": 99}], 1, 1),
            ([{"id": 1}, {"id": 2, "i0": 1}], 2, 801),  # hint first, reject second -> atomic reject
        ]
        sr0 = read_stats(api)
        for items, num, exp_rc in rejects:
            a = make_attr_records(items)
            cfg = LaunchConfig(1, 1, 1, 32, 1, 1, 0, None, C.cast(a, C.c_void_p), num)
            reset_u32(api, dptr)
            self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg), fn, arg_ptrs, None), exp_rc, (items, exp_rc))
            self.assertEqual(api["cuCtxSynchronize"](), 0)
            self.assertEqual(read_u32(api, dptr), 0xDEADBEEF, f"rejected launch wrote GPU memory: {items}")
        # Null attrs with numAttrs=1 and numAttrs=33
        cfg_null = LaunchConfig(1, 1, 1, 32, 1, 1, 0, None, None, 1)
        self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg_null), fn, arg_ptrs, None), 1)
        a_ok = make_attr_records([{"id": 1}] * 33)
        cfg_33 = LaunchConfig(1, 1, 1, 32, 1, 1, 0, None, C.cast(a_ok, C.c_void_p), 33)
        self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg_33), fn, arg_ptrs, None), 1)
        sr1 = read_stats(api)
        self.assertEqual(sr1[6] - sr0[6], len(rejects) + 2)
        self.assertEqual(sr1[7] - sr0[7], 0, "failed attr lists must not add hint_ignored count")

        # Valid hints with failing kernel grid (blockDim=0) -> launch fails with 1, hints still counted.
        a_h = make_attr_records([{"id": 1}, {"id": 8, "i0": 3}])
        cfg_b0 = LaunchConfig(1, 1, 1, 0, 1, 1, 0, None, C.cast(a_h, C.c_void_p), 2)
        sp0 = read_stats(api)
        self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg_b0), fn, arg_ptrs, None), 1)
        sp1 = read_stats(api)
        self.assertEqual(sp1[7] - sp0[7], 2)

    def test_06_launch_ex_capture_rejection_no_nodes_and_valid_replay(self):
        api = self.api
        m = self.load_and_track(make_ptx(1, 9100))
        fn = C.c_void_p()
        self.assertEqual(api["cuModuleGetFunction"](C.byref(fn), m, b"k_0"), 0)
        dptr = self.alloc_out()
        arg_val = C.c_uint64(dptr)
        arg_ptrs = (C.c_void_p * 1)(C.cast(C.byref(arg_val), C.c_void_p))

        s = C.c_void_p()
        self.assertEqual(api["cuStreamCreate"](C.byref(s), 1), 0)
        try:
            # Rejected attr during capture does not append nodes and does not break capture.
            self.assertEqual(api["cuStreamBeginCapture_v2"](s, 0), 0)
            bad_a = make_attr_records([{"id": 2, "i0": 1}])
            cfg_bad = LaunchConfig(1, 1, 1, 32, 1, 1, 0, s, C.cast(bad_a, C.c_void_p), 1)
            self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg_bad), fn, arg_ptrs, None), 801)
            cap = C.c_int(0)
            self.assertEqual(api["cuStreamIsCapturing"](s, C.byref(cap)), 0)
            self.assertEqual(cap.value, 1)
            g = C.c_void_p()
            self.assertEqual(api["cuStreamEndCapture"](s, C.byref(g)), 0)
            try:
                cnt = C.c_size_t(99)
                self.assertEqual(api["cuGraphGetNodes"](g, None, C.byref(cnt)), 0)
                self.assertEqual(cnt.value, 0)
            finally:
                self.assertEqual(api["cuGraphDestroy"](g), 0)

            # Valid launch with hints captured and replayed on GPU.
            self.assertEqual(api["cuStreamBeginCapture_v2"](s, 0), 0)
            ok_a = make_attr_records([{"id": 1}, {"id": 14, "i0": 10}])
            cfg_ok = LaunchConfig(1, 1, 1, 32, 1, 1, 0, s, C.cast(ok_a, C.c_void_p), 2)
            self.assertEqual(api["cuLaunchKernelEx"](C.byref(cfg_ok), fn, arg_ptrs, None), 0)
            g2 = C.c_void_p()
            self.assertEqual(api["cuStreamEndCapture"](s, C.byref(g2)), 0)
            try:
                cnt = C.c_size_t(0)
                self.assertEqual(api["cuGraphGetNodes"](g2, None, C.byref(cnt)), 0)
                self.assertEqual(cnt.value, 1)
                ge = C.c_void_p()
                self.assertEqual(api["cuGraphInstantiateWithFlags"](C.byref(ge), g2, 0), 0)
                try:
                    reset_u32(api, dptr)
                    self.assertEqual(api["cuGraphLaunch"](ge, s), 0)
                    self.assertEqual(api["cuStreamSynchronize"](s), 0)
                    self.assertEqual(read_u32(api, dptr), 9100)
                finally:
                    self.assertEqual(api["cuGraphExecDestroy"](ge), 0)
            finally:
                self.assertEqual(api["cuGraphDestroy"](g2), 0)
        finally:
            self.assertEqual(api["cuStreamDestroy_v2"](s), 0)

    def test_07_runtime_cuda_launch_kernel_ex_c_rejected_attrs_and_last_error(self):
        rt = C.CDLL(str(self.bin_dir / "cudart64_12.dll"))

        class Dim3(C.Structure):
            _fields_ = [("x", C.c_uint32), ("y", C.c_uint32), ("z", C.c_uint32)]

        class RtCfg(C.Structure):
            _fields_ = [
                ("gridDim", Dim3), ("blockDim", Dim3), ("dynamicSmemBytes", C.c_size_t),
                ("stream", C.c_void_p), ("attrs", C.c_void_p), ("numAttrs", C.c_uint32),
            ]

        rt.cudaLaunchKernelExC.argtypes = [C.POINTER(RtCfg), C.c_void_p, C.c_void_p]
        rt.cudaLaunchKernelExC.restype = C.c_int
        rt.cudaGetLastError.argtypes = []
        rt.cudaGetLastError.restype = C.c_int

        self.assertEqual(rt.cudaGetLastError(), 0)
        self.assertEqual(rt.cudaLaunchKernelExC(None, None, None), 1)
        self.assertEqual(rt.cudaGetLastError(), 1)
        self.assertEqual(rt.cudaGetLastError(), 0)

        bad_a = make_attr_records([{"id": 2, "i0": 1}])
        cfg = RtCfg(Dim3(1, 1, 1), Dim3(1, 1, 1), 0, None, C.cast(bad_a, C.c_void_p), 1)
        self.assertEqual(rt.cudaLaunchKernelExC(C.byref(cfg), None, None), 801)
        self.assertEqual(rt.cudaGetLastError(), 801)
        self.assertEqual(rt.cudaGetLastError(), 0)

        unk_a = make_attr_records([{"id": 123}])
        cfg2 = RtCfg(Dim3(1, 1, 1), Dim3(1, 1, 1), 0, None, C.cast(unk_a, C.c_void_p), 1)
        self.assertEqual(rt.cudaLaunchKernelExC(C.byref(cfg2), None, None), 1)
        self.assertEqual(rt.cudaGetLastError(), 1)
        self.assertEqual(rt.cudaGetLastError(), 0)


def child_priority_main(mode):
    bin_dir = resolve_bin_dir()
    nv, api = bind_nv(bin_dir)
    assert api["cuInit"](0) == 0
    dev = C.c_int()
    assert api["cuDeviceGet"](C.byref(dev), 0) == 0
    ctx = C.c_void_p()
    assert api["cuDevicePrimaryCtxRetain"](C.byref(ctx), dev.value) == 0
    assert api["cuCtxSetCurrent"](ctx) == 0

    def push(sm):
        t = C.c_uint64()
        assert api["tls_push"](sm, C.byref(t)) == 0
        return t.value

    def pop(t):
        assert api["tls_pop"](t) == 0

    def load_info(explicit=0):
        ptx_b = make_ptx(1, 9900)
        m, buf = load_ptx_mod(api, ptx_b, explicit)
        info = module_info(api, m)
        dptr = C.c_uint64()
        assert api["cuMemAlloc_v2"](C.byref(dptr), 64) == 0
        fn = C.c_void_p()
        assert api["cuModuleGetFunction"](C.byref(fn), m, b"k_0") == 0
        assert launch_and_read(api, fn, dptr.value) == 0
        assert api["cuCtxSynchronize"]() == 0
        val = read_u32(api, dptr.value)
        api["cuMemFree_v2"](dptr.value)
        api["cuModuleUnload"](m)
        assert val == 9900, val
        return (info.selected_target_sm, info.target_sm_source)

    ok = True
    detail = {}
    if mode == "default_legacy":
        got = load_info(0)
        detail["got"] = got
        ok = got[1] == 4 and got[0] > 0
    elif mode == "tls_fallback":
        t = push(61)
        got1 = load_info(0)
        pop(t)
        got2 = load_info(0)
        detail["got1"] = got1
        detail["got2"] = got2
        ok = got1 == (61, 3) and got2[1] == 4
    elif mode == "env_beats_tls":
        t = push(61)
        got = load_info(0)
        pop(t)
        detail["got"] = got
        ok = got == (75, 2)
    elif mode == "explicit_beats_env":
        t = push(61)
        got_e = load_info(0)
        got_x = load_info(80)
        pop(t)
        detail["got_env"] = got_e
        detail["got_explicit"] = got_x
        ok = got_e == (75, 2) and got_x == (80, 1)
    elif mode == "invalid_env_tls":
        t = push(61)
        got1 = load_info(0)
        pop(t)
        got2 = load_info(0)
        detail["got1"] = got1
        detail["got2"] = got2
        ok = got1 == (61, 3) and got2[1] == 4
    elif mode == "legacy_cc_env":
        got = load_info(0)
        detail["got"] = got
        ok = got == (75, 4)

    api["cuCtxSetCurrent"](None)
    api["cuDevicePrimaryCtxRelease_v2"](dev.value)
    print("P13B_PRIORITY_OK " + json.dumps({"mode": mode, "ok": bool(ok), "detail": detail}), flush=True)
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child-priority":
        child_priority_main(sys.argv[2])
    else:
        unittest.main()
