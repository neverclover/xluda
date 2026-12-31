"""Runtime reliability regression tests for low-VA VMM device allocations and generation events.

Pure ctypes against nvcuda.dll (no PyTorch import required). On a shared GPU host run via:
  python gpu_lock.py -- python -m unittest tests.runtime_reliability.test_memory_and_events -v
"""
from __future__ import annotations

import ctypes as C
import os
from pathlib import Path
import random
import subprocess
import sys
import unittest

CU_SUCCESS = 0
CU_MEMORYTYPE_DEVICE = 2
CU_POINTER_ATTRIBUTE_MEMORY_TYPE = 2
CU_STREAM_NON_BLOCKING = 1
CU_EVENT_DISABLE_TIMING = 2


def _candidate_bin_dirs() -> list[Path]:
    out: list[Path] = []
    env_bin = os.environ.get("CUDA_A770_BIN_DIR")
    if env_bin:
        out.append(Path(env_bin))
    for entry in os.environ.get("PATH", "").split(os.pathsep):
        if entry:
            out.append(Path(entry))
    root = Path(__file__).resolve().parents[2]
    out.append(root / "build" / "bin" / "Release")
    out.append(root / "bin")
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        out.append(Path(local_app) / "cuda-a770" / "bin")
    return out


def _load_nvcuda():
    oneapi_bins = [
        r"C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\dnnl\latest\bin",
        r"C:\Program Files (x86)\Intel\oneAPI\tbb\latest\bin",
    ]
    added = []
    seen = set()
    for d in [str(p) for p in _candidate_bin_dirs()] + oneapi_bins:
        if d and os.path.isdir(d) and d.lower() not in seen:
            seen.add(d.lower())
            try:
                os.add_dll_directory(d)
                added.append(d)
            except OSError:
                pass
    if added:
        os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")
    for bdir in _candidate_bin_dirs():
        f = bdir / "nvcuda.dll"
        if f.is_file():
            try:
                return C.CDLL(str(f)), str(bdir)
            except OSError:
                continue
    return C.CDLL("nvcuda.dll"), ""


NC, BIN_DIR = _load_nvcuda()


def _bind():
    NC.cuInit.argtypes = [C.c_uint]
    NC.cuInit.restype = C.c_int
    NC.cuDevicePrimaryCtxRetain.argtypes = [C.POINTER(C.c_void_p), C.c_int]
    NC.cuDevicePrimaryCtxRetain.restype = C.c_int
    NC.cuCtxSetCurrent.argtypes = [C.c_void_p]
    NC.cuCtxSetCurrent.restype = C.c_int
    NC.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_uint64), C.c_size_t]
    NC.cuMemAlloc_v2.restype = C.c_int
    NC.cuMemFree_v2.argtypes = [C.c_uint64]
    NC.cuMemFree_v2.restype = C.c_int
    NC.cuMemGetAddressRange_v2.argtypes = [C.POINTER(C.c_uint64), C.POINTER(C.c_size_t), C.c_uint64]
    NC.cuMemGetAddressRange_v2.restype = C.c_int
    NC.cuMemGetInfo_v2.argtypes = [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
    NC.cuMemGetInfo_v2.restype = C.c_int
    NC.cuPointerGetAttributes.argtypes = [C.c_uint, C.POINTER(C.c_int), C.c_void_p, C.c_uint64]
    NC.cuPointerGetAttributes.restype = C.c_int
    NC.cuMemsetD8_v2.argtypes = [C.c_uint64, C.c_ubyte, C.c_size_t]
    NC.cuMemsetD8_v2.restype = C.c_int
    NC.cuMemsetD8Async.argtypes = [C.c_uint64, C.c_ubyte, C.c_size_t, C.c_void_p]
    NC.cuMemsetD8Async.restype = C.c_int
    NC.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_uint64, C.c_size_t]
    NC.cuMemcpyDtoH_v2.restype = C.c_int
    NC.cuMemcpyHtoD_v2.argtypes = [C.c_uint64, C.c_void_p, C.c_size_t]
    NC.cuMemcpyHtoD_v2.restype = C.c_int
    NC.cuStreamCreate.argtypes = [C.POINTER(C.c_void_p), C.c_uint]
    NC.cuStreamCreate.restype = C.c_int
    NC.cuStreamDestroy_v2.argtypes = [C.c_void_p]
    NC.cuStreamDestroy_v2.restype = C.c_int
    NC.cuStreamSynchronize.argtypes = [C.c_void_p]
    NC.cuStreamSynchronize.restype = C.c_int
    NC.cuStreamWaitEvent.argtypes = [C.c_void_p, C.c_void_p, C.c_uint]
    NC.cuStreamWaitEvent.restype = C.c_int
    NC.cuEventCreate.argtypes = [C.POINTER(C.c_void_p), C.c_uint]
    NC.cuEventCreate.restype = C.c_int
    NC.cuEventDestroy_v2.argtypes = [C.c_void_p]
    NC.cuEventDestroy_v2.restype = C.c_int
    NC.cuEventRecord.argtypes = [C.c_void_p, C.c_void_p]
    NC.cuEventRecord.restype = C.c_int
    NC.cuEventSynchronize.argtypes = [C.c_void_p]
    NC.cuEventSynchronize.restype = C.c_int
    NC.cuEventQuery.argtypes = [C.c_void_p]
    NC.cuEventQuery.restype = C.c_int


_bind()


def _init_primary_ctx() -> C.c_void_p:
    assert NC.cuInit(0) == CU_SUCCESS
    ctx = C.c_void_p(0)
    assert NC.cuDevicePrimaryCtxRetain(C.byref(ctx), 0) == CU_SUCCESS
    assert NC.cuCtxSetCurrent(ctx) == CU_SUCCESS
    return ctx


def _free_mb() -> float:
    f, t = C.c_size_t(0), C.c_size_t(0)
    assert NC.cuMemGetInfo_v2(C.byref(f), C.byref(t)) == CU_SUCCESS
    return f.value / (1024.0 * 1024.0)


def _event_worker_main(rounds: int) -> int:
    _init_primary_ctx()
    s = [C.c_void_p(0), C.c_void_p(0)]
    for i in range(2):
        if NC.cuStreamCreate(C.byref(s[i]), CU_STREAM_NON_BLOCKING) != CU_SUCCESS:
            print("STREAM_CREATE_FAIL", flush=True)
            return 2
    ev = [C.c_void_p(0), C.c_void_p(0)]
    et = C.c_void_p(0)
    for e in ev:
        if NC.cuEventCreate(C.byref(e), CU_EVENT_DISABLE_TIMING) != CU_SUCCESS:
            print("EVENT_CREATE_FAIL", flush=True)
            return 2
    if NC.cuEventCreate(C.byref(et), 0) != CU_SUCCESS:
        print("TIMING_EVENT_CREATE_FAIL", flush=True)
        return 2

    buf = C.c_uint64(0)
    if NC.cuMemAlloc_v2(C.byref(buf), 8192) != CU_SUCCESS or not buf.value:
        print("BUF_ALLOC_FAIL", flush=True)
        return 3
    out = (C.c_ubyte * 4096)()

    for r in range(rounds):
        a, b = (0, 1) if (r % 2 == 0) else (1, 0)
        va, vb = (r * 7 + 13) & 0xFF, (r * 11 + 29) & 0xFF
        sa, sb = s[a], s[b]
        calls = [
            NC.cuMemsetD8Async(buf.value, va, 2048, sa),
            NC.cuEventRecord(ev[a], sa),
            NC.cuStreamWaitEvent(sb, ev[a], 0),
            NC.cuMemsetD8Async(buf.value + 2048, vb, 2048, sb),
            NC.cuEventRecord(ev[b], sb),
            NC.cuEventRecord(et, sb),
            NC.cuStreamWaitEvent(sa, ev[b], 0),
        ]
        if any(rc != CU_SUCCESS for rc in calls):
            print(f"API_RC_FAIL round={r} rcs={calls}", flush=True)
            return 4
        NC.cuEventQuery(ev[a])
        if NC.cuEventSynchronize(ev[b]) != CU_SUCCESS or NC.cuStreamSynchronize(sa) != CU_SUCCESS:
            print(f"SYNC_FAIL round={r}", flush=True)
            return 5
        if r % 20 == 0:
            if NC.cuMemcpyDtoH_v2(out, buf.value, 4096) != CU_SUCCESS:
                print(f"DTOH_FAIL round={r}", flush=True)
                return 6
            b1 = bytes(out[:2048])
            b2 = bytes(out[2048:])
            if any(x != va for x in b1) or any(x != vb for x in b2):
                print(f"DATA_MISMATCH round={r}", flush=True)
                return 7

    NC.cuStreamSynchronize(s[0])
    NC.cuStreamSynchronize(s[1])
    NC.cuMemFree_v2(buf.value)
    for e in ev:
        NC.cuEventDestroy_v2(e)
    NC.cuEventDestroy_v2(et)
    for st in s:
        NC.cuStreamDestroy_v2(st)
    print(f"WORKER_DONE rounds={rounds}", flush=True)
    return 0


class LowVaDeviceAllocationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = _init_primary_ctx()

    def test_canonical_pointer_attributes_and_address_range(self):
        if os.environ.get("CUDA_A770_LOW_VA_DEVICE_ALLOC") == "0":
            self.skipTest("low-VA allocation disabled via CUDA_A770_LOW_VA_DEVICE_ALLOC=0")
        base_free = _free_mb()
        p = C.c_uint64(0)
        req = 1234567
        self.assertEqual(NC.cuMemAlloc_v2(C.byref(p), req), CU_SUCCESS)
        addr = p.value
        try:
            self.assertNotEqual(addr, 0)
            self.assertEqual(addr >> 63, 0, f"expected canonical low VA (bit 63 clear), got {hex(addr)}")
            self.assertLess(addr, 1 << 63, "pointer must be positive in signed intptr_t")

            base, size = C.c_uint64(0), C.c_size_t(0)
            self.assertEqual(NC.cuMemGetAddressRange_v2(C.byref(base), C.byref(size), addr), CU_SUCCESS)
            self.assertEqual(base.value, addr)
            self.assertGreaterEqual(size.value, req)

            mtype = C.c_int(-1)
            attr_arr = (C.c_int * 1)(CU_POINTER_ATTRIBUTE_MEMORY_TYPE)
            data_arr = (C.c_void_p * 1)(C.addressof(mtype))
            interior = addr + req - 1
            self.assertEqual(NC.cuPointerGetAttributes(1, attr_arr, data_arr, interior), CU_SUCCESS)
            self.assertEqual(mtype.value, CU_MEMORYTYPE_DEVICE)

            used_during = base_free - _free_mb()
            self.assertGreater(used_during, 0.0, "cuMemGetInfo should reflect physical allocation")
        finally:
            self.assertEqual(NC.cuMemFree_v2(addr), CU_SUCCESS)

        self.assertNotEqual(NC.cuMemGetAddressRange_v2(C.byref(C.c_uint64(0)), C.byref(C.c_size_t(0)), addr), CU_SUCCESS)
        after_free = _free_mb()
        self.assertAlmostEqual(after_free, base_free, delta=32.0)

    def test_mixed_size_random_stress_no_overlap_and_data_integrity(self):
        rng = random.Random(20261231)
        live: dict[int, tuple[int, int]] = {}
        sizes = [128, 333, 1024, 4097, 65536, 300000, 1048576, 5 * 1024 * 1024]

        def check_tail(addr: int, sz: int, pat: int) -> None:
            n = min(sz, 256)
            host = (C.c_ubyte * n)()
            self.assertEqual(NC.cuMemcpyDtoH_v2(host, addr + sz - n, n), CU_SUCCESS)
            self.assertTrue(all(x == pat for x in host), "allocation tail corrupted by neighbor")

        try:
            for step in range(600):
                if live and (len(live) >= 80 or rng.random() < 0.45):
                    k = rng.choice(list(live.keys()))
                    sz, pat = live.pop(k)
                    check_tail(k, sz, pat)
                    self.assertEqual(NC.cuMemFree_v2(k), CU_SUCCESS)
                else:
                    sz = rng.choice(sizes)
                    p = C.c_uint64(0)
                    self.assertEqual(NC.cuMemAlloc_v2(C.byref(p), sz), CU_SUCCESS)
                    a = p.value
                    self.assertNotEqual(a, 0)
                    for other, (osz, _) in live.items():
                        self.assertTrue(a + sz <= other or other + osz <= a, f"overlap between {hex(a)} and {hex(other)}")
                    pat = rng.randint(1, 255)
                    self.assertEqual(NC.cuMemsetD8_v2(a, pat, sz), CU_SUCCESS)
                    live[a] = (sz, pat)
        finally:
            for a in list(live.keys()):
                NC.cuMemFree_v2(a)
            live.clear()


class CrossStreamEventMultiprocessTests(unittest.TestCase):
    def test_cross_process_multistream_event_record_wait_no_deadlock(self):
        rounds = 120
        timeout_s = 180
        env = dict(os.environ)
        if BIN_DIR:
            env["CUDA_A770_BIN_DIR"] = BIN_DIR
            env["PATH"] = BIN_DIR + os.pathsep + env.get("PATH", "")
        procs = [
            subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--event-worker", str(rounds)],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            for _ in range(2)
        ]
        failed = []
        for i, proc in enumerate(procs):
            try:
                out, err = proc.communicate(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                failed.append(f"worker {i} timed out after {timeout_s}s (deadlock regression)")
                continue
            if proc.returncode != 0 or f"WORKER_DONE rounds={rounds}" not in out:
                failed.append(f"worker {i} rc={proc.returncode} out={out[-400:]} err={err[-400:]}")
        self.assertEqual(failed, [], "; ".join(failed))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--event-worker":
        sys.exit(_event_worker_main(int(sys.argv[2])))
    unittest.main()
