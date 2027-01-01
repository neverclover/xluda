"""Offline DG2 lab for the FP32 MoE router in src/esimd_kernels.

For finite contiguous [tokens, experts] logits, order by (-value, column).
Return the original int32 expert IDs and FP32 softmax weights over those K
logits only. Every width 1..256 and K in 1..min(width, 8) is supported.
One ESIMD work-item owns a row. It caches eight tile maxima and removes
only the winning lane on each of up to eight passes.

From the worktree root with xpu-daily and bytecode disabled, import this
module from tests/esimd_bridge and call ensure_compiled() outside gpu_lock.
Then run python -B -m unittest discover -s tests/esimd_bridge
-p test_w32_topk_moe_f32_lab.py -v under gpu_lock. The launcher uses the
current XPU stream and a private zebin, with no deployment or registration.
Append -k test_stress_ to run the five stress tests separately. They cover
200 seeded shapes against a CPU sort and FP32 softmax, exact ties, very
negative logits and odd token counts. The red-zone test measures 500 direct
launches and 500 recorded command-list replays, with one sync per batch.

One Intel Arc A770 run, [1024, 128], K=8, preallocated outputs, 150 calls
after warm-up and one final sync per batch, in microseconds per call:
ESIMD 49.97, torch.topk + softmax + int32 index copy 458.25. These are
wall-clock measurements including dispatch, with no speed threshold.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/esimd_kernels/w32_topk_moe_f32.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_topk_moe_f32")
DLL = r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
SPEC_SIG = "pppiii"
SPEC_BX = 32
GX_DIV = SPEC_BX


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Build on the CPU only on a source cache miss, publishing the hash last."""
    binary = LAB / (SOURCE.stem + ".zebin")
    sidecar = LAB / "source.sha256"
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if (binary.is_file() and sidecar.is_file()
            and sidecar.read_text(encoding="ascii").strip() == digest):
        return binary

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load("_w32_topk_build", ROOT / "scripts/build_esimd_kernels.py")
    with tempfile.TemporaryDirectory(dir=LAB) as directory:
        work = Path(directory)
        child = dict(os.environ, TEMP=directory, TMP=directory)

        def run(*args):
            subprocess.run([str(arg) for arg in args], cwd=work, env=child,
                           timeout=300, check=True)

        bc0, bc1, bc2 = (work / f"step{i}.bc" for i in range(3))
        run(tc.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
            "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
        run(tc.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
        run(tc.LLVM_LINK, "-only-needed", bc1, *sorted(tc.CLIB_DIR.glob("libsycl-*.bc")),
            "-o", bc2, "--suppress-warnings")
        table = work / "postlink.table"
        run(tc.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
            "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
            "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
            "-split-esimd", "-lower-esimd", "-out-dir", work, "-o", table.name, bc2)
        kernels = []
        for line in table.read_text(encoding="utf-8").splitlines():
            if not line or line.startswith("["):
                continue
            code, _, symbols = line.split("|")
            spv = work / Path(code).with_suffix(".spv").name
            code = work / code if (work / code).is_file() else work.parent / code
            run(tc.LLVM_SPIRV, code, "-o", spv, *tc.SPIRV_FLAGS)
            # -symbols with -emit-only-kernels-as-entry-points lists kernel names.
            for name in (work / symbols).read_text(encoding="utf-8").splitlines():
                if name:
                    kernels.append((name, spv))
        if len(kernels) != 1:
            raise RuntimeError(f"Expected a single entry point, got {kernels}")
        base = work / "topk_native"
        run(tc.OCLOC, "compile", "-file", kernels[0][1], "-device", "dg2",
            "-spirv_input", "-output", base, "-output_no_suffix")
        native = base.with_suffix(".bin")
        if native.read_bytes()[:4] != b"\x7fELF":
            raise RuntimeError("ocloc did not produce a native ELF")
        native.replace(binary)
        stamp = work / sidecar.name
        stamp.write_text(digest + "\n", encoding="ascii")
        stamp.replace(sidecar)
    return binary


class _NativeStats(C.Structure):
    _fields_ = [(field, C.c_uint64) for field in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


def _reference(x, k):
    """Independent CPU selection, including ties crossing the K boundary."""
    rows = x.float().tolist()
    ids = torch.tensor([
        sorted(range(len(row)), key=lambda j: (-row[j], j))[:k] for row in rows
    ], dtype=torch.int64)
    logits = x.float().gather(1, ids)
    return torch.softmax(logits, dim=1), ids.to(torch.int32)


def _random(rows, experts):
    generator = torch.Generator().manual_seed(1009 * rows + experts)
    return torch.randn(rows, experts, generator=generator, dtype=torch.float32)


class TestW32TopKMoeF32(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        import torch

        blob = ensure_compiled().read_bytes()
        es = _load("_w32_topk_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        dll_var = "CUDA_A770_LAYERB_L0_DLL"
        if dll_var in os.environ:
            cls.addClassCleanup(os.environ.__setitem__, dll_var, os.environ[dll_var])
        else:
            cls.addClassCleanup(os.environ.pop, dll_var, None)
        os.environ[dll_var] = DLL
        lib = cls.lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_NativeStats)]
        lib.a770_lb_get_stats.restype = None

        sample = torch.empty(1, device="xpu", dtype=torch.float32)
        rt = es._rt()
        if rt is None:
            raise RuntimeError("ESIMD Level Zero runtime unavailable")
        qptr, ze_ctx, _, _ = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        cls.queue = qptr
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(8 if t == "p" else 4 for t in SPEC_SIG))
        status = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(SPEC_SIG), SPEC_BX, C.byref(status))
        if not handle or status.value:
            raise RuntimeError(f"create rc={status.value}, {lib.a770_lb_get_last_error()!r}")
        cls.handle = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.handle)

        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        cls.nargs = lib.a770_lb_kernel_properties(
            cls.handle, C.byref(local), C.byref(private), C.byref(spill))
        cls.spill = spill.value
        if cls.nargs != len(SPEC_SIG) or cls.spill:
            raise AssertionError(f"numKernelArgs={cls.nargs}, spill_mem={cls.spill}")

        base = lib.a770_lb_arg_storage(cls.handle)
        if not base:
            raise RuntimeError("Missing native kernel argument storage")
        cls.args = []
        for i, t in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            rc = lib.a770_lb_arg_offset(cls.handle, i, C.byref(offset))
            if rc:
                raise RuntimeError(f"offset {i} failed with {rc}")
            ctype = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}[t]
            cls.args.append(ctype.from_address(base + offset.value))

    def _stats(self):
        stats = _NativeStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, x, weights, ids, count=1):
        """Launch only legal, contiguous test fixtures. Synchronize once per batch."""
        rows, experts = x.shape
        values = (x.data_ptr(), weights.data_ptr(), ids.data_ptr(),
                  experts, weights.size(1), rows)
        for arg, value in zip(self.args, values, strict=True):
            arg.value = value
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        gx = (rows + GX_DIV - 1) // GX_DIV
        self.assertEqual(qptr.value, self.queue)
        before = self._stats()
        launch, handle = self.lib.a770_lb_launch, self.handle
        start = time.perf_counter_ns()
        codes = [launch(qptr, handle, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = time.perf_counter_ns() - start
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed / (1000 * count)

    def _check(self, cpu, k, x, weights, ids):
        shape = (cpu.size(0), k)
        self.assertEqual(x.device.type, "xpu")
        self.assertEqual(weights.device, x.device)
        self.assertEqual(ids.device, x.device)
        self.assertEqual(weights.shape, shape)
        self.assertEqual(ids.shape, shape)
        self.assertEqual(weights.dtype, torch.float32)
        self.assertEqual(ids.dtype, torch.int32)
        self.assertTrue(weights.is_contiguous())
        self.assertTrue(ids.is_contiguous())

        w, i = weights.cpu(), ids.cpu()
        expected_w, expected_i = _reference(cpu, k)
        torch.testing.assert_close(i, expected_i, rtol=0, atol=0)
        torch.testing.assert_close(w, expected_w, rtol=2e-6, atol=5e-7)
        self.assertTrue(torch.isfinite(w).all().item())
        self.assertGreaterEqual(w.min().item(), 0.0)
        self.assertLessEqual(w.max().item(), 1.0)
        self.assertLessEqual((w.sum(dim=1) - 1).abs().max().item(), 1e-5)
        self.assertGreaterEqual(i.min().item(), 0)
        self.assertLess(i.max().item(), cpu.size(1))
        if k > 1:
            ordered = i.sort(dim=1).values
            self.assertTrue((ordered[:, 1:] > ordered[:, :-1]).all().item())
            self.assertTrue((w[:, :-1] >= w[:, 1:]).all().item())
        return w, i

    def _case(self, cpu, k):
        x = cpu.contiguous().to("xpu")
        shape = (cpu.size(0), k)
        weights = torch.full(shape, float("nan"), device=x.device, dtype=torch.float32)
        ids = torch.full(shape, -1, device=x.device, dtype=torch.int32)
        self._launch(x, weights, ids)
        return self._check(cpu, k, x, weights, ids)

    def test_native_contract(self):
        self.assertIsNotNone(self.handle.value)
        self.assertEqual(self.nargs, len(SPEC_SIG))
        self.assertEqual(self.spill, 0)
        self.assertGreaterEqual(self._stats().kernels_created, 1)
        self.assertEqual(C.sizeof(C.c_void_p), 8)

    def test_singleton_and_top_one(self):
        w, i = self._case(torch.tensor([[-42.0]]), 1)
        self.assertEqual(i.item(), 0)
        self.assertEqual(w.item(), 1.0)
        w, i = self._case(torch.tensor([[-9., -3., -3.], [-5., 0., 1.]]), 1)
        self.assertEqual(i.tolist(), [[1], [2]])
        self.assertEqual(w.tolist(), [[1.0], [1.0]])

    def test_full_width_top_k(self):
        for k in range(2, 9):
            with self.subTest(k=k):
                w, i = self._case(torch.zeros(3, k), k)
                self.assertEqual(i[0].tolist(), list(range(k)))
                torch.testing.assert_close(w, torch.full_like(w, 1 / k))
                self._case(_random(5, k), k)

    def test_negative_16_top4(self):
        x = -_random(17, 16).abs() - 1
        x[0] = torch.arange(-16, 0, dtype=torch.float32)
        w, i = self._case(x, 4)
        self.assertEqual(i[0].tolist(), [15, 14, 13, 12])
        self.assertGreater(w[0, 0].item(), 0.6)

    def test_ties_across_tiles_and_cutoff(self):
        x = torch.full((3, 129), -8.0)
        x[0, [3, 31, 32, 64, 95, 128]] = 5.0
        x[1, [0, 8, 65, 127]] = 2.0
        x[1, [63, 128]] = 4.0
        x[2, [32, 33, 34, 96]] = -2.0
        w, i = self._case(x, 4)
        self.assertEqual(i[0].tolist(), [3, 31, 32, 64])
        self.assertEqual(i[1].tolist(), [63, 128, 0, 8])
        self.assertEqual(i[2].tolist(), [32, 33, 34, 96])
        self.assertEqual(w[0].tolist(), [0.25] * 4)
        self.assertEqual(w[1, 0].item(), w[1, 1].item())

    def test_widths_and_partial_groups(self):
        for rows, experts, k in ((7, 9, 7), (31, 31, 2), (32, 32, 3), (33, 33, 5),
                                 (65, 64, 4), (97, 101, 6), (127, 128, 8),
                                 (63, 193, 8), (3, 255, 7), (129, 256, 8)):
            with self.subTest(rows=rows, experts=experts, k=k):
                self._case(_random(rows, experts), k)

    def test_extreme_finite_logits(self):
        low = torch.finfo(torch.float32).min
        x = torch.full((4, 256), low)
        x[1, 255] = -low
        x[2, 248:] = torch.arange(10000, 10008, dtype=torch.float32)
        x[3, 120:128] = torch.arange(-10008, -10000, dtype=torch.float32)
        w, i = self._case(x, 8)
        self.assertEqual(i[0].tolist(), list(range(8)))
        self.assertEqual(i[1].tolist(), [255, 0, 1, 2, 3, 4, 5, 6])
        self.assertEqual(w[1].tolist(), [1.0] + [0.0] * 7)
        torch.testing.assert_close(w[2], w[3], rtol=0, atol=0)

    def test_signed_zero_and_adjacent_values(self):
        eps = torch.finfo(torch.float32).eps
        tiny = torch.finfo(torch.float32).tiny / 2
        x = torch.tensor([[-0.0, -eps, 0.0, eps, -0.0, 0.0],
                          [1.0, 1 + eps, 1.0, 1 - eps, 1 + eps, 1.0],
                          [-tiny, -0.0, 0.0, tiny, -tiny / 2, tiny / 2]])
        _, i = self._case(x, 5)
        self.assertEqual(i[0].tolist(), [3, 0, 2, 4, 5])
        self.assertEqual(i[1].tolist(), [1, 4, 0, 2, 5])
        self.assertEqual(i[2].tolist(), [3, 5, 1, 2, 4])

    def test_large_offset_guards(self):
        rows, experts, k = 35, 67, 5
        prefix, suffix = 65537, 1027
        cpu = _random(rows, experts)

        def guarded(cols, fill, dtype):
            backing = torch.full((prefix + rows * cols + suffix,), fill,
                                 device="xpu", dtype=dtype)
            return backing, backing[prefix:-suffix].view(rows, cols)

        xb, x = guarded(experts, 5000.0, torch.float32)
        wb, w = guarded(k, -1234.5, torch.float32)
        ib, i = guarded(k, -4567, torch.int32)
        x.copy_(cpu)
        self.assertEqual(x.data_ptr() - xb.data_ptr(), 4 * prefix)
        self.assertEqual(w.storage_offset(), prefix)
        self.assertEqual(i.storage_offset(), prefix)
        self._launch(x, w, i)
        self._check(cpu, k, x, w, i)
        torch.testing.assert_close(x.cpu(), cpu, rtol=0, atol=0)
        for backing, sentinel in ((xb, 5000.0), (wb, -1234.5), (ib, -4567)):
            host = backing.cpu()
            self.assertTrue((host[:prefix] == sentinel).all().item())
            self.assertTrue((host[-suffix:] == sentinel).all().item())

    def test_pipeline_timing(self):
        rows, experts, k, count = 1024, 128, 8, 150
        # Distinct values make torch.topk's unspecified tie order irrelevant.
        cpu = _random(rows, experts).argsort(dim=1).float() / 32
        x = cpu.to("xpu")
        weights = torch.empty((rows, k), device=x.device, dtype=torch.float32)
        ids = torch.empty_like(weights, dtype=torch.int32)
        logits = torch.empty_like(weights)
        long_ids = torch.empty_like(ids, dtype=torch.int64)
        torch_w, torch_i = torch.empty_like(weights), torch.empty_like(ids)

        def baseline():
            torch.topk(x, k, dim=1, out=(logits, long_ids))
            torch.softmax(logits, dim=1, out=torch_w)
            torch_i.copy_(long_ids)

        for _ in range(5):
            baseline()
        self._launch(x, weights, ids, count=5)
        self._check(cpu, k, x, weights, ids)
        torch.testing.assert_close(torch_i.cpu(), ids.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(torch_w.cpu(), weights.cpu(), rtol=2e-6, atol=5e-7)

        weights.fill_(float("nan"))
        ids.fill_(-1)
        torch.xpu.synchronize()
        native_us = self._launch(x, weights, ids, count=count)
        start = time.perf_counter_ns()
        for _ in range(count):
            baseline()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)

        self._check(cpu, k, x, weights, ids)
        self.assertTrue(math.isfinite(native_us))
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(native_us, 0)
        self.assertGreater(torch_us, 0)
        print(f"\n{torch.xpu.get_device_name()} FP32 [{rows}, {experts}] K={k}, "
              f"{count} calls, us/call: ESIMD {native_us:.2f}, "
              f"torch.topk + softmax + int32 copy {torch_us:.2f}", flush=True)

    def test_stress_200_seeded_shapes(self):
        # Sampling widths without replacement guarantees 200 distinct shapes.
        rng = random.Random(2027)
        for seed, experts in enumerate(rng.sample(range(1, 257), 200)):
            rows = rng.randint(1, 97)
            k = rng.randint(1, min(8, experts))
            with self.subTest(seed=seed, rows=rows, experts=experts, k=k):
                gen = torch.Generator().manual_seed(seed)
                cpu = torch.randn(rows, experts, dtype=torch.float32, generator=gen)
                if seed % 3 == 0:
                    cpu.round_()  # Frequent ties at the cutoff.
                # _case checks every token against _reference's (-value, id)
                # order and FP32 softmax, with absolute error below 1e-5.
                self._case(cpu, k)

    def test_stress_constant_rows(self):
        constants = torch.tensor([-1000.0, -0.25, 0.0, 1234.0], dtype=torch.float32)
        for experts, k in ((8, 8), (17, 3), (65, 7), (255, 1), (256, 8)):
            with self.subTest(experts=experts, k=k):
                cpu = constants[:, None].expand(-1, experts).contiguous()
                weights, ids = self._case(cpu, k)
                self.assertEqual(ids.tolist(), [list(range(k))] * len(constants))
                torch.testing.assert_close(weights, torch.full_like(weights, 1 / k),
                                           rtol=0, atol=1e-6)

    def test_stress_large_negative_distractors(self):
        cpu = torch.full((3, 97), -1000.0, dtype=torch.float32)
        columns = [1, 31, 32, 96]
        # Even the winning logits in row 1 underflow without max subtraction.
        cpu[0, columns] = torch.tensor([-4., -3., -2., -1.])
        cpu[1, columns] = cpu[0, columns] - 995
        cpu[2, columns] = torch.tensor([-999.75, -999.5, -999.25, -999.0])
        weights, ids = self._case(cpu, 4)
        self.assertEqual(ids.tolist(), [[96, 32, 31, 1]] * 3)
        self.assertTrue((cpu.gather(1, ids.long()) > -1000).all().item())
        torch.testing.assert_close(weights[0], weights[1], rtol=0, atol=0)

    def test_stress_odd_token_counts(self):
        for rows in (1, 7, 33):
            with self.subTest(rows=rows):
                cpu = torch.full((rows, 65), -10.0, dtype=torch.float32)
                # Distinct winners expose row aliasing. The last row wins
                # in the lone active lane of the last 32-column tile.
                winners = (64 - 17 * torch.arange(rows - 1, -1, -1)) % 65
                cpu[torch.arange(rows), winners] = 1.0
                _, ids = self._case(cpu, 5)
                self.assertEqual(ids[:, 0].tolist(), winners.tolist())
                self.assertEqual(ids[-1].tolist(), [64, 0, 1, 2, 3])

    def test_stress_red_zones_and_500_replays(self):
        rows, experts, k, count = 257, 255, 7, 500
        cpu = _random(rows, experts)
        guards = []

        def guarded(width, prefix, sentinel, dtype):
            # Different, unaligned starts and space for all inactive tail rows.
            suffix = 8193
            buf = torch.full((prefix + rows * width + suffix,), sentinel,
                             dtype=dtype, device="xpu")
            guards.append((buf, prefix, suffix, sentinel))
            return buf[prefix:-suffix].view(rows, width)

        x = guarded(experts, 4097, 5000.0, torch.float32)
        w = guarded(k, 4099, -2000.0, torch.float32)
        ids = guarded(k, 4101, -3333, torch.int32)
        x.copy_(cpu)
        self._launch(x, w, ids, count=5)
        self._check(cpu, k, x, w, ids)

        def verify():
            self._check(cpu, k, x, w, ids)
            torch.testing.assert_close(x.cpu(), cpu, rtol=0, atol=0)
            for buf, prefix, suffix, sentinel in guards:
                host = buf.cpu()
                self.assertTrue((host[:prefix] == sentinel).all().item())
                self.assertTrue((host[-suffix:] == sentinel).all().item())

        # Poison the interiors so warm-up results cannot satisfy the checks.
        w.fill_(float("nan"))
        ids.fill_(-1)
        torch.xpu.synchronize()
        direct_us = self._launch(x, w, ids, count=count)
        self.assertTrue(math.isfinite(direct_us))
        self.assertGreater(direct_us, 0.0)
        verify()
        print(f"\nFP32 [{rows}, {experts}] K={k}, {count} native launches "
              f"with red zones, {direct_us:.2f} us/call", flush=True)

        w.fill_(float("nan"))
        ids.fill_(-1)
        replay_us = self._time_recorded_replay(rows, count)
        self.assertTrue(math.isfinite(replay_us))
        self.assertGreater(replay_us, 0.0)
        verify()
        print(f"{count} recorded replays, {replay_us:.2f} us/call", flush=True)

    def _time_recorded_replay(self, rows, count):
        """Record the last launch's staged arguments while all buffers are live."""
        lib = self.lib
        ptr = C.c_void_p
        u64p = C.POINTER(C.c_uint64)
        for fn, params in (
            (lib.a770_lb_replay_create, [ptr, ptr, C.POINTER(ptr)]),
            (lib.a770_lb_replay_append, [ptr, ptr, C.c_uint32]),
            (lib.a770_lb_replay_close, [ptr]),
            (lib.a770_lb_replay_run, [ptr, ptr]),
            (lib.a770_lb_replay_stats, [ptr, u64p, u64p, C.POINTER(C.c_int32)]),
            (lib.a770_lb_replay_destroy, [ptr]),
        ):
            fn.argtypes = params
            fn.restype = C.c_int32

        def check(rc):
            self.assertEqual(rc, 0, lib.a770_lb_get_last_error())

        qptr = ptr(torch.xpu.current_stream().sycl_queue)
        rec = ptr()
        check(lib.a770_lb_replay_create(qptr, self.handle, C.byref(rec)))
        try:
            check(lib.a770_lb_replay_append(rec, self.handle, (rows + GX_DIV - 1) // GX_DIV))
            check(lib.a770_lb_replay_close(rec))
            run = lib.a770_lb_replay_run
            torch.xpu.synchronize()
            start = time.perf_counter_ns()
            codes = [run(rec, qptr) for _ in range(count)]
            torch.xpu.synchronize()
            elapsed = time.perf_counter_ns() - start
            # The replay ABI reports +1 for a completed synchronous fallback.
            self.assertTrue(all(rc in (0, 1) for rc in codes), lib.a770_lb_get_last_error())
            nodes, runs, last = C.c_uint64(), C.c_uint64(), C.c_int32()
            check(lib.a770_lb_replay_stats(rec, C.byref(nodes), C.byref(runs), C.byref(last)))
            self.assertEqual(nodes.value, 1)
            self.assertEqual(runs.value, count)
            self.assertEqual(last.value, codes[-1])
            if 1 in codes:
                print(f"Replay synchronous fallback count {codes.count(1)}", flush=True)
            return elapsed / (1000 * count)
        finally:
            check(lib.a770_lb_replay_destroy(rec))


if __name__ == "__main__":
    unittest.main()
