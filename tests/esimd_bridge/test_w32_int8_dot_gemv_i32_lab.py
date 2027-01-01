r"""Offline DG2 lab for signed INT8 [M,K] @ [K] -> INT32 [M].

One ESIMD work-item per row, eight rows per group, no padding. Signed DP4A
accumulates 64 bytes per step in 16 INT32 lanes. Masked gathers handle the
last 0..63 bytes before horizontal reduction. K can be any integer in
[1, 65536]. Tests stay within [1, 32768] and require exact CPU INT64
agreement, including values beyond the precision of FP32.

An A770 run at M=1024, K=4096 averaged 72.71 us/op for ESIMD and 523.05
us/op for torch XPU (cast both inputs to INT32, multiply, sum rows). Both
paths reused buffers, warmed up four times, then timed 128 submissions
with one final sync. Wall time includes host dispatch and excludes uploads.

At the same shape and batch size, a separate A770 run with values in [-8, 8]
measured 78.52 us/op (106.83 GOP/s) for ESIMD and 177.18 us/op (47.35
GFLOP/s) for torch.mm with FP16 inputs converted before timing. Against
CPU INT64 the maximum absolute errors were 0 and 2 respectively. FP16
differed on 103 of 1024 rows with relative L2 error 0.0002147.

From the worktree root with the XPU venv, run the build outside gpu_lock
    python -B -c "import sys; sys.path.insert(0, r'tests\esimd_bridge'); import test_w32_int8_dot_gemv_i32_lab as m; m.ensure_compiled()"
Then run under gpu_lock with the deployed Layer B DLL on PATH
    python -B -m unittest discover -s tests\esimd_bridge -p test_w32_int8_dot_gemv_i32_lab.py -v
Append -k test_extended for the five stress tests alone. These cover the
four endpoint sign pairs, unit impulses, 100 odd shapes plus K=1000,
100 interleaved launches and a comparison with a preconverted FP16 GEMV.
Both throughput figures count two operations per matrix element. All
integer results must match CPU INT64 exactly, even when FP16 rounds.
Only the lab directory holds compiler outputs. The native launch uses the
current PyTorch queue and the lab ELF directly, without kernel registration.
"""

import ctypes as C
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "w32_int8_dot_gemv_i32"
SOURCE = ROOT / "src" / "esimd_kernels" / f"{STEM}.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_int8_dot_gemv_i32")
SPEC_SIG = "pppii"
SPEC_BX = 8
GX_DIV = SPEC_BX
GUARD = 4099
SENTINEL = 0x5A17BEEF  # Outside the full range of a legal dot product.


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Reuse the source-matched zebin or build it offline with the project flags."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    sidecar = LAB / "source.sha256"
    zebin = LAB / f"{STEM}.zebin"
    if zebin.is_file() and sidecar.is_file() and sidecar.read_text("ascii").strip() == digest:
        return zebin

    tc = _load_module(f"_{STEM}_build", ROOT / "scripts" / "build_esimd_kernels.py")
    LAB.mkdir(parents=True, exist_ok=True)
    compiler_env = dict(os.environ, TEMP=str(LAB), TMP=str(LAB))

    def run(*args):
        subprocess.run(args, cwd=LAB, env=compiler_env, check=True, timeout=300)

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tc.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tc.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tc.CLIB_DIR.glob("libsycl-*.bc"))
    if not libs:
        raise FileNotFoundError("Missing SYCL device libraries")
    run(tc.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(tc.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    rows = [line.split("|") for line in table.read_text("utf-8").splitlines()
            if line and not line.startswith("[")]
    if len(rows) != 1:
        raise RuntimeError(f"Expected one ESIMD module, got {len(rows)}")
    code = LAB / rows[0][0]
    spv = LAB / "mod0.spv"
    run(tc.LLVM_SPIRV, code, "-o", spv, *tc.SPIRV_FLAGS)
    base = LAB / f"{STEM}_native"
    binary = base.with_suffix(".bin")
    binary.unlink(missing_ok=True)
    run(tc.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    if binary.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a DG2 ELF")
    binary.replace(zebin)
    sidecar.write_text(digest + "\n", encoding="ascii")
    return zebin


class _Stats(C.Structure):
    _fields_ = [
        ("launches_immediate", C.c_uint64),
        ("launches_queue_ring", C.c_uint64),
        ("errors_total", C.c_uint64),
        ("kernels_created", C.c_uint64),
        ("kernels_destroyed", C.c_uint64),
    ]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


class TestInt8DotGemvI32(unittest.TestCase):
    @classmethod
    def _stats(cls):
        stats = _Stats()
        cls.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        # Keep both torch and the Level Zero runtime out of the build process.
        import torch

        cls.torch = torch
        check = unittest.TestCase()
        check.assertTrue(torch.xpu.is_available())
        es = _load_module(f"_{STEM}_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        # _native_lib binds the queue, handle, storage and blob as 64-bit pointers.
        lib = cls.lib = es._native_lib()
        check.assertIsNotNone(lib, es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None
        rt = es._rt()
        check.assertIsNotNone(rt)
        sample = torch.empty(1, device="xpu", dtype=torch.int8)
        qptr, ze_ctx, _nat, _is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        check.assertEqual(qptr, torch.xpu.current_stream().sycl_queue)
        check.assertTrue(ze_ctx)
        check.assertTrue(ze_dev)

        kinds = {"p": C.c_uint64, "i": C.c_int32}
        types = [kinds[ch] for ch in SPEC_SIG]
        sizes = (C.c_uint32 * len(types))(*(C.sizeof(t) for t in types))
        st = C.c_int32()
        before = cls._stats()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(SPEC_SIG), SPEC_BX, C.byref(st),
        )
        if handle:
            cls.addClassCleanup(lib.a770_lb_destroy_kernel, handle)
        check.assertEqual(st.value, 0, lib.a770_lb_get_last_error())
        check.assertTrue(handle)
        cls.handle = handle
        check.assertEqual(cls._stats().kernels_created, before.kernels_created + 1)

        local_mem, private_mem, spill_mem = C.c_uint32(), C.c_uint32(), C.c_uint32()
        num_args = lib.a770_lb_kernel_properties(
            handle, C.byref(local_mem), C.byref(private_mem), C.byref(spill_mem)
        )
        check.assertEqual(num_args, len(SPEC_SIG))
        check.assertEqual(spill_mem.value, 0)
        print(f"DG2 {STEM} numKernelArgs={num_args} spill={spill_mem.value}", flush=True)
        base = lib.a770_lb_arg_storage(handle)
        check.assertTrue(base)
        cls.slots = []
        for index, kind in enumerate(types):
            offset = C.c_uint32()
            check.assertEqual(lib.a770_lb_arg_offset(handle, index, C.byref(offset)), 0)
            cls.slots.append(kind.from_address(base + offset.value))

    def _stage_args(self, w, x, y):
        m, k = w.shape
        args = (w.data_ptr(), x.data_ptr(), y.data_ptr(), m, k)
        for slot, value in zip(self.slots, args, strict=True):
            slot.value = value
        return (m + GX_DIV - 1) // GX_DIV

    def _launch(self, w, x, y, count):
        torch = self.torch
        gx = self._stage_args(w, x, y)
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch
        handle = self.handle
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(queue, handle, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.errors_total, before.errors_total)
        self.assertEqual(after.launches - before.launches, count)
        return elapsed

    def _random(self, m, k):
        torch = self.torch
        rng = torch.Generator().manual_seed(100003 * m + k)
        w = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=rng)
        x = torch.randint(-128, 128, (k,), dtype=torch.int8, generator=rng)
        return w, x

    def _check(self, w, x, *, offsets=(0, 0), benchmark=False):
        torch = self.torch
        m, k = w.shape
        self.assertGreater(m, 0)
        self.assertGreaterEqual(k, 1)
        self.assertLessEqual(k, 32768)
        self.assertEqual(w.dtype, torch.int8)
        self.assertEqual(x.dtype, torch.int8)
        self.assertEqual(x.shape, (k,))
        self.assertEqual(w.device.type, "cpu")
        self.assertEqual(x.device.type, "cpu")
        ref64 = (w.long() * x.long()).sum(dim=1)
        self.assertLessEqual(ref64.abs().max().item(), k * 16384)
        expected = ref64.int()
        if k <= 1024:  # All integer partial sums fit in 24 significant bits.
            fp32 = (w.float() * x.float()).sum(dim=1)
            self.assertTrue(torch.equal(fp32, expected.float()))

        def upload(tensor, offset):
            buf = torch.empty(offset + tensor.numel(), dtype=torch.int8, device="xpu")
            return buf[offset:].view_as(tensor).copy_(tensor)

        dw, dx = upload(w, offsets[0]), upload(x, offsets[1])
        self.assertTrue(dw.is_contiguous())
        self.assertTrue(dx.is_contiguous())
        self.assertEqual(dw.storage_offset(), offsets[0])
        self.assertEqual(dx.storage_offset(), offsets[1])
        buf = torch.full((GUARD + m + GUARD,), SENTINEL, device="xpu", dtype=torch.int32)
        y = buf[GUARD:GUARD + m]
        self.assertEqual(y.shape, (m,))
        self.assertEqual(y.dtype, torch.int32)
        self.assertEqual(y.device.type, "xpu")
        self.assertEqual(y.device, dw.device)
        self.assertEqual(y.device, dx.device)
        self.assertEqual(y.data_ptr(), buf.data_ptr() + GUARD * y.element_size())

        count = 128 if benchmark else 1
        if benchmark:
            self._launch(dw, dx, y, 4)
            y.fill_(SENTINEL)
            torch.xpu.synchronize()
        native_us = self._launch(dw, dx, y, count)
        host = buf.cpu()
        got = host[GUARD:GUARD + m]
        self.assertTrue(torch.equal(got, expected), f"M={m}, K={k}, offsets={offsets}")
        self.assertTrue(torch.all(host[:GUARD] == SENTINEL).item())
        self.assertTrue(torch.all(host[GUARD + m:] == SENTINEL).item())
        self.assertTrue(torch.equal(dw.cpu(), w))
        self.assertTrue(torch.equal(dx.cpu(), x))
        if benchmark:
            self._compare_torch(dw, dx, expected, native_us, count)
        return got

    def _compare_torch(self, w, x, expected, native_us, count):
        torch = self.torch
        wide_w = torch.empty_like(w, dtype=torch.int32)
        wide_x = torch.empty_like(x, dtype=torch.int32)
        products = torch.empty_like(wide_w)
        result = torch.empty(w.size(0), device=w.device, dtype=torch.int32)

        def baseline():
            wide_w.copy_(w)
            wide_x.copy_(x)
            torch.mul(wide_w, wide_x, out=products)
            torch.sum(products, dim=1, dtype=torch.int32, out=result)

        for _ in range(4):
            baseline()
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            baseline()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)
        self.assertEqual(result.dtype, torch.int32)
        self.assertEqual(result.device, w.device)
        self.assertTrue(torch.equal(result.cpu(), expected))
        self.assertTrue(math.isfinite(native_us))
        self.assertGreater(native_us, 0)
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(torch_us, 0)
        print(f"DG2 M={w.size(0)} K={w.size(1)} n={count} mean us/op "
              f"ESIMD={native_us:.2f} torch XPU INT32 cast+mul+sum={torch_us:.2f}",
              flush=True)

    def test_single_column_signed_extremes(self):
        torch = self.torch
        w = torch.tensor([[-128], [127], [-1], [0], [1]], dtype=torch.int8)
        neg = self._check(w, torch.tensor([-128], dtype=torch.int8))
        pos = self._check(w, torch.tensor([127], dtype=torch.int8))
        self.assertEqual(neg.tolist(), [16384, -16256, 128, 0, -128])
        self.assertEqual(pos.tolist(), [-16256, 16129, -127, 0, 127])

    def test_single_row_short_widths(self):
        for k in (1, 2, 3, 15, 16, 17, 31, 32, 33, 48, 63):
            with self.subTest(k=k):
                self._check(*self._random(1, k))

    def test_exact_block_and_group_boundaries(self):
        for m in (7, 8, 9, 16, 33):
            with self.subTest(m=m):
                self._check(*self._random(m, 64))

    def test_odd_rows_k100(self):
        self._check(*self._random(33, 100))

    def test_all_block_remainders_with_unaligned_inputs(self):
        for tail in range(64):
            with self.subTest(tail=tail):
                self._check(*self._random(17, 128 + tail), offsets=(1, 3))

    def test_full_byte_domain(self):
        torch = self.torch
        x = torch.arange(-128, 128).to(torch.int8)
        w = torch.stack((x, x.flip(0), torch.ones_like(x), torch.zeros_like(x)))
        got = self._check(w, x)
        self.assertEqual(got[0].item(), sum(i * i for i in range(-128, 128)))
        self.assertLess(got[1].item(), 0)
        self.assertEqual(got[2].item(), -128)
        self.assertEqual(got[3].item(), 0)

    def test_last_column_impulse(self):
        torch = self.torch
        w, x = self._random(33, 4097)
        x.zero_()
        x[-1] = -128
        w[:, -1] = torch.arange(-16, 17, dtype=torch.int8)
        got = self._check(w, x, offsets=(4097, 4099))
        self.assertTrue(torch.equal(got, w[:, -1].int() * -128))

    def test_random_large_k(self):
        for k in (4095, 4096, 32768):
            with self.subTest(k=k):
                self._check(*self._random(33, k))

    def test_max_test_width_extremes(self):
        torch = self.torch
        x = torch.full((32768,), -128, dtype=torch.int8)
        w = torch.stack((x, torch.full_like(x, 127), torch.ones_like(x)))
        got = self._check(w, x)
        self.assertEqual(got[0].item(), 1 << 29)
        self.assertEqual(got[1].item(), -16256 * 32768)
        self.assertEqual(got[2].item(), -128 * 32768)

    def test_low_bits_above_fp32_precision(self):
        torch = self.torch
        k = 32767
        x = torch.full((k,), -128, dtype=torch.int8)
        x[-1] = 1
        w = x.repeat(2, 1)
        w[1, -1] = -1
        got = self._check(w, x)
        self.assertEqual(got[0].item(), (k - 1) * 16384 + 1)
        self.assertEqual(got[1].item(), (k - 1) * 16384 - 1)
        self.assertEqual((got[0] - got[1]).item(), 2)

    def test_pipeline_vs_torch_xpu(self):
        self._check(*self._random(1024, 4096), benchmark=True)

    def test_extended_endpoint_formulas(self):
        torch = self.torch
        for m, k in ((1, 1), (7, 63), (8, 64), (9, 65), (33, 1000), (17, 32768)):
            for a, b in ((127, 127), (127, -128), (-128, 127), (-128, -128)):
                with self.subTest(m=m, k=k, weight=a, vector=b):
                    w = torch.full((m, k), a, dtype=torch.int8)
                    x = torch.full((k,), b, dtype=torch.int8)
                    got = self._check(w, x)
                    self.assertEqual(got.tolist(), [k * a * b] * m)

    def test_extended_unit_impulses(self):
        torch = self.torch
        m, k = 33, 147
        w, _ = self._random(m, k)
        for j in (0, 3, 4, 15, 16, 63, 64, 127, 128, 143, 144, k - 1):
            with self.subTest(j=j):
                x = torch.zeros(k, dtype=torch.int8)
                x[j] = 1
                got = self._check(w, x, offsets=(3, 1))
                self.assertTrue(torch.equal(got, w[:, j].int()))

    def test_extended_random_odd_shapes(self):
        rng = random.Random(713)
        # Sample without replacement and keep the even width as an extra case.
        widths = [1, 17, *rng.sample(range(19, 4096, 2), 98), 1000]
        for k in widths:
            m = rng.randrange(1, 128, 2)
            with self.subTest(m=m, k=k):
                self._check(*self._random(m, k))

    def test_extended_alternating_pointers(self):
        torch = self.torch
        rng = torch.Generator().manual_seed(997)
        # Keep every input and destination alive until the entire queue drains.
        # The two shapes also alternate the scalar arguments and group count.
        pairs = 50
        banks = []
        for m, k in ((7, 17), (33, 1000)):
            w = torch.randint(-128, 128, (pairs, m, k), dtype=torch.int8, generator=rng)
            x = torch.randint(-128, 128, (pairs, k), dtype=torch.int8, generator=rng)
            buf = torch.full((pairs, m + 2 * GUARD), SENTINEL, device="xpu", dtype=torch.int32)
            banks.append((w, x, w.to("xpu"), x.to("xpu"), buf))

        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        before = self._stats()
        codes = []
        for i in range(pairs):
            for _, _, dw, dx, buf in banks:
                gx = self._stage_args(dw[i], dx[i], buf[i, GUARD:-GUARD])
                codes.append(self.lib.a770_lb_launch(queue, self.handle, gx))
        torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(codes, [0] * 100, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, 100)
        self.assertEqual(after.errors_total, before.errors_total)
        for w, x, dw, dx, buf in banks:
            expected = (w.long() * x.long().unsqueeze(1)).sum(dim=2).int()
            host = buf.cpu()
            self.assertTrue(torch.equal(host[:, GUARD:-GUARD], expected))
            self.assertTrue(torch.all(host[:, :GUARD] == SENTINEL).item())
            self.assertTrue(torch.all(host[:, -GUARD:] == SENTINEL).item())
            self.assertTrue(torch.equal(dw.cpu(), w))
            self.assertTrue(torch.equal(dx.cpu(), x))

    def test_extended_fp16_throughput_and_accuracy(self):
        torch = self.torch
        m, k, count = 1024, 4096, 128
        # Limit magnitudes so FP16 shows rounding without overflowing to inf.
        rng = torch.Generator().manual_seed(183)
        w = torch.randint(-8, 9, (m, k), dtype=torch.int8, generator=rng)
        x = torch.randint(-8, 9, (k,), dtype=torch.int8, generator=rng)
        ref = (w.long() * x.long()).sum(dim=1)
        self.assertLessEqual(ref.abs().max().item(), torch.finfo(torch.float16).max)
        dw, dx = w.to("xpu"), x.to("xpu")
        buf = torch.full((m + 2 * GUARD,), SENTINEL, device="xpu", dtype=torch.int32)
        y = buf[GUARD:-GUARD]
        w16, x16 = dw.half(), dx.half().view(k, 1)
        y16 = torch.empty((m, 1), device="xpu", dtype=torch.float16)

        self._launch(dw, dx, y, 4)
        y.fill_(SENTINEL)
        for _ in range(4):
            torch.mm(w16, x16, out=y16)
        torch.xpu.synchronize()
        native_us = self._launch(dw, dx, y, count)
        start = time.perf_counter_ns()
        for _ in range(count):
            torch.mm(w16, x16, out=y16)
        torch.xpu.synchronize()
        fp16_us = (time.perf_counter_ns() - start) / (1000 * count)

        host = buf.cpu()
        got = host[GUARD:-GUARD]
        self.assertTrue(torch.equal(got, ref.int()))
        self.assertTrue(torch.all(host[:GUARD] == SENTINEL).item())
        self.assertTrue(torch.all(host[-GUARD:] == SENTINEL).item())
        half = y16[:, 0].cpu()
        self.assertEqual(half.dtype, torch.float16)
        self.assertEqual(half.shape, ref.shape)
        self.assertTrue(torch.isfinite(half).all().item())
        error = half.double() - ref.double()
        rel_l2 = (error.norm() / ref.double().norm()).item()
        for elapsed in (native_us, fp16_us):
            self.assertTrue(math.isfinite(elapsed))
            self.assertGreater(elapsed, 0)
        ops = 2 * m * k
        print(f"DG2 M={m} K={k} n={count} mean us/op vs CPU INT64 reference\n"
              f"  ESIMD {native_us:.2f} us, {ops / (native_us * 1000):.2f} GOP/s, "
              f"max_abs={(got.long() - ref).abs().max().item()}\n"
              f"  torch XPU FP16 {fp16_us:.2f} us, {ops / (fp16_us * 1000):.2f} GFLOP/s, "
              f"max_abs={error.abs().max().item():g}, rel_L2={rel_l2:.6g}, "
              f"inexact={error.count_nonzero().item()}/{m}", flush=True)


if __name__ == "__main__":
    unittest.main()
