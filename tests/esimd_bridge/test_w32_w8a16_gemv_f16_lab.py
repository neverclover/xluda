"""DG2 W8A16 GEMV lab. Call ensure_compiled() on the CPU before taking
gpu_lock.py. Inside the lock run the following from the worktree root.

    python -B -m unittest discover -s tests/esimd_bridge -p test_w32_w8a16_gemv_f16_lab.py -v

Append -k test_stress_ to select the five stress tests. The 50-case sweep
checks all output slices after reusing the same native handle. The throughput
test measures peak extra bytes tracked by the Torch XPU allocator above
resident inputs and outputs. It excludes driver and device-private storage.

Flat ABI "ppppiii" takes (const int8_t* w, const float* scales,
const sycl::half* x, float* y, int M, int K, int group_size). Arrays are
contiguous. Row m uses K signed bytes and K // group_size FP32 scales.
The FP16 vector has length K. Both the accumulation and y[M] are FP32.
M >= 1, K > 0, group_size in {32, 64, 128}, K % group_size == 0.
Launch bx = 16 and gx = ceil(M / 16), with one ESIMD work-item per row.

One A770 run with M=1001, K=4096 and group_size=64 averaged 152.36 us for
ESIMD and 481.46 us for Torch XPU dequantization plus FP32 matmul (3.16x).
Each time includes host submission and one final sync for 120 calls after
five warmups. Timings vary with system load.
"""

import ctypes as C
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "w32_w8a16_gemv_f16"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_w8a16_gemv_f16")
SPEC_SIG = "ppppiii"
SPEC_BX = 16
GX_DIV = SPEC_BX


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Cache only the standalone DG2 image. No torch or device initialization."""
    image = LAB / (STEM + ".zebin")
    sidecar = LAB / "source.sha256"
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if image.is_file() and sidecar.is_file() and sidecar.read_text("ascii").strip() == digest:
        return image

    tools = _load_module("_w32_gemv_tools", ROOT / "scripts" / "build_esimd_kernels.py")
    LAB.mkdir(parents=True, exist_ok=True)
    # A private working directory prevents a failed stage from reusing stale
    # post-link modules or a stale .bin on a later cache miss.
    with tempfile.TemporaryDirectory(dir=LAB) as scratch:
        work = Path(scratch)

        def run(*args):
            subprocess.run(args, cwd=work, check=True, timeout=300)

        bc0, bc1, bc2 = (work / f"step{i}.bc" for i in range(3))
        run(tools.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
            "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
        run(tools.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
        libs = sorted(tools.CLIB_DIR.glob("libsycl-*.bc"))
        run(tools.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
        table = work / "postlink.table"
        run(tools.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
            "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
            "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
            "-split-esimd", "-lower-esimd", "-out-dir", work, "-o", table.name, bc2)
        rows = [line.split("|")[0] for line in table.read_text("utf-8").splitlines()
                if line.strip() and not line.startswith("[")]
        if len(rows) != 1:
            raise RuntimeError(f"expected one ESIMD module, got {rows}")
        spv = work / "mod0.spv"
        run(tools.LLVM_SPIRV, work / rows[0], "-o", spv, *tools.SPIRV_FLAGS)
        base = work / (STEM + "_native")
        run(tools.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
            "-output", base, "-output_no_suffix")
        binary = base.with_suffix(".bin")
        if binary.read_bytes()[:4] != b"\x7fELF":
            raise RuntimeError("ocloc did not produce a DG2 ELF image")
        binary.replace(image)
        sidecar.write_text(digest + "\n", encoding="ascii")
    return image


class _NativeStats(C.Structure):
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


def _random_inputs(m, k, group):
    rng = torch.Generator().manual_seed(11 * m + 17 * k + group)
    w = torch.randint(-128, 128, (m, k), dtype=torch.int8, generator=rng)
    scales = (torch.rand((m, k // group), generator=rng) + 0.125) / 64
    x = torch.randn(k, generator=rng).half()
    return w, scales, x


def _reference(w, scales, x, group):
    weights = w.float() * scales.repeat_interleave(group, dim=1)
    return torch.matmul(weights, x.float())


class TestW8A16GemvF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        image = ensure_compiled()
        import torch

        es = _load_module("_w32_gemv_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        lib = cls.lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        # The shim already binds the kernel and queue handles as void pointers.
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_NativeStats)]
        lib.a770_lb_get_stats.restype = None
        sample = torch.empty(1, device="xpu")
        rt = es._rt()
        _qptr, ze_ctx, _nat, is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        blob = image.read_bytes()
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(8 if t == "p" else 4 for t in SPEC_SIG))
        st = C.c_int32()
        h = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(sizes), SPEC_BX, C.byref(st),
        )
        if not h or st.value:
            raise RuntimeError(f"create_kernel rc={st.value} {lib.a770_lb_get_last_error()!r}")
        cls.kernel = C.c_void_p(h)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        nargs = lib.a770_lb_kernel_properties(
            cls.kernel, C.byref(local), C.byref(private), C.byref(spill)
        )
        checks = cls()
        checks.assertEqual(nargs, len(SPEC_SIG), "numKernelArgs")
        checks.assertEqual(spill.value, 0, "spillMemSize")
        base = lib.a770_lb_arg_storage(cls.kernel)
        checks.assertIsNotNone(base)
        cls.args = []
        arg_types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        for i, kind in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            rc = lib.a770_lb_arg_offset(cls.kernel, i, C.byref(offset))
            checks.assertEqual(rc, 0)
            cls.args.append(arg_types[kind].from_address(base + offset.value))
        print(f"DG2 {STEM} args={nargs} spill={spill.value} bx={SPEC_BX} immediate={is_imm}")

    def _stats(self):
        stats = _NativeStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch_batch(self, w, scales, x, y, group, count=1):
        m, k = w.shape
        # The raw L0 argument slots carry addresses without tensor metadata.
        self.assertGreater(m, 0)
        self.assertGreater(k, 0)
        self.assertIn(group, (32, 64, 128))
        self.assertEqual(k % group, 0)
        self.assertEqual(w.dtype, torch.int8)
        self.assertEqual(scales.dtype, torch.float32)
        self.assertEqual(scales.shape, (m, k // group))
        self.assertEqual(x.dtype, torch.float16)
        self.assertEqual(x.shape, (k,))
        self.assertEqual(y.dtype, torch.float32)
        self.assertEqual(y.shape, (m,))
        self.assertEqual(y.device.type, "xpu")
        self.assertTrue(all(t.device == y.device for t in (w, scales, x)))
        self.assertTrue(all(t.is_contiguous() for t in (w, scales, x, y)))
        values = (w.data_ptr(), scales.data_ptr(), x.data_ptr(), y.data_ptr(), m, k, group)
        for ref, value in zip(self.args, values, strict=True):
            ref.value = value
        gx = (m + GX_DIV - 1) // GX_DIV
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(qptr, self.kernel, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = time.perf_counter_ns() - start
        after = self._stats()
        for rc in codes:
            self.assertEqual(rc, 0, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed / (1000 * count)

    def _check(self, w, scales, x, group):
        m = w.shape[0]
        expected = _reference(w, scales, x, group)
        dw, ds, dx = (t.to("xpu") for t in (w, scales, x))
        guard = 4099
        sentinel = -98765.25
        storage = torch.full((guard + m + guard,), sentinel, dtype=torch.float32, device="xpu")
        y = storage[guard:guard + m]
        y.fill_(float("nan"))
        self._launch_batch(dw, ds, dx, y, group)
        data = storage.cpu()
        self.assertTrue((data[:guard] == sentinel).all().item(), "prefix was overwritten")
        self.assertTrue((data[guard + m:] == sentinel).all().item(), "y[M:] was overwritten")
        actual = data[guard:guard + m]
        self.assertTrue(torch.isfinite(actual).all().item())
        norm = torch.linalg.vector_norm
        rel_l2 = norm(actual - expected).item() / max(norm(expected).item(), 1e-12)
        self.assertLessEqual(rel_l2, 1e-2)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-4)
        return actual, rel_l2

    def test_random_odd_rows(self):
        errors = []
        for group in (32, 64, 128):
            for m, k in ((33, 128), (257, 1024), (1001, 4096)):
                with self.subTest(M=m, K=k, group_size=group):
                    _, error = self._check(*_random_inputs(m, k, group), group)
                    errors.append(error)
        if errors:
            print(f"Random grid max relative L2 = {max(errors):.3g}")

    def test_signed_bytes_minimum_shape(self):
        w = torch.zeros(1, 32, dtype=torch.int8)
        w[0, 0], w[0, -1] = -128, 127
        x = torch.ones(32, dtype=torch.float16)
        x[-1] = -0.5
        y, _ = self._check(w, torch.tensor([[0.25]]), x, 32)
        self.assertEqual(y.item(), (-128 - 127 * 0.5) * 0.25)

    def test_scale_transitions(self):
        for group in (32, 64, 128):
            with self.subTest(group_size=group):
                # Sample both sides of each boundary, including the last K lane.
                k = group * 3
                w = torch.zeros(6, k, dtype=torch.int8)
                w[torch.arange(6), [0, group - 1, group, 2 * group - 1, 2 * group, k - 1]] = 1
                scales = torch.tensor([[0.25, 0.5, 2.0]]).repeat(6, 1)
                x = torch.ones(k, dtype=torch.float16)
                y, _ = self._check(w, scales, x, group)
                self.assertEqual(y.tolist(), [0.25, 0.25, 0.5, 0.5, 2.0, 2.0])

    def test_workgroup_edges_and_row_stride(self):
        for m in (15, 16, 17):
            with self.subTest(M=m):
                w = torch.ones(m, 320, dtype=torch.int8)
                scales = torch.arange(m * 5, dtype=torch.float32).view(m, 5)
                x = torch.ones(320, dtype=torch.float16)
                y, _ = self._check(w, scales, x, 64)
                self.assertEqual(y[0].item(), 64 * 10)
                self.assertEqual(y[-1].item(), 64 * (25 * (m - 1) + 10))
                self.assertTrue((y.diff() == 64 * 25).all().item())

    def test_fp32_scales_and_range(self):
        w = torch.ones(3, 32, dtype=torch.int8)
        scales = torch.tensor([[1 + 2**-15], [2**-19], [2048.5]], dtype=torch.float32)
        y, _ = self._check(w, scales, torch.ones(32, dtype=torch.float16), 32)
        self.assertEqual(y[0].item(), 32 + 2**-10)
        self.assertEqual(y[1].item(), 2**-14)
        self.assertGreater(y[2].item(), torch.finfo(torch.float16).max)
        self.assertEqual(y[2].item(), 65552.0)

    def test_fp32_cancellation(self):
        # These three terms land in the same SIMD lane. Half accumulation loses 1/8.
        w = torch.ones(2, 96, dtype=torch.int8)
        w[1].neg_()
        x = torch.zeros(96, dtype=torch.float16)
        x[0], x[32], x[64] = 4096, 0.125, -4096
        y, _ = self._check(w, torch.ones(2, 3), x, 32)
        self.assertEqual(y[0].item(), 0.125)
        self.assertEqual(y[1].item(), -0.125)

    def test_zero_terms(self):
        w, scales, x = _random_inputs(33, 384, 128)
        w[::2].zero_()
        scales[1::2].zero_()
        y, _ = self._check(w, scales, x, 128)
        self.assertEqual(torch.count_nonzero(y).item(), 0)
        w, scales, x = _random_inputs(19, 128, 64)
        y, _ = self._check(w, scales, x.zero_(), 64)
        self.assertEqual(y.abs().max().item(), 0.0)

    def test_offset_inputs_and_relaunch(self):
        w, scales, x = _random_inputs(33, 192, 32)

        def offset_copy(t):
            buf = torch.empty(t.numel() + 1, dtype=t.dtype, device="xpu")
            return buf[1:].view_as(t).copy_(t)

        dw, ds, dx = map(offset_copy, (w, scales, x))
        self.assertEqual(dw.data_ptr() % 4, 1)
        self.assertEqual(dx.data_ptr() % 4, 2)
        y = torch.full((33,), float("nan"), device="xpu")
        self._launch_batch(dw, ds, dx, y, 32)
        first = y.cpu()
        torch.testing.assert_close(first, _reference(w, scales, x, 32), atol=2e-3, rtol=1e-4)
        y.fill_(float("nan"))
        self._launch_batch(dw, ds, dx, y, 32)
        self.assertTrue(torch.equal(y.cpu(), first))
        self.assertTrue(torch.equal(dw.cpu(), w))
        self.assertTrue(torch.equal(ds.cpu(), scales))
        self.assertTrue(torch.equal(dx.cpu(), x))

    def test_pipelined_timing(self):
        m, k, group, count = 1001, 4096, 64, 120
        host = _random_inputs(m, k, group)
        expected = _reference(*host, group)
        w, scales, x = (t.to("xpu") for t in host)
        y = torch.full((m,), float("nan"), device="xpu")
        self._launch_batch(w, scales, x, y, group, count=5)
        torch.testing.assert_close(y.cpu(), expected, atol=2e-3, rtol=1e-4)
        for _ in range(5):
            baseline = _reference(w, scales, x, group)
        torch.xpu.synchronize()
        torch.testing.assert_close(baseline.cpu(), expected, atol=2e-3, rtol=1e-4)

        y.fill_(float("nan"))
        native_us = self._launch_batch(w, scales, x, y, group, count)
        start = time.perf_counter_ns()
        for _ in range(count):
            baseline = _reference(w, scales, x, group)
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)
        self.assertTrue(math.isfinite(native_us))
        self.assertGreater(native_us, 0)
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(torch_us, 0)
        torch.testing.assert_close(y.cpu(), expected, atol=2e-3, rtol=1e-4)
        torch.testing.assert_close(baseline.cpu(), expected, atol=2e-3, rtol=1e-4)
        print(f"A770 M={m} K={k} group={group} n={count} us/call "
              f"ESIMD={native_us:.2f} torch XPU dequant+matmul={torch_us:.2f} "
              f"ratio={torch_us / native_us:.2f}x")

    def test_stress_int8_endpoints(self):
        # Every block is dense, including the last byte of the last row.
        k = 4096
        w = torch.empty((4, k), dtype=torch.int8)
        w[0].fill_(-128)
        w[1].fill_(127)
        w[2, ::2], w[2, 1::2] = -128, 127
        w[3] = w[2].flip(0)
        x = torch.tensor([1.0, -0.5], dtype=torch.float16).repeat(k // 2)
        pairs = k // 2
        exact = torch.tensor([-64.0, 63.5, -191.5, 191.0]) * pairs
        for group in (32, 64, 128):
            with self.subTest(group_size=group):
                y, _ = self._check(w, torch.ones(4, k // group), x, group)
                torch.testing.assert_close(y, exact, atol=0, rtol=0)

    def test_stress_mixed_scale_magnitudes(self):
        # The last two rows isolate the small contribution so a large term
        # cannot hide a rounded or flushed scale in a norm over the whole output.
        scales = torch.tensor([[1e-5, 10.0, 1e-5, 10.0],
                               [10.0, 1e-5, 10.0, 1e-5]]).repeat(2, 1)
        blocks = torch.tensor([[127, 1, 127, 1], [-1, -128, -1, -128],
                               [127, 0, 127, 0], [0, -128, 0, -128]], dtype=torch.int8)
        for group in (32, 64, 128):
            with self.subTest(group_size=group):
                w = blocks.repeat_interleave(group, dim=1)
                x = torch.full((4 * group,), 0.5, dtype=torch.float16)
                y, _ = self._check(w, scales, x, group)
                exact = (blocks.double() * scales.double()).sum(dim=1) * (group * 0.5)
                torch.testing.assert_close(y.double(), exact, atol=0, rtol=1e-6)
                self.assertGreater(y[0].item(), 10.0 * group)
                self.assertLess(y[1].item(), -10.0 * group)

    def test_stress_negative_activation_cancellation(self):
        # The second half cancels the first except for a signed one-byte
        # perturbation. Binary fractions keep the small remainder exact in FP32.
        m, half, group = 33, 2048, 64
        rng = torch.Generator().manual_seed(418)
        left = torch.randint(1, 127, (m, half), generator=rng, dtype=torch.int8)
        w = torch.cat((left, -left), dim=1)
        delta = (torch.arange(m) % 3 - 1).to(torch.int8)
        w[:, -1] += delta
        x = -torch.randint(1, 9, (half,), generator=rng).half().repeat(2) / 8
        scales = torch.full((m, 2 * half // group), 0.25)
        y, _ = self._check(w, scales, x, group)
        residual = delta.float() * x[-1].float() * 0.25
        torch.testing.assert_close(y, residual, atol=0, rtol=0)
        self.assertEqual(y.count_nonzero().item(), 22)

    def test_stress_50_alternating_groups(self):
        rng = torch.Generator().manual_seed(937)
        # Distinct odd row counts in a non-monotonic order exercise both
        # shrinking and growing grids. Keep all destinations live until the end.
        rows = (2 * torch.randperm(257, generator=rng)[:50] + 1).tolist()
        widths = torch.randint(1, 33, (50,), generator=rng).tolist()
        guard, marker = 4099, -123456.5
        stride = max(rows) + guard
        pool = torch.full((len(rows), stride), marker, dtype=torch.float32, device="xpu")
        cases = []
        before = self._stats()
        for i, m in enumerate(rows):
            group = (32, 128, 64)[i % 3]
            k = widths[i] * group
            host = _random_inputs(m, k, group)
            expected = _reference(*host, group)
            w, scales, x = (t.to("xpu") for t in host)
            y = pool[i, :m]
            y.fill_(float("nan"))
            self._launch_batch(w, scales, x, y, group)
            cases.append((m, k, group, expected))

        self.assertEqual(self._stats().launches - before.launches, 50)
        data = pool.cpu()
        errors = []
        for i, (m, k, group, expected) in enumerate(cases):
            with self.subTest(case=i, M=m, K=k, group_size=group):
                self.assertNotEqual(m % 16, 0)
                self.assertTrue((data[i, m:] == marker).all().item())
                actual = data[i, :m]
                torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-4)
                norm = torch.linalg.vector_norm
                error = norm(actual - expected).item() / max(norm(expected).item(), 1e-12)
                self.assertLessEqual(error, 1e-2)
                errors.append(error)
        self.assertEqual(len(errors), 50)
        print(f"50 alternating groups max relative L2 = {max(errors):.3g}")

    def test_stress_pipelined_memory_and_throughput(self):
        m, k, group, count = 2049, 2048, 128, 120
        host = _random_inputs(m, k, group)
        expected = _reference(*host, group)
        w, scales, x = (t.to("xpu") for t in host)
        y = torch.empty(m, device="xpu", dtype=torch.float32)
        baseline = torch.empty_like(y)

        def torch_chain():
            dequant = w.float() * scales.repeat_interleave(group, dim=1)
            torch.matmul(dequant, x.float(), out=baseline)

        self._launch_batch(w, scales, x, y, group, count=5)
        for _ in range(5):
            torch_chain()
        torch.xpu.synchronize()
        for out in (y, baseline):
            torch.testing.assert_close(out.cpu(), expected, atol=2e-3, rtol=1e-4)
            out.fill_(float("nan"))
        torch.xpu.synchronize()

        # Measure live allocation peaks separately, excluding warmups, both
        # preallocated outputs and the allocator's cache of unused blocks.
        torch.xpu.reset_peak_memory_stats()
        resident = torch.xpu.memory_allocated()
        native_us = self._launch_batch(w, scales, x, y, group, count)
        native_peak = torch.xpu.max_memory_allocated() - resident

        torch.xpu.reset_peak_memory_stats()
        resident = torch.xpu.memory_allocated()
        start = time.perf_counter_ns()
        for _ in range(count):
            torch_chain()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)
        torch_peak = torch.xpu.max_memory_allocated() - resident

        for out, latency in ((y, native_us), (baseline, torch_us)):
            torch.testing.assert_close(out.cpu(), expected, atol=2e-3, rtol=1e-4)
            self.assertTrue(math.isfinite(latency))
            self.assertGreater(latency, 0)
        self.assertGreaterEqual(native_peak, 0)
        self.assertGreaterEqual(torch_peak, m * k * y.element_size())
        self.assertLess(native_peak, torch_peak)
        print(f"A770 M={m} K={k} group={group} n={count} "
              f"ESIMD {native_us:.2f} us/call {1e6 / native_us:.0f} calls/s "
              f"peak +{native_peak} B, Torch XPU dequant+matmul "
              f"{torch_us:.2f} us/call {1e6 / torch_us:.0f} calls/s "
              f"peak +{torch_peak} B, ratio={torch_us / native_us:.2f}x")


if __name__ == "__main__":
    unittest.main()
