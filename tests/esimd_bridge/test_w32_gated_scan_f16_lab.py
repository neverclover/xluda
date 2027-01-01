r"""DG2 ESIMD gated scan lab for contiguous FP16 matrices [seq_len, channels].

The ABI is (a, x, out, seq_len, channels). With bx=1, gx=ceil(channels/16),
a work-item scans up to 16 independent channels, masking the last partial
vector. Starting from zero, h = float(a[t]) * h + float(x[t]) stays in FP32
registers. Only out[t] is rounded to half. All positive int32 widths work.

Run from the worktree root with xpu-daily, the deployed DLL directory on PATH,
and bytecode writes disabled. Compile outside the GPU lock after vcvars64.bat
    import sys
    sys.path.insert(0, "tests/esimd_bridge")
    import test_w32_gated_scan_f16_lab as lab
    lab.ensure_compiled()
Then run the same interpreter under gpu_lock.py with these arguments
    -B -m unittest discover -s tests/esimd_bridge -p test_w32_gated_scan_f16_lab.py -v
Append -k test_scan_ to run only the five extended checks. These cover zero
gates across all finite FP16 encodings, unit gates against FP32 cumsum,
the closed-form impulse response, all 15 tail sizes and handle reuse.
The reuse test queues 30 different [50, 1025] inputs on one kernel handle
and times the same 30 scans with a 50-step Python loop on XPU. Each timing
includes one batch synchronization. Both sets of outputs are checked against
independent CPU recurrences after timing. One A770 batch measured 80.95 us/scan
for ESIMD including rebinding and 7047.80 us/scan for the Python XPU loop.
The source digest and all build outputs stay in kernels_lab/w32_gated_scan_f16.

One A770 run on [128, 4096] took 83.09 us/scan for ESIMD and 11292.92 us/scan
for eager torch XPU (FP32 state, addcmul and FP16 copy per row). Both used
preallocated buffers and three warmups. Times include host submission and
one final synchronization per batch of 100 scans, with no per-scan waits.
"""

import ctypes as C
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/esimd_kernels/w32_gated_scan_f16.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_gated_scan_f16")
SPEC_SIG = "pppii"
SPEC_BX = 1
GX_DIV = 16


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Build the single DG2 image on a cache miss, without importing torch."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    sidecar = LAB / "source.sha256"
    zebin = LAB / f"{SOURCE.stem}.zebin"
    if (zebin.is_file() and sidecar.is_file()
            and sidecar.read_text(encoding="ascii").strip() == digest):
        return zebin

    LAB.mkdir(parents=True, exist_ok=True)
    tools = _load_module("_scan_build_tools", ROOT / "scripts/build_esimd_kernels.py")
    build_env = dict(os.environ, TEMP=str(LAB), TMP=str(LAB))

    def run(*cmd):
        subprocess.run(cmd, cwd=LAB, env=build_env, check=True, timeout=300)

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tools.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tools.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tools.CLIB_DIR.glob("libsycl-*.bc"))
    if not libs:
        raise FileNotFoundError("Missing SYCL device libraries")
    run(tools.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")

    table = LAB / "postlink.table"
    run(tools.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    modules = [line.split("|")[0] for line in table.read_text(encoding="utf-8").splitlines()
               if line and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected one ESIMD module, got {modules}")
    spv = LAB / "mod0.spv"
    run(tools.LLVM_SPIRV, LAB / modules[0], "-o", spv, *tools.SPIRV_FLAGS)
    base = LAB / f"{SOURCE.stem}_native"
    run(tools.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    image = base.with_suffix(".bin")
    if image.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a DG2 ELF image")
    image.replace(zebin)
    sidecar.write_text(digest + "\n", encoding="ascii")
    return zebin


class _NativeStats(C.Structure):
    _fields_ = [(field, C.c_uint64) for field in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


def _reference(a, x):
    """Independent CPU recurrence, with one final conversion of the history."""
    h = torch.zeros(a.size(1), dtype=torch.float32)
    history = []
    for gate, value in zip(a.float().unbind(), x.float().unbind()):
        h = gate * h + value
        history.append(h)
    return torch.stack(history).half()


def _inputs(steps, channels, *, amplify=False):
    rng = torch.Generator().manual_seed(steps * 65537 + channels)
    a = torch.rand((steps, channels), generator=rng)
    if amplify:
        a = 1.04 + 0.02 * a
    x = torch.randn((steps, channels), generator=rng) * 0.25
    return a.half(), x.half()


class TestW32GatedScanF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        blob = ensure_compiled().read_bytes()
        # The DLL runtime check resolves sycl8.dll from the loaded torch runtime.
        import torch
        check = cls()
        check.assertTrue(torch.xpu.is_available())
        es = _load_module("_scan_esimd_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        # _native_lib binds handles and USM pointers at full width.
        lib = cls.lib = es._native_lib()
        check.assertIsNotNone(lib, es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_NativeStats)]
        lib.a770_lb_get_stats.restype = None

        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        sample = torch.empty(1, dtype=torch.float16, device="xpu")
        rt = es._rt()
        check.assertIsNotNone(rt)
        qptr, ze_ctx, _, _ = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        check.assertEqual(qptr, torch.xpu.current_stream().sycl_queue)
        check.assertTrue(ze_ctx)
        check.assertTrue(ze_dev)

        sizes = (C.c_uint32 * len(SPEC_SIG))(*(8 if k == "p" else 4 for k in SPEC_SIG))
        st = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(SPEC_SIG), SPEC_BX, C.byref(st),
        )
        check.assertIsNotNone(handle, lib.a770_lb_get_last_error())
        cls.kernel = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        check.assertEqual(st.value, 0)
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        num_args = lib.a770_lb_kernel_properties(
            cls.kernel, C.byref(local), C.byref(private), C.byref(spill)
        )
        check.assertEqual(num_args, len(SPEC_SIG))
        check.assertEqual(spill.value, 0)
        check.assertEqual(local.value, 0)
        base = lib.a770_lb_arg_storage(cls.kernel)
        check.assertIsNotNone(base)
        cls.args = []
        for i, kind in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            check.assertEqual(lib.a770_lb_arg_offset(cls.kernel, i, C.byref(offset)), 0)
            ctype = C.c_uint64 if kind == "p" else C.c_int32
            cls.args.append(ctype.from_address(base + offset.value))

    def _stats(self):
        stats = _NativeStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, a, x, out, repeats=1):
        steps, channels = x.shape
        self.assertGreater(steps, 0)
        self.assertGreater(channels, 0)
        self.assertLess(steps, 1 << 31)
        self.assertLess(channels, 1 << 31)
        self.assertEqual(x.device.type, "xpu")
        self.assertNotEqual(out.data_ptr(), a.data_ptr())
        self.assertNotEqual(out.data_ptr(), x.data_ptr())
        for matrix in (a, x, out):
            self.assertEqual(matrix.shape, x.shape)
            self.assertEqual(matrix.device, x.device)
            self.assertEqual(matrix.dtype, torch.float16)
            self.assertTrue(matrix.is_contiguous())
        values = (a.data_ptr(), x.data_ptr(), out.data_ptr(), steps, channels)
        for arg, value in zip(self.args, values, strict=True):
            arg.value = value
        gx = (channels + GX_DIV - 1) // GX_DIV
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch
        before = self._stats()
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        codes = [launch(qptr, self.kernel, gx) for _ in range(repeats)]
        torch.xpu.synchronize()
        elapsed = (time.perf_counter_ns() - start) / (1000 * repeats)
        after = self._stats()
        self.assertEqual(codes, [0] * repeats, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, repeats)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed

    def _check_output(self, out, expected):
        self.assertEqual(out.shape, expected.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.device.type, "xpu")
        actual = out.cpu()
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=0)
        error = (actual.float() - expected.float()).norm()
        self.assertLessEqual(error.item() / max(expected.float().norm().item(), 1e-12), 2e-2)
        return actual

    def _scan(self, a, x):
        a_dev, x_dev = a.to("xpu"), x.to("xpu")
        out = torch.full_like(x_dev, math.nan)
        self._launch(a_dev, x_dev, out)
        actual = self._check_output(out, _reference(a, x))
        self.assertTrue(torch.equal(actual[0], x[0]))
        return actual

    def _decay_cases(self, steps):
        for channels in (48, 100, 257):
            with self.subTest(steps=steps, channels=channels):
                a, x = _inputs(steps, channels)
                self.assertGreaterEqual(a.min().item(), 0)
                self.assertLessEqual(a.max().item(), 1)
                self._scan(a, x)

    def test_single_row(self):
        self._decay_cases(1)

    def test_seven_rows(self):
        self._decay_cases(7)

    def test_medium_decay(self):
        self._decay_cases(128)

    def test_long_decay(self):
        self._decay_cases(512)

    def test_amplification(self):
        for steps, channels in ((7, 48), (17, 100), (31, 257)):
            with self.subTest(steps=steps, channels=channels):
                a, x = _inputs(steps, channels, amplify=True)
                self.assertGreater(a.min().item(), 1.03)
                self.assertLess(a.max().item(), 1.07)
                self._scan(a, x)

    def test_fp32_state_survives_output_rounding(self):
        # At 1.0 each increment is 1/4 of a half ULP. Feeding back the
        # output would keep the entire scan at 1.0, even on the tail lane.
        a = torch.ones((512, 17), dtype=torch.float16)
        x = torch.full_like(a, 2**-12)
        x[0] = 1
        out = self._scan(a, x)
        self.assertTrue(torch.equal(out[1], out[0]))
        self.assertEqual(out[4, 0].item(), 1 + 2**-10)
        self.assertEqual(out[256, -1].item(), 1.0625)
        self.assertTrue(torch.all(out[-1] == 1.125).item())

    def test_reset_gates(self):
        a, x = _inputs(13, 33)
        a[4] = 0
        a[9, ::2] = 0
        out = self._scan(a, x)
        self.assertTrue(torch.equal(out[4], x[4]))
        self.assertTrue(torch.equal(out[9, ::2], x[9, ::2]))
        self.assertFalse(torch.equal(out[9, 1::2], x[9, 1::2]))

    def test_channel_isolation(self):
        x = torch.zeros((11, 65), dtype=torch.float16)
        x[1, 15], x[3, 16], x[5, 64] = 1, -2, 4
        out = self._scan(torch.full_like(x, 0.5), x)
        self.assertEqual(torch.count_nonzero(out).item(), 10 + 8 + 6)
        self.assertEqual(out[10, 15].item(), 2**-9)
        self.assertEqual(out[10, 16].item(), -(2**-6))
        self.assertEqual(out[10, 64].item(), 2**-3)

    def test_guarded_odd_offsets(self):
        # Offsets are in half elements. Inputs and output start on different
        # two-byte boundaries beyond 128 KiB, including full and masked loads.
        for channels in (1, 2, 7, 15, 16, 17, 31, 32, 63, 64, 65, 257):
            with self.subTest(channels=channels):
                a, x = _inputs(9, channels)
                size = x.numel()
                prefix = 65537
                sentinel = -12304
                buf = torch.full((prefix + size + 4099,), sentinel, dtype=x.dtype)
                gate, value, result = (buf.to("xpu") for _ in range(3))
                a_dev = gate[prefix + 2:prefix + 2 + size].view_as(a)
                x_dev = value[prefix + 4:prefix + 4 + size].view_as(x)
                out = result[prefix:prefix + size].view_as(x)
                a_dev.copy_(a)
                x_dev.copy_(x)
                self.assertEqual(out.data_ptr() - result.data_ptr(), 2 * prefix)
                self._launch(a_dev, x_dev, out)
                self._check_output(out, _reference(a, x))
                readback = result.cpu()
                self.assertTrue(torch.equal(readback[:prefix], buf[:prefix]))
                self.assertTrue(torch.equal(readback[prefix + size:], buf[prefix + size:]))
                self.assertTrue(torch.equal(a_dev.cpu(), a))
                self.assertTrue(torch.equal(x_dev.cpu(), x))

    def test_pipelined_timing(self):
        steps, channels, repeats = 128, 4096, 100
        a, x = _inputs(steps, channels)
        expected = _reference(a, x)
        a_dev, x_dev = a.to("xpu"), x.to("xpu")
        out = torch.full_like(x_dev, math.nan)
        baseline = torch.full_like(out, math.nan)
        state = torch.empty(channels, dtype=torch.float32, device=x_dev.device)
        rows = tuple(zip(a_dev.unbind(), x_dev.unbind(), baseline.unbind()))

        def torch_scan():
            state.zero_()
            for gate, value, dest in rows:
                torch.addcmul(value, gate, state, out=state)
                dest.copy_(state)

        self._launch(a_dev, x_dev, out, 3)
        self._check_output(out, expected)
        for _ in range(3):
            torch_scan()
        torch.xpu.synchronize()
        self._check_output(baseline, expected)

        out.fill_(math.nan)
        native_us = self._launch(a_dev, x_dev, out, repeats)
        self._check_output(out, expected)
        baseline.fill_(math.nan)
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(repeats):
            torch_scan()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * repeats)
        self._check_output(baseline, expected)
        self.assertTrue(math.isfinite(native_us))
        self.assertGreater(native_us, 0)
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(torch_us, 0)
        print(f"\nGated scan FP16 [{steps}, {channels}], {repeats} scans/batch, "
              f"ESIMD {native_us:.2f} us/scan, torch XPU addcmul {torch_us:.2f} us/scan",
              flush=True)

    def test_scan_zero_gates(self):
        # All finite half encodings, including subnormals and both signed zeros.
        bits = torch.arange(-32768, 32768, dtype=torch.int32).short()
        values = bits.view(torch.float16)
        x = values[torch.isfinite(values)].reshape(2048, 31)
        actual = self._scan(torch.zeros_like(x), x)
        self.assertTrue(torch.equal(actual, x))

    def test_scan_unit_gates_cumsum(self):
        # Every partial sum of these dyadic values is exact in FP32.
        rng = torch.Generator().manual_seed(712)
        x = torch.randint(-256, 257, (512, 257), generator=rng).float().div_(256).half()
        actual = self._scan(torch.ones_like(x), x)
        prefix = torch.cumsum(x, dim=0, dtype=torch.float32).half()
        torch.testing.assert_close(actual, prefix, atol=0, rtol=0)

    def test_scan_impulse_response(self):
        steps, channels = 64, 37
        gates = torch.linspace(0.875, 0.99609375, channels).half()
        a = gates.expand(steps, -1).contiguous()
        x = torch.zeros_like(a)
        x[0] = 1
        actual = self._scan(a, x)
        t = torch.arange(steps, dtype=torch.float64)[:, None]
        expected = gates.double().pow(t).half()
        torch.testing.assert_close(actual, expected, atol=0, rtol=2**-10)
        self.assertTrue(torch.all(actual[1:] < actual[:-1]).item())

    def test_scan_adjacent_row_boundaries(self):
        # The first vector integrates positive tags. The last 16 columns
        # reset to negative tags, unique to each (row, column) pair.
        steps, guard = 19, 4097
        row = torch.arange(1, steps + 1)[:, None]
        lane = torch.arange(GX_DIV)[None, :]
        for tail in range(1, GX_DIV):
            with self.subTest(tail=tail):
                channels = 2 * GX_DIV + tail
                x = torch.zeros((steps, channels), dtype=torch.float16)
                x[:, :GX_DIV] = row + lane
                x[:, -GX_DIV:] = -(row * GX_DIV + lane)
                a = torch.zeros_like(x)
                a[:, :GX_DIV] = 1
                buf = torch.full((2 * guard + x.numel(),), 12304, dtype=x.dtype, device="xpu")
                buf[-guard:].fill_(-12304)
                out = buf[guard:-guard].view_as(x)
                out.fill_(math.nan)
                a_dev, x_dev = a.to("xpu"), x.to("xpu")
                self._launch(a_dev, x_dev, out)
                actual = self._check_output(out, _reference(a, x))
                heads = x[:, :GX_DIV].float().cumsum(0).half()
                self.assertTrue(torch.equal(actual[:, :GX_DIV], heads))
                self.assertTrue(torch.equal(actual[:, -GX_DIV:], x[:, -GX_DIV:]))
                self.assertEqual(torch.count_nonzero(actual[:, GX_DIV:-GX_DIV]).item(), 0)
                red = buf.cpu()
                self.assertTrue(torch.all(red[:guard] == 12304).item())
                self.assertTrue(torch.all(red[-guard:] == -12304).item())

    def test_scan_reuse_handle(self):
        count, steps, channels = 30, 50, 1025
        shape = (count, steps, channels)
        rng = torch.Generator().manual_seed(3050)
        a = torch.rand(shape, generator=rng).half()
        x = torch.randn(shape, generator=rng).mul_(0.25).half()
        expected = [_reference(gates, values) for gates, values in zip(a, x)]
        a_dev, x_dev = a.to("xpu"), x.to("xpu")
        out = torch.full_like(x_dev, math.nan)
        baseline = torch.full_like(out, math.nan)

        # Keep all 30 sets of buffers alive until both batches have drained.
        bindings = [(g.data_ptr(), v.data_ptr(), dst.data_ptr(), steps, channels)
                    for g, v, dst in zip(a_dev, x_dev, out)]
        rows = [tuple(zip(g, v, dst)) for g, v, dst in zip(a_dev, x_dev, baseline)]
        state = torch.empty(channels, dtype=torch.float32, device=x_dev.device)

        def python_scan(scan_rows):
            state.zero_()
            for gate, value, dest in scan_rows:
                torch.addcmul(value, gate, state, out=state)
                dest.copy_(state)

        self._launch(a_dev[0], x_dev[0], out[0])
        python_scan(rows[0])
        out.fill_(math.nan)
        baseline.fill_(math.nan)
        torch.xpu.synchronize()

        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        gx = (channels + GX_DIV - 1) // GX_DIV
        launch = self.lib.a770_lb_launch
        codes = []
        before = self._stats()
        start = time.perf_counter_ns()
        for values in bindings:
            for arg, value in zip(self.args, values, strict=True):
                arg.value = value
            codes.append(launch(qptr, self.kernel, gx))
        torch.xpu.synchronize()
        native_us = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        self.assertEqual(after.kernels_created, before.kernels_created)
        self.assertEqual(after.kernels_destroyed, before.kernels_destroyed)

        start = time.perf_counter_ns()
        for scan_rows in rows:
            python_scan(scan_rows)
        torch.xpu.synchronize()
        python_us = (time.perf_counter_ns() - start) / (1000 * count)
        for i, reference in enumerate(expected):
            with self.subTest(scan=i):
                actual = self._check_output(out[i], reference)
                self.assertTrue(torch.equal(actual[0], x[i, 0]))
                self._check_output(baseline[i], reference)
        for elapsed in (native_us, python_us):
            self.assertTrue(math.isfinite(elapsed))
            self.assertGreater(elapsed, 0)
        print(f"\n{count} distinct [{steps}, {channels}] scans, one handle, "
              f"ESIMD {native_us:.2f} us/scan ({1e6 / native_us:.0f} scans/s), "
              f"Python loop on XPU {python_us:.2f} us/scan ({1e6 / python_us:.0f} scans/s)",
              flush=True)


if __name__ == "__main__":
    unittest.main()
