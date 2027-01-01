"""DG2 lab for fused FP16 column bias + erf GELU.

The single entry takes (const half* x, const half* bias, half* out, int cols,
int rows), in that order. Use contiguous [rows, cols] input and output and
a shared [cols] bias, never a [rows, cols] bias. Both dimensions are positive.
Launch rows groups of 32 work-items. Masked tails allow any column count.
FP32 z = x + bias feeds 0.5*z*(1 + erf(z/sqrt(2))), matching the default
F.gelu. A&S 7.1.26 approximates erf (absolute error bound 1.5e-7) using
the complementary tail directly on the negative side. Only the result
is rounded to FP16.

With the xpu-daily interpreter and deployed launcher on PATH, import this
module and call ensure_compiled() outside the GPU lock. Then under gpu_lock
run python -B -m unittest discover -s tests/esimd_bridge
-p test_w32_bias_gelu_f16_lab.py -v from the worktree root.
Append -k test_stress_ to run just the five stress tests. The mixed-shape
test keeps all 30 destinations live until the final synchronization. The
second pipeline benchmark adds a one-element tail to each 3072-column row.

Two A770 runs on [512, 3072] measured 67.31 and 69.56 us/call for ESIMD
versus 154.02 and 287.95 us/call for eager FP16 F.gelu(x + bias). Each
timing includes 128 calls and one final sync. ESIMD reuses its output.
PyTorch allocates the intermediate sum and output. Timing varies by run.
With [512, 3073] and the same 128-call batch, one stress run measured
63.43 us/call (24.81 Gelem/s) for ESIMD and 124.07 us/call (12.68 Gelem/s)
for eager FP16 F.gelu(x + bias).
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
STEM = "w32_bias_gelu_f16"
SOURCE = ROOT / "src" / "esimd_kernels" / f"{STEM}.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
DLL = r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
SPEC_SIG = "pppii"
SPEC_BX = 32


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Build only this source, keeping every intermediate in the external lab."""
    zebin = LAB / f"{STEM}.zebin"
    stamp = LAB / "source.sha256"
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if zebin.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return zebin

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load_module("_w32_bias_gelu_build", ROOT / "scripts/build_esimd_kernels.py")

    def run(*args):
        subprocess.run(args, cwd=LAB, check=True, timeout=300,
                       env=dict(os.environ, TEMP=str(LAB), TMP=str(LAB)))

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tc.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tc.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tc.CLIB_DIR.glob("libsycl-*.bc"))
    run(tc.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(tc.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    modules = [line.split("|") for line in table.read_text("utf-8").splitlines()
               if line and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected a single ESIMD module, got {modules}")
    code, _, symbols = modules[0]
    entries = (LAB / symbols).read_text("utf-8").splitlines()
    if len(entries) != 1:
        raise RuntimeError(f"Expected one kernel entry for automatic selection, got {entries}")
    spv = LAB / "mod0.spv"
    run(tc.LLVM_SPIRV, LAB / code, "-o", spv, *tc.SPIRV_FLAGS)
    base = LAB / f"{STEM}_native"
    run(tc.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    binary = base.with_suffix(".bin")
    if not binary.read_bytes().startswith(b"\x7fELF"):
        raise RuntimeError("ocloc did not produce native ELF")
    binary.replace(zebin)
    stamp.write_text(digest + "\n", encoding="ascii")
    return zebin


class _Stats(C.Structure):
    _fields_ = [(field, C.c_uint64) for field in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


def _gx(rows):
    return rows  # One group per row, including rows shorter than a vector.


class TestW32BiasGeluF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        cls.zebin = ensure_compiled()
        import torch

        es = _load_module("_w32_bias_gelu_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = DLL
        # _native_lib configures the pointer-sized create, storage and launch ABI.
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None

        sample = torch.empty(1, device="xpu", dtype=torch.float16)
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Level Zero runtime initialization failed")
        qptr, ze_ctx, _nat, _is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        cls.queue = qptr
        blob = cls.zebin.read_bytes()
        types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(C.sizeof(types[ch]) for ch in SPEC_SIG))
        status = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(sizes), SPEC_BX, C.byref(status),
        )
        if not handle or status.value:
            raise RuntimeError(f"create rc={status.value}, {lib.a770_lb_get_last_error()!r}")
        cls.handle = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.handle)

        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        num_args = lib.a770_lb_kernel_properties(
            cls.handle, C.byref(local), C.byref(private), C.byref(spill))
        check = unittest.TestCase()
        check.assertEqual(num_args, len(SPEC_SIG), "numKernelArgs")
        check.assertEqual(spill.value, 0, "spill_mem")
        check.assertEqual(local.value, 0, "local_mem")
        base = lib.a770_lb_arg_storage(cls.handle)
        check.assertIsNotNone(base)
        cls.args = []
        for i, ch in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            rc = lib.a770_lb_arg_offset(cls.handle, i, C.byref(offset))
            check.assertEqual(rc, 0)
            cls.args.append(types[ch].from_address(base + offset.value))

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, x, bias, out, count=1):
        """Bind only legal test buffers. Time a batch with a single final fence."""
        rows, cols = x.shape
        self.assertGreater(rows, 0)
        self.assertGreater(cols, 0)
        self.assertEqual(bias.shape, (cols,))
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(x.device.type, "xpu")
        for buf in (x, bias, out):
            self.assertTrue(buf.is_contiguous())
            self.assertEqual(buf.dtype, torch.float16)
            self.assertEqual(buf.device, x.device)
        self.assertNotEqual(out.data_ptr(), x.data_ptr())
        self.assertNotEqual(out.data_ptr(), bias.data_ptr())
        values = (x.data_ptr(), bias.data_ptr(), out.data_ptr(), cols, rows)
        for arg, value in zip(self.args, values, strict=True):
            arg.value = value

        qptr = torch.xpu.current_stream().sycl_queue
        self.assertEqual(qptr, self.queue)
        launch = self.lib.a770_lb_launch
        queue, handle, gx = C.c_void_p(qptr), self.handle, _gx(rows)
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(queue, handle, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = time.perf_counter_ns() - start
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed / (count * 1000)

    def _verify(self, x, bias, out):
        # Copy the launched destination itself. Compute an independent FP32 CPU oracle.
        actual = out.cpu()
        ref = torch.nn.functional.gelu(x.cpu().float() + bias.cpu().float()).half()
        self.assertEqual(actual.shape, ref.shape)
        self.assertEqual(actual.dtype, ref.dtype)
        self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual, ref, atol=2e-2, rtol=0)
        error = torch.linalg.vector_norm(actual.float() - ref.float()).item()
        norm = torch.linalg.vector_norm(ref.float()).item()
        self.assertLessEqual(error / max(norm, 1e-12), 1e-2)
        return actual

    def _run(self, x, bias):
        out = torch.full_like(x, float("nan"))
        self._launch(x, bias, out)
        return self._verify(x, bias, out)

    @staticmethod
    def _inputs(rows, cols):
        rng = torch.Generator().manual_seed(rows * 100003 + cols)
        x = torch.randn(rows, cols, generator=rng) * 2
        bias = torch.randn(cols, generator=rng)
        return x.half().to("xpu"), bias.half().to("xpu")

    def test_cached_artifact_and_launcher(self):
        self.assertTrue(Path(self.lib._name).samefile(DLL))
        self.assertEqual(self.zebin.parent, LAB)
        self.assertEqual(self.zebin.read_bytes()[:4], b"\x7fELF")
        self.assertEqual((LAB / "source.sha256").read_text("ascii").strip(),
                         hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        self.assertEqual(len({C.addressof(arg) for arg in self.args}), len(SPEC_SIG))
        self.assertGreater(self._stats().kernels_created, 0)

    def test_exact_cancellation(self):
        x, _ = self._inputs(1, 513)
        bias = -x[0]
        actual = self._run(x.repeat(5, 1), bias)
        self.assertEqual(torch.count_nonzero(actual).item(), 0)

    def test_fp32_add_before_gelu(self):
        # Half an FP16 ulp is lost by an early rounding of x + bias.
        x = torch.ones((3, 19), device="xpu", dtype=torch.float16)
        bias = torch.full_like(x[0], 2.0 ** -11)
        actual = self._run(x, bias)
        rounded = torch.nn.functional.gelu((x.cpu() + bias.cpu()).float()).half()
        self.assertTrue((actual > rounded).all().item())

    def test_erf_curve(self):
        grid = torch.arange(-320, 321, dtype=torch.float32) / 64
        x = grid.half().unsqueeze(0).to("xpu")
        values = self._run(x, torch.zeros_like(x[0]))[0].float()
        self.assertEqual(values[320].item(), 0.0)
        self.assertGreater(values.min().item(), -0.171)
        self.assertLess(values.min().item(), -0.169)
        # At z = -3 the tanh approximation differs by about 4e-4.
        self.assertAlmostEqual(values[128].item(), -0.004049694, delta=4e-6)
        torch.testing.assert_close(values - values.flip(0), grid, atol=2.1e-3, rtol=0)

    def test_all_finite_half_inputs_with_zero_bias(self):
        # All nonnegative half encodings below +inf, then their sign reversals.
        magnitudes = torch.arange(0x7c00, dtype=torch.int16).view(torch.float16)
        inputs = torch.cat((magnitudes, -magnitudes)).view(-1, 512)
        x = inputs.to("xpu")
        actual = self._run(x, torch.zeros_like(x[0]))
        self.assertEqual(actual[inputs <= -8].count_nonzero().item(), 0)
        torch.testing.assert_close(actual[inputs >= 8], inputs[inputs >= 8], rtol=0, atol=0)
        self.assertTrue((actual[inputs < 0] <= 0).all().item())
        self.assertTrue((actual[inputs > 0] >= 0).all().item())

    def test_column_broadcast(self):
        x = torch.arange(-3, 4).view(7, 1).repeat(1, 333).half().to("xpu")
        bias = ((torch.arange(333) % 37 - 18) / 5).half().to("xpu")
        actual = self._run(x, bias)
        torch.testing.assert_close(actual[:, :-37], actual[:, 37:], rtol=0, atol=0)
        self.assertFalse(torch.equal(actual[0], actual[-1]))
        self.assertGreater(actual[3, -1].item(), 3.5)

    def test_short_rows_and_all_tail_masks(self):
        for cols in (*range(1, 18), 31, 32, 33):
            with self.subTest(cols=cols):
                self._run(*self._inputs(3, cols))

    def test_offset_guards(self):
        # Odd half offsets exercise unaligned full blocks and masked tails.
        for cols in (1, 100, 333, 511, 512, 513, 1025):
            with self.subTest(cols=cols):
                rows = 7
                x0, b0 = self._inputs(rows, cols)
                start = 65539
                end = start + rows * cols
                storage = torch.full((end + 4099,), -1234.0, device="xpu", dtype=torch.float16)
                out = storage[start:end].view(rows, cols)
                out.fill_(float("nan"))
                x_buf = torch.full_like(storage, 71.0)
                b_buf = torch.full_like(storage, 83.0)
                x = x_buf[start:end].view(rows, cols)
                bias = b_buf[start:start + cols]
                x.copy_(x0)
                bias.copy_(b0)
                before_x, before_b = x_buf.cpu(), b_buf.cpu()
                self.assertEqual(out.data_ptr() - storage.data_ptr(), start * 2)
                self._launch(x, bias, out)
                self._verify(x, bias, out)
                self.assertTrue((storage[:start].cpu() == -1234.0).all().item())
                self.assertTrue((storage[end:].cpu() == -1234.0).all().item())
                self.assertTrue(torch.equal(x_buf.cpu(), before_x))
                self.assertTrue(torch.equal(b_buf.cpu(), before_b))

    def test_transformer_shapes(self):
        for rows, cols in ((197, 768), (127, 3072), (65, 4096), (1, 16399)):
            with self.subTest(rows=rows, cols=cols):
                self._run(*self._inputs(rows, cols))

    def test_pipeline(self):
        count = 128
        x, bias = self._inputs(512, 3072)
        out = torch.full_like(x, float("nan"))
        gelu = torch.nn.functional.gelu
        self._launch(x, bias, out, count=5)
        self._verify(x, bias, out)
        for _ in range(5):
            baseline = gelu(x + bias)
        torch.xpu.synchronize()

        out.fill_(float("nan"))
        native_us = self._launch(x, bias, out, count)
        actual = self._verify(x, bias, out)
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            baseline = gelu(x + bias)
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (count * 1000)

        torch.testing.assert_close(actual, baseline.cpu(), atol=2e-2, rtol=0)
        self.assertTrue(math.isfinite(native_us))
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(native_us, 0)
        self.assertGreater(torch_us, 0)
        print(f"\nA770 FP16 {tuple(x.shape)} x {count}, us/call: "
              f"ESIMD {native_us:.2f}, torch F.gelu(x + bias) {torch_us:.2f}, "
              f"torch/ESIMD {torch_us / native_us:.2f}x", flush=True)

    def test_stress_guarded_columns_across_row_counts(self):
        # A distinct value per column makes a shifted or wrapped bias visible.
        for cols in (12, 100, 333):
            bias = (((torch.arange(cols) * 73) % 337 - 168) / 128).half().to("xpu")
            x, _ = self._inputs(65, cols)
            previous = None
            for rows in (1, 2, 17, 65):
                with self.subTest(rows=rows, cols=cols):
                    start = 131071
                    end = start + rows * cols
                    buf = torch.full((end + 1025,), -777.0, dtype=x.dtype, device=x.device)
                    buf[end:].fill_(991.0)
                    out = buf[start:end].view(rows, cols)
                    out.fill_(float("nan"))
                    self._launch(x[:rows], bias, out)
                    actual = self._verify(x[:rows], bias, out)
                    self.assertTrue((buf[:start].cpu() == -777).all().item())
                    self.assertTrue((buf[end:].cpu() == 991).all().item())
                    if previous is not None:
                        torch.testing.assert_close(actual[:len(previous)], previous, rtol=0, atol=0)
                    previous = actual

    def test_stress_zero_bias_matches_pure_gelu(self):
        x, _ = self._inputs(37, 1027)
        actual = self._run(x, torch.zeros_like(x[0]))
        pure = torch.nn.functional.gelu(x.cpu().float()).half()
        torch.testing.assert_close(actual, pure, rtol=0, atol=2e-3)

    def test_stress_extreme_bias_saturation(self):
        # Negative sums can exceed the half range before activation. Positive
        # sums stay representable after rounding, even at the largest bias.
        bias = torch.tensor([65504, -65504, 1024, -1024], dtype=torch.float16).repeat(9)
        x = torch.tensor([-256, -64, -32, 0, 8], dtype=torch.float16)[:, None]
        x = x.repeat(1, bias.numel())
        actual = self._run(x.to("xpu"), bias.to("xpu"))
        z = x.float() + bias.float()
        self.assertLess(z.min().item(), -torch.finfo(torch.float16).max)
        self.assertEqual(actual[:, 1::2].count_nonzero().item(), 0)
        torch.testing.assert_close(actual[:, ::2], z[:, ::2].half(), rtol=0, atol=0)

    def test_stress_alternating_shapes_one_handle(self):
        shapes = ((1, 12), (33, 333), (2, 100), (65, 1025), (7, 512))
        pending = []
        for rows, cols in shapes * 6:
            x, bias = self._inputs(rows, cols)
            pending.append((x, bias, torch.full_like(x, float("nan"))))
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        handle = self.handle
        torch.xpu.synchronize()
        before = self._stats()
        codes = []
        for x, bias, out in pending:
            rows, cols = x.shape
            values = (x.data_ptr(), bias.data_ptr(), out.data_ptr(), cols, rows)
            for arg, value in zip(self.args, values, strict=True):
                arg.value = value
            codes.append(self.lib.a770_lb_launch(queue, handle, _gx(rows)))
        torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(codes, [0] * 30, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, 30)
        self.assertEqual(after.errors_total, before.errors_total)
        self.assertEqual(after.kernels_created, before.kernels_created)
        self.assertEqual(after.kernels_destroyed, before.kernels_destroyed)
        first = {}
        for i, (x, bias, out) in enumerate(pending):
            with self.subTest(index=i, shape=tuple(x.shape)):
                actual = self._verify(x, bias, out)
                if x.shape in first:
                    torch.testing.assert_close(actual, first[x.shape], rtol=0, atol=0)
                else:
                    first[x.shape] = actual

    def test_stress_masked_tail_pipeline(self):
        count = 128
        x, bias = self._inputs(512, 3073)
        out = torch.full_like(x, float("nan"))
        gelu = torch.nn.functional.gelu
        self._launch(x, bias, out, count=5)
        self._verify(x, bias, out)
        for _ in range(5):
            baseline = gelu(x + bias)
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            baseline = gelu(x + bias)
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (count * 1000)
        out.fill_(float("nan"))
        native_us = self._launch(x, bias, out, count)
        actual = self._verify(x, bias, out)
        torch.testing.assert_close(actual, baseline.cpu(), atol=2e-2, rtol=0)
        for elapsed in (native_us, torch_us):
            self.assertTrue(math.isfinite(elapsed))
            self.assertGreater(elapsed, 0)
        print(f"\nA770 FP16 {tuple(x.shape)} x {count}: "
              f"ESIMD {native_us:.2f} us ({x.numel() / native_us / 1000:.2f} Gelem/s), "
              f"torch F.gelu(x + bias) {torch_us:.2f} us "
              f"({x.numel() / torch_us / 1000:.2f} Gelem/s)", flush=True)


if __name__ == "__main__":
    unittest.main()
