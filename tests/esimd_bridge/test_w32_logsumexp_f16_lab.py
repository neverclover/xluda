r"""A770 lab for FP16 [rows, cols] -> FP32 [rows] LogSumExp.

Run ensure_compiled() once outside gpu_lock, then run unittest discover
-s tests\esimd_bridge -p test_w32_logsumexp_f16_lab.py -v under gpu_lock
with xpu-daily. The SHA-256 cache and all device build products live in
G:\xluda-esimd\kernels_lab\w32_logsumexp_f16. No manifest is required.
Append -k test_stress_ to select the five boundary and stress cases.
The guarded batches compare 4097 random rows per width (17, 255, 1023)
against the CPU FP32 reference with atol=1e-4 and rtol=0.

One group (bx=32, gx=rows) per contiguous row, for any positive int32
width. Two FP32 reductions compute m + log(sum(exp(x - m))). The second
pass sums in chunks to bound rounding drift on very long rows. All -inf
returns -inf, a positive infinity returns +inf, and even the most negative
finite half still contributes exp(0) at each maximum. Inputs exclude NaNs.

Sample A770 measurement for [1024, 4096] after warm-up, 128 queued calls
with one final sync per batch, mean wall time including submission
    ESIMD via the native launcher             87.96 us/call
    torch.logsumexp(x.float(), dim=-1)       746.37 us/call
The PyTorch measurement includes FP16 to FP32 conversion on XPU.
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
STEM = "w32_logsumexp_f16"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "ppii"
SPEC_BX = 32
GX_DIV = 1


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Compile just this ESIMD device module, without importing torch."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    binary = LAB / (STEM + ".zebin")
    if binary.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return binary

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load("_w32_lse_tools", ROOT / "scripts" / "build_esimd_kernels.py")
    # Use only the toolchain constants. Keep even compiler scratch files local.
    build_env = dict(os.environ, TEMP=str(LAB), TMP=str(LAB))

    def run(*args):
        subprocess.run([str(a) for a in args], cwd=LAB, env=build_env, check=True, timeout=300)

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
    modules = [line.split("|")[0] for line in table.read_text("utf-8").splitlines()
               if line and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected one ESIMD module, got {modules}")
    spv = LAB / "mod0.spv"
    run(tc.LLVM_SPIRV, LAB / modules[0], "-o", spv, *tc.SPIRV_FLAGS)
    base = LAB / (STEM + "_native")
    run(tc.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    native = base.with_suffix(".bin")
    if native.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce native ELF")
    native.replace(binary)
    stamp.write_text(digest + "\n", encoding="ascii")
    return binary


class _Stats(C.Structure):
    _fields_ = [(field, C.c_uint64) for field in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def native(self):
        return self.launches_immediate + self.launches_queue_ring


class TestW32LogSumExpF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch

        es = _load("_w32_lse_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None
        sample = torch.empty(1, dtype=torch.float16, device="xpu")
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Could not initialize the Level Zero runtime")
        _, ze_ctx, _, _ = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        sizes = {"p": 8, "i": 4, "f": 4}
        size_array = (C.c_uint32 * len(SPEC_SIG))(*(sizes[ch] for ch in SPEC_SIG))
        status = C.c_int32()
        # _native_lib configures 64-bit context/device, pointer and handle types.
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            size_array, len(SPEC_SIG), SPEC_BX, C.byref(status),
        )
        if not handle or status.value:
            raise RuntimeError(f"create_kernel rc={status.value} {lib.a770_lb_get_last_error()!r}")
        cls.kernel = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        base = lib.a770_lb_arg_storage(cls.kernel)
        if not base:
            raise RuntimeError("Missing native argument storage")
        types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        cls.args = []
        for i, ch in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            if lib.a770_lb_arg_offset(cls.kernel, i, C.byref(offset)) != 0:
                raise RuntimeError(f"Missing native argument {i}")
            cls.args.append(types[ch].from_address(base + offset.value))

    def setUp(self):
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        num_args = self.lib.a770_lb_kernel_properties(
            self.kernel, C.byref(local), C.byref(private), C.byref(spill),
        )
        self.assertEqual(num_args, len(SPEC_SIG))
        self.assertEqual(spill.value, 0)
        self.assertGreaterEqual(local.value, 2 * SPEC_BX * C.sizeof(C.c_float))

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, x, out, count=1):
        rows, cols = x.shape
        self.assertEqual(x.device.type, "xpu")
        self.assertEqual(x.dtype, torch.float16)
        self.assertTrue(x.is_contiguous())
        self.assertEqual(out.device, x.device)
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.shape, (rows,))
        self.assertTrue(out.is_contiguous())
        for slot, value in zip(self.args, (x.data_ptr(), out.data_ptr(), cols, rows), strict=True):
            slot.value = value

        gx = (rows + GX_DIV - 1) // GX_DIV
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(qptr, self.kernel, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = time.perf_counter_ns() - start
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.native - before.native, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed / (1000 * count)

    def _verify(self, cpu_x, out, atol=2e-3):
        # Copy the actual native destination. Compute the reference independently on CPU.
        actual = out.cpu()
        values = cpu_x.float()
        expected = torch.logsumexp(values, dim=-1)
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertFalse(torch.isnan(actual).any().item())
        if torch.isfinite(values).all():
            self.assertTrue(torch.isfinite(actual).all().item())
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)
        maxima = values.amax(dim=-1)
        self.assertTrue((actual >= maxima).all().item())
        self.assertTrue((actual <= maxima + math.log(values.shape[1]) + atol).all().item())
        return actual

    def _check(self, cpu_x, atol=2e-3):
        x = cpu_x.to("xpu")
        out = torch.full((x.size(0),), math.nan, dtype=torch.float32, device=x.device)
        self._launch(x, out)
        return self._verify(cpu_x, out, atol)

    @staticmethod
    def _random(rows, cols, seed):
        gen = torch.Generator().manual_seed(seed)
        return torch.randn((rows, cols), generator=gen).half()


    def test_single_column_identity(self):
        x = torch.tensor([[-65504], [-60000], [-0.25], [0], [0.125], [10], [65504]],
                         dtype=torch.float16)
        actual = self._check(x, atol=0)
        torch.testing.assert_close(actual, x[:, 0].float(), atol=0, rtol=0)
        self.assertEqual(actual[3].item(), 0.0)

    def test_random_block_boundaries(self):
        for cols in (2, 3, 7, 8, 9, 15, 17, 31, 32, 33, 63, 64, 65, 511, 1023, 1024, 1025):
            with self.subTest(cols=cols):
                x = self._random(13, cols, cols)
                actual = self._check(x, atol=1e-4)
                ref = torch.logsumexp(x.float(), dim=-1)
                err = torch.linalg.vector_norm(actual - ref)
                self.assertLess(err.item(), 1e-5 * torch.linalg.vector_norm(ref).item())
                self.assertLess((actual - ref).abs().max().item(), 1e-4)

    def test_wide_odd_rows(self):
        for rows, cols in ((1, 4097), (37, 8192), (5, 65539), (3, 262143)):
            with self.subTest(rows=rows, cols=cols):
                x = self._random(rows, cols, rows) * 6
                actual = self._check(x, atol=1e-4)
                self.assertTrue((actual > 0).all().item())
                self.assertGreaterEqual(actual.min().item(), x.amax(dim=1).min().item())

    def test_long_accumulation(self):
        # Repeated non-unit exponentials expose drift in long serial FP32 sums.
        cols = (1 << 25) + 7
        x = torch.full((1, cols), -0.125, dtype=torch.float16)
        x[0, -1] = 0
        actual = self._check(x, atol=1e-4)
        exact = math.log1p((cols - 1) * math.exp(-0.125))
        self.assertAlmostEqual(actual.item(), exact, delta=1e-4)

    def test_constant_extremes(self):
        levels = torch.tensor([-65504, -60000, -1000, 0, 1000, 60000, 65504],
                              dtype=torch.float16)
        for cols in (5, 32, 1031, 16384):
            with self.subTest(cols=cols):
                x = levels[:, None].expand(-1, cols).contiguous()
                actual = self._check(x)
                torch.testing.assert_close(actual, levels.float() + math.log(cols), atol=2e-3, rtol=0)
                self.assertAlmostEqual(actual[1].item(), -60000 + math.log(cols), delta=2e-3)
                self.assertGreater(actual[-1].item(), 65504)
                self.assertGreater(actual[0].item(), -65504)

    def test_all_negative_infinity(self):
        for cols in (1, 29, 32, 1024, 2053):
            with self.subTest(cols=cols):
                x = torch.full((7, cols), -math.inf, dtype=torch.float16)
                actual = self._check(x)
                self.assertTrue(torch.isneginf(actual).all().item())
                self.assertFalse(torch.isfinite(actual).any().item())

    def test_mixed_infinities_and_sparse_rows(self):
        x = torch.full((7, 2081), -math.inf, dtype=torch.float16)
        x[1, -1] = -60000
        x[2, 32] = -65504
        x[3, [0, 1025, -1]] = 8
        x[4, 2048:] = 0
        x[5, -1] = math.inf
        x[6, [0, 100, -1]] = math.inf
        actual = self._check(x)
        self.assertEqual(actual[0].item(), -math.inf)
        self.assertEqual(actual[1].item(), -60000)
        self.assertEqual(actual[2].item(), -65504)
        self.assertAlmostEqual(actual[3].item(), 8 + math.log(3), delta=1e-5)
        self.assertAlmostEqual(actual[4].item(), math.log(33), delta=1e-5)
        self.assertTrue(torch.isposinf(actual[5:]).all().item())

    def test_dominant_tail_and_ties(self):
        x = torch.full((5, 1055), -60000, dtype=torch.float16)
        x[0, 0] = 100
        x[1, -1] = 100
        x[2, [0, -1]] = 100
        x[3, [31, 32, 1023, 1024]] = 100
        x[4, -1] = 65504
        actual = self._check(x)
        self.assertEqual(actual[0].item(), 100)
        self.assertEqual(actual[1].item(), actual[0].item())
        self.assertAlmostEqual(actual[2].item(), 100 + math.log(2), delta=1e-5)
        self.assertAlmostEqual(actual[3].item(), 100 + math.log(4), delta=1e-5)
        self.assertEqual(actual[4].item(), 65504)

    def test_shift_and_permutation(self):
        # Integer-valued halves keep these translations exact before reduction.
        x = (self._random(19, 3079, 61) * 3).round()
        original = self._check(x, atol=1e-4)
        reversed_cols = self._check(x.flip(1), atol=1e-4)
        shifted = self._check(x + 512, atol=1e-4)
        torch.testing.assert_close(reversed_cols, original, atol=1e-5, rtol=0)
        torch.testing.assert_close(shifted, original + 512, atol=1e-4, rtol=0)

    def test_offset_input_and_output_guards(self):
        rows, cols = 33, 2017
        prefix, suffix = 65537, 4099
        host = self._random(rows, cols, 81)
        src = torch.full((prefix + host.numel() + suffix,), 65504, device="xpu", dtype=host.dtype)
        x = src[prefix:-suffix].view_as(host)
        x.copy_(host)
        sentinel = -1234567.0
        dest = torch.full((prefix + rows + suffix,), sentinel, device=x.device, dtype=torch.float32)
        out = dest[prefix:-suffix]
        out.fill_(math.nan)
        self.assertEqual(x.data_ptr() - src.data_ptr(), prefix * x.element_size())
        self.assertEqual(out.data_ptr() - dest.data_ptr(), prefix * out.element_size())
        self._launch(x, out)
        self._verify(host, out, atol=1e-4)
        self.assertTrue((dest[:prefix] == sentinel).all().item())
        self.assertTrue((dest[-suffix:] == sentinel).all().item())
        self.assertTrue((src[:prefix] == 65504).all().item())
        self.assertTrue((src[-suffix:] == 65504).all().item())
        torch.testing.assert_close(x.cpu(), host, atol=0, rtol=0)

    def test_pipeline_timing(self):
        count = 128
        host = self._random(1024, 4096, 77)
        x = host.to("xpu")
        out = torch.full((x.size(0),), math.nan, device=x.device, dtype=torch.float32)
        self._launch(x, out)
        actual = self._verify(host, out, atol=1e-4)
        warm = torch.logsumexp(x.float(), dim=-1)
        torch.testing.assert_close(warm.cpu(), actual, atol=1e-4, rtol=0)

        out.fill_(math.nan)
        native_us = self._launch(x, out, count)
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            baseline = torch.logsumexp(x.float(), dim=-1)
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)
        torch.testing.assert_close(out.cpu(), actual, atol=1e-4, rtol=0)
        torch.testing.assert_close(baseline.cpu(), actual, atol=1e-4, rtol=0)
        self.assertTrue(math.isfinite(native_us))
        self.assertGreater(native_us, 0)
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(torch_us, 0)
        print(f"\nLogSumExp {tuple(x.shape)}, {count} queued calls, us/call "
              f"ESIMD={native_us:.2f} torch.logsumexp(x.float())={torch_us:.2f}", flush=True)

    def test_stress_signed_negative_infinity(self):
        # Interleave empty rows and finite rows, including both ends of the batch.
        x = self._random(65, 1055, 118)
        x[::2] = -math.inf
        actual = self._check(x, atol=1e-4)
        for row in range(0, x.size(0), 2):
            value = actual[row].item()
            self.assertTrue(math.isinf(value), row)
            self.assertEqual(math.copysign(1.0, value), -1.0, row)
            self.assertEqual(value, -math.inf, row)
        self.assertTrue(torch.isfinite(actual[1::2]).all().item())

    def test_stress_ignore_negative_infinity(self):
        # Scatter finite values across a full block boundary and into the tail.
        finite = self._random(129, 9, 119) * 4
        x = torch.full((finite.size(0), 1023), -math.inf, dtype=torch.float16)
        x[:, [0, 31, 32, 255, 511, 991, 992, 1015, 1022]] = finite
        actual = self._check(x, atol=1e-4)
        self.assertTrue(torch.isfinite(actual).all().item())
        compact = torch.logsumexp(finite.float(), dim=-1)
        torch.testing.assert_close(actual, compact, atol=1e-5, rtol=0)

    def test_stress_positive_overflow(self):
        # Equal peaks straddle a block boundary and the final partial block.
        peaks = torch.tensor([30, 100], dtype=torch.float16)
        x = (peaks[:, None] - 2).expand(-1, 255).contiguous()
        x[:, [31, 32, -1]] = peaks[:, None]
        actual = self._check(x, atol=1e-5)
        self.assertTrue(torch.isfinite(actual).all().item())
        self.assertTrue((actual > peaks.float()).all().item())
        correction = math.log(3 + 252 * math.exp(-2))
        for peak, value in zip(peaks.tolist(), actual.tolist()):
            self.assertAlmostEqual(value, peak + correction, delta=1e-5)

    def test_stress_negative_underflow(self):
        peaks = torch.tensor([-500, -1000], dtype=torch.float16)
        x = (peaks[:, None] - 1).expand(-1, 1023).contiguous()
        x[:, -1] = peaks
        # Direct FP32 exponentiation loses every term, including the maximum.
        self.assertEqual(torch.count_nonzero(x.float().exp()).item(), 0)
        actual = self._check(x, atol=1e-4)
        self.assertTrue(torch.isfinite(actual).all().item())
        self.assertTrue((actual > peaks.float()).all().item())
        self.assertTrue((actual < 0).all().item())
        correction = math.log1p(1022 * math.exp(-1))
        for peak, value in zip(peaks.tolist(), actual.tolist()):
            self.assertAlmostEqual(value, peak + correction, delta=1e-4)

    def test_stress_guarded_random_rows(self):
        rows = 4097
        prefix, suffix = 65537, 4099
        for cols in (17, 255, 1023):
            with self.subTest(rows=rows, cols=cols):
                host = self._random(rows, cols, 120 + cols) * 7
                # Large guards make an extra input term dominate the final row.
                src = torch.full((prefix + host.numel() + suffix,), 65504,
                                 dtype=torch.float16, device="xpu")
                x = src[prefix:-suffix].view_as(host)
                x.copy_(host)
                dest = torch.full((prefix + rows + suffix,), math.nan,
                                  dtype=torch.float32, device=x.device)
                dest[:prefix].fill_(-1234567)
                dest[-suffix:].fill_(7654321)
                out = dest[prefix:-suffix]
                self._launch(x, out)
                self._verify(host, out, atol=1e-4)
                self.assertTrue((dest[:prefix] == -1234567).all().item())
                self.assertTrue((dest[-suffix:] == 7654321).all().item())
                self.assertTrue((src[:prefix] == 65504).all().item())
                self.assertTrue((src[-suffix:] == 65504).all().item())
                torch.testing.assert_close(x.cpu(), host, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
