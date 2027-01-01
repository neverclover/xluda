r"""Standalone DG2 lab for w32_gelu_mul_bf16.cpp.

Use xpu-daily from the worktree with tests/esimd_bridge on sys.path. First
import test_w32_gelu_mul_bf16_lab and call ensure_compiled() outside gpu_lock.
Then run under gpu_lock with -B -X utf8 -m unittest discover -s tests\esimd_bridge
-p "test_w32_gelu_mul_bf16_lab.py" -v. Only the latter step needs torch/XPU.
The source hash and native binary stay in the external lab directory.

Input is contiguous BF16 [rows, 2*cols] with gate g followed by value v.
Output is contiguous BF16 [rows, cols], rounded after the FP32 computation
0.5*g*(1+tanh(sqrt(2/pi)*(g+0.044715*g^3)))*v. The exponential uses -2*abs(z)
for tanh(z). Positive rows and cols, cols % 8 == 0. With gx=rows and bx=32
each work-item handles 16 columns starting at 16*lid with step 512 and an
optional last 8. The only arguments are x, out and cols in that order.

One A770 run with 512 rows and 4096 output columns, 8 warmups, 128 queued
calls and one final sync per timed batch measured 76.39 us/call for ESIMD
and 179.43 us/call for torch BF16 gelu(tanh) + mul (2.35x). Both use
preallocated output. The torch timing baseline rounds the intermediate
activation to BF16. Accuracy uses a separate FP32 reference throughout.

For the five boundary and stress tests alone, add -k test_stress_ to discovery.
The second benchmark times packed BF16 input through FP32 tanh GELU and
multiply to BF16 output, including conversions on every torch iteration.
At 127 x 8200 with 8 warmups and 128 queued calls, one A770 run measured
69.66 us/call (14.95 Gelem/s) for ESIMD and 298.43 us/call (3.49 Gelem/s)
for the preallocated torch chain. Timing ratios are reported for comparison.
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
STEM = "w32_gelu_mul_bf16"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "ppi"
SPEC_BX = 32


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Build the single ESIMD device image only on a source cache miss."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    zebin = LAB / (STEM + ".zebin")
    if zebin.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return zebin

    LAB.mkdir(parents=True, exist_ok=True)
    b = _load("_geglu_build_paths", ROOT / "scripts" / "build_esimd_kernels.py")

    def run(*cmd):
        subprocess.run(cmd, cwd=LAB, check=True, timeout=300,
                       env={**os.environ, "TEMP": str(LAB), "TMP": str(LAB)})

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(b.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(b.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(b.CLIB_DIR.glob("libsycl-*.bc"))
    if not libs:
        raise FileNotFoundError(f"Missing SYCL device libraries in {b.CLIB_DIR}")
    run(b.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(b.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    modules = [line.split("|") for line in table.read_text("utf-8").splitlines()
               if line and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected one ESIMD module, got {len(modules)}")
    code, _, symbols = modules[0]
    names = (LAB / symbols).read_text("utf-8").splitlines()
    if len(names) != 1 or "W32GeluMulBF16Kernel" not in names[0]:
        raise RuntimeError(f"Unexpected device entries: {names}")
    spv = LAB / "mod0.spv"
    run(b.LLVM_SPIRV, LAB / code, "-o", spv, *b.SPIRV_FLAGS)
    base = LAB / (STEM + "_native")
    native = base.with_suffix(".bin")
    native.unlink(missing_ok=True)
    run(b.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    if native.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a native ELF image")
    native.replace(zebin)
    stamp.write_text(digest + "\n", encoding="ascii")
    return zebin


class _Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


def _geometry(x, out, device):
    """Return (gx, cols) for disjoint packed matrices or reject before launch."""
    import torch

    if x.ndim != 2 or x.device != device or out.device != device:
        return None
    rows, packed = x.shape
    cols = packed // 2
    if not (0 < rows <= 0xFFFFFFFF and 0 < cols <= 0x7FFFFFFF) or packed % 16:
        return None
    if x.dtype != torch.bfloat16 or out.dtype != x.dtype or out.shape != (rows, cols):
        return None
    if not x.is_contiguous() or not out.is_contiguous():
        return None
    a, b = x.data_ptr(), out.data_ptr()
    if a < b + out.nbytes and b < a + x.nbytes:
        return None
    return rows, cols


def _reference(x):
    import torch

    cols = x.shape[1] // 2
    gate = torch.nn.functional.gelu(x[:, :cols].float(), approximate="tanh")
    return (gate * x[:, cols:].float()).to(torch.bfloat16)


class TestW32GeluMulBF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = ensure_compiled()
        import torch

        es = _load("_geglu_esimd_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        lib = cls.lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None

        sample = torch.empty(1, device="xpu", dtype=torch.bfloat16)
        cls.device = sample.device
        rt = es._rt()
        if rt is None:
            raise RuntimeError(f"ESIMD runtime unavailable: {es.get_stats()}")
        _, ze_ctx, _, _ = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        blob = cls.image.read_bytes()
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(8 if c == "p" else 4 for c in SPEC_SIG))
        status = C.c_int32()
        # _native_lib configures the handles as void* and context/device as uint64.
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(SPEC_SIG), SPEC_BX, C.byref(status),
        )
        if handle:
            cls.addClassCleanup(lib.a770_lb_destroy_kernel, handle)
        if status.value != 0 or not handle:
            raise RuntimeError(f"create rc={status.value}: {lib.a770_lb_get_last_error()}")
        cls.kernel = handle
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        cls.num_args = lib.a770_lb_kernel_properties(
            handle, C.byref(local), C.byref(private), C.byref(spill)
        )
        cls.spill_mem = spill.value
        if cls.num_args != len(SPEC_SIG) or cls.spill_mem != 0:
            raise AssertionError(f"numKernelArgs={cls.num_args}, spill={cls.spill_mem}")

        base = lib.a770_lb_arg_storage(handle)
        if not base:
            raise RuntimeError("Missing native argument storage")
        types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        cls.args = []
        for i, kind in enumerate(SPEC_SIG):
            off = C.c_uint32()
            if lib.a770_lb_arg_offset(handle, i, C.byref(off)) != 0:
                raise RuntimeError(f"Missing argument offset {i}")
            cls.args.append(types[kind].from_address(base + off.value))

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _run(self, x, out, count=1):
        """Stage arguments once and return synchronized batch time in us per call."""
        import torch

        geometry = _geometry(x, out, self.device)
        if geometry is None:
            return None
        gx, cols = geometry
        for arg, val in zip(self.args, (x.data_ptr(), out.data_ptr(), cols), strict=True):
            arg.value = val
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch
        handle = self.kernel
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(queue, handle, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed

    def _random(self, rows, cols):
        import torch

        rng = torch.Generator().manual_seed(1009 * rows + cols)
        return torch.randn(rows, 2 * cols, generator=rng).to(self.device, torch.bfloat16)

    def _check(self, x, out, expected):
        import torch

        self.assertEqual(out.shape, (x.shape[0], x.shape[1] // 2))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(out.device, x.device)
        self.assertTrue(out.is_contiguous())
        actual, ref = out.cpu().float(), expected.cpu().float()
        self.assertTrue(torch.isfinite(actual).all().item())
        # Allow a BF16 rounding step and FP32 tanh noise in the negative tail.
        torch.testing.assert_close(actual, ref, rtol=8e-3, atol=2e-5)
        norm = torch.linalg.vector_norm
        error = norm(actual - ref, dtype=torch.float64)
        scale = norm(ref, dtype=torch.float64).clamp_min(1e-30)
        self.assertLess((error / scale).item(), 5e-4)

    def _evaluate(self, x, out=None):
        if out is None:
            out = x.new_full((x.size(0), x.size(1) // 2), math.nan)
        expected = _reference(x)
        self.assertIsNotNone(self._run(x, out))
        self._check(x, out, expected)
        return out

    def test_native_image_and_abi(self):
        self.assertEqual(self.num_args, len(SPEC_SIG))
        self.assertEqual(self.spill_mem, 0)
        self.assertEqual([C.sizeof(arg) for arg in self.args], [8, 8, 4])
        self.assertEqual(self.device.type, "xpu")
        self.assertEqual(self.image.read_bytes()[:4], b"\x7fELF")
        self.assertEqual((LAB / "source.sha256").read_text("ascii").strip(),
                         hashlib.sha256(SOURCE.read_bytes()).hexdigest())
        print(f"DG2 numKernelArgs={self.num_args} spill={self.spill_mem} bytes")

    def test_full_blocks_and_multiple_passes(self):
        for rows, cols in ((1, 64), (7, 512), (13, 768), (31, 4096), (3, 8192), (5, 16384)):
            with self.subTest(rows=rows, cols=cols):
                self._evaluate(self._random(rows, cols))

    def test_eight_lane_tail(self):
        for cols in (8, 24, 72, 504, 520, 536, 1032, 4104, 16376):
            with self.subTest(cols=cols):
                self._evaluate(self._random(9, cols))

    def test_offset_guards(self):
        import torch

        rows, cols = 11, 1544
        n = rows * cols
        src_start, dst_start = 65539, 131073
        src = torch.full((src_start + 2*n + 257,), -37., device=self.device, dtype=torch.bfloat16)
        x = src.narrow(0, src_start, 2*n).view(rows, 2*cols)
        x.copy_(self._random(rows, cols))
        saved = src.clone()
        dst = x.new_full((dst_start + n + 513,), 73.)
        out = dst.narrow(0, dst_start, n).view(rows, cols)
        out.fill_(math.nan)
        self.assertEqual(x.storage_offset(), src_start)
        self.assertEqual(out.storage_offset(), dst_start)
        self.assertEqual(out.data_ptr(), dst.data_ptr() + 2*dst_start)
        self._evaluate(x, out)
        self.assertTrue(torch.equal(src, saved))
        self.assertTrue((dst[:dst_start] == 73).all().item())
        self.assertTrue((dst[dst_start + n:] == 73).all().item())

    def test_saturated_gates(self):
        import torch

        g = torch.tensor([8., 12., 64., 256., 1e4, 1e10, 1e20, 1e30],
                         dtype=torch.bfloat16, device=self.device)
        gates = torch.stack((g, -g, torch.zeros_like(g)))
        v = torch.full_like(gates, -0.5)
        out = self._evaluate(torch.cat((gates, v), dim=1))
        torch.testing.assert_close(out[0], -0.5 * g, rtol=0, atol=0)
        self.assertEqual(torch.count_nonzero(out[1]).item(), 0)
        self.assertEqual(torch.count_nonzero(out[2]).item(), 0)

    def test_packed_order_and_value_sign(self):
        import torch

        gate = torch.tensor([-5., -3., -1., -0.25, 0., 0.25, 1., 3.],
                            dtype=torch.bfloat16, device=self.device).repeat(3, 9)
        value = torch.ones_like(gate)
        value[1].neg_()
        value[2].zero_()
        out = self._evaluate(torch.cat((gate, value), dim=1))
        self.assertTrue(torch.equal(out[0], -out[1]))
        self.assertEqual(torch.count_nonzero(out[2]).item(), 0)
        self.assertLess(out[0, 2].item(), 0.)
        self.assertEqual(out[0, 4].item(), 0.)
        self.assertGreater(out[0, 7].item(), 2.9)

    def test_bf16_gate_sweep(self):
        import torch

        # Every BF16 magnitude in [1/32, 8), including the tanh saturation region.
        g = torch.arange(0x3D00, 0x4100, dtype=torch.int16).view(torch.bfloat16)
        gates = torch.stack((g, -g)).to(self.device)
        out = self._evaluate(torch.cat((gates, torch.ones_like(gates)), dim=1))
        # Odd symmetry of tanh gives GELU(g) - GELU(-g) = g before rounding.
        torch.testing.assert_close(out[0].float() - out[1].float(), gates[0].float(),
                                   rtol=4e-3, atol=0)

    def test_round_only_after_multiply(self):
        import torch

        # At g=1 and v=1.5, rounding the GELU result early changes the final BF16.
        x = torch.ones((3, 144), device=self.device, dtype=torch.bfloat16)
        x[:, 72:] = 1.5
        out = self._evaluate(x)
        early = torch.nn.functional.gelu(x[:, :72].float(), approximate="tanh").bfloat16()
        self.assertFalse(torch.equal(out, early * x[:, 72:]))
        torch.testing.assert_close(out, _reference(x), rtol=0, atol=0)

    def test_reuse_destination(self):
        import torch

        x = self._random(7, 520)
        out = self._evaluate(x)
        initial = out.clone()
        x[:, 520:].neg_()
        self._evaluate(x, out)
        self.assertTrue(torch.equal(out, -initial))
        self.assertFalse(torch.equal(out, initial))

    def test_reject_invalid_layouts_without_launch(self):
        x = self._random(3, 64)
        out = x.new_empty((3, 64))
        before = self._stats()
        self.assertIsNone(self._run(x.flatten(), out))
        self.assertIsNone(self._run(x[:0], out[:0]))
        self.assertIsNone(self._run(self._random(3, 68), x.new_empty((3, 68))))
        self.assertIsNone(self._run(x.new_empty((3, 129)), out))
        self.assertIsNone(self._run(x.float(), out))
        self.assertIsNone(self._run(x, out.float()))
        self.assertIsNone(self._run(x, out[:2]))
        self.assertIsNone(self._run(x.cpu(), out))
        self.assertIsNone(self._run(x, x[:, ::2]))
        self.assertIsNone(self._run(x.t().contiguous().t(), out))
        self.assertIsNone(self._run(x, x.flatten()[:192].view(3, 64)))
        self.assertEqual(self._stats().launches, before.launches)

    def test_pipeline(self):
        import torch

        rows, cols, count = 512, 4096, 128
        x = self._random(rows, cols)
        g, v = x[:, :cols], x[:, cols:]
        out = self._evaluate(x)
        tmp, baseline = torch.empty_like(out), torch.empty_like(out)
        gelu_out = torch.ops.aten.gelu.out

        def torch_chain():
            gelu_out(g, approximate="tanh", out=tmp)
            torch.mul(tmp, v, out=baseline)

        self.assertIsNotNone(self._run(x, out, 8))
        for _ in range(8):
            torch_chain()
        torch.xpu.synchronize()
        out.fill_(math.nan)
        native_us = self._run(x, out, count)
        start = time.perf_counter_ns()
        for _ in range(count):
            torch_chain()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)

        self.assertIsNotNone(native_us)
        self.assertTrue(math.isfinite(native_us))
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(native_us, 0)
        self.assertGreater(torch_us, 0)
        expected = _reference(x)
        self._check(x, out, expected)
        # Only the timing baseline rounds the activation to BF16 before mul.
        torch.testing.assert_close(baseline, expected, rtol=1.6e-2, atol=2e-5)
        print(f"BF16 {rows}x{cols}, {count} queued, us/call: ESIMD {native_us:.2f}, "
              f"torch gelu(tanh)+mul {torch_us:.2f}, ratio {torch_us/native_us:.2f}x")

    def test_stress_tanh_vs_erf_at_inflections(self):
        import torch
        import torch.nn.functional as F

        # Around +/-sqrt(2), choose values that put the two products on
        # opposite sides of a BF16 rounding boundary in every lane.
        g = torch.tensor([[-1.390625, -1.40625, -1.4140625, -1.421875, -1.4375,
                           1.40625, 1.4140625, 1.421875]], dtype=torch.float32)
        v = torch.tensor([[1.25, 1.5, 1.25, 1.5, 1.5, 1.15625, 1.40625, 1.3671875]])
        tanh = F.gelu(g, approximate="tanh")
        erf = F.gelu(g, approximate="none")
        delta = tanh - erf
        self.assertGreater(delta.min().item(), -2.35e-4)
        self.assertLess(delta.max().item(), -2.28e-4)
        x = torch.cat((g, v), dim=1).to(self.device, torch.bfloat16)
        actual = self._evaluate(x).cpu()
        torch.testing.assert_close(actual, (tanh * v).bfloat16(), rtol=0, atol=0)
        self.assertTrue((actual < (erf * v).bfloat16()).all().item())

    def test_stress_extreme_gates(self):
        import torch

        g = torch.tensor([-50., -10., 0., 10., 50., -50., 10., 50.],
                         dtype=torch.bfloat16).repeat(3, 3)
        v = torch.tensor([1., -2., 0.25], dtype=g.dtype)[:, None].expand_as(g)
        x = torch.cat((g, v), dim=1).to(self.device)
        out = self._evaluate(x).cpu()
        self.assertEqual(torch.count_nonzero(out[g <= 0]).item(), 0)
        torch.testing.assert_close(out[g > 0], (g * v)[g > 0], rtol=0, atol=0)

    def test_stress_signed_zero(self):
        import torch

        # Both zero gates and zero multipliers, plus saturated negative gates.
        # Repeat across a full block and the eight-lane tail. Equality alone
        # cannot distinguish negative zero from positive zero.
        g = torch.tensor([-0., -0., 0., 0., -1., 1., -50., -10.],
                         dtype=torch.bfloat16).repeat(1, 3)
        v = torch.tensor([2., -2., 2., -2., -0., -0., 1., -1.],
                         dtype=g.dtype).repeat(1, 3)
        x = torch.cat((g, v), dim=1).to(self.device)
        out = self._evaluate(x).cpu()
        negative = torch.signbit(g) ^ torch.signbit(v)
        self.assertEqual(negative.sum().item(), 12)
        self.assertEqual(torch.count_nonzero(out).item(), 0)
        torch.testing.assert_close(torch.signbit(out), negative)
        self.assertTrue(torch.equal(out.view(torch.int16), _reference(x).cpu().view(torch.int16)))

    def test_stress_row_boundaries_and_guard_pages(self):
        import torch

        # One 4 KiB sentinel page on each side plus a tail red zone. Shift
        # both pointers by odd BF16 element counts to break block alignment.
        page = 4096 // 2
        red = 32
        for rows in (1, 3, 127):
            for cols in (8, 504, 512, 520, 16376, 16384):
                with self.subTest(rows=rows, cols=cols):
                    n = rows * cols
                    start = page + rows
                    src = torch.full((start + 2*n + page,), -8192., device=self.device,
                                     dtype=torch.bfloat16)
                    x = src.narrow(0, start, 2*n).view(rows, 2*cols)
                    # Exact products make even a one-column shift observable.
                    ids = torch.arange(1, rows + 1)
                    gate = (8 + 8 * (ids % 2))[:, None].expand(rows, cols)
                    rng = torch.Generator().manual_seed(n)
                    value = torch.randint(-127, 128, (rows, cols), generator=rng)
                    value[:, 0], value[:, -1] = ids, -ids
                    x.copy_(torch.cat((gate, value), dim=1).bfloat16())
                    saved = src.clone()
                    offset = page + 7
                    dst = src.new_full((offset + n + red + page,), 8192.)
                    out = dst.narrow(0, offset, n).view(rows, cols)
                    out.fill_(math.nan)
                    tail = offset + n
                    dst[tail:tail + red].fill_(-4096.)
                    self._evaluate(x, out)
                    torch.testing.assert_close(out.cpu(), (gate * value).bfloat16(),
                                               rtol=0, atol=0)
                    self.assertTrue(torch.equal(src, saved))
                    self.assertTrue((dst[:offset] == 8192).all().item())
                    self.assertTrue((dst[tail:tail + red] == -4096).all().item())
                    self.assertTrue((dst[tail + red:] == 8192).all().item())

    def test_stress_fp32_chain_throughput(self):
        import torch

        rows, cols, count = 127, 8200, 128
        x = self._random(rows, cols)
        gate, value = x.chunk(2, dim=1)
        out = self._evaluate(x)
        baseline = torch.empty_like(out)
        g32 = torch.empty_like(out, dtype=torch.float32)
        v32, act = torch.empty_like(g32), torch.empty_like(g32)
        gelu_out = torch.ops.aten.gelu.out

        def torch_chain():
            g32.copy_(gate)
            v32.copy_(value)
            gelu_out(g32, approximate="tanh", out=act)
            act.mul_(v32)
            baseline.copy_(act)

        self.assertIsNotNone(self._run(x, out, 8))
        for _ in range(8):
            torch_chain()
        out.fill_(math.nan)
        baseline.fill_(math.nan)
        native_us = self._run(x, out, count)
        start = time.perf_counter_ns()
        for _ in range(count):
            torch_chain()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)

        torch.testing.assert_close(baseline, _reference(x), rtol=0, atol=0)
        self._check(x, out, baseline)
        for elapsed in (native_us, torch_us):
            self.assertTrue(math.isfinite(elapsed))
            self.assertGreater(elapsed, 0)
        # One output element per ns corresponds to one billion per second.
        native_rate = rows * cols / (native_us * 1000)
        torch_rate = rows * cols / (torch_us * 1000)
        print(f"BF16 {rows}x{cols}, FP32 intermediates, {count} queued: "
              f"ESIMD {native_us:.2f} us ({native_rate:.2f} Gelem/s), "
              f"torch {torch_us:.2f} us ({torch_rate:.2f} Gelem/s), "
              f"ratio {torch_us/native_us:.2f}x")


if __name__ == "__main__":
    unittest.main()
