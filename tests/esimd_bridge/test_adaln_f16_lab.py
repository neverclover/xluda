r"""A770 lab tests for a fused FP16 diffusion AdaLN ESIMD kernel.

The native module uses one 32-lane work-group per row and performs the
population-variance LayerNorm reduction, per-element ``(1 + scale)``
modulation, and shift in a single launch.  The standalone compiler cache is
kept outside the worktree at ``G:\xluda-esimd\kernels_lab\adaln_f16_lab``.
Run this file with the xpu-daily interpreter under ``gpu_lock.py``.  The
tests cover regular and non-multiple-of-32 widths, a one-column row, constant
and large-offset inputs, offset guards, a non-default stream, launch metadata,
and a two-size queued timing comparison against the honest three-kernel
``torch decomposed F.layer_norm + mul(1+scale) + add(shift)`` chain.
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
STEM = "adaln_f16_lab"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "ppppfii"
SPEC_BX = 32


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Compile this one ESIMD device module and cache its native image."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    binary = LAB / (STEM + ".zebin")
    if binary.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return binary

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load("_adaln_tools", ROOT / "scripts" / "build_esimd_kernels.py")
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


class TestAdalnF16Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch

        es = _load("_adaln_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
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
        self.assertLessEqual(local.value, 4096)

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _set_args(self, x, scale, shift, out, eps):
        rows, cols = x.shape
        values = (x.data_ptr(), scale.data_ptr(), shift.data_ptr(), out.data_ptr(),
                  float(eps), int(cols), int(rows))
        for slot, value in zip(self.args, values, strict=True):
            slot.value = value

    def _launch(self, x, scale, shift, out, eps=1e-5, count=1):
        rows, cols = x.shape
        self.assertEqual(x.device.type, "xpu")
        self.assertEqual(x.dtype, torch.float16)
        self.assertTrue(x.is_contiguous())
        self.assertEqual(scale.shape, x.shape)
        self.assertEqual(shift.shape, x.shape)
        self.assertEqual(scale.dtype, torch.float16)
        self.assertEqual(shift.dtype, torch.float16)
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertTrue(out.is_contiguous())
        self._set_args(x, scale, shift, out, eps)
        torch.xpu.synchronize()
        before = self._stats()
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        codes = [self.lib.a770_lb_launch(qptr, self.kernel, rows) for _ in range(count)]
        torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.native - before.native, count)
        self.assertEqual(after.errors_total, before.errors_total)

    @staticmethod
    def _reference(cpu_x, cpu_scale, cpu_shift, eps):
        xf = cpu_x.float()
        mean = xf.mean(-1, keepdim=True)
        var = xf.var(-1, keepdim=True, unbiased=False)
        return (((xf - mean) * torch.rsqrt(var + eps)) * (1.0 + cpu_scale.float())
                + cpu_shift.float()).half()

    def _check(self, cpu_x, cpu_scale=None, cpu_shift=None, eps=1e-5):
        if cpu_scale is None:
            cpu_scale = torch.zeros_like(cpu_x)
        if cpu_shift is None:
            cpu_shift = torch.zeros_like(cpu_x)
        x = cpu_x.to("xpu")
        scale = cpu_scale.to("xpu")
        shift = cpu_shift.to("xpu")
        out = torch.empty_like(x)
        self._launch(x, scale, shift, out, eps)
        actual = out.cpu().float()
        expected = self._reference(cpu_x, cpu_scale, cpu_shift, eps).float()
        max_abs = (actual - expected).abs().max().item()
        print(f"AdaLN shape={tuple(cpu_x.shape)} eps={eps:g} max_abs={max_abs:.6g}", flush=True)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
        return actual

    @staticmethod
    def _random(rows, cols, seed):
        gen = torch.Generator().manual_seed(seed)
        x = torch.randn((rows, cols), generator=gen, dtype=torch.float32).half()
        scale = (torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.2).half()
        shift = (torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.5).half()
        return x, scale, shift

    def test_shape_matrix(self):
        for rows, cols in ((4, 64), (8, 128), (16, 256), (32, 1024), (8, 4096)):
            with self.subTest(rows=rows, cols=cols):
                x, scale, shift = self._random(rows, cols, rows + cols)
                self._check(x, scale, shift)

    def test_non_multiple_widths(self):
        for rows, cols in ((7, 100), (5, 17), (3, 1000), (2, 4097)):
            with self.subTest(rows=rows, cols=cols):
                x, scale, shift = self._random(rows, cols, 1000 + cols)
                self._check(x, scale, shift, eps=1e-6)

    def test_single_column(self):
        x, scale, shift = self._random(7, 1, 41)
        actual = self._check(x, scale, shift, eps=1e-5)
        torch.testing.assert_close(actual, shift.float(), rtol=0, atol=2e-2)

    def test_eps_variants(self):
        x, scale, shift = self._random(6, 137, 53)
        for eps in (1e-5, 1e-6, 1e-3):
            with self.subTest(eps=eps):
                self._check(x, scale, shift, eps=eps)

    def test_constant_rows(self):
        rows, cols = 5, 1000
        levels = torch.tensor([-3.5, 0.0, 2.25, 50.0, -50.0], dtype=torch.float16)
        x = levels[:, None].expand(rows, cols).contiguous()
        _, _, shift = self._random(rows, cols, 79)
        actual = self._check(x, torch.randn_like(x) * 0.2, shift, eps=1e-3)
        self.assertLess((actual - shift.float()).abs().max().item(), 2e-2)

    def test_large_offset_stability(self):
        gen = torch.Generator().manual_seed(91)
        x = (torch.full((3, 1000), 50.0) + torch.randn((3, 1000), generator=gen) * 0.01).half()
        scale = (torch.randn((3, 1000), generator=gen) * 0.2).half()
        shift = (torch.randn((3, 1000), generator=gen) * 0.5).half()
        self._check(x, scale, shift, eps=1e-6)

    def test_offset_input_output_guards(self):
        rows, cols = 7, 100
        prefix, suffix = 137, 83
        host_x, host_scale, host_shift = self._random(rows, cols, 121)
        total = prefix + rows * cols + suffix
        x_store = torch.full((total,), 1234, dtype=torch.float16, device="xpu")
        scale_store = torch.full((total,), 1234, dtype=torch.float16, device="xpu")
        shift_store = torch.full((total,), 1234, dtype=torch.float16, device="xpu")
        out_store = torch.full((total,), -1234, dtype=torch.float16, device="xpu")
        x = x_store[prefix:-suffix].view(rows, cols)
        scale = scale_store[prefix:-suffix].view(rows, cols)
        shift = shift_store[prefix:-suffix].view(rows, cols)
        out = out_store[prefix:-suffix].view(rows, cols)
        x.copy_(host_x)
        scale.copy_(host_scale)
        shift.copy_(host_shift)
        self._launch(x, scale, shift, out)
        expected = self._reference(host_x, host_scale, host_shift, 1e-5).float()
        torch.testing.assert_close(out.cpu().float(), expected, rtol=2e-2, atol=2e-2)
        self.assertTrue(torch.all(x_store[:prefix] == 1234).item())
        self.assertTrue(torch.all(x_store[-suffix:] == 1234).item())
        self.assertTrue(torch.all(scale_store[:prefix] == 1234).item())
        self.assertTrue(torch.all(shift_store[-suffix:] == 1234).item())
        self.assertTrue(torch.all(out_store[:prefix] == -1234).item())
        self.assertTrue(torch.all(out_store[-suffix:] == -1234).item())

    def test_non_default_stream(self):
        x, scale, shift = self._random(8, 128, 141)
        x_dev, scale_dev, shift_dev = x.to("xpu"), scale.to("xpu"), shift.to("xpu")
        out = torch.empty_like(x_dev)
        stream = torch.xpu.Stream()
        with torch.xpu.stream(stream):
            self._launch(x_dev, scale_dev, shift_dev, out, eps=1e-5)
        torch.xpu.synchronize()
        expected = self._reference(x, scale, shift, 1e-5).float()
        torch.testing.assert_close(out.cpu().float(), expected, rtol=2e-2, atol=2e-2)

    def test_pipeline_timing(self):
        import torch.nn.functional as F

        count = 200
        for rows, cols in ((64, 1024), (128, 4096)):
            with self.subTest(rows=rows, cols=cols):
                x, scale, shift = self._random(rows, cols, rows + 2000)
                x_dev, scale_dev, shift_dev = x.to("xpu"), scale.to("xpu"), shift.to("xpu")
                out = torch.empty_like(x_dev)
                self._launch(x_dev, scale_dev, shift_dev, out)
                expected = self._reference(x, scale, shift, 1e-5).float()
                torch.testing.assert_close(out.cpu().float(), expected, rtol=2e-2, atol=2e-2)

                self._set_args(x_dev, scale_dev, shift_dev, out, 1e-5)
                qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
                for _ in range(20):
                    code = self.lib.a770_lb_launch(qptr, self.kernel, rows)
                    self.assertEqual(code, 0, self.lib.a770_lb_get_last_error())
                torch.xpu.synchronize()
                before = self._stats()
                start = time.perf_counter_ns()
                for _ in range(count):
                    code = self.lib.a770_lb_launch(qptr, self.kernel, rows)
                    self.assertEqual(code, 0, self.lib.a770_lb_get_last_error())
                torch.xpu.synchronize()
                native_us = (time.perf_counter_ns() - start) / (1000.0 * count)
                after = self._stats()
                self.assertEqual(after.native - before.native, count)

                for _ in range(20):
                    baseline = F.layer_norm(x_dev, (cols,), None, None, 1e-5)
                    baseline = baseline * (1.0 + scale_dev) + shift_dev
                torch.xpu.synchronize()
                start = time.perf_counter_ns()
                for _ in range(count):
                    baseline = F.layer_norm(x_dev, (cols,), None, None, 1e-5)
                    baseline = baseline * (1.0 + scale_dev) + shift_dev
                torch.xpu.synchronize()
                torch_us = (time.perf_counter_ns() - start) / (1000.0 * count)
                torch.testing.assert_close(baseline.cpu().float(), expected, rtol=2e-2, atol=2e-2)
                self.assertTrue(math.isfinite(native_us))
                self.assertGreater(native_us, 0)
                self.assertTrue(math.isfinite(torch_us))
                self.assertGreater(torch_us, 0)
                print(f"AdaLN timing shape={(rows, cols)} count={count} us/call "
                      f"ESIMD={native_us:.2f} torch decomposed F.layer_norm + "
                      f"mul(1+scale) + add(shift)={torch_us:.2f} "
                      f"speedup={torch_us / native_us:.2f}x", flush=True)

    def test_large_non_multiple_row_grid(self):
        rows, cols = 513, 192
        x, scale, shift = self._random(rows, cols, 2201)
        actual = self._check(x, scale, shift, eps=1e-5)
        self.assertEqual(actual.shape, (rows, cols))
        self.assertTrue(torch.isfinite(actual).all().item())

    def test_slm_simd_boundary_width_scan(self):
        for cols in (31, 32, 33, 63, 65, 127, 129):
            with self.subTest(cols=cols):
                x, scale, shift = self._random(4, cols, 2300 + cols)
                self._check(x, scale, shift, eps=1e-5)

    def test_extreme_input_amplitude_scaling(self):
        base, scale, shift = self._random(9, 257, 2401)
        for factor in (1e-3, 10.0):
            with self.subTest(factor=factor):
                x = (base.float() * factor).half()
                actual = self._check(x, scale, shift, eps=1e-6)
                expected = self._reference(x, scale, shift, 1e-6).float()
                relative = (actual - expected).abs() / (expected.abs() + 1e-2)
                self.assertLess(relative.max().item(), 0.25)

    def test_alternating_eps_updates_float_slot(self):
        x, scale, shift = self._random(6, 257, 2501)
        x = (x.float() * 0.1).half()
        scale.zero_()
        shift.zero_()
        x_dev, scale_dev, shift_dev = x.to("xpu"), scale.to("xpu"), shift.to("xpu")
        out = torch.empty_like(x_dev)
        eps_values = (1e-5, 1e-3, 1e-6, 1e-4, 1e-5, 1e-3, 1e-6, 1e-4)
        outputs = []
        for eps in eps_values:
            self._launch(x_dev, scale_dev, shift_dev, out, eps=eps)
            actual = out.cpu().float().clone()
            expected = self._reference(x, scale, shift, eps).float()
            torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
            outputs.append(actual)
        self.assertGreater((outputs[0] - outputs[1]).abs().max().item(), 0.0)

    def test_repeated_queued_launches_and_output_guard(self):
        rows, cols = 5, 129
        x, scale, shift = self._random(rows, cols, 2601)
        x_dev, scale_dev, shift_dev = x.to("xpu"), scale.to("xpu"), shift.to("xpu")
        count = rows * cols
        sentinel = -3210.0
        out_store = torch.full((count + 256,), sentinel, dtype=torch.float16, device="xpu")
        out = out_store[:count].view(rows, cols)
        self._launch(x_dev, scale_dev, shift_dev, out, eps=1e-5)
        first = out.cpu().clone()
        self._set_args(x_dev, scale_dev, shift_dev, out, 1e-5)
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        before = self._stats()
        codes = [self.lib.a770_lb_launch(qptr, self.kernel, rows) for _ in range(500)]
        torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(codes, [0] * 500, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.native - before.native, 500)
        self.assertTrue(torch.equal(out.cpu(), first))
        self.assertTrue(torch.all(out_store[count:] == sentinel).item())


if __name__ == "__main__":
    unittest.main()
