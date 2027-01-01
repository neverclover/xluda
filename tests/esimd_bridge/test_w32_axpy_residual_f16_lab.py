r"""DG2 lab for out = half(alpha * float(x) + beta * float(y)).

The single entry takes (x, y, out, alpha, beta, n), signature pppffi.
Use three contiguous FP16 vectors with 2-byte aligned starts and a positive
signed int length. A group of 32 work-items processes 1024 elements, including
a masked final vector. No pointer realignment or input copies in the launcher.

From the worktree with xpu-daily, CUDA_A770_DISABLE=1 and the deployed bin
directory first on PATH, run these two steps separately.

1. On the CPU, put tests/esimd_bridge on sys.path and call
   test_w32_axpy_residual_f16_lab.ensure_compiled(). The source digest and
   native image live under G:\xluda-esimd\kernels_lab\w32_axpy_residual_f16.
2. Under gpu_lock.py run python -B -m unittest discover -s tests/esimd_bridge
   -p test_w32_axpy_residual_f16_lab.py -v. Only the cached image is needed.
   Append -k test_stress_ to select the five extended tests. They cover every
   length from 1 to 4097, shared storage, 3/5-half offsets, rounding and timing.

Each FP32 product rounds before addition, including nearly cancelling terms.
The FP16 conversion rounds 65519 to 65504 and 65520 to infinity, with the
same thresholds for negative magnitudes. The two-op FP16 benchmark reuses
output storage and computes mul(x, alpha) then add_(y, alpha=beta).

Arc A770 measurements after warm-up, 128 calls and one final sync per batch
(wall time per call, native arguments and output buffer prepared once).

* n=1,048,579 with reusable FP16 outputs averaged 75.04 us native and
  132.81 us for the two eager operations described above.
* n=1,048,576 averaged 79.63 us native and 403.82 us for the eager FP32
  expression including casts, products, sum and tensor allocations.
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
STEM = "w32_axpy_residual_f16"
SOURCE = ROOT / "src" / "esimd_kernels" / f"{STEM}.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
DLL = r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
SPEC_SIG = "pppffi"
SPEC_BX = 32
GX_DIV = SPEC_BX * 32
ARG_TYPES = {"p": C.c_uint64, "f": C.c_float, "i": C.c_int32}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Build just the lab image, without initializing Torch or the GPU."""
    image = LAB / f"{STEM}.zebin"
    sidecar = LAB / "source.sha256"
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if (image.is_file() and sidecar.is_file()
            and sidecar.read_text(encoding="ascii").strip() == digest):
        return image

    LAB.mkdir(parents=True, exist_ok=True)
    tools = _load_module("_axpy_build_tools", ROOT / "scripts" / "build_esimd_kernels.py")

    def run(*args):
        subprocess.run(args, check=True, cwd=LAB, timeout=300)

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tools.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tools.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tools.CLIB_DIR.glob("libsycl-*.bc"))
    if not libs:
        raise FileNotFoundError("SYCL device libraries missing")
    run(tools.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(tools.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)

    # The Symbols column lists the entry points in each post-link module.
    entries = []
    for line in table.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("["):
            code, _, symbols = line.split("|")
            for name in (LAB / symbols).read_text(encoding="utf-8").splitlines():
                if name:
                    entries.append((LAB / code, name))
    if len(entries) != 1:
        raise RuntimeError(f"Expected one ESIMD kernel, found {entries}")
    spv = LAB / "mod0.spv"
    run(tools.LLVM_SPIRV, entries[0][0], "-o", spv, *tools.SPIRV_FLAGS)
    base = LAB / f"{STEM}_native"
    run(tools.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    binary = base.with_suffix(".bin")
    if binary.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a native ELF image")
    binary.replace(image)
    sidecar.write_text(digest + "\n", encoding="ascii")
    return image


def _groups(n):
    return (n + GX_DIV - 1) // GX_DIV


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


class TestAxpyResidualF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        import torch

        cls.torch = torch
        cls.max_abs = cls.max_rel_l2 = 0.0
        sample = torch.empty(1, device="xpu", dtype=torch.float16)
        es = _load_module("_axpy_esimd_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = DLL
        lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        cls.lib = lib
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_NativeStats)]
        lib.a770_lb_get_stats.restype = None

        rt = es._rt()
        if rt is None:
            raise RuntimeError("ESIMD Level Zero runtime unavailable")
        qptr, ze_ctx, nat, is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        cls.is_imm = bool(is_imm)
        cls.sizes = [C.sizeof(ARG_TYPES[ch]) for ch in SPEC_SIG]
        sizes_arr = (C.c_uint32 * len(SPEC_SIG))(*cls.sizes)
        status = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes_arr, len(SPEC_SIG), SPEC_BX, C.byref(status),
        )
        if not handle or status.value:
            raise RuntimeError(f"create rc={status.value} {lib.a770_lb_get_last_error()!r}")
        cls.kernel = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        cls.num_args = lib.a770_lb_kernel_properties(
            cls.kernel, C.byref(local), C.byref(private), C.byref(spill)
        )
        cls.spill_mem = spill.value
        if cls.num_args != len(SPEC_SIG) or cls.spill_mem != 0:
            raise AssertionError(f"numKernelArgs={cls.num_args} spill_mem={cls.spill_mem}")

        base = lib.a770_lb_arg_storage(cls.kernel)
        if not base:
            raise RuntimeError("Missing native argument storage")
        cls.args = []
        for i, ch in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            rc = lib.a770_lb_arg_offset(cls.kernel, i, C.byref(offset))
            if rc:
                raise RuntimeError(f"arg_offset({i}) rc={rc}")
            cls.args.append(ARG_TYPES[ch].from_address(base + offset.value))

    @classmethod
    def tearDownClass(cls):
        print(f"{STEM} numKernelArgs={cls.num_args} spill_mem={cls.spill_mem} "
              f"max_abs={cls.max_abs:.6g} max_rel_l2={cls.max_rel_l2:.6g}", flush=True)

    def _stats(self):
        stats = _NativeStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, x, y, out, alpha, beta, repeats=1):
        """Stage a legal case once and verify native counters for the entire batch."""
        torch = self.torch
        n = x.numel()
        values = (x.data_ptr(), y.data_ptr(), out.data_ptr(), alpha, beta, n)
        for slot, value in zip(self.args, values, strict=True):
            slot.value = value
        gx = _groups(n)
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch
        before = self._stats()
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        codes = [launch(queue, self.kernel, gx) for _ in range(repeats)]
        torch.xpu.synchronize()
        elapsed = time.perf_counter_ns() - start
        after = self._stats()
        self.assertEqual(codes, [0] * repeats, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.errors_total, before.errors_total)
        self.assertEqual(after.launches - before.launches, repeats)
        self.assertEqual(after.launches_immediate - before.launches_immediate,
                         repeats if self.is_imm else 0)
        return elapsed / (1000 * repeats)

    def _inputs(self, n):
        torch = self.torch
        gen = torch.Generator().manual_seed(7301 + n)
        return torch.randn((2, n), generator=gen).half().unbind()

    def _check_result(self, out, reference):
        torch = self.torch
        self.assertEqual(out.shape, reference.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.device, torch.device("xpu", torch.xpu.current_device()))
        self.assertTrue(out.is_contiguous())
        got = out.cpu()
        self.assertTrue(torch.isfinite(got).all().item())
        diff = got.float() - reference.float()
        max_abs = diff.abs().max().item()
        norm = torch.linalg.vector_norm(reference.float()).item()
        rel_l2 = torch.linalg.vector_norm(diff).item() / max(norm, 1e-12)
        cls = type(self)
        cls.max_abs = max(cls.max_abs, max_abs)
        cls.max_rel_l2 = max(cls.max_rel_l2, rel_l2)
        self.assertLessEqual(max_abs, 2e-2)
        self.assertLessEqual(rel_l2, 1e-3)
        torch.testing.assert_close(got, reference, rtol=0, atol=2e-2)
        return got

    def _case(self, x, y, alpha, beta, offsets=(0, 0, 0), guard=GX_DIV):
        """Keep the inputs at allocation ends and surround the output with canaries."""
        torch = self.torch
        n = x.numel()
        px, py, po = offsets
        start = guard + po
        stop = start + n
        hx = torch.cat((x.new_full((px,), -417), x))
        hy = torch.cat((y.new_full((py,), 719), y))
        ho = x.new_full((stop + guard,), 1177)
        ho[:start].fill_(-1399)
        ho[start:stop].fill_(float("nan"))
        bx, by, bo = hx.to("xpu"), hy.to("xpu"), ho.to("xpu")
        xv, yv, out = bx[px:], by[py:], bo[start:stop]
        self.assertEqual(xv.data_ptr() % 16, (2 * px) % 16)
        self.assertEqual(yv.data_ptr() % 16, (2 * py) % 16)
        self.assertEqual(out.data_ptr() % 16, (2 * start) % 16)
        self.assertEqual(xv.numel(), n)
        self.assertEqual(yv.shape, xv.shape)
        self.assertEqual(out.storage_offset(), start)
        self.assertGreaterEqual(bo.numel() - stop, GX_DIV)

        self._launch(xv, yv, out, alpha, beta)
        reference = (alpha * x.float() + beta * y.float()).half()
        got = self._check_result(out, reference)
        actual = bo.cpu()
        self.assertTrue(torch.equal(actual[:start], ho[:start]), "prefix overwritten")
        self.assertTrue(torch.equal(actual[stop:], ho[stop:]), "suffix overwritten")
        self.assertTrue(torch.equal(bx.cpu(), hx), "x storage modified")
        self.assertTrue(torch.equal(by.cpu(), hy), "y storage modified")
        return got

    def test_native_layout_and_grid(self):
        self.assertEqual(self.num_args, len(SPEC_SIG))
        self.assertEqual(self.spill_mem, 0)
        self.assertEqual(self.sizes, [8, 8, 8, 4, 4, 4])
        self.assertEqual(len(self.args), 6)
        for left, right in zip(self.args, self.args[1:]):
            self.assertLessEqual(C.addressof(left) + C.sizeof(left), C.addressof(right))
        self.assertEqual(_groups(1), 1)
        self.assertEqual(_groups(1024), 1)
        self.assertEqual(_groups(1025), 2)
        self.assertEqual(_groups(2**31 - 1), 2**21)

    def test_single_element(self):
        torch = self.torch
        x = torch.tensor([2.0], dtype=torch.float16)
        got = self._case(x, -2 * x, 1.25, -0.75, offsets=(3, 4, 3))
        self.assertEqual(got.item(), 5.5)

    def test_each_partial_vector(self):
        for n in range(2, 33):
            with self.subTest(n=n):
                self._case(*self._inputs(n), 0.75, -1.25)

    def test_vector_and_group_boundaries(self):
        for n in (33, 63, 64, 65, 1023, 1024, 1025, 2047, 2048, 2049):
            with self.subTest(n=n):
                self._case(*self._inputs(n), -1.375, 0.625)

    def test_every_half_alignment(self):
        x, y = self._inputs(3 * GX_DIV + 19)
        for i in (3, 4, 1, 2, 5, 6, 7, 0):
            offsets = (i, 7 - i, (3 * i) % 8)
            with self.subTest(offsets=offsets):
                self._case(x, y, 0.8125, -0.4375, offsets=offsets)

    def test_large_offset_redzones(self):
        x, y = self._inputs(131_103)
        self._case(x, y, -0.31723, 1.21351, offsets=(4099, 8196, 16389), guard=8192)

    def test_zero_weights(self):
        x, y = self._inputs(777)
        self.assertTrue(self.torch.equal(self._case(x, y, 0.0, 1.0), y))
        self.assertTrue(self.torch.equal(self._case(x, y, -1.0, 0.0), -x))
        zeros = self._case(x, y, 0.0, 0.0)
        self.assertEqual(zeros.count_nonzero().item(), 0)

    def test_sum_and_difference(self):
        x, y = self._inputs(4099)
        self.assertTrue(self.torch.equal(self._case(x, y, 1.0, 1.0), x + y))
        diff = self._case(x, y, 1.0, -1.0)
        self.assertTrue(self.torch.equal(diff, x - y))
        cancelled = self._case(x, x, 1.125, -1.125)
        self.assertEqual(cancelled.count_nonzero().item(), 0)

    def test_fp32_products_and_coefficients(self):
        torch = self.torch
        # Rounding 2047 * 1.5 to half first loses 0.5. 60000 * 1.5 overflows half.
        x = torch.tensor([2047, 60000], dtype=torch.float16).repeat(17)
        y = torch.tensor([3070, 60000], dtype=torch.float16).repeat(17)
        got = self._case(x, y, 1.5, -1.0)
        self.assertTrue((got[::2] == 0.5).all().item())
        self.assertTrue((got[1::2] == 30000).all().item())
        # The extra coefficient bit would be lost if alpha were narrowed to half.
        x = x.new_full((65,), 2048)
        got = self._case(x, x, 1.0 + 2**-12, -1.0)
        self.assertTrue((got == 0.5).all().item())

    def test_pipeline(self):
        torch = self.torch
        n, repeats = 1 << 20, 128
        alpha, beta = 0.875, -0.375
        hx, hy = self._inputs(n)
        reference = (alpha * hx.float() + beta * hy.float()).half()
        x, y = hx.to("xpu"), hy.to("xpu")
        out = torch.empty_like(x)

        def eager():
            return (alpha * x.float() + beta * y.float()).half()

        self._launch(x, y, out, alpha, beta, repeats=8)
        self._check_result(out, reference)
        for _ in range(8):
            baseline = eager()
        torch.xpu.synchronize()
        self._check_result(baseline, reference)

        out.fill_(float("nan"))
        native_us = self._launch(x, y, out, alpha, beta, repeats=repeats)
        self._check_result(out, reference)
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(repeats):
            baseline = eager()
        torch.xpu.synchronize()
        eager_us = (time.perf_counter_ns() - start) / (1000 * repeats)
        self._check_result(baseline, reference)

        self.assertTrue(math.isfinite(native_us))
        self.assertGreater(native_us, 0.0)
        self.assertTrue(math.isfinite(eager_us))
        self.assertGreater(eager_us, 0.0)
        print(f"{STEM} n={n} batch={repeats} native={native_us:.2f} us/call "
              f"torch_eager={eager_us:.2f} us/call", flush=True)

    def test_stress_all_lengths_through_4097(self):
        """Every odd, even and prime length gets a distinct row and a guarded tail."""
        torch = self.torch
        limit = 4097
        hx, hy = self._inputs(limit)
        alpha, beta = -0.5, 1.25
        reference = (alpha * hx.float() + beta * hy.float()).half()
        x, y = hx.to("xpu"), hy.to("xpu")
        width = _groups(limit) * GX_DIV
        rows = torch.full((limit, width), -4096, device="xpu", dtype=torch.float16)
        row_bytes = rows.stride(0) * rows.element_size()
        base = rows.data_ptr()
        xp, yp, op, a, b, length = self.args
        xp.value, yp.value = x.data_ptr(), y.data_ptr()
        a.value, b.value = alpha, beta
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        before = self._stats()
        codes = []
        for n in range(1, limit + 1):
            op.value = base + (n - 1) * row_bytes
            length.value = n
            codes.append(self.lib.a770_lb_launch(queue, self.kernel, _groups(n)))
        torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(codes, [0] * limit, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, limit)
        self.assertEqual(after.errors_total, before.errors_total)
        guard = hx.new_full((width,), -4096)
        for n, row in enumerate(rows.cpu().unbind(), start=1):
            self.assertTrue(torch.equal(row[:n], reference[:n]), f"wrong output at n={n}")
            self.assertTrue(torch.equal(row[n:], guard[n:]), f"tail overwritten at n={n}")

    def test_stress_shared_storage_redzones(self):
        torch = self.torch
        n = 2053
        x, y = self._inputs(n)
        left = x.new_full((2 * GX_DIV + 3,), -2136)
        right = x.new_full((3 * GX_DIV + 5,), 1529)
        # All three vectors share one allocation with independent guards around out.
        host = torch.cat((x, left, x.new_full((n,), float("nan")), right, y))
        storage = host.to("xpu")
        start = n + left.numel()
        stop = start + n
        xv, out, yv = storage[:n], storage[start:stop], storage[-n:]
        self.assertEqual(out.data_ptr(), storage.data_ptr() + start * storage.element_size())
        self._launch(xv, yv, out, -0.75, 1.5)
        self._check_result(out, (-0.75 * x.float() + 1.5 * y.float()).half())
        actual = storage.cpu()
        self.assertTrue(torch.equal(actual[n:start], left), "left redzone modified")
        self.assertTrue(torch.equal(actual[stop:-n], right), "right redzone modified")
        self.assertTrue(torch.equal(actual[:n], x))
        self.assertTrue(torch.equal(actual[-n:], y))

    def test_stress_exact_offsets_three_and_five(self):
        torch = self.torch
        n = 4093
        hx, hy = self._inputs(n + 5)
        bx, by = hx.to("xpu"), hy.to("xpu")
        for px, py, po in ((3, 5, 3), (5, 3, 5)):
            with self.subTest(offsets=(px, py, po)):
                bo = torch.full((po + n + GX_DIV,), 1977, device="xpu", dtype=torch.float16)
                x, y, out = bx[px:px + n], by[py:py + n], bo[po:po + n]
                for view, offset in ((x, px), (y, py), (out, po)):
                    self.assertEqual(view.storage_offset(), offset)
                    self.assertEqual(view.data_ptr() % 16, 2 * offset)
                self._launch(x, y, out, 0.75, -1.25)
                ref = (0.75 * hx[px:px + n].float() - 1.25 * hy[py:py + n].float()).half()
                self.assertTrue(torch.equal(self._check_result(out, ref), ref))
                actual = bo.cpu()
                self.assertTrue((actual[:po] == 1977).all().item())
                self.assertTrue((actual[po + n:] == 1977).all().item())

    def test_stress_extreme_coefficients_and_overflow(self):
        torch = self.torch
        tiny = 2.0**-24
        large, small = 2.0**39, 2.0**-39
        x = torch.tensor([0, tiny, -tiny, 0], dtype=torch.float16)
        y = torch.tensor([32768, 0, 0, -32768], dtype=torch.float16)
        exact = torch.tensor([tiny, 32768, -32768, -tiny], dtype=torch.float16)
        self.assertTrue(torch.equal(self._case(x, y, large, small), exact))
        self.assertTrue(torch.equal(self._case(y, x, -small, -large), -exact))

        # Round to nearest even at the half overflow threshold, on both signs.
        x = x.new_tensor([65504, 65504, 65504, -65504, -65504, -65504])
        y = y.new_tensor([0, 15, 16, 0, -15, -16])
        out = torch.full_like(x, float("nan"), device="xpu")
        self._launch(x.to("xpu"), y.to("xpu"), out, 1.0, 1.0)
        got = out.cpu()
        self.assertTrue(torch.equal(got, (x.float() + y.float()).half()))
        self.assertEqual(got[:3].tolist(), [65504, 65504, math.inf])
        self.assertTrue(torch.equal(got[3:], -got[:3]))
        print(f"{STEM} FP16(65504, 65519, 65520)={got[:3].tolist()} "
              f"negative={got[3:].tolist()}", flush=True)

        # Each product requires rounding in FP32 before the two terms cancel.
        values = x.new_full((65,), 2047)
        cancelled = self._case(values, values, 65537.0, -65537.0)
        self.assertEqual(cancelled.count_nonzero().item(), 0)

    def test_stress_two_kernel_eager_pipeline(self):
        torch = self.torch
        n, repeats = (1 << 20) + 3, 128
        # Doubling these FP16 inputs is exact, so the first eager op loses no bits.
        alpha, beta = 2.0, -0.5
        hx, hy = self._inputs(n)
        reference = (alpha * hx.float() + beta * hy.float()).half()
        x, y = hx.to("xpu"), hy.to("xpu")
        native, eager = torch.empty_like(x), torch.empty_like(x)

        def two_ops():
            torch.mul(x, alpha, out=eager)
            eager.add_(y, alpha=beta)

        self._launch(x, y, native, alpha, beta, repeats=8)
        for _ in range(8):
            two_ops()
        torch.xpu.synchronize()
        self._check_result(native, reference)
        self._check_result(eager, reference)
        native.fill_(float("nan"))
        eager.fill_(float("nan"))
        native_us = self._launch(x, y, native, alpha, beta, repeats=repeats)
        start = time.perf_counter_ns()
        for _ in range(repeats):
            two_ops()
        torch.xpu.synchronize()
        eager_us = (time.perf_counter_ns() - start) / (1000 * repeats)
        self._check_result(native, reference)
        self._check_result(eager, reference)
        for us in (native_us, eager_us):
            self.assertTrue(math.isfinite(us))
            self.assertGreater(us, 0.0)
        print(f"{STEM} n={n} batch={repeats} native={native_us:.2f} us/call "
              f"torch_mul_add_={eager_us:.2f} us/call", flush=True)


if __name__ == "__main__":
    unittest.main()
