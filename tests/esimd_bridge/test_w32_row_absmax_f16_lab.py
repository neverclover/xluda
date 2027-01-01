"""DG2 ESIMD row absmax lab for per-token quantization.

Each work-item reduces one contiguous FP16 row. It handles the first element
separately if needed, then uses aligned 32-element blocks and a masked tail.
Clearing the sign bit orders all magnitudes, including subnormals, as unsigned
integers. Any NaN propagates, even alongside infinity. Otherwise the FP32
result is exact, with +0 for all-zero rows and +inf for either infinity.
There is no epsilon floor or division by 127.

From the repository root with xpu-daily, run ensure_compiled() from this
module on the CPU first (add tests/esimd_bridge to sys.path). Then use
gpu_lock.py to run python -B -m unittest discover -s tests/esimd_bridge
-p test_w32_row_absmax_f16_lab.py -v. Only the external lab directory below
receives build products. The test loads the deployed Layer B DLL directly.
Append -k test_stress_ to select the five boundary and stress tests. They
include 100 reproducible widths, with at least 20 primes, and 128 launches
that alternate between two XPU streams sharing one native kernel handle.

One A770 run on [2048, 4096] averaged 83.31 us for ESIMD and 1301.78 us
for torch XPU x.float().abs().amax(-1). Each mean covers 128 submissions
and one final synchronization after five warmups. ESIMD reuses its output
buffer and bound arguments. These wall times are observations only.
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
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "src/esimd_kernels/w32_row_absmax_f16.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_row_absmax_f16")
DLL = r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
SPEC_SIG = "ppii"  # x, out, cols, rows
SPEC_BX = 32


def _gx(rows: int) -> int:
    return (rows + SPEC_BX - 1) // SPEC_BX


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def ensure_compiled() -> Path:
    """Build our single DG2 entry outside the tree, before taking the GPU lock."""
    zebin = LAB / (SOURCE.stem + ".zebin")
    sidecar = LAB / "source.sha256"
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if (zebin.is_file() and sidecar.is_file()
            and sidecar.read_text(encoding="ascii").strip() == digest):
        return zebin

    LAB.mkdir(parents=True, exist_ok=True)
    b = _load_module("_row_absmax_tools", ROOT / "scripts/build_esimd_kernels.py")

    def run(*args):
        subprocess.run([str(arg) for arg in args], cwd=LAB, check=True, timeout=300)

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(b.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(b.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(b.CLIB_DIR.glob("libsycl-*.bc"))
    run(b.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(b.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    modules = [line.split("|", 1)[0] for line in table.read_text(encoding="utf-8").splitlines()
               if line.strip() and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected a single ESIMD module, got {modules}")
    code = LAB / modules[0]
    if not code.is_file():
        code = LAB.parent / modules[0]
    spv = LAB / "mod0.spv"
    run(b.LLVM_SPIRV, code, "-o", spv, *b.SPIRV_FLAGS)
    base = LAB / (SOURCE.stem + "_native")
    run(b.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    binary = base.with_suffix(".bin")
    if binary.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a native ELF")
    binary.replace(zebin)
    sidecar.write_text(digest + "\n", encoding="ascii")
    return zebin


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


class TestRowAbsmaxF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        blob = ensure_compiled().read_bytes()
        import torch

        es = _load_module("_row_absmax_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = DLL
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_NativeStats)]
        lib.a770_lb_get_stats.restype = None

        sample = torch.empty(1, dtype=torch.float16, device="xpu")
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Level Zero runtime unavailable")
        _qptr, ze_ctx, _nat, _is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(8 if t == "p" else 4 for t in SPEC_SIG))
        status = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(SPEC_SIG), SPEC_BX, C.byref(status),
        )
        if not handle or status.value:
            raise RuntimeError(f"create rc={status.value} {lib.a770_lb_get_last_error()!r}")
        cls.handle = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.handle)

        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        nargs = lib.a770_lb_kernel_properties(
            cls.handle, C.byref(local), C.byref(private), C.byref(spill)
        )
        if nargs != len(SPEC_SIG) or spill.value != 0:
            raise AssertionError(f"numKernelArgs={nargs}, spill_mem={spill.value}")
        base = lib.a770_lb_arg_storage(cls.handle)
        if not base:
            raise RuntimeError("Null argument storage")
        cls.args = []
        for index, kind in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            if lib.a770_lb_arg_offset(cls.handle, index, C.byref(offset)) != 0:
                raise RuntimeError(f"Missing kernel argument {index}")
            ctype = C.c_uint64 if kind == "p" else C.c_int32
            cls.args.append(ctype.from_address(base + offset.value))

    def _stats(self):
        stats = _NativeStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, x, out, count=1):
        """Bind once and time a batch of native submissions and one final drain."""
        rows, cols = x.shape
        self.assertEqual(x.dtype, torch.float16)
        self.assertEqual(x.device.type, "xpu")
        self.assertTrue(x.is_contiguous())
        self.assertEqual(out.shape, (rows,))
        self.assertEqual(out.dtype, torch.float32)
        self.assertEqual(out.device, x.device)
        self.assertTrue(out.is_contiguous())
        for arg, value in zip(self.args, (x.data_ptr(), out.data_ptr(), cols, rows)):
            arg.value = value

        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch, handle, gx = self.lib.a770_lb_launch, self.handle, _gx(rows)
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter()
        codes = [launch(qptr, handle, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = time.perf_counter() - start
        after = self._stats()
        self.assertEqual(codes, [0] * count)
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed

    def _check(self, host):
        x = host.to("xpu")
        out = torch.full((x.size(0),), -1.0, device=x.device, dtype=torch.float32)
        self._launch(x, out)
        got = out.cpu()
        ref = host.float().abs().amax(dim=-1)
        valid = ~torch.isnan(ref)
        self.assertTrue(torch.equal(torch.isnan(got), torch.isnan(ref)))
        self.assertTrue(torch.equal(got[valid], ref[valid]))
        # Float equality alone does not distinguish +0 and -0.
        self.assertFalse(torch.signbit(got[valid]).any().item())
        return got

    def test_all_binary16_encodings_one_column(self):
        patterns = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16)
        got = self._check(patterns.view(torch.float16).reshape(-1, 1))
        self.assertEqual(torch.isnan(got).sum().item(), 2046)
        self.assertEqual(torch.isposinf(got).sum().item(), 2)
        self.assertEqual((got == 0).sum().item(), 2)
        self.assertEqual((got == 2**-24).sum().item(), 2)
        self.assertEqual((got == 65504).sum().item(), 2)

    def test_short_signed_rows(self):
        x = torch.tensor([
            [-0., 0., -0., -0., 0., 0., -0.],
            [-8., -4., -2., -1., -3., -5., -6.],
            [1., -1., -3., 3., -3., 1., -2.],
            [0., -1., 2., 3., 4., 5., -7.5],
        ], dtype=torch.float16)
        got = self._check(x)
        self.assertEqual(got.tolist(), [0., 8., 3., 7.5])
        self.assertEqual(got.view(torch.int32)[0].item(), 0)

    def test_extremes_without_scale_floor(self):
        x = torch.zeros(5, 33, dtype=torch.float16)
        x[0] = -0.
        x[1, 31] = -(2**-24)
        x[2, 32] = 2**-14 - 2**-24
        x[3, 0] = -(2**-14)
        x[4, 16] = -65504.
        got = self._check(x)
        self.assertEqual(got[0].item(), 0.)
        self.assertEqual(got[1].item(), 2**-24)
        self.assertEqual(got[2].item(), 2**-14 - 2**-24)
        self.assertEqual(got[3].item(), 2**-14)
        self.assertEqual(got[4].item(), 65504.)

    def test_nan_dominates_infinity(self):
        x = torch.full((9, 65), -2., dtype=torch.float16)
        x[0, 0] = -math.inf
        x[1, -1] = math.inf
        x[2, 0], x[2, 32] = math.nan, math.inf
        x[3, 32], x[3, -1] = -math.inf, math.nan
        x[4, 31] = -math.nan
        x[5, 63] = math.nan
        x[6, 64] = math.nan
        x[7] = math.nan
        got = self._check(x)
        self.assertTrue(torch.isposinf(got[:2]).all().item())
        self.assertTrue(torch.isnan(got[2:8]).all().item())
        self.assertEqual(got[8].item(), 2.)

    def test_tail_does_not_include_next_row(self):
        for cols in (7, 31, 32, 33, 63, 64, 65, 127, 128, 129, 1000, 4097):
            with self.subTest(cols=cols):
                x = torch.zeros(35, cols, dtype=torch.float16)
                peaks = torch.arange(1, 36, dtype=torch.float32)
                x[:, 0] = peaks - 0.5
                x[:, -1] = -peaks
                got = self._check(x)
                self.assertTrue(torch.equal(got, peaks))

    def test_random_shapes(self):
        gen = torch.Generator().manual_seed(724)
        for rows, cols in ((1, 1), (31, 7), (32, 256), (33, 1000),
                           (67, 1024), (129, 4096), (3, 65537)):
            with self.subTest(rows=rows, cols=cols):
                x = torch.randn(rows, cols, generator=gen).half()
                got = self._check(x)
                self.assertTrue(torch.isfinite(got).all().item())
                self.assertTrue((got > 0).all().item())

    def test_large_offsets_and_red_zones(self):
        rows, prefix, suffix = 37, 65539, 257
        for cols in (1, 33, 1000):
            with self.subTest(cols=cols):
                # Poison both sides of the input. The odd offset also gives
                # a two-byte aligned first row, including for even widths.
                host = torch.full((prefix + rows * cols + suffix,), 65504.,
                                  dtype=torch.float16)
                values = host[prefix:-suffix].view(rows, cols)
                values.zero_()
                values[:, -1] = -torch.arange(1, rows + 1)
                storage = host.to("xpu")
                x = storage[prefix:-suffix].view(rows, cols)
                guard = -12345.5
                buffer = torch.full((prefix + rows + suffix,), guard,
                                    dtype=torch.float32, device="xpu")
                out = buffer[prefix:-suffix]
                self.assertEqual(x.data_ptr() - storage.data_ptr(), prefix * 2)
                self.assertEqual(out.data_ptr() - buffer.data_ptr(), prefix * 4)
                self._launch(x, out)
                result = buffer.cpu()
                expected = values.float().abs().amax(-1)
                self.assertTrue(torch.equal(result[prefix:-suffix], expected))
                self.assertTrue((result[:prefix] == guard).all().item())
                self.assertTrue((result[-suffix:] == guard).all().item())
                self.assertTrue(torch.equal(storage.cpu(), host))

    def test_unaligned_first_element_competes_with_block_and_tail(self):
        # All four rows start two bytes past a dword boundary. After peeling
        # column 0 there is one full block and a single tail element.
        host = torch.ones(4, 34, dtype=torch.float16)
        host[:, 0] = torch.tensor([-8., -2., -3., math.nan])
        host[:, 1] = torch.tensor([4., -5., 1., math.inf])
        host[:, 33] = torch.tensor([-6., 4., -7., -math.inf])
        storage = torch.empty(host.numel() + 1, dtype=torch.float16, device="xpu")
        x = storage[1:].view_as(host)
        x.copy_(host)
        self.assertEqual(x.data_ptr() % 4, 2)
        out = torch.full((4,), -1., dtype=torch.float32, device=x.device)
        self._launch(x, out)
        got = out.cpu()
        torch.testing.assert_close(got, host.float().abs().amax(-1),
                                   rtol=0, atol=0, equal_nan=True)
        self.assertEqual(got[:3].tolist(), [8., 5., 7.])
        self.assertTrue(torch.isnan(got[3]).item())

    def test_rebind_overwrites_previous_maxima(self):
        out = torch.empty(33, device="xpu", dtype=torch.float32)
        for cols, value in ((256, math.nan), (33, -65504.), (7, -0.25), (1, -0.)):
            host = torch.full((33, cols), value, dtype=torch.float16)
            self._launch(host.to("xpu"), out)
            torch.testing.assert_close(out.cpu(), host.float().abs().amax(-1),
                                       rtol=0, atol=0, equal_nan=True)
        self.assertEqual(torch.count_nonzero(out.cpu().view(torch.int32)).item(), 0)

    def test_pipeline_against_torch(self):
        rows, cols, count = 2048, 4096, 128
        host = torch.randn(rows, cols, generator=torch.Generator().manual_seed(32)).half()
        expected = host.float().abs().amax(-1)
        x = host.to("xpu")
        out = torch.full((rows,), -1., device=x.device, dtype=torch.float32)
        self._launch(x, out, count=5)
        self.assertTrue(torch.equal(out.cpu(), expected))
        for _ in range(5):
            baseline = x.float().abs().amax(-1)
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(baseline.cpu(), expected))

        out.fill_(-1.)
        native_s = self._launch(x, out, count)
        self.assertTrue(torch.equal(out.cpu(), expected))
        start = time.perf_counter()
        for _ in range(count):
            baseline = x.float().abs().amax(-1)
        torch.xpu.synchronize()
        torch_s = time.perf_counter() - start
        self.assertTrue(torch.equal(baseline.cpu(), expected))
        self.assertTrue(math.isfinite(native_s))
        self.assertGreater(native_s, 0)
        self.assertTrue(math.isfinite(torch_s))
        self.assertGreater(torch_s, 0)
        print(f"\nA770 FP16 [{rows}, {cols}], {count} calls, mean wall time "
              f"ESIMD {native_s * 1e6 / count:.2f} us, "
              f"torch float/abs/amax {torch_s * 1e6 / count:.2f} us", flush=True)

    def test_stress_signed_zero_rows(self):
        for cols in (1, 31, 32, 33, 1000, 4096):
            with self.subTest(cols=cols):
                host = torch.zeros(67, cols, dtype=torch.float16)
                host[1::2].fill_(-0.0)
                self.assertTrue(torch.signbit(host[1::2]).all().item())
                self.assertFalse(torch.signbit(host[::2]).any().item())
                got = self._check(host)
                self.assertTrue(torch.equal(got.view(torch.int32), torch.zeros_like(
                    got, dtype=torch.int32)))

    def test_stress_all_negative_rows(self):
        # Move the minimum through every SIMD lane and the final partial block.
        cols = 131
        host = torch.full((cols, cols), -0.5, dtype=torch.float16)
        peaks = torch.arange(1, cols + 1, dtype=torch.float32)
        host.diagonal().copy_(-peaks)
        self.assertTrue((host < 0).all().item())
        got = self._check(host)
        self.assertTrue(torch.equal(got, peaks))
        self.assertTrue(torch.equal(got, -host.float().amin(dim=-1)))

    def test_stress_finite_limits_infinities_and_nan(self):
        host = torch.full((9, 1031), -1., dtype=torch.float16)
        host[0, 0] = 65504.
        host[1, -1] = -65504.
        host[2, 31], host[2, 32] = -65504., 65504.
        host[3, 1024] = math.inf
        host[4, 0] = -math.inf
        host[5, 512], host[5, -1] = math.inf, -math.inf
        host[6, 32], host[6, -1] = math.nan, math.inf
        host[7, 0], host[7, 1029] = -math.inf, -math.nan
        host[8, 1023] = math.nan
        got = self._check(host)
        self.assertTrue(torch.equal(got[:3], torch.full((3,), 65504.)))
        self.assertTrue(torch.isposinf(got[3:6]).all().item())
        self.assertTrue(torch.isnan(got[6:]).all().item())

    def test_stress_100_random_widths(self):
        rng = random.Random(770)
        gen = torch.Generator().manual_seed(770)
        primes = [n for n in range(2, 258)
                  if all(n % d for d in range(2, math.isqrt(n) + 1))]
        widths = rng.sample(primes, 20) + rng.sample(range(258, 8193), 80)
        self.assertEqual(len(set(widths)), 100)
        for cols in widths:
            rows = rng.randrange(1, 12)
            with self.subTest(rows=rows, cols=cols):
                host = torch.randn(rows, cols, generator=gen).half()
                got = self._check(host)
                self.assertTrue(torch.equal(got, host.float().abs().amax(dim=-1)))

    def test_stress_shared_handle_two_streams(self):
        batches = 64
        gen = torch.Generator().manual_seed(2027)
        cases = []
        for rows, cols in ((7, 1031), (65, 509)):
            stream = torch.xpu.Stream()
            host = torch.randn(batches, rows, cols, generator=gen).half()
            # Give every submission a distinct maximum, including across streams.
            host[:, 0, -1] = -torch.arange(cols, cols + batches)
            x = host.to("xpu")
            out = torch.full((batches, rows), -1., dtype=torch.float32, device=x.device)
            cases.append((stream, x, out, host.float().abs().amax(-1)))
        self.assertNotEqual(cases[0][0].sycl_queue, cases[1][0].sycl_queue)

        # Finish default-stream initialization once. Keep every buffer alive
        # while the host rebinds the same kernel without draining either queue.
        torch.xpu.synchronize()
        before = self._stats()
        codes = []
        try:
            for i in range(batches):
                for stream, x, out, _ in cases:
                    with torch.xpu.stream(stream):
                        rows, cols = x.shape[1:]
                        values = (x[i].data_ptr(), out[i].data_ptr(), cols, rows)
                        for arg, value in zip(self.args, values):
                            arg.value = value
                        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
                        codes.append(self.lib.a770_lb_launch(qptr, self.handle, _gx(rows)))
        finally:
            torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(codes, [0] * (2 * batches))
        self.assertEqual(after.launches - before.launches, 2 * batches)
        self.assertEqual(after.errors_total, before.errors_total)
        for stream, _, out, expected in cases:
            with self.subTest(queue=stream.sycl_queue):
                self.assertTrue(torch.equal(out.cpu(), expected))
