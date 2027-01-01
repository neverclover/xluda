"""Standalone DG2 W4A16 GEMV lab.

The contiguous ABI is packed uint8[M,K//2], scales float32[M,K//group_size],
x float16[K], y float32[M], then three int32 values M, K, group_size. M and K
are positive, group_size is 32, 64 or 128 and divides K. Little-nibble-first
means byte j has even k=2*j in bits 0..3 and odd k=2*j+1 in bits 4..7.
Each unsigned nibble u denotes q=u-8. Each row computes the FP32 dot product
of q * scales[m,k//group_size] with x. Launch bx=16, gx=(M+15)//16.

With the xpu-daily interpreter and tests/esimd_bridge on sys.path, import
this module and call ensure_compiled() outside gpu_lock. Then run unittest
discover -s tests/esimd_bridge -p test_w32_w4a16_gemv_f16_lab.py -v via
gpu_lock. The launcher uses only the lab zebin and the deployed Layer B DLL.
Add -k test_stress_ to run just the five extra tests. They isolate the first
and last nibble and an interior byte, check constant rows, guard odd row
counts, sample both sides of each scale change and compare 50 seeded random
matrices with CPU FP32 results. The stress test varies input storage offsets.
It reports total weights divided by total timed seconds across 50 batches
of 128 launches, excluding packing, transfers, warmup and reference checks.

One A770 run at M=2048, K=1024, group_size=128 averaged 59.71 us per
ESIMD launch and 817.25 us per torch XPU unpack + FP32 scale + mv chain.
Both paths start with resident packed inputs and preallocated output.
Timings include host submission and one final sync per 128 calls after
warmup. The ESIMD path reuses the bound arguments across the batch.
"""
import ctypes as C
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "w32_w4a16_gemv_f16"
SOURCE = ROOT / "src" / "esimd_kernels" / f"{STEM}.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_w4a16_gemv_f16")
SPEC_SIG = "ppppiii"
SPEC_BX = 16
GX_DIV = SPEC_BX


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def ensure_compiled() -> Path:
    """Reuse a source-matched ELF before loading any compiler or XPU code."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    zebin = LAB / f"{STEM}.zebin"
    if zebin.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return zebin

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load("_w4a16_build", ROOT / "scripts" / "build_esimd_kernels.py")

    def run(tool, *args):
        subprocess.run([tool, *args], cwd=LAB, check=True, timeout=300)

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tc.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tc.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tc.CLIB_DIR.glob("libsycl-*.bc"))
    if not libs:
        raise FileNotFoundError("missing SYCL device libraries")
    run(tc.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(tc.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    modules = [line.split("|")[0] for line in table.read_text("utf-8").splitlines()
               if line and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"expected one ESIMD module, got {modules}")
    spv = LAB / "mod0.spv"
    run(tc.LLVM_SPIRV, LAB / modules[0], "-o", spv, *tc.SPIRV_FLAGS)
    base = LAB / f"{STEM}_native"
    binary = base.with_suffix(".bin")
    binary.unlink(missing_ok=True)
    run(tc.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    if binary.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a native ELF")
    dump = LAB / "disasm"
    run(tc.OCLOC, "disasm", "-file", binary, "-dump", dump)
    info = (dump / ".ze_info").read_text("utf-8")
    indices = sorted({int(i) for i in re.findall(r"arg_index:\s*(\d+)", info)})
    if info.count("execution_env:") != 1 or indices != list(range(len(SPEC_SIG))):
        raise RuntimeError(f"expected one kernel with seven arguments, got {indices}")
    stamp.unlink(missing_ok=True)
    binary.replace(zebin)
    stamp.write_text(digest + "\n", encoding="ascii")
    return zebin


def _pack(u):
    """Pair consecutive unsigned codes in row-major order using Python integers."""
    codes = iter(u.flatten().tolist())
    return bytes(lo | (hi << 4) for lo, hi in zip(codes, codes, strict=True))


class _Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def native(self):
        return self.launches_immediate + self.launches_queue_ring


class TestW4A16GemvF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        # Keep torch entirely out of the CPU build path.
        global torch
        import torch

        es = _load("_w4a16_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
        name = "CUDA_A770_LAYERB_L0_DLL"
        dll = r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        if name in os.environ:
            cls.addClassCleanup(os.environ.__setitem__, name, os.environ[name])
        else:
            cls.addClassCleanup(os.environ.pop, name, None)
        os.environ[name] = dll
        lib = cls.lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        if Path(lib._name) != Path(dll):
            raise RuntimeError("expected the deployed Layer B launcher")
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None
        sample = torch.empty(1, dtype=torch.uint8, device="xpu")
        rt = es._rt()
        if rt is None:
            raise RuntimeError("ESIMD Level Zero runtime unavailable")
        _, ze_ctx, _, _ = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(8 if c == "p" else 4 for c in SPEC_SIG))
        st = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(sizes), SPEC_BX, C.byref(st),
        )
        if not handle or st.value:
            raise RuntimeError(f"create_kernel rc={st.value} {lib.a770_lb_get_last_error()!r}")
        cls.kernel = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        cls.num_args = lib.a770_lb_kernel_properties(
            cls.kernel, C.byref(local), C.byref(private), C.byref(spill),
        )
        cls.spill = spill.value
        if cls.num_args != len(SPEC_SIG) or cls.spill != 0:
            raise AssertionError(f"numKernelArgs={cls.num_args}, spill={cls.spill}")
        base = lib.a770_lb_arg_storage(cls.kernel)
        if not base:
            raise RuntimeError("null kernel argument storage")
        cls.args = []
        for i, kind in enumerate(SPEC_SIG):
            off = C.c_uint32()
            if lib.a770_lb_arg_offset(cls.kernel, i, C.byref(off)) != 0:
                raise RuntimeError(f"missing kernel argument {i}")
            field = C.c_uint64 if kind == "p" else C.c_int32
            cls.args.append(field.from_address(base + off.value))

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, packed, scales, x, y, group, count=1):
        m, k = y.numel(), x.numel()
        values = (packed.data_ptr(), scales.data_ptr(), x.data_ptr(), y.data_ptr(),
                  m, k, group)
        for arg, value in zip(self.args, values, strict=True):
            arg.value = value
        gx = (m + GX_DIV - 1) // GX_DIV
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        self.assertIsNotNone(queue.value)
        launch = self.lib.a770_lb_launch
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(queue, self.kernel, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed_us = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count)
        self.assertEqual(after.native - before.native, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed_us

    def _check_output(self, y, expected):
        self.assertEqual(y.shape, expected.shape)
        self.assertEqual(y.dtype, torch.float32)
        self.assertEqual(y.device.type, "xpu")
        actual = y.cpu()
        self.assertTrue(torch.isfinite(actual).all().item())
        diff = torch.linalg.vector_norm(actual - expected).item()
        norm = torch.linalg.vector_norm(expected).item()
        if norm == 0:
            self.assertEqual(diff, 0.0)
        rel_l2 = diff / norm if norm else 0.0
        self.assertLessEqual(rel_l2, 1.5e-2)
        torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-3)
        return actual, rel_l2

    def _case(self, u, scales, x, group, *, offset=19, benchmark=False):
        m, k = u.shape
        self.assertGreater(m, 0)
        self.assertGreater(k, 0)
        self.assertIn(group, (32, 64, 128))
        self.assertEqual(k % group, 0)
        self.assertEqual(u.dtype, torch.uint8)
        self.assertLess(u.max().item(), 16)
        self.assertEqual(scales.shape, (m, k // group))
        self.assertEqual(scales.dtype, torch.float32)
        self.assertEqual(x.shape, (k,))
        self.assertEqual(x.dtype, torch.float16)

        # Independent CPU reference starts from the codes before any packing.
        weights = (u.float() - 8.0) * scales.repeat_interleave(group, dim=1)
        expected = torch.mv(weights, x.float())
        raw = _pack(u)
        self.assertEqual(len(raw), m * (k // 2))
        packed = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(m, k // 2).to("xpu")
        scales, x = scales.contiguous().to("xpu"), x.contiguous().to("xpu")
        self.assertEqual(packed.stride(), (k // 2, 1))
        self.assertEqual(packed.dtype, torch.uint8)
        self.assertEqual(packed.device, x.device)
        self.assertEqual(scales.device, x.device)

        guard = -765432.5
        storage = torch.full((offset + m + 257,), guard, dtype=torch.float32, device=x.device)
        y = storage.narrow(0, offset, m)
        y.fill_(float("nan"))
        self.assertEqual(y.data_ptr() - storage.data_ptr(), 4 * offset)
        self.assertEqual(y.device, x.device)
        self._launch(packed, scales, x, y, group)
        actual, _ = self._check_output(y, expected)
        if benchmark:
            self._benchmark(packed, scales, x, y, group, expected)
        snapshot = storage.cpu()
        self.assertTrue((snapshot[:offset] == guard).all().item())
        self.assertTrue((snapshot[offset + m:] == guard).all().item())
        return actual

    def _random_case(self, m, k, group, **kwargs):
        gen = torch.Generator().manual_seed(1009 * m + k + group)
        u = torch.randint(16, (m, k), generator=gen, dtype=torch.uint8)
        scales = torch.rand((m, k // group), generator=gen) * 0.25
        x = torch.randn(k, generator=gen).half()
        return self._case(u, scales, x, group, **kwargs)

    def _benchmark(self, packed, scales, x, y, group, expected):
        m, k = y.numel(), x.numel()
        baseline = torch.empty_like(y)

        def torch_chain():
            pairs = torch.stack((packed & 15, packed >> 4), dim=-1)
            w = pairs.view(m, -1, group).float().sub_(8.0).mul_(scales.unsqueeze(-1))
            torch.mv(w.view(m, k), x.float(), out=baseline)

        count = 128
        for _ in range(5):
            torch_chain()
        torch.xpu.synchronize()
        self._check_output(baseline, expected)
        self._launch(packed, scales, x, y, group, count=5)
        y.fill_(float("nan"))
        native_us = self._launch(packed, scales, x, y, group, count=count)
        _, rel_l2 = self._check_output(y, expected)

        baseline.fill_(float("nan"))
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        for _ in range(count):
            torch_chain()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)
        self._check_output(baseline, expected)
        for us in (native_us, torch_us):
            self.assertTrue(math.isfinite(us))
            self.assertGreater(us, 0.0)
        print(f"\nW4A16 M={m} K={k} group={group} n={count} "
              f"ESIMD={native_us:.2f} us torch unpack+scale+mv={torch_us:.2f} us "
              f"torch/ESIMD={torch_us / native_us:.2f}x rel_L2={rel_l2:.3e}", flush=True)

    def test_kernel_abi(self):
        self.assertIsNotNone(self.kernel.value)
        self.assertEqual(self.num_args, len(SPEC_SIG))
        self.assertEqual(self.spill, 0)
        self.assertEqual([C.sizeof(arg) for arg in self.args], [8, 8, 8, 8, 4, 4, 4])
        self.assertGreaterEqual(self._stats().kernels_created, 1)

    def test_first_nibble_probe(self):
        u = torch.zeros((1, 32), dtype=torch.uint8)
        u[0, 0] = 15
        self.assertEqual(_pack(u), bytes([0x0f]) + bytes(15))
        x = torch.zeros(32, dtype=torch.float16)
        x[0] = 1
        first = self._case(u, torch.ones(1, 1), x, 32)
        self.assertEqual(first.item(), 7.0)
        x[0], x[1] = 0, 1
        second = self._case(u, torch.ones(1, 1), x, 32)
        self.assertEqual(second.item(), -8.0)

    def test_all_byte_values(self):
        b = torch.arange(256).view(16, 16)
        u = torch.stack((b % 16, b // 16), dim=-1).reshape(16, 32).byte()
        self.assertEqual(_pack(u), bytes(range(256)))
        x = torch.tensor([1, -2] * 16, dtype=torch.float16)
        y = self._case(u, torch.ones(16, 1), x, 32)
        self.assertEqual(y[0].item(), 248.0)
        self.assertEqual(y[-1].item(), -232.0)

    def test_scale_transitions(self):
        for group in (32, 64, 128):
            with self.subTest(group=group):
                u = torch.full((3, 3 * group), 9, dtype=torch.uint8)
                x = torch.zeros(3 * group, dtype=torch.float16)
                x[group - 1], x[group] = 1, 2
                x[2 * group - 1], x[2 * group], x[-1] = 4, 8, 16
                scales = torch.tensor([[1., 0., 0.], [0., 3., 0.], [0., 0., 0.5]])
                y = self._case(u, scales, x, group)
                self.assertEqual(y.tolist(), [1., 18., 12.])

    def test_fp32_scale_and_output(self):
        u = torch.full((2, 32), 15, dtype=torch.uint8)
        u[1].zero_()
        x = torch.full((32,), 1024., dtype=torch.float16)
        scales = torch.tensor([[1. + 2. ** -12], [1.]])
        y = self._case(u, scales, x, 32)
        self.assertGreater(y[0].item(), torch.finfo(torch.float16).max)
        self.assertEqual(y[0].item(), 7 * (32768 + 8))
        self.assertEqual(y[1].item(), -8 * 32768)

    def test_exact_zero_rows(self):
        u = torch.full((5, 192), 8, dtype=torch.uint8)
        u[1::2] = 15
        scales = torch.ones(5, 3)
        scales[1::2] = 0
        y = self._case(u, scales, torch.ones(192, dtype=torch.float16), 64)
        self.assertEqual(torch.count_nonzero(y).item(), 0)
        y = self._case(u, 1 - scales, torch.zeros(192, dtype=torch.float16), 64)
        self.assertEqual(y.tolist(), [0.] * 5)

    def test_workgroup_tails(self):
        for m in (1, 15, 16, 17, 31, 32, 33):
            with self.subTest(m=m):
                self._random_case(m, 96, 32)

    def test_large_output_offset(self):
        self._random_case(65, 448, 64, offset=(1 << 18) + 3)

    def test_long_odd_group_counts(self):
        for group in (32, 64, 128):
            with self.subTest(group=group):
                self._random_case(37, 4096 + group, group)

    def test_pipeline(self):
        self._random_case(2048, 1024, 128, benchmark=True)

    def test_stress_nibble_positions(self):
        # All other columns have q=0. Specify the packed bytes independently.
        u = torch.full((1, 96), 8, dtype=torch.uint8)
        u[0, 0], u[0, -1] = 15, 0
        u[0, 46], u[0, 47] = 2, 13
        raw = bytearray([0x88] * 48)
        raw[0], raw[23], raw[-1] = 0x8f, 0xd2, 0x08
        self.assertEqual(_pack(u), bytes(raw))
        for col, value in ((0, 7), (1, 0), (46, -6), (47, 5), (94, 0), (95, -8)):
            with self.subTest(col=col):
                x = torch.zeros(96, dtype=torch.float16)
                x[col] = 1
                y = self._case(u, torch.ones(1, 3), x, 32)
                self.assertEqual(y.item(), value)

    def test_stress_constant_extremes(self):
        u = torch.zeros((2, 192), dtype=torch.uint8)
        u[1].fill_(15)
        self.assertEqual(_pack(u), bytes(96) + bytes([0xff]) * 96)
        x = torch.tensor([1, 2, 4], dtype=torch.float16).repeat_interleave(64)
        scales = torch.tensor([[1., 2., 0.5], [0.25, 0.5, 1.]])
        y = self._case(u, scales, x, 64)
        self.assertEqual(y[0].item(), -8 * 64 * (1 + 4 + 2))
        self.assertEqual(y[1].item(), 7 * 64 * (0.25 + 1 + 4))

    def test_stress_odd_row_red_zones(self):
        for group in (32, 64, 128):
            for m in (1, 15, 17, 31, 33, 257):
                with self.subTest(group=group, m=m):
                    k = 5 * group
                    codes = (torch.arange(m) % 16).byte()
                    u = codes[:, None].expand(m, k)
                    x = torch.ones(k, dtype=torch.float16)
                    # _case checks every element before and after the output view.
                    y = self._case(u, torch.ones(m, 5), x, group, offset=(1 << 18) + m)
                    torch.testing.assert_close(y, (codes.float() - 8) * k, rtol=0, atol=0)

    def test_stress_scale_boundaries(self):
        scales = torch.tensor([[1., 8., 0.25, 2.], [4., 0.5, 16., 0.125],
                               [0.25, 4., 1., 8.]])
        q = torch.tensor([1., -2., 7.])
        for group in (32, 64, 128):
            u = (q + 8).byte().view(3, 1).expand(3, 4 * group)
            for g in range(4):
                # Probe both nibbles of each group's first and last byte.
                expected = q * scales[:, g]
                for lane in (0, 1, group - 2, group - 1):
                    col = g * group + lane
                    with self.subTest(group=group, g=g, col=col):
                        x = torch.zeros(4 * group, dtype=torch.float16)
                        x[col] = 1
                        y = self._case(u, scales, x, group)
                        torch.testing.assert_close(y, expected, rtol=0, atol=0)

    def test_stress_random_matrices(self):
        gen = torch.Generator().manual_seed(40316)
        count = 128
        total_weights = 0
        total_us = 0.0
        errors = []
        for i in range(50):
            group = (32, 64, 128)[i % 3]
            groups = (1, 2, 3, 5, 7, 11, 16, 17, 31, 33)[i % 10]
            m, k = 1 + (83 * i) % 512, groups * group
            with self.subTest(i=i, m=m, k=k, group=group):
                u = torch.randint(16, (m, k), generator=gen, dtype=torch.uint8)
                scales = torch.rand((m, groups), generator=gen) * 0.25
                activations = torch.randn(k + 1, generator=gen).half()
                start = (i // 4) % 2
                x = activations[start:start + k]
                weights = (u.float() - 8).view(m, groups, group) * scales.unsqueeze(-1)
                expected = torch.mv(weights.view(m, k), x.float())

                # Exercise byte-aligned packed data and half-aligned activations.
                prefix = i % 4
                data = bytearray([0xa5] * prefix) + _pack(u)
                buf = torch.frombuffer(data, dtype=torch.uint8).to("xpu")
                packed = buf[prefix:].view(m, k // 2)
                x_dev = activations.to("xpu")[start:start + k]
                self.assertEqual(packed.storage_offset(), prefix)
                self.assertEqual(x_dev.storage_offset(), start)
                scales_dev = scales.to("xpu")
                y = torch.empty(m, dtype=torch.float32, device="xpu")
                self._launch(packed, scales_dev, x_dev, y, group, count=3)
                y.fill_(float("nan"))
                us = self._launch(packed, scales_dev, x_dev, y, group, count=count)
                _, rel_l2 = self._check_output(y, expected)
                self.assertTrue(math.isfinite(us))
                self.assertGreater(us, 0.0)
                errors.append(rel_l2)
                total_us += us * count
                total_weights += m * k * count

        self.assertEqual(len(errors), 50)
        rate = total_weights / (total_us * 1000)
        self.assertGreater(rate, 0.0)
        print(f"\nW4A16 stress {len(errors)} matrices x {count} launches, "
              f"{rate:.2f} Gweights/s, max rel_L2={max(errors):.3e}", flush=True)


if __name__ == "__main__":
    unittest.main()
