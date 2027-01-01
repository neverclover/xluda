r"""A770 lab for the single W32SiluMulBF16 ESIMD entry.

The ABI is (const bf16* x, bf16* out, int cols, int rows). Use disjoint,
16-byte aligned contiguous buffers, positive rows and cols, cols % 8 == 0.
x is [rows, 2*cols] with gate then value in each row. out is [rows, cols].
With bx = 32 and gx = rows * ((cols + 511) // 512), each item writes 16
elements or the final 8. The FP32 sigmoid and products precede BF16 rounding.

One A770 run at [256, 11008] averaged 106.42 us per fused operation versus
133.98 us for torch BF16 SiLU followed by mul (1.26x). Both paths reused
buffers and ran 5 warmups, then 150 iterations with one sync at the end.
Native argument staging was outside the timed batch. The CPU reference
rounds only the final FP32 product, while torch's two XPU ops also round
the intermediate activation.

From the worktree root use the xpu-daily interpreter with -B, the deployed
bin directory on PATH and CUDA_A770_DISABLE=1. First build on CPU with
    python -B -c "import sys; sys.path.insert(0, 'tests/esimd_bridge'); import test_w32_silu_mul_bf16_lab as m; m.ensure_compiled()"
Run all 15 tests under the GPU lock with the source hash already cached
    python -B G:\xluda-esimd\gpu_lock.py --wait-timeout 1800 --cmd-timeout 600 -- G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe -B -X utf8 -m unittest discover -s tests\esimd_bridge -p test_w32_silu_mul_bf16_lab.py -v
Append -k test_stress_ to run only the five stress cases. These cover
widths through 32768, gates in [-20, 20], exact zeros and signs, 1024
tagged rows and 20 different input/output pairs on one native handle.
The rotating-buffer benchmark includes pointer rebinding in each launch.
After one correctness pass over all 20 pairs, six passes at [64, 4104]
averaged 53.50 us for ESIMD and 131.86 us for torch BF16 SiLU and mul
on one A770 run. Each timed path synchronizes once after 120 operations.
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
SOURCE = ROOT / "src/esimd_kernels/w32_silu_mul_bf16.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_silu_mul_bf16")
ZEBIN = LAB / "w32_silu_mul_bf16.zebin"
SPEC_SIG = "ppii"
SPEC_BX = 32
GX_DIV = SPEC_BX * 16


def _gx(rows, cols):
    return rows * ((cols + GX_DIV - 1) // GX_DIV)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def ensure_compiled() -> Path:
    """Mirror build_target's device commands locally without initializing XPU."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    if ZEBIN.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return ZEBIN

    LAB.mkdir(parents=True, exist_ok=True)
    b = _load_module("_w32_silu_tools", ROOT / "scripts/build_esimd_kernels.py")

    def run(stage, args):
        result = subprocess.run(args, cwd=LAB, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=300)
        (LAB / f"{stage}.log").write_bytes(result.stdout)
        if result.returncode:
            detail = result.stdout.decode("utf-8", errors="replace")
            raise RuntimeError(f"{stage} failed ({result.returncode})\n{detail}")

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run("1_icpx", [b.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
                   "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0])
    run("1b_llvm_link0", [b.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings"])
    libraries = sorted(b.CLIB_DIR.glob("libsycl-*.bc"))
    if not libraries:
        raise FileNotFoundError(f"No SYCL device libraries in {b.CLIB_DIR}")
    run("1c_llvm_link1", [b.LLVM_LINK, "-only-needed", bc1, *libraries,
                          "-o", bc2, "--suppress-warnings"])
    table = LAB / "postlink.table"
    run("2_postlink", [
        b.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2,
    ])
    modules = [line.split("|") for line in table.read_text("utf-8").splitlines()
               if line.strip() and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected one ESIMD module in {table}, got {modules}")
    code, _, symbols = modules[0]
    entries = (LAB / symbols).read_text("utf-8").splitlines()
    if len(entries) != 1 or "W32SiluMulBF16" not in entries[0]:
        raise RuntimeError(f"Unexpected ESIMD entries {entries}")
    spv = LAB / "mod0.spv"
    run("3_spirv", [b.LLVM_SPIRV, LAB / code, "-o", spv, *b.SPIRV_FLAGS])
    native = LAB / "w32_silu_mul_bf16_native.bin"
    run("4_ocloc", [b.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
                    "-output", native.with_suffix(""), "-output_no_suffix"])
    if not native.read_bytes().startswith(bytes([0x7f, 0x45, 0x4c, 0x46])):
        raise RuntimeError(f"Invalid DG2 native ELF in {native}")
    run("5_disasm", [b.OCLOC, "disasm", "-file", native, "-dump", LAB / "disasm"])
    native.replace(ZEBIN)
    stamp.write_text(digest + "\n", encoding="ascii")
    return ZEBIN


class _Stats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


class TestW32SiluMulBF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        import torch

        cls.torch = torch
        es = _load_module("_w32_silu_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        sample = torch.empty(8, dtype=torch.bfloat16, device="xpu")
        cls.device = sample.device
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        # _native_lib configures the 64-bit kernel, queue and staging pointers.
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Cannot initialize the Level Zero runtime")
        qptr, ze_ctx, _nat, is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        cls.queue = qptr
        cls.immediate = bool(is_imm)
        types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        arg_types = [types[ch] for ch in SPEC_SIG]
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(C.sizeof(t) for t in arg_types))
        status = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(SPEC_SIG), SPEC_BX, C.byref(status),
        )
        if not handle or status.value:
            raise RuntimeError(f"create rc={status.value}: {lib.a770_lb_get_last_error()!r}")
        cls.kernel = C.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        cls.num_args = lib.a770_lb_kernel_properties(
            cls.kernel, C.byref(local), C.byref(private), C.byref(spill))
        cls.spill_mem = spill.value
        if cls.num_args != len(SPEC_SIG) or cls.spill_mem != 0:
            raise AssertionError(f"numKernelArgs={cls.num_args}, spill={cls.spill_mem}")
        base = lib.a770_lb_arg_storage(cls.kernel)
        if not base:
            raise RuntimeError("Missing native argument storage")
        cls.args = []
        for index, arg_type in enumerate(arg_types):
            offset = C.c_uint32()
            rc = lib.a770_lb_arg_offset(cls.kernel, index, C.byref(offset))
            if rc:
                raise RuntimeError(f"arg_offset({index}) rc={rc}")
            cls.args.append(arg_type.from_address(base + offset.value))

    def _stats(self):
        result = _Stats()
        self.lib.a770_lb_get_stats(C.byref(result))
        return result

    def _native_batch(self, x, out, count=1):
        """Stage a legal packed pair once, submit in order, then drain once."""
        torch = self.torch
        rows, cols = out.shape
        self.assertGreater(rows, 0)
        self.assertGreater(cols, 0)
        self.assertEqual(cols % 8, 0)
        self.assertEqual(x.shape, (rows, 2 * cols))
        self.assertEqual(x.dtype, torch.bfloat16)
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(x.device, self.device)
        self.assertEqual(out.device, self.device)
        self.assertTrue(x.is_contiguous())
        self.assertTrue(out.is_contiguous())
        self.assertEqual(x.data_ptr() % 16, 0)
        self.assertEqual(out.data_ptr() % 16, 0)
        self.assertTrue(x.data_ptr() + x.nbytes <= out.data_ptr()
                        or out.data_ptr() + out.nbytes <= x.data_ptr())
        gx = _gx(rows, cols)
        self.assertLess(gx, 1 << 32)
        for arg, value in zip(self.args, (x.data_ptr(), out.data_ptr(), cols, rows), strict=True):
            arg.value = value
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        self.assertEqual(qptr.value, self.queue)
        launch, kernel = self.lib.a770_lb_launch, self.kernel
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(qptr, kernel, gx) for _ in range(count)]
        torch.xpu.synchronize()
        us = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.errors_total, before.errors_total)
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.launches_immediate - before.launches_immediate,
                         count if self.immediate else 0)
        return us

    def _packed(self, rows, cols, seed):
        torch = self.torch
        rng = torch.Generator().manual_seed(seed)
        return (torch.randn(rows, 2 * cols, generator=rng) * 2).bfloat16()

    def _reference(self, packed):
        gate, value = packed.float().chunk(2, dim=1)
        return (gate * self.torch.sigmoid(gate) * value).bfloat16()

    def _check_result(self, packed, out):
        torch = self.torch
        expected = self._reference(packed)
        actual = out.cpu()
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.isfinite(actual).all().item())
        # A last-bit change near a BF16 midpoint is possible with native exp.
        torch.testing.assert_close(actual, expected, rtol=1 / 128, atol=0)
        error = torch.linalg.vector_norm(actual.float() - expected.float()).item()
        norm = torch.linalg.vector_norm(expected.float()).item()
        self.assertLess(error / max(norm, 1e-30), 3e-4)
        return actual

    def _run(self, packed):
        torch = self.torch
        rows, width = packed.shape
        x = packed.to(self.device)
        out = torch.full((rows, width // 2), float("nan"), device=self.device,
                         dtype=torch.bfloat16)
        self._native_batch(x, out)
        self.assertTrue(torch.equal(x.cpu(), packed))
        return self._check_result(packed, out)

    def test_kernel_contract(self):
        self.assertIsNotNone(self.kernel.value)
        self.assertEqual(self.num_args, len(SPEC_SIG))
        self.assertEqual(self.spill_mem, 0)
        self.assertEqual([C.sizeof(arg) for arg in self.args], [8, 8, 4, 4])
        self.assertGreater(self._stats().kernels_created, 0)
        print(f"DG2 numKernelArgs={self.num_args} spill={self.spill_mem} B", flush=True)

    def test_minimum_width_packed_order(self):
        torch = self.torch
        packed = torch.tensor([[0, 1, -1, 2, -2, 3, -3, 4,
                                9, 2, 2, -3, -3, 0, 0, 1]], dtype=torch.bfloat16)
        y = self._run(packed)
        self.assertEqual(y.shape, (1, 8))
        self.assertEqual(y[0, 0].item(), 0)
        self.assertGreater(y[0, 1].item(), 1)
        self.assertLess(y[0, 2].item(), 0)
        self.assertLess(y[0, 3].item(), -5)
        self.assertGreater(y[0, 4].item(), 0)
        self.assertEqual(y[0, 5:7].count_nonzero().item(), 0)

    def test_bf16_midpoint_rounds_to_even(self):
        torch = self.torch
        # sigmoid(48) rounds to 1 in FP32. The exact products 48.375 and
        # 49.125 are ties that round up to 48.5 and down to 49 respectively.
        value = torch.tensor([129, 131, -129, -131] * 6) / 128
        packed = torch.cat((torch.full_like(value, 48), value)).view(1, -1).bfloat16()
        actual = self._run(packed)
        expected = torch.tensor([[48.5, 49, -48.5, -49] * 6], dtype=torch.bfloat16)
        self.assertTrue(torch.equal(actual, expected))

    def test_extreme_gates_and_bf16_range(self):
        torch = self.torch
        gate = torch.tensor([[-80, -32, -16, -8, 8, 16, 32, 80]])
        value = torch.tensor([[1, 1, 1, 1, 1, 1, 2.0**-40, 2.0**30]])
        y = self._run(torch.cat((gate, value), dim=1).bfloat16())
        self.assertTrue((y[0, :4] < 0).all().item())
        self.assertTrue((y[0, 4:] > 0).all().item())
        self.assertEqual(y[0, 6].item(), 2.0**-35)
        self.assertEqual(y[0, 7].item(), 80 * 2.0**30)

    def test_odd_rows_independent_halves(self):
        packed = self._packed(7, 40, 11)
        packed[0, :40] = 0
        packed[1, 40:] = 0
        packed[3, :40] = packed[2, :40]
        packed[3, 40:] = -packed[2, 40:]
        y = self._run(packed)
        self.assertEqual(y[:2].count_nonzero().item(), 0)
        self.assertGreater(y[2].count_nonzero().item(), 0)
        self.assertTrue(self.torch.equal(y[3], -y[2]))

    def test_vector_and_group_boundaries(self):
        for cols, groups in ((16, 1), (24, 1), (504, 1), (512, 1), (520, 2),
                             (528, 2), (1016, 2), (1024, 2), (1032, 3)):
            with self.subTest(cols=cols):
                self.assertEqual(_gx(5, cols), 5 * groups)
                self._run(self._packed(5, cols, cols))

    def test_large_offsets_and_guard_regions(self):
        torch = self.torch
        rows, cols = 9, 1032
        packed = self._packed(rows, cols, 17)
        n = rows * cols
        # Offset both pointers by 16 bytes relative to a cache line.
        prefix, suffix = (1 << 19) + 8, 4099
        source = torch.full((prefix + 2 * n + suffix,), -93, dtype=torch.bfloat16)
        source[prefix:prefix + 2 * n].copy_(packed.flatten())
        x_buf = source.to(self.device)
        x = x_buf[prefix:prefix + 2 * n].view(rows, 2 * cols)
        dst = torch.full((prefix + n + suffix,), 137, dtype=torch.bfloat16,
                         device=self.device)
        out = dst[prefix:prefix + n].view(rows, cols)
        out.fill_(float("nan"))
        self.assertEqual(x.data_ptr() - x_buf.data_ptr(), 2 * prefix)
        self.assertEqual(out.data_ptr() - dst.data_ptr(), 2 * prefix)
        self._native_batch(x, out)
        self._check_result(packed, out)
        self.assertTrue(torch.equal(x_buf.cpu(), source))
        guarded = dst.cpu()
        self.assertTrue((guarded[:prefix] == 137).all().item())
        self.assertTrue((guarded[prefix + n:] == 137).all().item())

    def test_mlp_widths(self):
        for rows, cols in ((1, 4096), (3, 11008), (17, 14336)):
            with self.subTest(rows=rows, cols=cols):
                y = self._run(self._packed(rows, cols, 37 + rows))
                self.assertEqual(y.stride(), (cols, 1))

    def test_rebind_live_buffers(self):
        torch = self.torch
        packed = self._packed(3, 520, 21)
        first = packed.to(self.device)
        second = packed.clone()
        second[:, 520:] = 0
        replacement = second.to(self.device)
        out = torch.empty((3, 520), dtype=torch.bfloat16, device=self.device)
        self._native_batch(first, out)
        y = self._check_result(packed, out)
        self.assertGreater(y.count_nonzero().item(), 0)
        self._native_batch(replacement, out)
        self.assertEqual(self._check_result(second, out).count_nonzero().item(), 0)

    def test_pipeline(self):
        torch = self.torch
        rows, cols, count = 256, 11008, 150
        packed = self._packed(rows, cols, 42)
        x = packed.to(self.device)
        gate, value = x.chunk(2, dim=1)
        out = torch.empty((rows, cols), dtype=torch.bfloat16, device=self.device)
        intermediate = torch.empty_like(out)
        baseline = torch.empty_like(out)

        def eager_batch(repeats):
            start = time.perf_counter_ns()
            for _ in range(repeats):
                torch.ops.aten.silu.out(gate, out=intermediate)
                torch.mul(intermediate, value, out=baseline)
            torch.xpu.synchronize()
            return (time.perf_counter_ns() - start) / (1000 * repeats)

        self._native_batch(x, out, 5)
        self._check_result(packed, out)
        eager_batch(5)
        native_us = self._native_batch(x, out, count)
        eager_us = eager_batch(count)
        self._check_result(packed, out)
        # The two-op baseline rounds its SiLU intermediate to BF16 as well.
        torch.testing.assert_close(baseline.cpu(), self._reference(packed), rtol=0.016, atol=0)
        for us in (native_us, eager_us):
            self.assertTrue(math.isfinite(us))
            self.assertGreater(us, 0)
        print(f"A770 BF16 [{rows}, {cols}] {count} launches, mean us/op "
              f"ESIMD={native_us:.2f} torch_silu_mul={eager_us:.2f} "
              f"torch/ESIMD={eager_us / native_us:.2f}x", flush=True)

    def test_stress_random_widths(self):
        torch = self.torch
        rng = torch.Generator().manual_seed(2027)
        for cols in (8, 64, 4088, 4096, 4104, 32760, 32768):
            with self.subTest(cols=cols):
                packed = torch.empty(5, 2 * cols).uniform_(-6, 6, generator=rng).bfloat16()
                y = self._run(packed)
                self.assertEqual(y.shape, (5, cols))
                self.assertTrue((y.abs() <= 36).all().item())

    def test_stress_gate_sweep(self):
        torch = self.torch
        # Exact BF16 steps including both endpoints and zero, plus a short tail.
        sweep = torch.arange(-160, 161) / 8
        near_zero = torch.arange(-3, 4) / 4096
        gate = torch.cat((sweep, near_zero)).repeat(2, 1)
        value = torch.ones_like(gate)
        value[1].fill_(-2)
        y = self._run(torch.cat((gate, value), dim=1).bfloat16()).float()
        self.assertTrue(torch.equal(y[1], -2 * y[0]))
        self.assertTrue((y[0, gate[0] < 0] < 0).all().item())
        self.assertTrue((y[0, gate[0] > 0] > 0).all().item())
        self.assertEqual(y[0, 160].item(), 0)
        # FP16 exp(20) would overflow and erase the negative endpoint.
        self.assertAlmostEqual(y[0, 0].item(), -20 / (1 + math.exp(20)), delta=2e-10)
        self.assertEqual(y[0, 320].item(), 20)
        self.assertTrue((y[0, 160:321].diff() >= 0).all().item())

    def test_stress_zero_and_negative_gates(self):
        torch = self.torch
        rows, cols = 3, 520
        zeros = torch.zeros((rows, 2 * cols), dtype=torch.bfloat16)
        self.assertEqual(self._run(zeros).count_nonzero().item(), 0)
        gate = -torch.linspace(0.125, 20, rows * cols).view(rows, cols)
        value = torch.tensor([1, -1, 0, 2, -2, 0, 4, -4]).repeat(rows, cols // 8)
        y = self._run(torch.cat((gate, value), dim=1).bfloat16())
        self.assertTrue(torch.equal(y == 0, value == 0))
        self.assertTrue((y[value > 0] < 0).all().item())
        self.assertTrue((y[value < 0] > 0).all().item())

    def test_stress_row_indexing(self):
        torch = self.torch
        rows, cols = 1024, 1032
        packed = self._packed(rows, cols, 47)
        # Encode each row in two base-32 digits. All tags survive BF16 exactly.
        row = torch.arange(rows)
        hi, lo = row // 32 + 1, row % 32 + 1
        tags = torch.stack((hi, lo, -hi, -lo, lo, hi), dim=1).bfloat16()
        columns = torch.tensor([0, 511, 512, 1023, 1024, cols - 1])
        packed[:, columns] = 32
        packed[:, cols + columns] = tags
        y = self._run(packed)
        self.assertEqual(_gx(rows, cols), 3072)
        self.assertTrue(torch.equal(y[:, columns], 32 * tags))

    def test_stress_rotating_buffers(self):
        torch = self.torch
        pairs, rows, cols = 20, 64, 4104
        packed = self._packed(pairs * rows, cols, 53)
        tags = torch.arange(1, pairs + 1).repeat_interleave(rows).bfloat16()
        packed[:, 0] = 32
        packed[:, cols] = tags
        x = packed.to(self.device)
        out = torch.full((pairs * rows, cols), float("nan"), dtype=torch.bfloat16,
                         device=self.device)
        baseline = torch.empty_like(out)
        activation = torch.empty_like(out[:rows])
        inputs = x.split(rows)
        pointers = [(src.data_ptr(), dst.data_ptr())
                    for src, dst in zip(inputs, out.split(rows), strict=True)]
        eager_args = [(*src.chunk(2, dim=1), dst)
                      for src, dst in zip(inputs, baseline.split(rows), strict=True)]
        self.assertEqual(len(pointers), pairs)
        self.assertTrue(all(src % 16 == dst % 16 == 0 for src, dst in pointers))
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        self.assertEqual(qptr.value, self.queue)
        launch, kernel = self.lib.a770_lb_launch, self.kernel
        gx = _gx(rows, cols)
        src_arg, dst_arg, cols_arg, rows_arg = self.args
        cols_arg.value, rows_arg.value = cols, rows

        def native_batch(cycles):
            before = self._stats()
            codes = []
            start = time.perf_counter_ns()
            for _ in range(cycles):
                for src, dst in pointers:
                    src_arg.value, dst_arg.value = src, dst
                    codes.append(launch(qptr, kernel, gx))
            torch.xpu.synchronize()
            elapsed = time.perf_counter_ns() - start
            after = self._stats()
            self.assertEqual(codes, [0] * (cycles * pairs), self.lib.a770_lb_get_last_error())
            self.assertEqual(after.launches - before.launches, cycles * pairs)
            self.assertEqual(after.errors_total, before.errors_total)
            self.assertEqual(after.kernels_created, before.kernels_created)
            return elapsed / (1000 * cycles * pairs)

        def eager_batch(cycles):
            start = time.perf_counter_ns()
            for _ in range(cycles):
                for gate, value, dst in eager_args:
                    torch.ops.aten.silu.out(gate, out=activation)
                    torch.mul(activation, value, out=dst)
            torch.xpu.synchronize()
            return (time.perf_counter_ns() - start) / (1000 * cycles * pairs)

        # Retain all 20 results until the queue drains to catch stale bindings.
        native_batch(1)
        actual = self._check_result(packed, out)
        self.assertTrue(torch.equal(actual[:, 0], 32 * tags))
        eager_batch(1)
        cycles = 6
        native_us = native_batch(cycles)
        eager_us = eager_batch(cycles)
        self._check_result(packed, out)
        self.assertTrue(torch.equal(x.cpu(), packed))
        torch.testing.assert_close(baseline.cpu(), self._reference(packed), rtol=0.016, atol=0)
        for us in (native_us, eager_us):
            self.assertTrue(math.isfinite(us))
            self.assertGreater(us, 0)
        print(f"A770 BF16 [{rows}, {cols}] {pairs} rotating pairs, "
              f"{cycles * pairs} operations, mean us/op ESIMD={native_us:.2f} "
              f"torch_silu_mul={eager_us:.2f} torch/ESIMD={eager_us / native_us:.2f}x",
              flush=True)


if __name__ == "__main__":
    unittest.main()
