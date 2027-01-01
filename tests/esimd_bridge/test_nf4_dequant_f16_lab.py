r"""A770 standalone NF4 to FP16 lab.

Run xpu-daily under gpu_lock from the worktree root with the deployed
Level Zero DLL and the worktree python directory on the module path.
    python -B -X utf8 -m unittest discover -s tests\esimd_bridge -p test_nf4_dequant_f16_lab.py -v
The device build and source hash live in G:\xluda-esimd\kernels_lab\nf4_dequant_f16_lab.

One group of 32 processes each row. A byte stores the even column in
its low nibble and the odd column in its high nibble (33 gives 1, 2).
Both row strides allow padding. Each code selects a caller-supplied
FP32 value from a 64-byte SLM table. Multiply by the column block's
FP32 scale, then round to FP16 once. Check both values and half bits.
Append -k test_stress_ to run just the stride, scale, LUT reload and
guard-row checks.

A770 sample for [512, 4096], row_bytes=2048, block_size=64. Mean wall
time includes submission and one final sync per batch of 200 calls
after five warm-ups. ESIMD took 248.96 us/call and eager PyTorch took
15106.10 us/call. PyTorch uses 7 tensor ops (mask, shift, stack, int64
cast, LUT gather, broadcast multiply, FP16 cast) and 4 metadata views.
"""

import ctypes as C
import hashlib
import importlib.util
import itertools
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "nf4_dequant_f16_lab"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "ppppiiii"
SPEC_BX = 32
NF4 = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.394825279712677,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611215293312073, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229194045066833, 1.0,
]
WIDTHS = (1, 2, 3, 15, 16, 17, 31, 32, 33, 64, 65, 129)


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
    tc = _load("_nf4_tools", ROOT / "scripts" / "build_esimd_kernels.py")

    def run(*args):
        # Keep compiler scratch files with the isolated device build.
        temp, tmp = os.environ["TEMP"], os.environ["TMP"]
        try:
            os.environ["TEMP"] = os.environ["TMP"] = str(LAB)
            subprocess.run([str(a) for a in args], cwd=LAB, check=True, timeout=300)
        finally:
            os.environ["TEMP"], os.environ["TMP"] = temp, tmp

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
    with native.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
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


def _reference(packed, scales, lut, cols, block_size):
    """Unpack every byte on XPU, trim padding, then gather by code and block."""
    pairs = torch.stack((packed & 0xF, packed >> 4), dim=-1)
    codes = pairs.flatten(1)[:, :cols].long()
    values = lut[codes.reshape(-1)].view_as(codes)
    blocks = torch.arange(cols, device=packed.device) // block_size
    return (values * scales[:, blocks]).half()


def _full_blocks(packed, scales, lut, block_size):
    """Benchmark full blocks using broadcast scales without a scale gather."""
    codes = torch.stack((packed & 0xF, packed >> 4), dim=-1).view(-1).long()
    values = lut[codes].view(packed.size(0), -1, block_size)
    return (values * scales.unsqueeze(-1)).half().view(packed.size(0), -1)


class TestNF4DequantF16Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch

        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        es = _load("_nf4_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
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
        self.assertGreaterEqual(local.value, 64)
        self.assertLessEqual(local.value, 65536)
        self.properties = (num_args, local.value, spill.value)
        self.rng = torch.Generator().manual_seed(701)

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _inputs(self, rows, cols, block_size, extra_bytes=0, extra_blocks=0):
        row_bytes = (cols + 1) // 2 + extra_bytes
        num_blocks = (cols + block_size - 1) // block_size + extra_blocks
        packed = torch.randint(256, (rows, row_bytes), dtype=torch.uint8, generator=self.rng)
        scales = torch.rand((rows, num_blocks), dtype=torch.float32, generator=self.rng) * 4 + 0.01
        return packed.to("xpu"), scales.to("xpu"), torch.tensor(NF4, dtype=torch.float32, device="xpu")

    def _bind(self, packed, scales, lut, out, block_size):
        rows, cols = out.shape
        self.assertGreater(block_size, 0)
        self.assertEqual(packed.size(0), rows)
        self.assertEqual(scales.size(0), rows)
        self.assertGreaterEqual(packed.size(1) * 2, cols)
        self.assertGreaterEqual(scales.size(1) * block_size, cols)
        self.assertEqual(lut.shape, (16,))
        tensors = (packed, scales, lut, out)
        self.assertEqual(out.device.type, "xpu")
        for tensor, dtype in zip(tensors, (torch.uint8, torch.float32, torch.float32, torch.float16)):
            self.assertEqual(tensor.device, out.device)
            self.assertEqual(tensor.dtype, dtype)
            self.assertTrue(tensor.is_contiguous())
        values = (packed.data_ptr(), scales.data_ptr(), lut.data_ptr(), out.data_ptr(),
                  packed.size(1), cols, block_size, scales.size(1))
        for slot, value in zip(self.args, values, strict=True):
            slot.value = value
        return C.c_void_p(torch.xpu.current_stream().sycl_queue)

    def _launch(self, packed, scales, lut, out, block_size):
        qptr = self._bind(packed, scales, lut, out, block_size)
        rc = self.lib.a770_lb_launch(qptr, self.kernel, out.size(0))
        if rc:
            self.fail(f"launch rc={rc} {self.lib.a770_lb_get_last_error()!r}")

    def _exact(self, actual, expected):
        self.assertEqual(actual.dtype, torch.float16)
        self.assertEqual(expected.dtype, torch.float16)
        self.assertTrue(torch.equal(actual, expected))
        # torch.equal on floating values alone accepts opposite signs of zero.
        self.assertTrue(torch.equal(actual.view(torch.int16), expected.view(torch.int16)))

    def _check(self, packed, scales, lut, cols, block_size):
        rows = packed.size(0)
        buf = torch.full((rows * cols + 64,), -1234., dtype=torch.float16, device="xpu")
        out = buf[:-64].view(rows, cols)
        guard = buf[-64:].clone()
        self._launch(packed, scales, lut, out, block_size)
        self._exact(out, _reference(packed, scales, lut, cols, block_size))
        self._exact(buf[-64:], guard)
        return out

    def test_native_properties(self):
        name = torch.xpu.get_device_name()
        self.assertIn("A770", name)
        num_args, local, spill = self.properties
        self.assertEqual(num_args, 8)
        print(f"\n{name} num_args={num_args} local={local} spill={spill}", flush=True)

    def test_standard_lut_byte_33(self):
        lut = torch.tensor(NF4, dtype=torch.float32)
        self.assertTrue(all(lut[i] <= lut[i + 1] for i in range(15)))
        packed = torch.tensor([[33]], dtype=torch.uint8, device="xpu")
        scales = torch.ones((1, 1), dtype=torch.float32, device="xpu")
        out = self._check(packed, scales, lut.to("xpu"), 2, 32)
        self._exact(out.cpu(), lut[[1, 2]].half().view(1, 2))

    def test_every_byte_against_scalar_decode(self):
        data = bytes(range(256)) * 2
        packed = torch.tensor(list(data), dtype=torch.uint8).view(1, 512)
        scales = torch.linspace(0.125, 3.125, 8, dtype=torch.float32).view(1, 8)
        lut = torch.tensor(NF4, dtype=torch.float32)
        expected = torch.empty((1, 512), dtype=torch.float32)
        for c in range(512):
            byte = data[c // 2]
            code = (byte >> 4) if c % 2 else (byte & 15)
            expected[0, c] = lut[code] * scales[0, c // 64]
        out = self._check(packed.to("xpu"), scales.to("xpu"), lut.to("xpu"), 512, 64)
        self._exact(out.cpu(), expected.half())

    def test_custom_lut(self):
        packed = torch.tensor([[i | ((i + 1) << 4) for i in range(0, 16, 2)]],
                              dtype=torch.uint8, device="xpu")
        scales = torch.ones((1, 1), dtype=torch.float32, device="xpu")
        lut = torch.tensor([-2.0 + i * 0.25 for i in range(16)], dtype=torch.float32, device="xpu")
        out = self._check(packed, scales, lut, 16, 16)
        self._exact(out, lut.half().view(1, 16))

    def test_round_only_after_fp32_multiply(self):
        packed = torch.tensor([[15]], dtype=torch.uint8, device="xpu")
        scales = torch.tensor([[1.0004]], dtype=torch.float32, device="xpu")
        lut = torch.tensor(NF4, dtype=torch.float32, device="xpu")
        lut[15] = 1.0004
        out = self._check(packed, scales, lut, 1, 1)
        # Both operands would round to 1 in FP16, but the product rounds up.
        self._exact(out.cpu(), torch.tensor([[1 + 2**-10]], dtype=torch.float16))

    def test_shape_grid_with_row_padding(self):
        for rows, cols, block in itertools.product((1, 4, 33, 257), WIDTHS, (16, 32, 64, 7)):
            with self.subTest(rows=rows, cols=cols, block=block):
                self._check(*self._inputs(rows, cols, block, extra_bytes=2), cols, block)

    def test_scale_padding(self):
        for block in (1, 7, 16, 32, 64, 100):
            with self.subTest(block=block):
                packed, scales, lut = self._inputs(33, 201, block, extra_bytes=2, extra_blocks=1)
                scales[:, -1] = -999.
                first = self._check(packed, scales, lut, 201, block)
                scales[:, -1] = torch.randint(10000, 30000, (33,), generator=self.rng).float().to("xpu")
                self._exact(first, self._check(packed, scales, lut, 201, block))

    def test_odd_tail_and_output_guard(self):
        for cols in (n for n in WIDTHS if n % 2):
            with self.subTest(cols=cols):
                packed, scales, lut = self._inputs(33, cols, 7)
                first = self._check(packed, scales, lut, cols, 7)
                # Nonzero XOR changes only the unused high nibble in every row.
                delta = torch.randint(1, 16, (33,), dtype=torch.uint8, generator=self.rng)
                packed[:, -1] ^= (delta << 4).to("xpu")
                self._exact(first, self._check(packed, scales, lut, cols, 7))

    def test_nondefault_stream(self):
        stream = torch.xpu.Stream()
        with torch.xpu.stream(stream):
            packed, scales, lut = self._inputs(33, 129, 32, extra_bytes=2)
            out = torch.empty((33, 129), dtype=torch.float16, device="xpu")
            scales.mul_(2)
            self._launch(packed, scales, lut, out, 32)
            result = out.clone()
            expected = _reference(packed, scales, lut, 129, 32)
        stream.synchronize()
        self._exact(result, expected)

    def test_reuse_handle_15_launches(self):
        pending = []
        for i in range(15):
            rows, cols = 1 + i, (3, 64, 129)[i % 3] + 2 * i
            block = (1, 7, 16, 64, 100)[i % 5]
            inputs = self._inputs(rows, cols, block, extra_bytes=i % 4, extra_blocks=i % 2)
            out = torch.empty((rows, cols), dtype=torch.float16, device="xpu")
            pending.append((inputs, out, block))
        # Queue all launches without intervening host transfers or comparisons.
        for inputs, out, block in pending:
            self._launch(*inputs, out, block)
        for i, (inputs, out, block) in enumerate(pending):
            with self.subTest(launch=i):
                self._exact(out, _reference(*inputs, out.size(1), block))

    def test_stress_random_row_strides(self):
        # CPU oracle indexes byte pairs directly, independently of XPU unpacking.
        pairs = torch.tensor([(b % 16, b // 16) for b in range(256)], dtype=torch.long)
        block = 17
        # 5000 independent rows per stride, plus a 5000-byte buffer and wide rows.
        cases = [(5000, 127, pad) for pad in (0, 1, 3, 8)]
        cases.extend([(200, 43, 3), (7, 9993, 3)])
        for rows, cols, pad in cases:
            row_bytes = (cols + 1) // 2 + pad
            with self.subTest(rows=rows, cols=cols, row_bytes=row_bytes):
                packed, scales, lut = self._inputs(rows, cols, block, extra_bytes=pad)
                self.assertEqual(packed.stride(0), row_bytes)
                out = self._check(packed, scales, lut, cols, block).cpu()
                codes = pairs[packed.cpu().long()].view(rows, 2 * row_bytes)[:, :cols]
                weights = scales.cpu().repeat_interleave(block, dim=1)[:, :cols]
                expected = (lut.cpu()[codes] * weights).half()
                for row in range(rows):
                    self.assertTrue(torch.equal(out[row], expected[row]), f"row {row}")

    def test_stress_scale_granularity(self):
        rows, cols = 7, 257
        # Codes 15 and 0 produce alternating +scale and -scale, including the tail.
        packed = torch.full((rows, (cols + 1) // 2), 0x0F, dtype=torch.uint8, device="xpu")
        lut = torch.tensor(NF4, dtype=torch.float32, device="xpu")
        for block, count in ((1, cols), (cols, 1)):
            with self.subTest(block=block):
                scales = torch.arange(1, rows * count + 1, dtype=torch.float32).view(rows, count)
                out = self._check(packed, scales.to("xpu"), lut, cols, block)
                expected = scales.expand(rows, cols).clone()
                expected[:, 1::2].neg_()
                self._exact(out.cpu(), expected.half())

    def test_stress_zero_scales(self):
        packed, scales, lut = self._inputs(33, 131, 7, extra_bytes=3)
        packed[:, 0] = 0xF0
        scales.zero_()
        out = self._check(packed, scales, lut, 131, 7)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))
        # NF4 codes 0 and 15 times +0 must preserve opposite zero signs.
        self._exact(out[0, :2].cpu(), torch.tensor([-0.0, 0.0], dtype=torch.float16))

    def test_stress_negative_scales(self):
        packed, scales, lut = self._inputs(33, 131, 7, extra_bytes=3)
        packed[:, 0] = 0xF0
        packed[:, 1] = 0x77
        scales.neg_()
        out = self._check(packed, scales, lut, 131, 7)
        self._exact(out[:, 0], (-scales[:, 0]).half())
        self._exact(out[:, 1], scales[:, 0].half())
        self._exact(out[0, 2:4].cpu(), torch.tensor([-0.0, -0.0], dtype=torch.float16))

    def test_stress_lut_in_place(self):
        rows, cols, block = 33, 128, 16
        packed, scales, lut = self._inputs(rows, cols, block)
        original = lut.clone()
        replacement = torch.arange(2, 18, dtype=torch.float32, device="xpu")
        address = lut.data_ptr()
        out = torch.empty((rows, cols), dtype=torch.float16, device="xpu")
        # Same stream, handle and pointers, without synchronization between launches.
        self._launch(packed, scales, lut, out, block)
        first = out.clone()
        lut.copy_(replacement)
        self.assertEqual(lut.data_ptr(), address)
        self._launch(packed, scales, lut, out, block)
        self._exact(first, _reference(packed, scales, original, cols, block))
        self._exact(out, _reference(packed, scales, replacement, cols, block))
        self.assertTrue(torch.all(out != first).item())

    def test_stress_guard_rows(self):
        rows, guards, cols, block = 33, 3, 127, 17
        row_bytes = (cols + 1) // 2 + 3
        packed, scales, lut = self._inputs(rows + guards, cols, block, extra_bytes=3)
        tail = packed.flatten()[rows * row_bytes:]
        self.assertEqual(tail.numel(), guards * row_bytes)
        tail.fill_(0xA5)
        saved = tail.clone()
        out = torch.full((rows + guards, cols), -4321., dtype=torch.float16, device="xpu")
        sentinel = out[rows:].clone()
        # Only the prefix views determine gx. All backing buffers include guard rows.
        self._launch(packed[:rows], scales[:rows], lut, out[:rows], block)
        expected = _reference(packed[:rows], scales[:rows], lut, cols, block)
        self._exact(out[:rows], expected)
        self._exact(out[rows:], sentinel)
        self.assertTrue(torch.equal(tail, saved))

    def test_benchmark(self):
        rows, cols, block, count = 512, 4096, 64, 200
        inputs = self._inputs(rows, cols, block)
        out = torch.empty((rows, cols), dtype=torch.float16, device="xpu")
        qptr = self._bind(*inputs, out, block)
        launch = self.lib.a770_lb_launch
        for _ in range(5):
            self.assertEqual(launch(qptr, self.kernel, rows), 0)
            expected = _full_blocks(*inputs, block)
        self._exact(out, expected)

        out.fill_(float("nan"))
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(qptr, self.kernel, rows) for _ in range(count)]
        torch.xpu.synchronize()
        native_us = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.native - before.native, count)
        self.assertEqual(after.errors_total, before.errors_total)

        start = time.perf_counter_ns()
        for _ in range(count):
            expected = _full_blocks(*inputs, block)
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)
        self._exact(out, expected)
        print(f"\nA770 {rows}x{cols} block={block}, {count} queued calls, one sync per batch\n"
              f"ESIMD {native_us:.2f} us/call, PyTorch {torch_us:.2f} us/call "
              "(7 ops: AND, shift, stack, long, LUT gather, multiply, half + 4 views)",
              flush=True)
