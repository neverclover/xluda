r"""A770 per-token FP16 to symmetric INT8 with a separate FP32 scale per row.

From the worktree root run xpu-daily under gpu_lock with the deployed DLL
    python -B -X utf8 -m unittest discover -s tests\esimd_bridge -p test_per_token_quant_int8_lab.py -v
Append -k test_stress_ to run the five boundary and stream tests alone.
The first run builds only this device module. Its source SHA-256 and build
products live in G:\xluda-esimd\kernels_lab\per_token_quant_int8_lab.

One group of 32 items shares 128 bytes of SLM and one barrier per row.
Zero rows use scale 1. The symmetric range [-127, 127] excludes -128.
Correctness uses an independent CPU FP32 reference. The torch 6-op chain
for timing keeps the input's FP16 arithmetic, including its scale.

Sample Intel Arc A770 wall times in microseconds per call, including
submission. Each path warms up for 10 calls, then queues 100 calls with
one final sync. ESIMD rebinds the arguments and reuses output buffers.

    rows x cols     ESIMD    torch 6-op chain    torch/ESIMD
     256 x 4096    163.67              782.68         4.782x
      64 x 4096    148.96              946.18         6.352x
"""

import ctypes as C
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "per_token_quant_int8_lab"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "pppii"
SPEC_BX = 32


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
    tc = _load("_quant_int8_tools", ROOT / "scripts" / "build_esimd_kernels.py")

    def run(*args):
        subprocess.run([str(a) for a in args], cwd=LAB, check=True, timeout=300)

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
    with native.open("rb") as image:
        if image.read(4) != b"\x7fELF":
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


def _torch_chain(x):
    m = x.abs().amax(-1, keepdim=True)
    s = torch.where(m > 0, m / 127.0, torch.ones_like(m))
    q = (x / s).round().clamp(-127, 127).to(torch.int8)
    return q, s


class TestPerTokenQuantInt8(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch

        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        es = _load("_quant_int8_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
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
        self.assertGreaterEqual(local.value, SPEC_BX * C.sizeof(C.c_float))
        self.assertLessEqual(local.value, 65536)
        self.properties = f"num_args={num_args} local={local.value} spill={spill.value}"
        self.generator = torch.Generator().manual_seed(2027)
        self.before = self._stats()
        self.launches = 0

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def tearDown(self):
        after = self._stats()
        self.assertGreater(self.launches, 0)
        self.assertEqual(after.native - self.before.native, self.launches)
        self.assertEqual(after.errors_total, self.before.errors_total)

    def _random(self, rows, cols):
        return torch.randn(rows, cols, generator=self.generator).half().to("xpu")

    @staticmethod
    def _outputs(x):
        q = torch.full_like(x, -128, dtype=torch.int8)
        scale = torch.full((x.shape[0],), float("nan"), device=x.device, dtype=torch.float32)
        return q, scale

    def _launch(self, x, q, scale):
        rows, cols = x.shape
        self.assertEqual(x.device.type, "xpu")
        self.assertEqual((x.dtype, q.dtype, scale.dtype), (torch.float16, torch.int8, torch.float32))
        self.assertEqual(q.shape, x.shape)
        self.assertEqual(scale.shape, (rows,))
        self.assertTrue(all(t.device == x.device and t.is_contiguous() for t in (x, q, scale)))
        values = (x.data_ptr(), q.data_ptr(), scale.data_ptr(), cols, rows)
        for slot, value in zip(self.args, values, strict=True):
            slot.value = value
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        rc = self.lib.a770_lb_launch(queue, self.kernel, rows)
        if rc:
            self.fail(f"launch rc={rc} {self.lib.a770_lb_get_last_error()!r}")
        self.launches += 1

    def _check(self, x, q, scale):
        x, q, scale = x.cpu().float(), q.cpu(), scale.cpu()
        m = x.abs().amax(dim=-1)
        s_ref = torch.where(m > 0, m / 127.0, torch.ones_like(m))
        torch.testing.assert_close(scale, s_ref, rtol=1e-5, atol=1e-7)
        self.assertTrue((scale > 0).all())
        self.assertTrue((q >= -127).all())
        self.assertTrue((q <= 127).all())
        zero = m == 0
        if zero.any():
            self.assertTrue(torch.equal(scale[zero], torch.ones_like(scale[zero])))
            self.assertTrue(torch.equal(q[zero], torch.zeros_like(q[zero])))
        deq = q.float() * scale[:, None]
        self.assertTrue(((deq - x).abs() <= scale[:, None] + 1e-3).all())
        q_ref = torch.round(x / s_ref[:, None]).clamp(-127, 127)
        rate = (q == q_ref).sum().item() / q.numel()
        print(f"  {tuple(x.shape)} exact INT8 match={rate:.6%}", flush=True)
        self.assertGreaterEqual(rate, 0.99)

    def _run_case(self, x):
        q, scale = self._outputs(x)
        self._launch(x, q, scale)
        self._check(x, q, scale)

    def test_single_column(self):
        self._run_case(self._random(257, 1))

    def test_narrow_rows(self):
        self._run_case(self._random(1, 7))
        self._run_case(self._random(3, 17))

    def test_group_boundary(self):
        self._run_case(self._random(33, 32))
        self._run_case(self._random(257, 33))

    def test_wide_rows(self):
        for shape in ((3, 100), (33, 1024), (257, 4097)):
            with self.subTest(shape=shape):
                self._run_case(self._random(*shape))

    def test_maximum_width(self):
        self._run_case(self._random(3, 32767))
        self._run_case(self._random(1, 32768))

    def test_zero_rows(self):
        self._run_case(torch.zeros((1, 1), dtype=torch.float16, device="xpu"))
        x = self._random(33, 100)
        x[::2].zero_()
        self._run_case(x)

    def test_isolated_nonzero(self):
        x = torch.zeros((3, 4097), dtype=torch.float16)
        x[1, -1] = -65504
        x = x.to("xpu")
        q, scale = self._outputs(x)
        self._launch(x, q, scale)
        self._check(x, q, scale)
        expected = torch.zeros(x.shape, dtype=torch.int8)
        expected[1, -1] = -127
        self.assertTrue(torch.equal(q.cpu(), expected))

    def test_extreme_scales(self):
        x = torch.randn(3, 1024, generator=self.generator)
        x[0] *= 1e-4
        x[1] *= 1e4
        x[2] = torch.linspace(-65504, 65504, 1024)
        self._run_case(x.half().to("xpu"))

    def test_round_to_nearest_even(self):
        x = torch.tensor([[-127, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 127]], dtype=torch.float16)
        self._run_case(x.to("xpu"))

    def test_output_guard(self):
        rows, cols = 33, 4097
        x = self._random(rows, cols)
        q_big = torch.full((rows * cols + 64,), 77, dtype=torch.int8, device="xpu")
        q = q_big[:rows * cols].view(rows, cols)
        scale = torch.empty(rows, dtype=torch.float32, device="xpu")
        self._launch(x, q, scale)
        self._check(x, q, scale)
        self.assertTrue(torch.equal(q_big[-64:], torch.full_like(q_big[-64:], 77)))

    def test_non_default_stream(self):
        stream = torch.xpu.Stream()
        with torch.xpu.stream(stream):
            x = self._random(33, 1024).neg()
            q, scale = self._outputs(x)
            self._launch(x, q, scale)
            copies = q.clone(), scale.clone()
        stream.synchronize()
        self._check(x, *copies)

    def test_reuse_handle(self):
        shapes = ((1, 1), (257, 33), (3, 4097), (33, 7), (1, 1024),
                  (3, 32), (257, 17), (1, 32768), (33, 100), (3, 4096))
        # Keep every allocation live while changing argument slots on the same handle.
        cases = []
        for i, shape in enumerate(shapes):
            x = self._random(*shape).mul_(-2.0 if i % 2 else 0.25)
            cases.append((x, *self._outputs(x)))
        for case in cases:
            self._launch(*case)
        torch.xpu.synchronize()
        for case in cases:
            self._check(*case)

    def test_stress_symmetric_extrema(self):
        amplitudes = torch.tensor([2**-24, 2**-14, 1, 127, 65504], dtype=torch.float16)
        positive = amplitudes[:, None].expand(-1, 33)
        x = torch.cat((positive, -positive), dim=1).to("xpu")
        q, scale = self._outputs(x)
        self._launch(x, q, scale)
        self._check(x, q, scale)
        # Even the smallest nonzero half must produce a nonzero FP32 scale.
        torch.testing.assert_close(scale.cpu(), amplitudes.float() / 127, rtol=1e-5, atol=0)
        left, right = q.cpu().chunk(2, dim=1)
        self.assertTrue(torch.equal(left, -right))
        self.assertTrue(torch.equal(left, torch.full_like(left, 127)))

    def test_stress_large_odd_batch(self):
        x = torch.randn(2049, 333, generator=self.generator).half()
        x.masked_fill_(x == 0, 2**-14)
        self.assertTrue((x != 0).all())
        self._run_case(x.to("xpu"))

    def test_stress_offset_view(self):
        rows, cols = 33, 65
        base_x = self._random(rows, cols + 16)
        view = base_x[:, 8:8 + cols]
        self.assertFalse(view.is_contiguous())
        packed = view.contiguous()
        q, scale = self._outputs(packed)
        with self.assertRaises(AssertionError):
            self._launch(view, q, scale)
        self.assertEqual(self.launches, 0)
        self._launch(packed, q, scale)
        self._check(view, q, scale)

        # Packing normally realigns the pointer. Also pass a dense view with
        # a genuine one-half offset to exercise the minimum input alignment.
        storage = torch.empty(rows * cols + 1, device="xpu", dtype=torch.float16)
        offset = storage[1:].view(rows, cols)
        offset.copy_(view)
        self.assertEqual(offset.data_ptr() - storage.data_ptr(), 2)
        q_offset, scale_offset = self._outputs(offset)
        self._launch(offset, q_offset, scale_offset)
        self._check(view, q_offset, scale_offset)
        self.assertTrue(torch.equal(q_offset, q))
        self.assertTrue(torch.equal(scale_offset, scale))

    def test_stress_stream_order(self):
        count, rows, cols = 300, 7, 65
        stream = torch.xpu.Stream()
        with torch.xpu.stream(stream):
            rng = torch.Generator(device="xpu").manual_seed(2027)
            x = torch.empty((rows, cols), device="xpu", dtype=torch.float16)
            q, scale = self._outputs(x)
            expected = torch.empty((count, rows, cols), device="xpu", dtype=torch.int8)
            observed = torch.empty_like(expected)
            scales = torch.empty((count, rows), device="xpu", dtype=torch.float32)
            for i in range(count):
                # Integer samples and an exact maximum make every code unambiguous.
                x.random_(-126, 127, generator=rng)
                x[:, 0].fill_(127)
                expected[i].copy_(x)
                x.mul_(8 if i % 2 else 1)
                self._launch(x, q, scale)
                observed[i].copy_(q)
                scales[i].copy_(scale)
        stream.synchronize()
        self.assertEqual(self.launches, count)
        self._check(x, q, scale)
        # Every consecutive input must be distinguishable after quantization.
        self.assertTrue((expected[1:] != expected[:-1]).flatten(1).any(dim=1).all())
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)
        expected_scales = torch.ones(count, rows)
        expected_scales[1::2] = 8
        torch.testing.assert_close(scales.cpu(), expected_scales, rtol=1e-5, atol=0)

    def test_stress_scale_guard(self):
        rows, cols = 257, 65
        x = self._random(rows, cols)
        x[-1].zero_()
        q = torch.empty_like(x, dtype=torch.int8)
        scale_big = torch.full((rows + 16,), -12345.5, device="xpu", dtype=torch.float32)
        scale = scale_big[:rows]
        self._launch(x, q, scale)
        self._check(x, q, scale)
        guard = scale_big[rows:]
        self.assertTrue(torch.equal(guard, torch.full_like(guard, -12345.5)))

    def test_benchmark(self):
        print(f"\n{torch.xpu.get_device_name()} {self.properties}", flush=True)
        count = 100

        def batch_us(submit):
            for _ in range(10):
                submit()
            torch.xpu.synchronize()
            start = time.perf_counter_ns()
            for _ in range(count):
                submit()
            torch.xpu.synchronize()
            return (time.perf_counter_ns() - start) / (1000 * count)

        for rows in (256, 64):
            x = self._random(rows, 4096)
            q, scale = self._outputs(x)
            native_us = batch_us(lambda: self._launch(x, q, scale))
            chain_us = batch_us(lambda: _torch_chain(x))
            self._check(x, q, scale)
            self.assertGreater(native_us, 0)
            self.assertGreater(chain_us, 0)
            print(f"  ({rows}, 4096) ESIMD {native_us:.2f} us/call, "
                  f"torch 6-op chain {chain_us:.2f} us/call, "
                  f"torch/ESIMD={chain_us / native_us:.3f}x", flush=True)


if __name__ == "__main__":
    unittest.main()
