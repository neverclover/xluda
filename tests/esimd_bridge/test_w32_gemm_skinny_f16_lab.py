"""DG2 FP16 skinny GEMM lab, using the deployed Layer B launcher directly.

A[M,K] @ B[K,N] -> C[M,N], all contiguous row-major half. M is 1, 4, 16
or 32 and N and K are positive multiples of 16. No transposition or packing
is required of the caller. A group of 16 ESIMD workers splits K, with two
SIMD8 DPAS chains per worker and a deterministic FP32 reduction through SLM.

From the worktree use xpu-daily, CUDA_A770_DISABLE=1 and the deployed bin
directory first on PATH. Run the first command outside the GPU lock and
the second through gpu_lock.py. The source hash caches the DG2 ELF in LAB.
    python -B -c "import sys; sys.path.insert(0, 'tests/esimd_bridge'); import test_w32_gemm_skinny_f16_lab as lab; lab.ensure_compiled()"
    python -B -m unittest discover -s tests/esimd_bridge -p test_w32_gemm_skinny_f16_lab.py -v

A770 sample in microseconds per call for N=1024, K=2048, M=(1,4,16,32):
    DPAS     (114.01, 116.35, 115.12, 118.08)
    torch.mm (148.64, 232.88, 160.49, 182.93)
Both use preallocated FP16 buffers, 8 warmups and 128 timed submissions
with one final sync. Wall time includes host dispatch and varies with load.

Append -k test_stress_ to exercise irregular sizes, FP32 GEMV, exact zeros,
tail guards, 50 queued rebindings, and the FP16 F.linear throughput table.
The bias-free F.linear benchmark uses a pretransposed contiguous weight.
Its timing includes output allocation, while DPAS reuses its output.
"""

import ctypes as ct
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
SOURCE = ROOT / "src/esimd_kernels/w32_gemm_skinny_f16.cpp"
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_gemm_skinny_f16")
DLL = r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
SPEC_SIG = "pppiii"
SPEC_BX = 16


def group_count(m, n):
    return (m // min(m, 8)) * (n // 16)


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def ensure_compiled() -> Path:
    """Run the offline compiler chain only on a source cache miss."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    zebin = LAB / (SOURCE.stem + ".zebin")
    if zebin.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return zebin

    LAB.mkdir(parents=True, exist_ok=True)
    tools = _load_module("_w32_gemm_build", ROOT / "scripts/build_esimd_kernels.py")

    def run(*args):
        subprocess.run(args, cwd=LAB, check=True, timeout=300)

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tools.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tools.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tools.CLIB_DIR.glob("libsycl-*.bc"))
    if not libs:
        raise FileNotFoundError("Missing SYCL device libraries")
    run(tools.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(tools.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    entries = []
    for line in table.read_text("utf-8").splitlines():
        if line and not line.startswith("["):
            code, _, symbols = line.split("|")
            entries.extend((LAB / code) for sym in (LAB / symbols).read_text().splitlines() if sym)
    if len(entries) != 1:
        raise RuntimeError(f"Expected one ESIMD kernel entry, got {len(entries)}")
    spv = LAB / "mod0.spv"
    run(tools.LLVM_SPIRV, entries[0], "-o", spv, *tools.SPIRV_FLAGS)
    native = LAB / "skinny_native.bin"
    native.unlink(missing_ok=True)
    run(tools.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", native.with_suffix(""), "-output_no_suffix")
    if native.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a native ELF binary")
    stamp.unlink(missing_ok=True)
    native.replace(zebin)
    stamp.write_text(digest + "\n", encoding="ascii")
    return zebin


class _Stats(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


class TestSkinnyGemmF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        import torch

        cls.torch = torch
        es = _load_module("_w32_gemm_l0", ROOT / "python/cuda_a770/shims/esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = DLL
        lib = cls.lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [ct.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None
        # The shim has already set the full, pointer-width-safe ctypes ABI.
        sample = torch.empty(1, device="xpu", dtype=torch.float16)
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Level Zero runtime initialization failed")
        _qptr, ze_ctx, _nat, is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        cls.device = sample.device
        sizes = (ct.c_uint32 * len(SPEC_SIG))(*(8 if c == "p" else 4 for c in SPEC_SIG))
        status = ct.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, ct.create_string_buffer(blob), len(blob), None,
            sizes, len(sizes), SPEC_BX, ct.byref(status),
        )
        if not handle or status.value != 0:
            raise RuntimeError(f"create_kernel rc={status.value} {lib.a770_lb_get_last_error()!r}")
        cls.kernel = ct.c_void_p(handle)
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.kernel)
        local, private, spill = ct.c_uint32(), ct.c_uint32(), ct.c_uint32()
        cls.nargs = lib.a770_lb_kernel_properties(
            cls.kernel, ct.byref(local), ct.byref(private), ct.byref(spill),
        )
        cls.slm, cls.spill = local.value, spill.value
        if cls.nargs != len(SPEC_SIG) or cls.spill != 0:
            raise AssertionError(f"numKernelArgs={cls.nargs}, spill_mem={cls.spill}")
        base = lib.a770_lb_arg_storage(cls.kernel)
        if not base:
            raise RuntimeError("Missing native argument storage")
        cls.args = []
        types = {"p": ct.c_uint64, "i": ct.c_int32, "f": ct.c_float}
        for i, kind in enumerate(SPEC_SIG):
            offset = ct.c_uint32()
            if lib.a770_lb_arg_offset(cls.kernel, i, ct.byref(offset)) != 0:
                raise RuntimeError(f"Cannot locate kernel argument {i}")
            cls.args.append(types[kind].from_address(base + offset.value))
        print(f"DG2 args={cls.nargs} spill={cls.spill} SLM={cls.slm} immediate={is_imm}")

    def _stats(self):
        stats = _Stats()
        self.lib.a770_lb_get_stats(ct.byref(stats))
        return stats

    def _bind(self, a, b, out):
        """Validate and stage all six arguments for the next native launch."""
        torch = self.torch
        m, k = a.shape
        n = b.size(1)
        self.assertIn(m, (1, 4, 16, 32))
        self.assertGreater(n, 0)
        self.assertGreater(k, 0)
        self.assertEqual(n % 16, 0)
        self.assertEqual(k % 16, 0)
        self.assertEqual(b.shape, (k, n))
        self.assertEqual(out.shape, (m, n))
        for buf in (a, b, out):
            self.assertTrue(buf.is_contiguous())
            self.assertEqual(buf.dtype, torch.float16)
            self.assertEqual(buf.device, self.device)
        values = (a.data_ptr(), b.data_ptr(), out.data_ptr(), m, n, k)
        for arg, value in zip(self.args, values, strict=True):
            arg.value = value
        gx = group_count(m, n)
        queue = ct.c_void_p(torch.xpu.current_stream().sycl_queue)
        self.assertIsNotNone(queue.value)
        return queue, gx

    def _launch(self, a, b, out, count=1):
        """Bind once and submit a batch on the current PyTorch XPU queue."""
        torch = self.torch
        queue, gx = self._bind(a, b, out)
        launch, kernel = self.lib.a770_lb_launch, self.kernel
        before = self._stats()
        torch.xpu.synchronize()
        start = time.perf_counter_ns()
        codes = [launch(queue, kernel, gx) for _ in range(count)]
        torch.xpu.synchronize()
        us = (time.perf_counter_ns() - start) / (1e3 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.errors_total, before.errors_total)
        self.assertEqual(after.launches - before.launches, count)
        return us

    def _check_output(self, out, ref):
        torch = self.torch
        self.assertEqual(out.shape, ref.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(out.device.type, "xpu")
        self.assertEqual(ref.dtype, torch.float32)
        actual = out.cpu()
        self.assertTrue(torch.isfinite(actual).all().item())
        delta = actual.float() - ref
        rel = delta.norm().item() / max(ref.norm().item(), 1e-12)
        peak = delta.abs().max().item()
        self.assertLessEqual(rel, 1.5e-2)
        self.assertLessEqual(peak, 2e-2)
        torch.testing.assert_close(actual, ref.half(), atol=2e-3, rtol=1e-3)
        return rel, peak

    def _inputs(self, m, n, k):
        torch = self.torch
        rng = torch.Generator().manual_seed(17 + (m << 24) + (n << 12) + k)
        a = (torch.randn(m, k, generator=rng) * k**-0.5).half()
        b = torch.randn(k, n, generator=rng).half()
        return a, b

    def _run(self, a, b):
        torch = self.torch
        ref = torch.matmul(a.float(), b.float())
        out = torch.full(ref.shape, float("nan"), device=self.device, dtype=torch.float16)
        self._launch(a.to(self.device), b.to(self.device), out)
        return self._check_output(out, ref)

    def _grid(self, m):
        worst_rel = worst_abs = 0.0
        for n in (64, 256, 512, 1024):
            for k in (64, 512, 2048):
                with self.subTest(m=m, n=n, k=k):
                    rel, peak = self._run(*self._inputs(m, n, k))
                    worst_rel = max(worst_rel, rel)
                    worst_abs = max(worst_abs, peak)
        print(f"M={m} worst relative L2={worst_rel:.3g} max_abs={worst_abs:.3g}")

    def test_abi_and_resources(self):
        self.assertIsNotNone(self.kernel.value)
        self.assertEqual(self.nargs, len(SPEC_SIG))
        self.assertEqual(self.spill, 0)
        self.assertEqual(self.slm, 8192)
        self.assertEqual([ct.sizeof(arg) for arg in self.args], [8, 8, 8, 4, 4, 4])
        self.assertGreaterEqual(self._stats().kernels_created, 1)

    def test_m1_gemv(self):
        self._grid(1)

    def test_m4(self):
        self._grid(4)

    def test_m16(self):
        self._grid(16)

    def test_m32(self):
        self._grid(32)

    def test_minimum_and_partial_stripes(self):
        for shape in ((1, 16, 16), (4, 48, 240), (16, 80, 256),
                      (32, 112, 272), (1, 1008, 48), (32, 16, 2064)):
            with self.subTest(mnk=shape):
                self._run(*self._inputs(*shape))

    def test_b_layout_and_lane_order(self):
        torch = self.torch
        rows = (torch.arange(32) * 13 + 15) % 48
        a = torch.zeros((32, 48), dtype=torch.float16)
        a[torch.arange(32), rows] = 1
        b = ((torch.arange(48 * 80).reshape(48, 80) % 1021) - 510).half()
        out = torch.empty((32, 80), dtype=torch.float16, device=self.device)
        self._launch(a.to(self.device), b.to(self.device), out)
        self._check_output(out, torch.matmul(a.float(), b.float()))
        torch.testing.assert_close(out.cpu(), b[rows], atol=0, rtol=0)

    def test_fp32_cancellation(self):
        # In FP16, 4096 + 1 would lose the unit before the cancellation.
        # Exercise both the same worker (step 256) and distinct workers.
        torch = self.torch
        a = torch.ones((4, 528), dtype=torch.float16)
        b = torch.zeros((528, 48), dtype=torch.float16)
        b[0] = 4096
        b[256, :16], b[512, :16] = 1, -4096
        b[16, 16:32], b[32, 16:32] = 1, -4096
        b[256, 32:], b[16, 32:] = 1, -4096
        ref = torch.matmul(a.float(), b.float())
        self.assertTrue((ref == 1).all().item())
        out = torch.full_like(ref, float("nan"), dtype=torch.float16, device=self.device)
        self._launch(a.to(self.device), b.to(self.device), out)
        self._check_output(out, ref)
        torch.testing.assert_close(out.cpu(), ref.half(), atol=0, rtol=0)

    def _padded(self, src, offset, sentinel):
        torch = self.torch
        storage = torch.full((offset + src.numel() + 4099,), sentinel, dtype=src.dtype)
        storage[offset:offset + src.numel()].copy_(src.flatten())
        device_storage = storage.to(self.device)
        view = device_storage[offset:offset + src.numel()].view_as(src)
        self.assertEqual(view.storage_offset(), offset)
        return device_storage, view

    def test_guards_and_unaligned_offsets(self):
        torch = self.torch
        n, k = 80, 304
        base = 65536
        sentinel = -177.0
        # Vary each base independently so all three alignment checks matter.
        for m, da, db, dc in ((1, 1, 0, 0), (4, 0, 3, 0), (16, 0, 0, 5),
                              (32, 5, 7, 3), (32, 0, 0, 0)):
            with self.subTest(m=m, offsets=(da, db, dc)):
                a, b = self._inputs(m, n, k)
                ref = torch.matmul(a.float(), b.float())
                _, ax = self._padded(a, base + da, sentinel)
                _, bx = self._padded(b, base + db, sentinel)
                prefix = base + dc
                initial = torch.full_like(ref, float("nan"), dtype=torch.float16)
                buf, out = self._padded(initial, prefix, sentinel)
                self.assertEqual(ax.data_ptr() % 16, da * 2)
                self.assertEqual(bx.data_ptr() % 16, db * 2)
                self.assertEqual(out.data_ptr() % 16, dc * 2)
                self.assertEqual(out.data_ptr() - buf.data_ptr(), 2 * prefix)
                self._launch(ax, bx, out)
                self._check_output(out, ref)
                self.assertTrue((buf[:prefix].cpu() == sentinel).all().item())
                self.assertTrue((buf[prefix + m * n:].cpu() == sentinel).all().item())
                torch.testing.assert_close(ax.cpu(), a, rtol=0, atol=0)
                torch.testing.assert_close(bx.cpu(), b, rtol=0, atol=0)

    def test_rebind_and_overwrite(self):
        torch = self.torch
        a, b = self._inputs(4, 48, 272)
        ax, bx = a.to(self.device), b.to(self.device)
        zero = torch.zeros_like(ax)
        out = torch.empty((4, 48), dtype=ax.dtype, device=self.device)
        ref = torch.matmul(a.float(), b.float())
        self._launch(ax, bx, out)
        self._check_output(out, ref)
        first = out.cpu()
        self.assertGreater(first.abs().max().item(), 0)
        self._launch(zero, bx, out)
        self.assertEqual(out.cpu().count_nonzero().item(), 0)
        self._launch(ax, bx, out)
        torch.testing.assert_close(out.cpu(), first, rtol=0, atol=0)

    def test_pipeline_vs_torch_mm(self):
        torch = self.torch
        count = 128
        n, k = 1024, 2048
        for m in (1, 4, 16, 32):
            with self.subTest(m=m):
                a, b = self._inputs(m, n, k)
                ref = torch.matmul(a.float(), b.float())
                ax, bx = a.to(self.device), b.to(self.device)
                out = torch.full((m, n), float("nan"), dtype=ax.dtype, device=self.device)
                baseline = torch.empty_like(out)
                self._launch(ax, bx, out, 8)
                self._check_output(out, ref)
                for _ in range(8):
                    torch.mm(ax, bx, out=baseline)
                torch.xpu.synchronize()

                out.fill_(float("nan"))
                kernel_us = self._launch(ax, bx, out, count)
                start = time.perf_counter_ns()
                for _ in range(count):
                    torch.mm(ax, bx, out=baseline)
                torch.xpu.synchronize()
                torch_us = (time.perf_counter_ns() - start) / (1e3 * count)
                self._check_output(out, ref)
                self._check_output(baseline, ref)
                self.assertTrue(math.isfinite(kernel_us))
                self.assertGreater(kernel_us, 0.0)
                self.assertTrue(math.isfinite(torch_us))
                self.assertGreater(torch_us, 0.0)
                print(f"M={m} N={n} K={k} batch={count} "
                      f"DPAS={kernel_us:.2f} us torch.mm={torch_us:.2f} us")

    def test_stress_m1_gemv_and_irregular_sizes(self):
        torch = self.torch
        for n, k in ((48, 32), (176, 496), (336, 1008), (1008, 4080), (528, 4096)):
            with self.subTest(n=n, k=k):
                a, b = self._inputs(1, n, k)
                # A true matrix-vector reference with no batch dimension.
                ref = torch.mv(b.float().t().contiguous(), a[0].float())
                out = torch.full((1, n), float("nan"), device=self.device, dtype=a.dtype)
                self._launch(a.to(self.device), b.to(self.device), out)
                self._check_output(out[0], ref)
        for shape in ((4, 144, 32), (16, 432, 1296), (32, 784, 4096)):
            with self.subTest(mnk=shape):
                self._run(*self._inputs(*shape))

    def test_stress_exact_zero_blocks_and_rows(self):
        torch = self.torch
        a, b = self._inputs(32, 112, 528)
        # Zero a complete row tile, individual rows across tile boundaries,
        # and an interior column tile. Neighbouring outputs must stay live.
        a[8:16] = 0
        rows = [0, 7, 16, 31]
        a[rows] = 0
        b[:, 48:64] = 0
        out = torch.full((32, 112), float("nan"), device=self.device, dtype=a.dtype)
        ax = a.to(self.device)
        self._launch(ax, b.to(self.device), out)
        self._check_output(out, torch.matmul(a.float(), b.float()))
        actual = out.cpu()
        self.assertEqual(actual[8:16].count_nonzero().item(), 0)
        self.assertEqual(actual[rows].count_nonzero().item(), 0)
        self.assertEqual(actual[:, 48:64].count_nonzero().item(), 0)
        self.assertGreater(actual[17:, 64:].count_nonzero().item(), 0)
        # Overwrite the previously nonzero C buffer with a zero product.
        self._launch(ax, torch.zeros_like(b, device=self.device), out)
        self.assertEqual(out.cpu().count_nonzero().item(), 0)

    def test_stress_tail_red_zone(self):
        torch = self.torch
        # Compare every byte from the first one past C, including an odd
        # number of half elements. Vary C alignment independently of A and B.
        guard = ((torch.arange(8193) % 251) + 1024).half()
        for m, n, k, offset in ((1, 16, 32, 0), (4, 144, 272, 1),
                                (16, 336, 752, 7), (32, 1008, 4096, 8)):
            with self.subTest(m=m, n=n, k=k, offset=offset):
                a, b = self._inputs(m, n, k)
                end = offset + m * n
                buf = torch.full((end + guard.numel(),), float("nan"), dtype=a.dtype)
                buf[end:] = guard
                storage = buf.to(self.device)
                out = storage[offset:end].view(m, n)
                self.assertEqual(storage[end:].data_ptr(), out.data_ptr() + out.numel() * 2)
                self._launch(a.to(self.device), b.to(self.device), out)
                self._check_output(out, torch.matmul(a.float(), b.float()))
                self.assertTrue(torch.equal(storage[end:].cpu().view(torch.uint8),
                                            guard.view(torch.uint8)))

    def test_stress_rebind_50_random_inputs(self):
        torch = self.torch
        count, m, n, k = 50, 4, 240, 784
        rng = torch.Generator().manual_seed(907)
        a = (torch.randn(count, m, k, generator=rng) * k**-0.5).half()
        b = torch.randn(k, n, generator=rng).half()
        ref = torch.matmul(a.float(), b.float())
        ax, bx = a.to(self.device), b.to(self.device)
        out = torch.full((count, m, n), float("nan"), device=self.device, dtype=a.dtype)
        # All 50 input and output views remain live until the queue drains.
        # Rebinding must not affect previously submitted work on the handle.
        kernel = self.kernel
        codes = []
        torch.xpu.synchronize()
        before = self._stats()
        for i in range(count):
            queue, gx = self._bind(ax[i], bx, out[i])
            codes.append(self.lib.a770_lb_launch(queue, kernel, gx))
        torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        self.assertEqual(after.kernels_created, before.kernels_created)
        self.assertEqual(after.kernels_destroyed, before.kernels_destroyed)
        for i in range(count):
            with self.subTest(launch=i):
                self._check_output(out[i], ref[i])

    def test_stress_pipeline_vs_linear(self):
        torch = self.torch
        from torch.nn import functional as F

        count, n, k = 128, 1024, 2048
        print(f"\nFP16 N={n} K={k} batch={count} (8 warmups)")
        print(" M | DPAS us | F.linear us | DPAS calls/s | F.linear calls/s")
        for m in (1, 4, 16, 32):
            with self.subTest(m=m):
                a, b = self._inputs(m, n, k)
                ref = torch.matmul(a.float(), b.float())
                ax, bx = a.to(self.device), b.to(self.device)
                weight = b.t().contiguous().to(self.device)
                self.assertEqual(weight.dtype, ax.dtype)
                self.assertEqual(weight.shape, (n, k))
                out = torch.full((m, n), float("nan"), dtype=ax.dtype, device=self.device)
                self._launch(ax, bx, out, 8)
                self._check_output(out, ref)
                for _ in range(8):
                    baseline = F.linear(ax, weight)
                torch.xpu.synchronize()
                self._check_output(baseline, ref)

                out.fill_(float("nan"))
                kernel_us = self._launch(ax, bx, out, count)
                start = time.perf_counter_ns()
                for _ in range(count):
                    baseline = F.linear(ax, weight)
                torch.xpu.synchronize()
                linear_us = (time.perf_counter_ns() - start) / (1e3 * count)
                self._check_output(out, ref)
                self._check_output(baseline, ref)
                for us in (kernel_us, linear_us):
                    self.assertTrue(math.isfinite(us))
                    self.assertGreater(us, 0.0)
                print(f"{m:2d} | {kernel_us:7.2f} | {linear_us:11.2f} | "
                      f"{1e6 / kernel_us:12.0f} | {1e6 / linear_us:16.0f}")


if __name__ == "__main__":
    unittest.main()
