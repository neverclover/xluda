r"""A770 single-launch half-split RoPE on K and paged NHD KV append.

Run xpu-daily under gpu_lock with -B -X utf8 -m unittest discover
-s tests\esimd_bridge -p test_rope_kv_append_f16_lab.py -v. The device-only
build and its SHA-256 cache live in G:\xluda-esimd\kernels_lab\rope_kv_append_f16_lab.
The production baseline uses the existing rope_packed_f16 (K heads only)
and kv_append_paged_f16 in sequence on the same torch XPU stream.

A770 sample for B=8, sk=1, Hkv=8, D=128, ps=16 with pre-bound arguments.
Median of five warm runs of 100 queued steps with one sync per run,
including native submission, was 59.45 us/step fused and 119.67 us/step
for the two production kernels (2.013x). Timing is informational.
"""

import ctypes as C
import hashlib
import importlib.util
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "rope_kv_append_f16_lab"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "p" * 8 + "i" * 5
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
    tc = _load("_rope_kv_tools", ROOT / "scripts" / "build_esimd_kernels.py")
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
    with native.open("rb") as f:
        if f.read(4) != b"\x7fELF":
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


def _reference(k, v, old_k, old_v, inv, bt, seq):
    """Independent FP32 rotation and indexed writes on CPU."""
    pos = seq.long()[:, None] + torch.arange(k.size(1))
    angle = pos.float()[:, :, None, None] * inv
    cos, sin = angle.cos(), angle.sin()
    x1, x2 = k.float().chunk(2, dim=-1)
    rotated = torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    ps = old_k.size(1)
    pages = bt.gather(1, pos // ps).long()
    slots = pos % ps
    kc, vc = old_k.clone(), old_v.clone()
    kc[pages, slots] = rotated.half()
    vc[pages, slots] = v
    unchanged_mask = torch.ones(old_k.shape[:2], dtype=torch.bool)
    unchanged_mask[pages, slots] = False
    return kc, vc, seq + k.size(1), unchanged_mask


def _half_rank(x):
    """Monotone FP16 encoding for finite values, mapping both zeros to 0."""
    bits = x.view(torch.int16).int()
    return torch.where(bits < 0, -32768 - bits, bits)


class TestRopeKvAppendF16Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch

        cls.es = es = _load("_rope_kv_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        lib.a770_lb_get_stats.restype = None
        cls.errors = {"PyTorch": [0.0, 0], "production": [0.0, 0]}
        cls.ulp_samples = {}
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
        self.assertEqual(len(SPEC_SIG), 13)
        self.assertEqual(num_args, len(SPEC_SIG))
        self.assertEqual(spill.value, 0)
        self.assertLessEqual(local.value, 32768)
        self.properties = (num_args, local.value, private.value, spill.value)

    @classmethod
    def tearDownClass(cls):
        torch.xpu.synchronize()
        for native in cls.es._NATIVE_HANDLES.values():
            cls.lib.a770_lb_destroy_kernel(native.h)
        cls.es._NATIVE_HANDLES.clear()
        for name, (absolute, ulps) in cls.errors.items():
            print(f"K vs {name}  max_abs={absolute:.8g}  max_ULP={ulps}")
            if name in cls.ulp_samples:
                case, got, expected = cls.ulp_samples[name]
                print(f"  At max_ULP in {case}  actual={got:.9g}  reference={expected:.9g}  "
                      f"abs_diff={abs(got - expected):.8g}")

    def _launch(self, k, v, kc, vc, inv, bt, seq):
        b, sk, hkv, d = k.shape
        after = torch.full_like(seq, -1)
        tensors = (k, v, kc, vc, inv, bt, seq, after)
        self.assertTrue(all(t.is_contiguous() and t.device.type == "xpu" for t in tensors))
        values = tuple(t.data_ptr() for t in tensors) + (sk, kc.size(1), hkv, d, bt.size(1))
        for slot, value in zip(self.args, values, strict=True):
            slot.value = value
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        rc = self.lib.a770_lb_launch(queue, self.kernel, b * sk * hkv)
        self.assertEqual(rc, 0, self.lib.a770_lb_get_last_error())
        return after

    def _production(self, k, v, kc, vc, inv, bt, seq, indptr, rotated):
        b, sk, hkv, d = k.shape
        # Zero Q heads. Mode 1 uses tok - indptr[b] + seq[b] even for sk > 1.
        src, dst = k.data_ptr(), rotated.data_ptr()
        ok = self.es._launch("rope_packed_f16", (b * sk * hkv + 63) // 64, (
            src, src, dst, dst, indptr.data_ptr(), seq.data_ptr(), inv.data_ptr(),
            b * sk, 0, hkv, d, d, 0, 0, 1, b,
        ), src, torch)
        self.assertTrue(ok, "Production RoPE launch failed")
        after = self.es.try_kv_append_paged(kc, vc, rotated, v, bt, seq, sk)
        self.assertIsNotNone(after, "Production KV append failed")
        return after

    def _compare(self, name, actual, expected):
        kc, vc, after = actual
        ref_k, ref_v, ref_after = expected
        self.assertTrue(torch.equal(after, ref_after), f"seq_after vs {name}")
        self.assertTrue(torch.equal(vc, ref_v), f"V vs {name}")
        self.assertTrue(torch.equal(vc.view(torch.int16), ref_v.view(torch.int16)))
        torch.testing.assert_close(kc, ref_k, rtol=2e-3, atol=2e-3)
        absolute = (kc.float() - ref_k.float()).abs().max().item()
        distances = (_half_rank(kc) - _half_rank(ref_k)).abs()
        ulps = distances.max().item()
        maxima = self.errors[name]
        if ulps > maxima[1]:
            index = distances.argmax().item()
            self.ulp_samples[name] = (self.id().split(".")[-1], kc.flatten()[index].item(),
                                      ref_k.flatten()[index].item())
        maxima[0] = max(maxima[0], absolute)
        maxima[1] = max(maxima[1], ulps)

    def _exercise(self, starts, sk, hkv, d, ps, *, steps=1, benchmark=False):
        b = len(starts)
        cols = (max(starts) + steps * sk + ps - 1) // ps
        rng = torch.Generator().manual_seed(1701 + d + sk + ps)
        # Reserve physical page 0 and two pages above the table's maximum.
        table = torch.randperm(b * cols, generator=rng, dtype=torch.int32).view(b, cols) + 1
        cache_shape = (b * cols + 3, ps, hkv, d)
        seq_cpu = torch.tensor(starts, dtype=torch.int32)
        inv_cpu = 10000.0 ** (-torch.arange(d // 2, dtype=torch.float32) / (d // 2))
        bt, seq, inv = (x.to("xpu") for x in (table, seq_cpu, inv_cpu))
        indptr = (torch.arange(b + 1, dtype=torch.int32) * sk).to("xpu")

        def random_half(shape):
            return torch.randn(shape, generator=rng).half()

        cpu_k, cpu_v = random_half(cache_shape), random_half(cache_shape)
        kc, vc = cpu_k.to("xpu"), cpu_v.to("xpu")
        prod_k, prod_v = kc.clone(), vc.clone()
        old_k, old_v = cpu_k, cpu_v
        for step in range(steps):
            shape = (b, sk, hkv, d)
            k_cpu, v_cpu = random_half(shape), random_half(shape)
            k, v = k_cpu.to("xpu"), v_cpu.to("xpu")
            rotated = torch.empty_like(k)
            after = self._launch(k, v, kc, vc, inv, bt, seq)
            prod_after = self._production(k, v, prod_k, prod_v, inv, bt, seq, indptr, rotated)
            if benchmark:
                # All tensors backing the pre-bound slots stay alive through the sync.
                self._benchmark(b * sk * hkv)

            cpu_k, cpu_v, seq_cpu, mask = _reference(
                k_cpu, v_cpu, cpu_k, cpu_v, inv_cpu, table, seq_cpu)
            actual = kc.cpu(), vc.cpu(), after.cpu()
            with self.subTest(step=step):
                self._compare("PyTorch", actual, (cpu_k, cpu_v, seq_cpu))
                self._compare("production", actual, (prod_k.cpu(), prod_v.cpu(), prod_after.cpu()))
                for cache, old in zip(actual[:2], (old_k, old_v)):
                    self.assertTrue(torch.equal(cache[mask].view(torch.int16),
                                                old[mask].view(torch.int16)),
                                    "Write outside the destination slots")
            old_k, old_v = actual[:2]
            seq = after

    def _benchmark(self, gx):
        # Reuse the native handles and slots just bound by _launch and try_kv_append_paged.
        handles = self.es._NATIVE_HANDLES
        rope = C.c_void_p(handles["rope_packed_f16"].h)
        append = C.c_void_p(handles["kv_append_paged_f16"].h)
        fused = ((self.kernel, gx),)
        production = ((rope, (gx + 63) // 64), (append, gx))
        stream = torch.xpu.current_stream()
        queue = C.c_void_p(stream.sycl_queue)
        launch = self.lib.a770_lb_launch

        def measure(calls, count):
            before, after = _Stats(), _Stats()
            self.lib.a770_lb_get_stats(C.byref(before))
            start = time.perf_counter_ns()
            codes = [launch(queue, handle, groups) for _ in range(count) for handle, groups in calls]
            stream.synchronize()
            elapsed = time.perf_counter_ns() - start
            self.lib.a770_lb_get_stats(C.byref(after))
            self.assertEqual(codes, [0] * len(codes), self.lib.a770_lb_get_last_error())
            self.assertEqual(after.native - before.native, count * len(calls))
            self.assertEqual(after.errors_total, before.errors_total)
            return elapsed / (1000 * count)

        stream.synchronize()
        measure(fused, 10)
        measure(production, 10)
        samples = [(measure(fused, 100), measure(production, 100)) for _ in range(5)]
        one, two = (median(times) for times in zip(*samples))
        print(f"100 queued steps  fused={one:.2f} us  production RoPE + append={two:.2f} us  "
              f"production/fused={two / one:.3f}x")

    def test_zero_position_d64(self):
        self._exercise([0], sk=1, hkv=2, d=64, ps=16)

    def test_batched_decode_d128(self):
        self._exercise([0, 1, 7, 15, 16, 31, 63, 100], sk=1, hkv=8, d=128, ps=16)

    def test_two_tokens_page_size_eight(self):
        self._exercise([7, 17, 31], sk=2, hkv=2, d=128, ps=8)

    def test_cross_page_at_fifteen(self):
        self._exercise([15, 63, 100], sk=3, hkv=8, d=64, ps=16)

    def test_non_power_of_two_pages(self):
        self._exercise([6, 12, 28], sk=5, hkv=2, d=128, ps=7)

    def test_odd_heads(self):
        self._exercise([2, 14, 20], sk=3, hkv=3, d=64, ps=7)

    def test_one_slot_per_page(self):
        self._exercise([3], sk=5, hkv=1, d=128, ps=1)

    def test_past_table_end_and_negative_page(self):
        # The first two positions exceed the only logical page. The last
        # hits a padding entry. As in production, lengths still advance.
        seq = torch.tensor([7, 8, 0], dtype=torch.int32, device="xpu")
        bt = torch.tensor([[1], [0], [-1]], dtype=torch.int32, device="xpu")
        k = torch.ones((3, 1, 2, 64), dtype=torch.float16, device="xpu")
        v = -k
        inv = torch.ones(32, dtype=torch.float32, device="xpu")
        # Back the negative page with a guard page to catch a stray write.
        kc = torch.zeros((3, 7, 2, 64), dtype=torch.float16, device="xpu")
        vc = torch.zeros_like(kc)
        after = self._launch(k, v, kc[1:], vc[1:], inv, bt, seq)
        self.assertTrue(torch.equal(after.cpu(), torch.tensor([8, 9, 1], dtype=torch.int32)))
        self.assertEqual(kc.cpu().count_nonzero().item(), 0)
        self.assertEqual(vc.cpu().count_nonzero().item(), 0)

    def test_four_decode_steps(self):
        self._exercise([0, 14, 31], sk=1, hkv=8, d=128, ps=16, steps=4)

    def test_non_default_stream(self):
        stream = torch.xpu.Stream()
        self.assertNotEqual(stream.sycl_queue, torch.xpu.current_stream().sycl_queue)
        with torch.xpu.stream(stream):
            self._exercise([7, 13, 16], sk=3, hkv=2, d=64, ps=8)

    def test_rebind_same_handle(self):
        for d, sk in ((64, 5), (128, 1), (64, 2), (128, 3)):
            with self.subTest(d=d, sk=sk):
                self._exercise([6, 13, 27], sk=sk, hkv=3, d=d, ps=7)

    def test_pipeline(self):
        args, local, private, spill = self.properties
        print(f"\n{torch.xpu.get_device_name()}  num_args={args}  "
              f"local={local}  private={private}  spill={spill}")
        self._exercise([0, 1, 7, 15, 16, 31, 63, 100], sk=1, hkv=8, d=128, ps=16,
                       benchmark=True)

    def test_stress_first_append_all_zero(self):
        self._exercise([0] * 8, sk=5, hkv=3, d=128, ps=7)

    def test_stress_cross_page_at_1023(self):
        self._exercise([1023, 1022, 1024], sk=5, hkv=2, d=128, ps=16)

    def test_stress_alternate_dimensions_twenty_times(self):
        handle = self.kernel.value
        for i in range(20):
            d = (64, 128)[i % 2]
            sk = (1, 2, 3, 5)[i % 4]
            with self.subTest(launch=i, d=d, sk=sk):
                self._exercise([i, i + 6, i + 31], sk=sk, hkv=3, d=d, ps=7)
                self.assertEqual(self.kernel.value, handle)
                self.assertEqual(self.args[11].value, d)

    def _guarded_caches(self, pages, ps):
        kc = torch.full((pages, ps, 2, 64), 512.0, dtype=torch.float16, device="xpu")
        return kc, torch.full_like(kc, -512.0)

    def _append_with_table(self, kc, vc, bt, starts, sk, scale=1):
        """Check one append on caller-owned XPU caches and a mutable page table."""
        b, hkv, d = len(starts), kc.size(2), kc.size(3)
        k = torch.linspace(0.125, 1.0, b * sk * hkv * d).reshape(b, sk, hkv, d)
        k = (k * scale).half()
        v = -k.flip(-1)
        inv = torch.linspace(1.0, 0.001, d // 2)
        seq = torch.tensor(starts, dtype=torch.int32)
        old_k, old_v = kc.cpu(), vc.cpu()
        ref_k, ref_v, ref_seq, mask = _reference(k, v, old_k, old_v, inv, bt.cpu(), seq)

        k, v, inv, seq = (x.to("xpu") for x in (k, v, inv, seq))
        prod_k, prod_v = kc.clone(), vc.clone()
        indptr = (torch.arange(b + 1, dtype=torch.int32) * sk).to("xpu")
        rotated = torch.empty_like(k)
        after = self._launch(k, v, kc, vc, inv, bt, seq)
        prod_after = self._production(k, v, prod_k, prod_v, inv, bt, seq, indptr, rotated)
        actual = kc.cpu(), vc.cpu(), after.cpu()
        self._compare("PyTorch", actual, (ref_k, ref_v, ref_seq))
        self._compare("production", actual, (prod_k.cpu(), prod_v.cpu(), prod_after.cpu()))
        for cache, old in zip(actual[:2], (old_k, old_v)):
            self.assertTrue(torch.equal(cache[mask].view(torch.int16), old[mask].view(torch.int16)))
        return actual

    def test_stress_unused_table_columns(self):
        # Each row crosses from column 0 to 1. Columns 2 through 4 point
        # at valid, distinct physical pages that must stay entirely intact.
        table = torch.tensor([[6, 2, 14, 11, 9],
                              [4, 1, 13, 10, 7],
                              [5, 3, 15, 12, 8]], dtype=torch.int32)
        unused = table[:, 2:].flatten().long()
        kc, vc = self._guarded_caches(16, ps=8)
        initial_k, initial_v = kc.cpu(), vc.cpu()
        out_k, out_v, _ = self._append_with_table(kc, vc, table.to("xpu"), [5, 6, 7], sk=4)
        self.assertTrue(torch.equal(out_k[unused], initial_k[unused]))
        self.assertTrue(torch.equal(out_v[unused], initial_v[unused]))

    def test_stress_exact_page_fill(self):
        ps, sk = 16, 3
        table = torch.arange(1, 13, dtype=torch.int32).view(3, 4)
        last_pages = [1, 6, 11]
        adjacent = [2, 7, 12]
        kc, vc = self._guarded_caches(13, ps)
        for page in adjacent:
            kc[page, 0] = 1024 + page
            vc[page, 0] = -1024 - page
        initial_k, initial_v = kc.cpu(), vc.cpu()
        starts = [n * ps - sk for n in (1, 2, 3)]
        out_k, out_v, after = self._append_with_table(kc, vc, table.to("xpu"), starts, sk)
        self.assertEqual(after.tolist(), [16, 32, 48])
        for out, initial in ((out_k, initial_k), (out_v, initial_v)):
            self.assertTrue((out[last_pages, -1] != initial[last_pages, -1]).all().item())
            self.assertTrue(torch.equal(out[adjacent, 0], initial[adjacent, 0]))

    def test_stress_remap_one_page(self):
        kc, vc = self._guarded_caches(5, ps=8)
        bt = torch.tensor([[3, 1, 4]], dtype=torch.int32, device="xpu")
        first_k, first_v, _ = self._append_with_table(kc, vc, bt, [9], sk=3)
        # Change only logical page 1 in place. Different inputs expose a
        # stale translation even if the original destination was populated.
        bt[0, 1] = 2
        out_k, out_v, _ = self._append_with_table(kc, vc, bt, [9], sk=3, scale=4)
        self.assertTrue(torch.equal(out_k[1], first_k[1]))
        self.assertTrue(torch.equal(out_v[1], first_v[1]))
        changed = out_k.view(torch.int16) != first_k.view(torch.int16)
        new_slots = out_k[2, 1:4]
        self.assertEqual(changed.sum().item(), new_slots.numel())
        self.assertTrue(changed[2, 1:4].all().item())
        # Both sets of rotated values are bounded by 8. Every other
        # element must still contain the original 512 sentinel.
        self.assertEqual((out_k.abs() < 8).sum().item(), 2 * new_slots.numel())
        self.assertEqual((out_k == 512).sum().item(), out_k.numel() - 2 * new_slots.numel())


if __name__ == "__main__":
    unittest.main()
