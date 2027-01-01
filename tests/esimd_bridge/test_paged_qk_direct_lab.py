r"""A770 paged QK^T lab with a direct NHD cache read and FP32 scores.

Use xpu-daily under gpu_lock.py from the checkout root with
    -B -X utf8 -m unittest discover -s tests\esimd_bridge
    -p test_paged_qk_direct_lab.py -v
Append -k test_stress_ to run the six boundary and stress tests alone.
The standalone DG2 build is cached by source SHA-256 outside the checkout.
CPU checks gather through the page table, then use FP32 matmul per head.
The benchmark also checks an XPU gather and grouped matmul on the same data.

A770 sample with B=8, Hq=32, Hkv=8, D=128, 16-slot pages, length 1024.
Mean wall time including submission, 10 warmups, 50 calls, one final sync
    ESIMD direct with preallocated scores                           253.49 us
    PyTorch fancy gather, FP32 K conversion and layout, grouped
    matmul and scaling including allocations                        696.54 us
The baseline took 2.748x the direct time. Its FP32 Q and long page IDs
were prepared before timing. This measures scoring only.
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
STEM = "paged_qk_direct_lab"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "p" * 6 + "i" * 5 + "f"
SPEC_BX = 64
SENTINEL = -12345.0
GUARD = 256
ATOL = 1e-5
RTOL = 1e-5

os.environ.setdefault(
    "CUDA_A770_LAYERB_L0_DLL",
    r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll",
)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Build the single device module without importing torch or deploying it."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    binary = LAB / (STEM + ".zebin")
    if binary.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return binary

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load("_paged_qk_tools", ROOT / "scripts" / "build_esimd_kernels.py")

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
    with native.open("rb") as stream:
        if stream.read(4) != b"\x7fELF":
            raise RuntimeError("ocloc did not produce native ELF")
    native.replace(binary)
    stamp.write_text(digest + "\n", encoding="ascii")
    return binary


def _reference(inputs, slots, scale):
    q, cache, indptr, indices, last = inputs
    batch, hq, dim = q.shape
    _, ps, hkv, _ = cache.shape
    scores = torch.full((batch, hq, slots), SENTINEL, dtype=torch.float32)
    lengths = []
    for b in range(batch):
        npg = int((indptr[b + 1] - indptr[b]).item())
        kvl = (npg - 1) * ps + int(last[b].item()) if npg > 0 else 0
        n = min(kvl, slots)
        lengths.append(n)
        if n:
            pages = indices[indptr[b].item():indptr[b + 1].item()].long()
            # A clipped row may reference billions of slots via shared pages.
            needed = (n + ps - 1) // ps
            logical = cache[pages[:needed]].reshape(-1, hkv, dim)[:n].float()
            for h in range(hq):
                keys = logical[:, h // (hq // hkv)]
                scores[b, h, :n] = torch.matmul(keys, q[b, h].float()) * scale
    return scores, lengths


def _timed(operation):
    count = 50
    for _ in range(10):
        operation()
    torch.xpu.synchronize()
    start = time.perf_counter_ns()
    for _ in range(count):
        result = operation()
    torch.xpu.synchronize()
    return (time.perf_counter_ns() - start) / (1000 * count), result


class TestPagedQkDirectLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch

        es = _load("_paged_qk_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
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
        self.assertEqual(len(SPEC_SIG), 12)
        self.assertEqual(num_args, len(SPEC_SIG))
        self.assertEqual(spill.value, 0)
        self.assertGreaterEqual(local.value, 512)

    def _inputs(self, offsets, heads, dim, ps, last=None, *, pool_size=None, seed=1729):
        indptr = torch.tensor(offsets, dtype=torch.int32)
        batch = indptr.numel() - 1
        hq, hkv = heads
        rng = torch.Generator().manual_seed(seed)
        pages = indptr[-1].item()
        if pool_size is None:
            pool_size = pages
        self.assertGreaterEqual(pool_size, pages)
        indices = torch.randperm(pool_size, generator=rng, dtype=torch.int32)[:pages]
        self.assertFalse(torch.equal(indices, torch.arange(pages, dtype=torch.int32)))
        if last is None:
            last = torch.randint(1, ps + 1, (batch,), generator=rng, dtype=torch.int32)
            self.assertTrue((last < ps).any().item())
        else:
            last = torch.tensor(last, dtype=torch.int32)
        q = torch.randn(batch, hq, dim, generator=rng).half()
        cache = torch.randn(pool_size, ps, hkv, dim, generator=rng).half()
        return q, cache, indptr, indices, last

    def _check(self, inputs, slots, scale=None, benchmark=False, *, guard=GUARD, keepalive=None):
        q, cache, indptr, indices, last = device = tuple(t.to("xpu") for t in inputs)
        batch, hq, dim = q.shape
        _, ps, hkv, cache_dim = cache.shape
        self.assertEqual(dim, cache_dim)
        self.assertTrue(1 <= dim <= 128)
        self.assertEqual(hq % hkv, 0)
        self.assertTrue(all(t.is_contiguous() for t in device))
        if scale is None:
            scale = 1 / math.sqrt(dim)
        scale = C.c_float(scale).value
        gx = batch * hq
        storage = torch.full((gx * slots + 2 * guard,), SENTINEL, dtype=torch.float32, device="xpu")
        out = storage[guard:-guard].view(batch, hq, slots)
        if keepalive is not None:
            keepalive.append((*device, out))
        values = (q.data_ptr(), cache.data_ptr(), out.data_ptr(), indptr.data_ptr(),
                  indices.data_ptr(), last.data_ptr(), ps, slots, hq, hkv, dim, scale)
        for slot, value in zip(self.args, values, strict=True):
            slot.value = value
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        launch = self.lib.a770_lb_launch

        def direct():
            if launch(qptr, self.kernel, gx) != 0:
                raise RuntimeError(self.lib.a770_lb_get_last_error())

        if benchmark:
            self._benchmark(direct, device, out, scale)
        else:
            direct()
        # The copy follows the native submission on the current stream.
        host = storage.cpu()
        guards = torch.full((guard,), SENTINEL, dtype=torch.float32)
        self.assertTrue(torch.equal(host[:guard], guards))
        self.assertTrue(torch.equal(host[-guard:], guards))
        got = host[guard:-guard].view_as(out)
        expected, lengths = _reference(inputs, slots, scale)
        for b, n in enumerate(lengths):
            torch.testing.assert_close(got[b, :, :n], expected[b, :, :n], atol=ATOL, rtol=RTOL)
            self.assertTrue(torch.equal(got[b, :, n:], expected[b, :, n:]), f"padding in batch {b}")
        return got

    def _benchmark(self, direct, device, out, scale):
        q, cache, _, indices, _ = device
        batch, hq, length = out.shape
        _, _, hkv, dim = cache.shape
        pages = indices.view(batch, -1).long()
        queries = q.float().view(batch, hkv, hq // hkv, dim)

        def gather_matmul():
            # Gather once per KV head. Grouping shares K across its query heads.
            keys = cache[pages].view(batch, length, hkv, dim)
            keys = keys.transpose(1, 2).to(dtype=torch.float32, memory_format=torch.contiguous_format)
            return torch.matmul(queries, keys.transpose(-1, -2)).view_as(out).mul_(scale)

        direct_us, _ = _timed(direct)
        baseline_us, baseline = _timed(gather_matmul)
        torch.testing.assert_close(out.cpu(), baseline.cpu(), atol=ATOL, rtol=RTOL)
        print(f"\n{torch.xpu.get_device_name()} B=8 Hq=32 Hkv=8 D=128 ps=16 L=1024"
              "\n10 warmups, 50 queued calls, one final sync, mean wall time (us/call)"
              f"\n  ESIMD direct, preallocated output                 {direct_us:9.2f}"
              "\n  torch fancy gather + FP32 K layout conversion,"
              f"\n  grouped matmul + scale (includes allocations)     {baseline_us:9.2f}"
              f"\n  torch / direct                                    {baseline_us / direct_us:9.3f}x"
              "\n  FP32 Q and long page IDs prepared outside timing.", flush=True)

    def test_shuffled_pages_manual_dot(self):
        inputs = self._inputs([0, 4, 6, 12, 15], (32, 8), 128, 16)
        got = self._check(inputs, 128)
        q, cache, indptr, indices, last = inputs
        b, h = 2, 19
        s = 5 * 16 + last[b].item() - 1
        page = indices[indptr[b].item() + s // 16].item()
        manual = math.fsum(q[b, h, d].item() * cache[page, s % 16, 4, d].item()
                           for d in range(128)) / math.sqrt(128)
        self.assertAlmostEqual(got[b, h, s].item(), manual, delta=ATOL)

    def test_mha_d64_page8(self):
        self._check(self._inputs([0, 1, 12, 15, 23], (16, 16), 64, 8), 96)

    def test_gqa_page7_variable_lengths(self):
        offsets = [0, 9, 10, 13, 26, 31, 33, 43, 49]
        self._check(self._inputs(offsets, (8, 2), 128, 7), 101)

    def test_empty_middle_batch(self):
        inputs = self._inputs([0, 3, 3, 7], (32, 8), 64, 16, [6, 0, 12])
        got = self._check(inputs, 96)
        self.assertTrue(torch.equal(got[1], torch.full_like(got[1], SENTINEL)))

    def test_wide_padding(self):
        inputs = self._inputs([0, 7], (8, 2), 64, 16, [4])
        got = self._check(inputs, 512)
        padding = got[:, :, 100:]
        self.assertTrue(torch.equal(padding, torch.full_like(padding, SENTINEL)))

    def test_one_and_full_last_page(self):
        inputs = self._inputs([0, 5, 9, 10, 18], (16, 16), 128, 16, [1, 16, 1, 16])
        self._check(inputs, 128)

    def test_scale_linearity(self):
        inputs = self._inputs([0, 11], (8, 2), 128, 8, [5])
        small = self._check(inputs, 128, scale=0.088)
        large = self._check(inputs, 128, scale=0.125)
        self.assertTrue(torch.allclose(large[..., :85], small[..., :85] * (0.125 / 0.088),
                                       atol=ATOL, rtol=RTOL))

    def test_nondefault_stream(self):
        original = torch.xpu.current_stream()
        stream = torch.xpu.Stream()
        self.assertNotEqual(stream.sycl_queue, original.sycl_queue)
        with torch.xpu.stream(stream):
            self.assertEqual(torch.xpu.current_stream(), stream)
            self._check(self._inputs([0, 12, 18, 23, 31], (32, 8), 64, 7), 96)

    def test_head_dim_tail_and_single_slot_pages(self):
        for dim in (1, 15, 67, 127):
            with self.subTest(dim=dim):
                self._check(self._inputs([0, 65], (8, 2), dim, 1, [1]), 66)

    def test_output_capacity_limit(self):
        self._check(self._inputs([0, 17], (8, 2), 64, 7, [7]), 73)

    def test_benchmark_gather_matmul(self):
        inputs = self._inputs(range(0, 513, 64), (32, 8), 128, 16, [16] * 8)
        self._check(inputs, 1024, benchmark=True)

    def test_stress_extreme_page_sizes(self):
        for ps, offsets, tails in (
            (1, [0, 1025, 1794, 2049], [1, 1, 1]),
            (32, [0, 33, 58, 66], [1, 31, 32]),
        ):
            with self.subTest(page_size=ps):
                inputs = self._inputs(offsets, (8, 2), 128, ps, tails)
                self._check(inputs, 1056)

    def test_stress_sparse_physical_pool(self):
        inputs = self._inputs([0, 101, 174, 181, 300], (16, 2), 64, 8,
                              [3, 8, 1, 7], pool_size=4096)
        _, cache, _, indices, _ = inputs
        self.assertEqual(cache.shape[0], 4096)
        self.assertEqual(indices.unique().numel(), 300)
        self.assertGreater(indices.max().item(), 3900)
        self._check(inputs, 960)

    def test_stress_head_mapping(self):
        for hq, hkv in ((1, 1), (4, 4), (16, 2), (32, 8)):
            with self.subTest(hq=hq, hkv=hkv):
                inputs = self._inputs([0, 5], (hq, hkv), 64, 16, [13])
                q, cache, _, indices, _ = inputs
                # Encode both head IDs in the first dot product. Other slots
                # retain random keys and are checked by the per-head reference.
                q_ids = torch.arange(1, hq + 1)
                kv_ids = torch.arange(1, hkv + 1)
                q[0, :, 0] = q_ids
                first = cache[indices[0].item(), 0]
                first.zero_()
                first[:, 0] = kv_ids
                got = self._check(inputs, 80)
                expected = q_ids * kv_ids.repeat_interleave(hq // hkv) / 8
                self.assertTrue(torch.equal(got[0, :, 0], expected))

    def test_stress_capacity_boundary(self):
        for length, tail in ((128, 16), (127, 15)):
            with self.subTest(length=length):
                inputs = self._inputs([0, 8], (8, 2), 128, 16, [tail])
                got = self._check(inputs, 128, guard=64)
                self.assertTrue((got[..., :length] != SENTINEL).all().item())
                if length == 127:
                    last = got[..., -1]
                    self.assertTrue(torch.equal(last, torch.full_like(last, SENTINEL)))

    def test_stress_argument_rebinding(self):
        # Keep every allocation live so the XPU allocator cannot recycle an
        # address and accidentally hide a stale pointer in the native handle.
        keepalive = []
        previous = None
        for step in range(20):
            with self.subTest(step=step):
                offsets = [0, 3, 12, 16] if step % 2 else [0, 8, 9, 16]
                inputs = self._inputs(offsets, (8, 2), 64, 16, [step % 16 + 1, 8, 15],
                                      seed=2000 + step)
                if previous is not None:
                    for i in (0, 2, 3):
                        self.assertFalse(torch.equal(inputs[i], previous[i]))
                self._check(inputs, 144, keepalive=keepalive)
                previous = inputs
        for tensors in zip(*keepalive, strict=True):
            self.assertEqual(len({t.data_ptr() for t in tensors}), 20)

    def test_stress_logical_length_overflow(self):
        # Repeated page IDs make the logical sequence huge with just two
        # physical pages. Only the first 65 scores fit in the output.
        ps = 1 << 16
        q = torch.ones((1, 1, 16), dtype=torch.float16)
        cache = torch.zeros((2, ps, 1, 16), dtype=torch.float16)
        cache[1].fill_(0.5)
        for length in ((1 << 31) - 1, 1 << 31, (1 << 31) + 1):
            with self.subTest(length=length):
                pages, tail = divmod(length - 1, ps)
                indptr = torch.tensor([0, pages + 1], dtype=torch.int32)
                indices = (torch.arange(pages + 1, dtype=torch.int32) + 1) % 2
                last = torch.tensor([tail + 1], dtype=torch.int32)
                got = self._check((q, cache, indptr, indices, last), 65)
                self.assertTrue(torch.equal(got, torch.full_like(got, 2.0)))


if __name__ == "__main__":
    unittest.main()
