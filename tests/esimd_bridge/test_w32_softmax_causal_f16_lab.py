r"""A770 lab for FP16 causal softmax. Each 16-thread group owns a row.

Pass contiguous, disjoint XPU half matrices, their positive column count
(any width), and a signed int32 offset. Row r sees columns through r + offset
inclusive. Zero gives a lower triangle, cols - rows gives bottom-right
alignment. A negative limit yields an entirely zero row. Only visible values
must be finite. The kernel uses FP32 max, shifted exp and sum.

From the worktree root with xpu-daily Python, the deployed bin first on PATH,
CUDA_A770_DISABLE=1 and PYTHONPATH pointing to this checkout's python directory,
call ensure_compiled() once outside the GPU lock (vcvars64 shell). Then run
under gpu_lock.py with -B -X utf8 -m unittest discover -s tests/esimd_bridge
-p "test_w32_softmax_causal_f16_lab.py" -v. Append -k test_stress_ for the
50 shapes sampled with seed 770 and fixed-buffer reuse. Use -k test_boundary_
for split queries, the first hidden key, full rows beyond 65536 columns,
50 more shapes near multiples of 256 (seed 16384), and alternating guarded
views on one handle. Without a filter both groups run with the core tests.

The benchmark uses a precomputed mask, warmups and a single final XPU
synchronization per timed batch.
One A770 run at [128, 1000], offset 872, averaged 57.04 us per native launch
and 279.98 us per torch masked_fill + softmax over 128 iterations each.
These are wall times including submission and the final wait. The native
path reuses a bound output and the torch expression allocates its results.
"""

import ctypes as C
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "w32_softmax_causal_f16"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab\w32_softmax_causal_f16")
SPEC_SIG = "ppii"
SPEC_BX = 16


def grid_x(rows):
    return rows


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Use only the build script's tool paths and translator options."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    binary = LAB / (STEM + ".zebin")
    if binary.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return binary

    tools = _load_module("_w32_causal_tools", ROOT / "scripts" / "build_esimd_kernels.py")
    LAB.mkdir(parents=True, exist_ok=True)
    # Isolate partial outputs, especially post-link tables, from previous runs.
    work = Path(tempfile.mkdtemp(dir=LAB, prefix="build_"))

    def run(*args):
        subprocess.run(args, cwd=work, check=True, timeout=300)

    bc0, bc1, bc2 = (work / f"step{i}.bc" for i in range(3))
    run(tools.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tools.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tools.CLIB_DIR.glob("libsycl-*.bc"))
    run(tools.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = work / "postlink.table"
    run(tools.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", work, "-o", table.name, bc2)
    modules = [line.split("|")[0] for line in table.read_text("utf-8").splitlines()
               if line.strip() and not line.startswith("[")]
    if len(modules) != 1:
        raise RuntimeError(f"Expected one ESIMD module, got {modules}")
    spv = work / "mod0.spv"
    run(tools.LLVM_SPIRV, work / modules[0], "-o", spv, *tools.SPIRV_FLAGS)
    base = work / (STEM + "_native")
    run(tools.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", base, "-output_no_suffix")
    native = base.with_suffix(".bin")
    if native.read_bytes()[:4] != bytes([0x7f, 0x45, 0x4c, 0x46]):
        raise RuntimeError("ocloc produced no DG2 ELF")
    stamp.unlink(missing_ok=True)
    native.replace(binary)
    stamp.write_text(digest + "\n", encoding="ascii")
    return binary


class _NativeStats(C.Structure):
    _fields_ = [(field, C.c_uint64) for field in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed",
    )]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


def _reference(scores, offset):
    import torch
    import torch.nn.functional as F

    rows, cols = scores.shape
    columns = torch.arange(cols)
    visible = torch.stack([columns <= r + offset for r in range(rows)])
    logits = scores.float().masked_fill(~visible, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    probs[~visible.any(dim=1)] = 0
    return probs.half(), visible


class TestCausalSoftmaxF16(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        import torch

        cls.torch = torch
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        es = _load_module("_w32_causal_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        # _native_lib sets the pointer-sized ctypes prototypes for the kernel API.
        lib = cls.lib = es._native_lib()
        check = unittest.TestCase()
        check.assertIsNotNone(lib, es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_NativeStats)]
        lib.a770_lb_get_stats.restype = None
        rt = es._rt()
        check.assertIsNotNone(rt)
        sample = torch.empty(1, device="xpu", dtype=torch.float16)
        qptr, ze_ctx, nat, is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        check.assertEqual(qptr, torch.xpu.current_stream().sycl_queue)
        check.assertTrue(ze_dev)
        check.assertTrue(nat)
        check.assertIn(is_imm, (0, 1))

        sizes = [{"p": 8, "i": 4, "f": 4}[kind] for kind in SPEC_SIG]
        sizes_arr = (C.c_uint32 * len(sizes))(*sizes)
        st = C.c_int32()
        handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes_arr, len(sizes), SPEC_BX, C.byref(st),
        )
        if handle:
            cls.addClassCleanup(lib.a770_lb_destroy_kernel, handle)
        check.assertEqual(st.value, 0, lib.a770_lb_get_last_error())
        check.assertIsNotNone(handle)
        cls.handle = handle
        local, private, spill_mem = C.c_uint32(), C.c_uint32(), C.c_uint32()
        num_args = lib.a770_lb_kernel_properties(
            handle, C.byref(local), C.byref(private), C.byref(spill_mem)
        )
        check.assertEqual(num_args, len(SPEC_SIG), "numKernelArgs")
        check.assertEqual(spill_mem.value, 0, "spillMemSize")
        print(f"DG2 kernel args={num_args} SLM={local.value} private={private.value} "
              f"spill={spill_mem.value} bx={SPEC_BX}", flush=True)

        base = lib.a770_lb_arg_storage(handle)
        check.assertIsNotNone(base)
        cls.slots = []
        for i, kind in enumerate(SPEC_SIG):
            off = C.c_uint32()
            check.assertEqual(lib.a770_lb_arg_offset(handle, i, C.byref(off)), 0)
            ctype = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}[kind]
            cls.slots.append(ctype.from_address(base + off.value))

    def _stats(self):
        stats = _NativeStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _batch(self, x, out, offset, count=1):
        """Bind once. Retain tensors and check every native return code after timing."""
        torch = self.torch
        rows, cols = x.shape
        self.assertEqual(out.shape, x.shape)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(x.dtype, out.dtype)
        self.assertEqual(x.device.type, "xpu")
        self.assertEqual(out.device, x.device)
        self.assertTrue(x.is_contiguous() and out.is_contiguous())
        self.assertNotEqual(x.data_ptr(), out.data_ptr())
        vals = (x.data_ptr(), out.data_ptr(), cols, offset)
        for slot, value in zip(self.slots, vals, strict=True):
            slot.value = value
        launch = self.lib.a770_lb_launch
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        gx = grid_x(rows)
        torch.xpu.synchronize()
        before = self._stats()
        start = time.perf_counter_ns()
        codes = [launch(qptr, self.handle, gx) for _ in range(count)]
        torch.xpu.synchronize()
        us = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(codes, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return us

    def _check_result(self, actual, expected, visible):
        torch = self.torch
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, torch.float16)
        self.assertTrue(torch.isfinite(actual).all().item())
        self.assertGreaterEqual(actual.min().item(), 0.0)
        self.assertLessEqual(actual.max().item(), 1.0)
        self.assertEqual(torch.count_nonzero(actual[~visible]).item(), 0)
        nonempty = visible.any(dim=1)
        self.assertEqual(torch.count_nonzero(actual[~nonempty]).item(), 0)
        sums = actual.float().sum(dim=1)
        torch.testing.assert_close(sums, nonempty.float(), atol=5e-3, rtol=0)
        torch.testing.assert_close(actual, expected, atol=3e-3, rtol=0)

    def _scores(self, rows, cols):
        torch = self.torch
        rng = torch.Generator().manual_seed(1009 * rows + cols)
        return (torch.randn(rows, cols, generator=rng) * 2.5).half()

    def _case(self, scores, offset, guard=35):
        torch = self.torch
        expected, visible = _reference(scores, offset)
        # Odd storage offsets exercise naturally aligned half pointers. A
        # negative sentinel in the output also detects missing zero stores.
        n = scores.numel()
        initial = torch.full((n + 2 * guard,), 1234.0, dtype=torch.float16)
        initial[guard:guard + n].copy_(scores.flatten())
        src = initial.to("xpu")
        dst = torch.full_like(src, -1234.0)
        x = src[guard:guard + n].view_as(scores)
        out = dst[guard:guard + n].view_as(scores)
        self.assertEqual(out.storage_offset(), guard)
        self._batch(x, out, offset)
        result = dst.cpu()
        self.assertTrue((result[:guard] == -1234.0).all().item())
        self.assertTrue((result[-guard:] == -1234.0).all().item())
        torch.testing.assert_close(src.cpu(), initial, atol=0, rtol=0, equal_nan=True)
        actual = result[guard:guard + n].view_as(scores)
        self._check_result(actual, expected, visible)
        return actual

    def test_lower_triangle_37(self):
        y = self._case(self._scores(37, 37), 0)
        self.assertEqual(y[0, 0].item(), 1.0)
        self.assertEqual(y.triu(1).count_nonzero().item(), 0)

    def test_decode_bottom_right_128(self):
        rows, cols = 7, 128
        y = self._case(self.torch.zeros(rows, cols).half(), cols - rows)
        self.assertEqual(y[0].count_nonzero().item(), cols - rows + 1)
        self.assertEqual(y[-1].count_nonzero().item(), cols)
        self.assertEqual(y[-1, -1].item(), 1 / cols)

    def test_single_query_decode(self):
        # With one query the final key must participate in the distribution.
        x = self.torch.zeros((1, 1000), dtype=self.torch.float16)
        x[0, -1] = 10
        y = self._case(x, 999)
        self.assertGreater(y[0, -1].item(), 0.95)
        self.assertEqual(y.argmax().item(), 999)

    def test_negative_offset(self):
        y = self._case(self._scores(13, 37), -5)
        self.assertEqual(y[:5].count_nonzero().item(), 0)
        self.assertEqual(y[5, 0].item(), 1.0)
        self.assertEqual(y[6, 2:].count_nonzero().item(), 0)

    def test_longer_query_than_keys(self):
        y = self._case(self._scores(23, 7), 7 - 23)
        self.assertEqual(y[:16].count_nonzero().item(), 0)
        self.assertEqual(y[16].count_nonzero().item(), 1)

    def test_single_column(self):
        y = self._case(self._scores(5, 1), -2)
        self.assertEqual(y.flatten().tolist(), [0, 0, 1, 1, 1])

    def test_int32_offsets(self):
        x = self._scores(5, 19)
        empty = self._case(x, -(1 << 31))
        self.assertEqual(empty.count_nonzero().item(), 0)
        full = self._case(x, (1 << 31) - 1)
        self.assertTrue((full.sum(1) > 0).all().item())

    def test_tile_boundaries(self):
        for cols in (2, 7, 8, 15, 16, 17, 31, 32, 33, 255, 256, 257):
            with self.subTest(cols=cols):
                self._case(self._scores(5, cols), cols - 3)

    def test_red_zones_1000(self):
        self._case(self._scores(17, 1000), 983, guard=65539)

    def test_wide_odd_rows(self):
        self._case(self._scores(9, 4099), 4095, guard=8193)

    def test_finite_extremes(self):
        x = self.torch.full((5, 35), -65504.0, dtype=self.torch.float16)
        x[1:, 0] = 65504.0
        x[2:, 15] = 65504.0
        x[3:, 16] = 65504.0
        y = self._case(x, 30)
        self.assertEqual(y[0].count_nonzero().item(), 31)
        self.assertEqual(y[1, 0].item(), 1.0)
        self.assertEqual(y[2, 15].item(), 0.5)
        self.assertEqual(y[3].count_nonzero().item(), 3)

    def test_hidden_nonfinite_scores(self):
        x = self._scores(25, 39)
        for r, row in enumerate(x):
            row[max(0, r - 2):] = (float("nan"), float("inf"), -float("inf"))[r % 3]
        y = self._case(x, -3)
        self.assertEqual(y[:3].count_nonzero().item(), 0)
        self.assertEqual(y[3, 0].item(), 1.0)

    def test_pipeline(self):
        torch = self.torch
        rows, cols, count = 128, 1000, 128
        offset = cols - rows
        scores = self._scores(rows, cols)
        expected, visible = _reference(scores, offset)
        x = scores.to("xpu")
        out = torch.empty_like(x)
        hidden = (~visible).to("xpu")

        def baseline():
            # All rows here are nonempty. Both GPU operations use FP16.
            return torch.softmax(x.masked_fill(hidden, float("-inf")), dim=-1)

        self._batch(x, out, offset, 8)
        self._check_result(out.cpu(), expected, visible)
        for _ in range(8):
            ref = baseline()
        torch.xpu.synchronize()
        self._check_result(ref.cpu(), expected, visible)

        native_us = self._batch(x, out, offset, count)
        start = time.perf_counter_ns()
        for _ in range(count):
            ref = baseline()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * count)
        self._check_result(out.cpu(), expected, visible)
        self._check_result(ref.cpu(), expected, visible)
        self.assertTrue(math.isfinite(native_us))
        self.assertGreater(native_us, 0)
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(torch_us, 0)
        print(f"A770 FP16 {rows}x{cols} offset={offset} n={count} "
              f"ESIMD={native_us:.2f} us torch masked_fill+softmax={torch_us:.2f} us",
              flush=True)

    def test_stress_signed_offset_boundaries(self):
        torch = self.torch
        rows, cols = 41, 33
        scores = torch.zeros((rows, cols), dtype=torch.float16)
        # Uniform logits make every visible probability strictly positive.
        for offset in (-(1 << 31), -rows, 1 - rows, -5, 0, 1, 15, 31, 32):
            with self.subTest(offset=offset):
                y = self._case(scores, offset)
                widths = (torch.arange(rows) + offset + 1).clamp(0, cols)
                self.assertTrue(torch.equal(y.count_nonzero(dim=1), widths))
                if offset <= -rows:
                    self.assertEqual(y.count_nonzero().item(), 0)
                elif offset <= 0:
                    self.assertEqual(y[-offset, 0].item(), 1.0)

    def test_stress_past_last_key_matches_softmax(self):
        torch = self.torch
        rows, cols = 17, 263
        scores = self._scores(rows, cols)
        plain = torch.softmax(scores.float(), dim=-1).half()
        for offset in (cols, cols + 4096, (1 << 31) - 1):
            with self.subTest(offset=offset):
                y = self._case(scores, offset)
                torch.testing.assert_close(y, plain, atol=3e-3, rtol=0)
        # In a mixed batch, row 4 ends exactly on the last key.
        mixed = self._case(scores, cols - 5)
        self.assertEqual(mixed[3, -1].item(), 0.0)
        torch.testing.assert_close(mixed[4:], plain[4:], atol=3e-3, rtol=0)

    def test_stress_random_50_shapes(self):
        rng = random.Random(770)
        widths = rng.sample(range(1, 257), 10) + rng.sample(range(257, 4098), 40)
        before = self._stats()
        for cols in widths:
            rows = rng.randint(1, 97)
            offset = rng.choice((0, cols - rows, -rng.randrange(rows), rng.randrange(cols)))
            with self.subTest(rows=rows, cols=cols, offset=offset):
                self._case(self._scores(rows, cols), offset)
        self.assertEqual(self._stats().launches - before.launches, 50)

    def test_stress_future_scores_do_not_change_prefix(self):
        torch = self.torch
        rows, cols, offset = 35, 289, 239
        scores = self._scores(rows, cols)
        future = torch.arange(cols) > torch.arange(rows)[:, None] + offset
        baseline = self._case(scores, offset)
        for value in (1000.0, 65504.0):
            with self.subTest(future_score=value):
                y = self._case(scores.masked_fill(future, value), offset)
                self.assertTrue(torch.equal(y[~future], baseline[~future]))
                self.assertEqual(y[future].count_nonzero().item(), 0)

    def test_stress_guarded_handle_reuse(self):
        torch = self.torch
        rows, cols = 19, 1031
        scores = self._scores(rows, cols)
        x = scores.to("xpu")
        left, right = 65539, 521
        left_guard, right_guard = -1234.0, 1234.0
        storage = torch.full((left + scores.numel() + right,), left_guard,
                             dtype=torch.float16, device=x.device)
        storage[-right:].fill_(right_guard)
        out = storage[left:-right].view_as(x)
        handle = self.handle
        before = self._stats()
        # Leave the previous probabilities in place, especially when going
        # from full visibility to all zeros, so a missed store is observable.
        offsets = (cols, -rows, cols - rows, -1, 256, -7, 0, 1 - rows) * 3
        for step, offset in enumerate(offsets):
            with self.subTest(step=step, offset=offset):
                expected, visible = _reference(scores, offset)
                self._batch(x, out, offset)
                result = storage.cpu()
                self.assertEqual(self.handle, handle)
                self.assertTrue((result[:left] == left_guard).all().item())
                self.assertTrue((result[-right:] == right_guard).all().item())
                self._check_result(result[left:-right].view_as(scores), expected, visible)
        after = self._stats()
        self.assertEqual(after.launches - before.launches, len(offsets))
        self.assertEqual(after.kernels_created, before.kernels_created)
        self.assertEqual(after.kernels_destroyed, before.kernels_destroyed)
        self.assertTrue(torch.equal(x.cpu(), scores))

    def test_boundary_query_subblocks(self):
        torch = self.torch
        rows, cols = 282, 265
        scores = self._scores(rows, cols)
        offset = cols - rows
        whole = self._case(scores, offset)
        # Rebase the mask at each cut, including the first nonempty row.
        cuts = (0, 13, 17, 33, 272, rows)
        blocks = [self._case(scores[start:end], offset + start)
                  for start, end in zip(cuts, cuts[1:])]
        self.assertTrue(torch.equal(torch.cat(blocks), whole))
        self.assertEqual(whole[:17].count_nonzero().item(), 0)
        self.assertEqual(whole[17, 0].item(), 1.0)
        empty = self._case(scores, -(1 << 31))
        self.assertEqual(empty.count_nonzero().item(), 0)

    def test_boundary_full_rows_beyond_65536(self):
        torch = self.torch
        rows, cols = 7, 65537
        # Give the last scalar and the final vector distinct, significant mass.
        scores = torch.full((rows, cols), -32.0, dtype=torch.float16)
        scores[:, 0] = 0
        scores[:, -2] = -1
        scores[:, -1] = torch.arange(-3, 4)
        plain = torch.softmax(scores.float(), dim=-1).half()
        for offset in (cols + 1, (1 << 31) - 3):
            with self.subTest(offset=offset):
                y = self._case(scores, offset)
                torch.testing.assert_close(y, plain, atol=3e-3, rtol=0)
                self.assertTrue((y[:, -2:] > 0).all().item())
                self.assertEqual(y[-1].argmax().item(), cols - 1)

    def test_boundary_50_wide_shapes(self):
        torch = self.torch
        rng = random.Random(16384)
        before = self._stats()
        for tiles in rng.sample(range(17, 257), 50):
            rows = rng.randint(1, 9)
            cols = tiles * 256 + rng.choice((-1, 0, 1))
            with self.subTest(rows=rows, cols=cols):
                x = self._scores(rows, cols)
                y = self._case(x, cols - rows)
                # The last row sees every key. Check small probabilities
                # collectively since many fall below the absolute tolerance.
                ref = torch.softmax(x[-1].float(), dim=0)
                relative_l2 = (y[-1].float() - ref).norm() / ref.norm()
                self.assertLess(relative_l2.item(), 2e-3)
        self.assertEqual(self._stats().launches - before.launches, 50)

    def test_boundary_first_hidden_key(self):
        torch = self.torch
        rows, cols = 259, 260
        scores = self._scores(rows, cols)
        baseline = self._case(scores, 0)
        r = torch.arange(rows)
        scores[r, r + 1] = 1000.0
        hidden = self._case(scores, 0)
        self.assertTrue(torch.equal(hidden, baseline))
        # Moving the diagonal by one must expose exactly the injected peak.
        exposed = self._case(scores, 1)
        self.assertTrue((exposed[r, r + 1] == 1).all().item())
        self.assertEqual(exposed.count_nonzero().item(), rows)

    def test_boundary_alternating_guarded_views(self):
        torch = self.torch
        inputs = (self._scores(9, 257), self._scores(23, 37))
        sources = [scores.to("xpu") for scores in inputs]
        starts = (65539, 65539 + inputs[0].numel() + 128)
        capacity = starts[1] + inputs[1].numel() + 513
        storage = torch.full((capacity,), -1234.0, dtype=torch.float16, device="xpu")
        previous = storage.cpu()
        handle = self.handle
        before = self._stats()
        offsets = (257, -23, 0, -5, -9, 37, 8, 0)
        for step, offset in enumerate(offsets):
            i = step % 2
            x = sources[i]
            start = starts[i]
            end = start + x.numel()
            with self.subTest(step=step, shape=tuple(x.shape), offset=offset):
                expected, visible = _reference(inputs[i], offset)
                self._batch(x, storage[start:end].view_as(x), offset)
                current = storage.cpu()
                # This checks both red zones and the other view's previous result.
                self.assertTrue(torch.equal(current[:start], previous[:start]))
                self.assertTrue(torch.equal(current[end:], previous[end:]))
                self._check_result(current[start:end].view_as(expected), expected, visible)
                self.assertEqual(self.handle, handle)
                previous = current
        after = self._stats()
        self.assertEqual(after.launches - before.launches, len(offsets))
        self.assertEqual(after.kernels_created, before.kernels_created)
        self.assertEqual(after.kernels_destroyed, before.kernels_destroyed)


if __name__ == "__main__":
    unittest.main()
