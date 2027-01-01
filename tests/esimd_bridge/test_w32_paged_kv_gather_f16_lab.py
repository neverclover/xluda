"""Standalone DG2 FP16 paged KV gather lab.

Run ensure_compiled() with xpu-daily outside gpu_lock, then run unittest
discovery for test_w32_paged_kv_gather_f16_lab.py under gpu_lock. Only the
private lab directory receives build artifacts. Importing this module for
the build does not import torch or initialize an XPU context.

The flat arguments are two FP16 caches [pages, P, H, D], int32 physical
page IDs [B, M], int32 lengths [B], two FP16 outputs [B, M*P, H, D], then
int32 P, H, D, M. All tensors are contiguous. P is 8, 16 or 32, D is 64 or
128. At 0 <= t < lengths[b] <= M*P, copy cache[table[b, t // P], t % P]
to output[b, t]. The rest is filled with positive zero. One group of 32
covers eight tokens of a single head, so gx = B * (M * P // 8) * H.

One A770 run for [4, 128, 8, 128], P=16 and lengths [128, 123, 97, 65]
averaged 63.48 us per K/V pair for ESIMD and 258.51 us for torch FP16
index_select + masked_fill_ with precomputed row indices and padding mask.
Both timings used preallocated outputs, eight warmups, 128 submissions
and one final synchronization per timed batch. These are wall times
including dispatch. The test reports fresh timings on each run.

The same protocol on [128, 128, 4, 64] with P=16 and 12,309 valid tokens
measured 231.35 us for ESIMD and 1049.75 us for torch (53.20 and 11.73
million valid tokens/s). Padding contributes to elapsed time only. Pass
-k test_stress_ to unittest discovery to run just the five stress cases.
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
STEM = "w32_paged_kv_gather_f16"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "ppppppiiii"
SPEC_BX = 32
GX_DIV = 8


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    """Build one private native image on a source hash miss, without using a GPU."""
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    sidecar = LAB / "source.sha256"
    image = LAB / (STEM + ".zebin")
    if image.is_file() and sidecar.is_file() and sidecar.read_text("ascii").strip() == digest:
        return image

    LAB.mkdir(parents=True, exist_ok=True)
    tools = _load_module("_paged_kv_build", ROOT / "scripts" / "build_esimd_kernels.py")

    def run(*cmd):
        # Confine the compiler's own scratch files to the same private directory.
        subprocess.run([str(arg) for arg in cmd], cwd=LAB, check=True, timeout=300,
                       env=dict(os.environ, TEMP=str(LAB), TMP=str(LAB)))

    bc0, bc1, bc2 = (LAB / f"step{i}.bc" for i in range(3))
    run(tools.ICPX, "-fsycl", "-fsycl-targets=spir64_gen", "-fsycl-device-only",
        "-O3", "-std=c++17", "-c", SOURCE, "-o", bc0)
    run(tools.LLVM_LINK, bc0, "-o", bc1, "--suppress-warnings")
    libs = sorted(tools.CLIB_DIR.glob("libsycl-*.bc"))
    run(tools.LLVM_LINK, "-only-needed", bc1, *libs, "-o", bc2, "--suppress-warnings")
    table = LAB / "postlink.table"
    run(tools.SPL, "-O2", "-device-globals", "-properties", "-spec-const=emulation",
        "-split=source", "-emit-only-kernels-as-entry-points", "-emit-param-info",
        "-symbols", "-emit-exported-symbols", "-emit-imported-symbols",
        "-split-esimd", "-lower-esimd", "-out-dir", LAB, "-o", table.name, bc2)
    rows = [s.split("|") for s in table.read_text("utf-8").splitlines()
            if s and not s.startswith("[")]
    if len(rows) != 1 or len((LAB / rows[0][2]).read_text("utf-8").splitlines()) != 1:
        raise RuntimeError("Expected a single ESIMD module with one kernel symbol")

    spv = LAB / "mod0.spv"
    run(tools.LLVM_SPIRV, LAB / rows[0][0], "-o", spv, *tools.SPIRV_FLAGS)
    native = LAB / (STEM + "_native")
    run(tools.OCLOC, "compile", "-file", spv, "-device", "dg2", "-spirv_input",
        "-output", native, "-output_no_suffix")
    binary = native.with_suffix(".bin")
    if binary.read_bytes()[:4] != b"\x7fELF":
        raise RuntimeError("ocloc did not produce a DG2 native ELF image")
    binary.replace(image)
    sidecar.write_text(digest + "\n", encoding="ascii")
    return image


class _NativeStats(C.Structure):
    _fields_ = [(name, C.c_uint64) for name in (
        "launches_immediate", "launches_queue_ring", "errors_total",
        "kernels_created", "kernels_destroyed")]

    @property
    def launches(self):
        return self.launches_immediate + self.launches_queue_ring


def _reference(caches, table, lengths, page_size):
    """CPU token loop. Ignore unused cache pages, which may contain NaNs."""
    shape = (len(lengths), len(table[0]) * page_size, *caches[0].shape[2:])
    keys, values = (cache.float() for cache in caches)
    out_k, out_v = (torch.zeros(shape, dtype=torch.float32) for _ in caches)
    for b, length in enumerate(lengths):
        for t in range(length):
            block, slot = divmod(t, page_size)
            page = table[b][block]
            out_k[b, t] = keys[page, slot]
            out_v[b, t] = values[page, slot]
    return out_k.half(), out_v.half()


class PagedKVGatherLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global torch
        image = ensure_compiled()
        import torch

        es = _load_module("_paged_kv_l0", ROOT / "python" / "cuda_a770" / "shims" / "esimd_l0.py")
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll")
        sample = torch.empty(1, device="xpu", dtype=torch.float16)
        cls.lib = lib = es._native_lib()
        if lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        lib.a770_lb_get_stats.argtypes = [C.POINTER(_NativeStats)]
        lib.a770_lb_get_stats.restype = None
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Level Zero runtime unavailable")
        _qptr, ze_ctx, _nat, _is_imm = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        blob = image.read_bytes()
        sizes = (C.c_uint32 * len(SPEC_SIG))(*(8 if ch == "p" else 4 for ch in SPEC_SIG))
        st = C.c_int32()
        cls.handle = lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            sizes, len(sizes), SPEC_BX, C.byref(st))
        if not cls.handle or st.value:
            raise RuntimeError(f"create_kernel rc={st.value} {lib.a770_lb_get_last_error()!r}")
        cls.addClassCleanup(lib.a770_lb_destroy_kernel, cls.handle)

        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        cls.num_args = lib.a770_lb_kernel_properties(
            cls.handle, C.byref(local), C.byref(private), C.byref(spill))
        cls.spill_mem = spill.value
        if cls.num_args != len(SPEC_SIG) or cls.spill_mem != 0:
            raise AssertionError(f"args={cls.num_args}, spill={cls.spill_mem}")

        base = lib.a770_lb_arg_storage(cls.handle)
        if not base:
            raise RuntimeError("Missing native argument storage")
        cls.slots = []
        for i, ch in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            if lib.a770_lb_arg_offset(cls.handle, i, C.byref(offset)) != 0:
                raise RuntimeError(f"Missing argument {i}")
            kind = C.c_uint64 if ch == "p" else C.c_int32
            cls.slots.append(kind.from_address(base + offset.value))

    def _stats(self):
        stats = _NativeStats()
        self.lib.a770_lb_get_stats(C.byref(stats))
        return stats

    def _launch(self, gx, count=1):
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        self.assertIsNotNone(qptr.value)
        self.assertGreater(gx, 0)
        self.assertLess(gx, 1 << 32)
        launch = self.lib.a770_lb_launch
        before = self._stats()
        start = time.perf_counter_ns()
        results = [launch(qptr, self.handle, gx) for _ in range(count)]
        torch.xpu.synchronize()
        elapsed = (time.perf_counter_ns() - start) / (1000 * count)
        after = self._stats()
        self.assertEqual(results, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)
        return elapsed

    def _case(self, page_size, heads, width, lengths, table, *, guard=128, benchmark=False):
        batch, blocks = len(lengths), len(table[0])
        capacity = blocks * page_size
        shape = (batch, capacity, heads, width)
        pages = max(map(max, table)) + 3
        used = {row[j] for row, n in zip(table, lengths, strict=True)
                for j in range((n + page_size - 1) // page_size)}
        self.assertTrue(all(0 <= n <= capacity for n in lengths))
        self.assertTrue(all(0 <= page < pages for page in used))

        # Leave holes and two trailing pages poisoned, including in all-empty cases.
        poisons = (-30000, 30000)
        caches = [torch.full((pages, page_size, heads, width), marker, dtype=torch.float16)
                  for marker in poisons]
        rng = torch.Generator().manual_seed(103 + page_size + heads + width)
        for page in sorted(used):
            for cache in caches:
                cache[page].copy_(torch.randn(cache.shape[1:], generator=rng))
        if used:
            # Signed zeros and both ends of the finite half range survive pure copies.
            caches[0][min(used), 0, 0, :6] = torch.tensor(
                [-0.0, 0.0, 2.0**-24, -(2.0**-24), 65504, -65504])

        expected = _reference(caches, table, lengths, page_size)
        inputs = [*caches, torch.tensor(table, dtype=torch.int32),
                  torch.tensor(lengths, dtype=torch.int32)]
        device_inputs = [x.to("xpu") for x in inputs]
        size = math.prod(shape)
        markers = (101, -103)
        buffers = [torch.full((size + 2 * guard,), marker, device="xpu", dtype=torch.float16)
                   for marker in markers]
        outputs = [buf[guard:guard + size].view(shape) for buf in buffers]
        ptrs = [t.data_ptr() for t in (*device_inputs, *outputs)]
        scalars = (page_size, heads, width, blocks)
        for slot, value in zip(self.slots, (*ptrs, *scalars), strict=True):
            slot.value = value
        gx = batch * (capacity // GX_DIV) * heads
        self._launch(gx)

        actual = []
        for name, buf, output, ref, poison, marker in zip(
                "KV", buffers, outputs, expected, poisons, markers, strict=True):
            self.assertEqual(tuple(output.shape), shape)
            self.assertEqual(output.dtype, torch.float16)
            self.assertEqual(output.device.type, "xpu")
            self.assertEqual(output.device, device_inputs[0].device)
            self.assertTrue(output.is_contiguous())
            self.assertEqual(output.data_ptr() - buf.data_ptr(), guard * output.element_size())
            host = buf.cpu()
            self.assertTrue(torch.all(host[:guard] == marker).item(), f"{name} prefix guard")
            self.assertTrue(torch.all(host[-guard:] == marker).item(), f"{name} suffix guard")
            got = host[guard:guard + size].view(shape)
            self.assertFalse(torch.any(got == poison).item(), f"{name} unmapped page")
            self.assertTrue(torch.equal(got, ref), f"{name} FP16 gather mismatch")
            self.assertTrue(torch.equal(got.view(torch.int16), ref.view(torch.int16)),
                            f"{name} bit mismatch")
            for b, length in enumerate(lengths):
                padding = got[b, length:].view(torch.int16)
                self.assertEqual(torch.count_nonzero(padding).item(), 0, f"{name} padding {b}")
            actual.append(got)
        for device, original in zip(device_inputs, inputs, strict=True):
            self.assertTrue(torch.equal(device.cpu(), original), "modified input")
        if benchmark:
            self._benchmark(gx, device_inputs, outputs, expected)
        return actual, caches

    def _benchmark(self, gx, inputs, outputs, expected):
        # Give torch precomputed row indices and mask, and reuse both output buffers.
        k, v, table, lengths = inputs
        batch, capacity, heads, width = outputs[0].shape
        page_size = k.size(1)
        pos = torch.arange(capacity, device=k.device)
        pad = pos[None, :] >= lengths[:, None]
        rows = table.long().index_select(1, pos // page_size) * page_size + pos % page_size
        rows = rows.masked_fill_(pad, 0).flatten()
        mask = pad.reshape(-1, 1, 1)
        flat_k, flat_v = (x.flatten(0, 1) for x in (k, v))
        ref_k, ref_v = (torch.empty_like(x).flatten(0, 1) for x in outputs)

        def baseline():
            torch.index_select(flat_k, 0, rows, out=ref_k).masked_fill_(mask, 0)
            torch.index_select(flat_v, 0, rows, out=ref_v).masked_fill_(mask, 0)

        repeats = 128
        for _ in range(8):
            baseline()
        self._launch(gx, 8)
        for x in outputs:
            x.fill_(37)
        torch.xpu.synchronize()
        native_us = self._launch(gx, repeats)
        start = time.perf_counter_ns()
        for _ in range(repeats):
            baseline()
        torch.xpu.synchronize()
        torch_us = (time.perf_counter_ns() - start) / (1000 * repeats)
        for output, other, ref in zip(outputs, (ref_k, ref_v), expected, strict=True):
            self.assertTrue(torch.equal(output.cpu(), ref))
            self.assertTrue(torch.equal(other.view_as(output).cpu(), ref))
        self.assertTrue(math.isfinite(native_us))
        self.assertGreater(native_us, 0)
        self.assertTrue(math.isfinite(torch_us))
        self.assertGreater(torch_us, 0)
        valid_tokens = int(lengths.sum().item())
        print(f"\nA770 FP16 paged KV [{batch}, {capacity}, {heads}, {width}] P={page_size} "
              f"n={repeats}, ESIMD {native_us:.2f} us, "
              f"torch index_select + masked_fill_ {torch_us:.2f} us per K/V pair, "
              f"{valid_tokens} valid tokens, ESIMD {valid_tokens / native_us:.2f} "
              f"vs torch {valid_tokens / torch_us:.2f} M valid tokens/s",
              flush=True)

    def test_native_abi(self):
        self.assertIsNotNone(self.handle)
        self.assertEqual(self.num_args, len(SPEC_SIG))
        self.assertEqual(self.spill_mem, 0)
        self.assertEqual([C.sizeof(x) for x in self.slots], [8] * 6 + [4] * 4)
        self.assertGreater(self._stats().kernels_created, 0)

    def test_mixed_lengths(self):
        (k, v), (kc, vc) = self._case(16, 3, 64, [27, 5, 0, 64], [
            [7, 3, -1, -1], [4, -1, -1, -1], [-1] * 4, [9, 1, 8, 5]])
        self.assertTrue(torch.equal(k[0, 16], kc[3, 0]))
        self.assertTrue(torch.equal(v[0, 26], vc[3, 10]))
        self.assertEqual(k[2].count_nonzero().item(), 0)
        self.assertTrue(torch.equal(v[3, -1], vc[5, -1]))

    def test_page_edges_wide_heads(self):
        (k, v), (kc, vc) = self._case(8, 5, 128, [7, 8, 9], [[6, -1], [3, -1], [1, 5]])
        self.assertTrue(torch.equal(k[1, 7], kc[3, -1]))
        self.assertTrue(torch.equal(v[2, 8, -1, 64:], vc[5, 0, -1, 64:]))

    def test_shared_and_repeated_pages(self):
        (k, v), _ = self._case(32, 2, 128, [95, 33], [[2, 6, 2], [2, 3, -1]])
        self.assertTrue(torch.equal(k[0, :32], k[1, :32]))
        self.assertTrue(torch.equal(v[0, :31], v[0, 64:95]))
        self.assertFalse(torch.equal(k[0, 32], k[1, 32]))

    def test_no_valid_pages(self):
        (k, v), _ = self._case(32, 1, 64, [0, 0, 0], [[-1, -1]] * 3)
        self.assertEqual(k.view(torch.int16).count_nonzero().item(), 0)
        self.assertEqual(v.view(torch.int16).count_nonzero().item(), 0)

    def test_one_token_half_bits(self):
        (k, v), (_, vc) = self._case(8, 1, 64, [1], [[0]])
        self.assertEqual(k[0, 0, 0, :6].view(torch.int16).tolist(),
                         [-32768, 0, 1, -32767, 31743, -1025])
        self.assertTrue(torch.equal(v[0, 0], vc[0, 0]))

    def test_large_unaligned_output_offset(self):
        (k, v), (kc, _) = self._case(
            16, 7, 128, [47], [[13, 0, 11]], guard=(1 << 20) + 3)
        self.assertTrue(torch.equal(k[0, 46, -1], kc[11, 14, -1]))
        self.assertEqual(v[0, 47].count_nonzero().item(), 0)

    def test_reverse_non_power_of_two_table(self):
        (k, v), (kc, vc) = self._case(8, 3, 64, [40], [[9, 7, 5, 3, 1]])
        self.assertTrue(torch.equal(k[0, :8], kc[9]))
        self.assertTrue(torch.equal(v[0, -8:], vc[1]))

    def test_pipelined_gather(self):
        table = [[(13 * i + 7) % 37 for i in range(b * 8, (b + 1) * 8)] for b in range(4)]
        self._case(16, 8, 128, [128, 123, 97, 65], table, benchmark=True)

    def _rebound_series(self, tables, lengths, page_size, heads, width):
        """Submit independent contiguous slices on a single handle before one sync."""
        count, batch, blocks = len(tables), len(tables[0]), len(tables[0][0])
        capacity = page_size * blocks
        pages = 1 + max(max(row) for table in tables for row in table)
        used = torch.zeros((count, pages), dtype=torch.bool)
        for i, (table, lens) in enumerate(zip(tables, lengths, strict=True)):
            for row, n in zip(table, lens, strict=True):
                used[i, row[:(n + page_size - 1) // page_size]] = True
        self.assertTrue((~used).any(dim=1).all().item())
        rng = torch.Generator().manual_seed(758)
        caches = []
        for _ in range(2):
            cache = torch.randn((count, pages, page_size, heads, width), generator=rng).half()
            cache[~used] = math.nan
            caches.append(cache)

        inputs = [*caches, torch.tensor(tables, dtype=torch.int32),
                  torch.tensor(lengths, dtype=torch.int32)]
        device_inputs = [x.to("xpu") for x in inputs]
        shape = (count, batch, capacity, heads, width)
        outputs = [torch.full(shape, math.nan, device="xpu", dtype=torch.float16)
                   for _ in range(2)]
        # Keep all six stacks live. Even across launches no two pointers may alias.
        pointers = [tuple(x[i].data_ptr() for x in (*device_inputs, *outputs))
                    for i in range(count)]
        self.assertEqual(len({p for ptrs in pointers for p in ptrs}), 6 * count)
        scalars = (page_size, heads, width, blocks)
        gx = batch * (capacity // GX_DIV) * heads
        qptr = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        before = self._stats()
        results = []
        for ptrs in pointers:
            for slot, value in zip(self.slots, (*ptrs, *scalars), strict=True):
                slot.value = value
            results.append(self.lib.a770_lb_launch(qptr, self.handle, gx))
        torch.xpu.synchronize()
        after = self._stats()
        self.assertEqual(results, [0] * count, self.lib.a770_lb_get_last_error())
        self.assertEqual(after.launches - before.launches, count)
        self.assertEqual(after.errors_total, before.errors_total)

        for device, host in zip(device_inputs, inputs, strict=True):
            # Compare representations so unchanged NaN sentinels compare equal.
            self.assertTrue(torch.equal(device.cpu().view(torch.int16), host.view(torch.int16)))
        actual = [x.cpu() for x in outputs]
        for i in range(count):
            refs = _reference([x[i] for x in caches], tables[i], lengths[i], page_size)
            for name, got, ref in zip("KV", actual, refs, strict=True):
                with self.subTest(submission=i, tensor=name):
                    self.assertTrue(torch.isfinite(got[i]).all().item())
                    self.assertTrue(torch.equal(got[i], ref))
                    self.assertTrue(torch.equal(got[i].view(torch.int16), ref.view(torch.int16)))
        return actual

    def test_stress_permutation_nan_holes(self):
        rng = torch.Generator().manual_seed(471)
        ids = (2 * torch.randperm(20, generator=rng) + 1).tolist()
        perm = ids[:6]
        # The first two pages are shared. All even IDs in the table point to
        # poisoned, in-range pages that are excluded solely by the lengths.
        table = [perm, perm[::-1], perm[:2] + [ids[6], 0, 2, 4], [0, 2, 4, 6, 8, 10]]
        outputs = self._rebound_series([table], [[96, 96, 37, 0]], 16, 3, 128)
        for stack in outputs:
            out = stack[0]
            reversed_pages = out[0].unflatten(0, (6, 16)).flip(0).flatten(0, 1)
            self.assertTrue(torch.equal(out[1], reversed_pages))
            self.assertTrue(torch.equal(out[2, :32], out[0, :32]))
            self.assertFalse(torch.equal(out[2, 32:37], out[0, 32:37]))
            self.assertEqual(out[2, 37:].view(torch.int16).count_nonzero().item(), 0)
            self.assertEqual(out[3].view(torch.int16).count_nonzero().item(), 0)

    def test_stress_empty_full_page_matrix(self):
        for page_size in (8, 16, 32):
            for width in (64, 128):
                with self.subTest(page_size=page_size, width=width):
                    capacity = 3 * page_size
                    lengths = [0, capacity, 1, capacity - 1, page_size - 1,
                               page_size, page_size + 1]
                    table = [[-1] * 3, [11, 7, 3], [2, -1, -1], [0, 12, 4],
                             [9, -1, -1], [5, -1, -1], [8, 6, -1]]
                    outputs, caches = self._case(page_size, 3, width, lengths, table)
                    for out, cache in zip(outputs, caches, strict=True):
                        self.assertEqual(out[0].view(torch.int16).count_nonzero().item(), 0)
                        self.assertTrue(torch.equal(out[1, -1], cache[3, -1]))
                        self.assertTrue(torch.equal(out[-1, page_size], cache[6, 0]))

    def test_stress_concurrent_group_indices(self):
        # 2,925 groups, with the group at head 64 immediately before the next tile.
        table = [[(17 * (5 * b + j) + 11) % 47 for j in range(5)] for b in range(9)]
        outputs, caches = self._case(8, 65, 64, [40] * 9, table)
        ids = torch.tensor(table)
        for out, cache in zip(outputs, caches, strict=True):
            self.assertTrue(torch.equal(out[:, ::8], cache[ids, 0]))
            self.assertTrue(torch.equal(out[:, 7::8, 63:65], cache[ids, 7, 63:65]))

    def test_stress_50_pointer_changes(self):
        tables, lengths = [], []
        for i in range(50):
            direction = 1 if i % 2 == 0 else -1
            tables.append([[(i + direction * (5 * b + j)) % 53 for j in range(5)]
                           for b in range(3)])
            lengths.append([40 if i % 2 == 0 else 0, (7 * i + 1) % 41, 39 - i % 8])
        outputs = self._rebound_series(tables, lengths, 8, 3, 64)
        for out in outputs:
            self.assertEqual(out[1::2, 0].view(torch.int16).count_nonzero().item(), 0)
            self.assertTrue(out[::2, 0, -1].ne(0).any(dim=-1).all().item())

    def test_stress_large_batch_throughput(self):
        rng = torch.Generator().manual_seed(817)
        table = torch.randperm(128 * 8, generator=rng).view(128, 8).tolist()
        lengths = [0, 128] + [65 + (b * 29) % 64 for b in range(126)]
        self._case(16, 4, 64, lengths, table, benchmark=True)


if __name__ == "__main__":
    unittest.main()
