"""Numerical, mutation and torch.compile checks for cuda_a770.ops."""

import sys
import unittest
from pathlib import Path

_WORKTREE_PYTHON = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(_WORKTREE_PYTHON))

import torch

_expected_pkg_init = (_WORKTREE_PYTHON / "cuda_a770" / "__init__.py").resolve()
_cached_pkg = sys.modules.get("cuda_a770")
if _cached_pkg is not None:
    _cached_file = getattr(_cached_pkg, "__file__", None)
    if not _cached_file or Path(_cached_file).resolve() != _expected_pkg_init:
        for _name in [k for k in list(sys.modules) if k == "cuda_a770" or k.startswith("cuda_a770.")]:
            sys.modules.pop(_name, None)

from cuda_a770 import ops


def _rope_reference(x, positions, interleave, scale, theta):
    # Explicit token positions and a quarter-turn of each pair give an
    # independent reference for both the split-half and adjacent layouts.
    width = x.shape[-1]
    powers = torch.arange(0, width, 2, device=x.device, dtype=torch.float32) / width
    angles = (positions.float()[:, None] / scale) * theta ** (-powers)
    angles = angles[:, None, :, None]
    if interleave:
        pairs = x.float().unflatten(-1, (-1, 2))
    else:
        pairs = x.float().unflatten(-1, (2, -1)).transpose(-2, -1)
    turned = torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1)
    rotated = pairs * angles.cos() + turned * angles.sin()
    if not interleave:
        rotated = rotated.transpose(-2, -1)
    return rotated.flatten(-2).to(x.dtype)


def _append_and_read(k_cache, v_cache, k_new, v_new, table, lengths):
    after = torch.ops.xluda.kv_append_paged(
        k_cache, v_cache, k_new, v_new, table, lengths, k_new.shape[1]
    )
    return after, k_cache.float().sum(-1), v_cache.float().sum(-1)


def _swiglu_graph(x):
    return torch.ops.xluda.swiglu(x).float() + 1


class TestXludaCustomOps(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = "xpu" if torch.xpu.is_available() else "cpu"

    def setUp(self):
        self.rng = torch.Generator().manual_seed(177)

    def _input(self, shape, dtype=torch.float16):
        x = torch.randn(shape, generator=self.rng, dtype=torch.float32)
        return x.to(device=self.device, dtype=dtype)

    def _check(self, actual, expected, *, exact=False):
        # assert_close also checks shape, dtype and device.
        torch.testing.assert_close(actual, expected, rtol=0, atol=0 if exact else 4e-3)

    def test_swiglu(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = self._input((2, 5, 256), dtype)
                gate, value = x.float().chunk(2, dim=-1)
                expected = (gate * gate.sigmoid() * value).to(dtype)
                self._check(torch.ops.xluda.swiglu(x), expected)

    def test_rmsnorm(self):
        for dtype in (torch.float16, torch.float32):
            with self.subTest(dtype=dtype):
                x = self._input((2, 5, 128), dtype)
                weight = self._input((128,), dtype)
                eps = 0.003
                norm = (x.float().square().mean(-1, keepdim=True) + eps).sqrt()
                expected = (x.float() / norm * weight.float()).to(dtype)
                self._check(torch.ops.xluda.rmsnorm(x, weight, eps), expected)

    def test_rope_packed(self):
        scale, theta = 2.5, 5000.0
        for dtype in (torch.float16, torch.float32):
            for interleave in (False, True):
                index_device = "cpu" if interleave else self.device
                with self.subTest(dtype=dtype, interleave=interleave, indices=index_device):
                    q = self._input((6, 4, 64), dtype)
                    k = self._input((6, 2, 64), dtype)
                    indptr = torch.tensor([0, 2, 3, 6], device=index_device)
                    offsets = torch.tensor([4, 9, 1], dtype=torch.int32, device=index_device)
                    original = indptr.clone(), offsets.clone()
                    positions = torch.tensor([4, 5, 9, 1, 2, 3], device=self.device)
                    q_out, k_out = torch.ops.xluda.rope_packed(
                        q, k, indptr, offsets, interleave, scale, theta
                    )
                    for src, out in ((q, q_out), (k, k_out)):
                        expected = _rope_reference(src, positions, interleave, scale, theta)
                        self._check(out, expected)
                    self._check((indptr, offsets), original, exact=True)

    def _kv_inputs(self, dtype=torch.float16, count=3):
        k_cache = torch.full((7, 4, 2, 64), -5, dtype=dtype, device=self.device)
        v_cache = torch.full_like(k_cache, 7)
        values = torch.arange(1, 2 * count * 2 * 64 + 1, device=self.device)
        k_new = values.reshape(2, count, 2, 64).to(dtype)
        v_new = -k_new
        table = torch.tensor([[4, 1, 5], [2, 6, 0]], dtype=torch.int32, device=self.device)
        lengths = torch.tensor([3, 6], dtype=torch.int64, device=self.device)
        return k_cache, v_cache, k_new, v_new, table, lengths

    def test_kv_append_paged(self):
        # Explicit physical slots for positions 3..5 and 6..8. Both rows
        # cross a page boundary and page 3 is never referenced.
        slots = (((4, 3), (1, 0), (1, 1)), ((6, 2), (6, 3), (0, 0)))
        for dtype in (torch.float16, torch.float32):
            for count in (1, 3):
                with self.subTest(dtype=dtype, count=count):
                    args = self._kv_inputs(dtype, count)
                    kc, vc, kn, vn, table, lengths = args
                    k_ref, v_ref = kc.clone(), vc.clone()
                    original = table.clone(), lengths.clone()
                    for batch, row in enumerate(slots):
                        for token, slot in enumerate(row[:count]):
                            k_ref[slot] = kn[batch, token]
                            v_ref[slot] = vn[batch, token]
                    if count == 1:
                        after = torch.ops.xluda.kv_append_paged(*args)
                    else:
                        after = torch.ops.xluda.kv_append_paged(*args, count)
                    self._check(after, original[1].int() + count, exact=True)
                    self._check((kc, vc), (k_ref, v_ref), exact=True)
                    self._check((table, lengths), original, exact=True)

    def _check_compiled(self, backend):
        args = self._kv_inputs()
        k_cache, v_cache = args[:2]
        k_ref, v_ref = k_cache.clone(), v_cache.clone()
        expected = _append_and_read(k_ref, v_ref, *args[2:])
        compiled = torch.compile(_append_and_read, backend=backend, fullgraph=True)
        actual = compiled(*args)
        # Check both caller-visible storage and the reads inside the graph.
        self._check((k_cache, v_cache), (k_ref, v_ref), exact=True)
        self._check(actual, expected, exact=True)

        x = self._input((8, 256))
        compiled_swiglu = torch.compile(_swiglu_graph, backend=backend, fullgraph=True)
        self._check(compiled_swiglu(x), _swiglu_graph(x))

    def test_compile_eager(self):
        self._check_compiled("eager")

    def test_compile_inductor(self):
        if self.device != "xpu":
            self.skipTest("torch.xpu.is_available() is false")
        x = torch.ones(8, device=self.device)
        try:
            probe = torch.compile(lambda t: t + 1, backend="inductor", fullgraph=True)
            result = probe(x)
            torch.xpu.synchronize()
        except Exception as exc:
            self.skipTest(f"XPU Inductor probe failed ({type(exc).__name__}): {exc}")
        self._check(result, x + 1, exact=True)
        self._check_compiled("inductor")

    def test_registration(self):
        writes = {
            "xluda::swiglu": [],
            "xluda::rmsnorm": [],
            "xluda::rope_packed": [],
            "xluda::kv_append_paged": ["k_cache", "v_cache"],
        }
        summary = ops.get_ops_summary()
        self.assertCountEqual(summary["ops"], writes)
        self.assertEqual(summary["mutates_args"], writes)

    def test_fake_tensors(self):
        from torch._subclasses import FakeTensorMode

        with FakeTensorMode():
            q = torch.empty((6, 4, 64), device=self.device, dtype=torch.float16)
            k = q.new_empty((6, 2, 64))
            indptr = q.new_empty((3,), dtype=torch.int32)
            lengths = q.new_empty((2,), dtype=torch.long)
            table = indptr.new_empty((2, 3))
            kc, vc = (q.new_empty((7, 4, 2, 64)) for _ in range(2))
            kn, vn = (q.new_empty((2, 1, 2, 64)) for _ in range(2))
            gate = torch.ops.xluda.swiglu(q)
            norm = torch.ops.xluda.rmsnorm(q, q.new_empty((64,)))
            qo, ko = torch.ops.xluda.rope_packed(q, k, indptr, lengths)
            after = torch.ops.xluda.kv_append_paged(kc, vc, kn, vn, table, lengths)
            for out, shape in ((gate, (6, 4, 32)), (norm, q.shape), (qo, q.shape), (ko, k.shape)):
                self.assertEqual(out.shape, shape)
                self.assertEqual(out.dtype, q.dtype)
                self.assertEqual(out.device, q.device)
            self.assertEqual(after.shape, lengths.shape)
            self.assertEqual(after.dtype, torch.int32)
            self.assertEqual(after.device, lengths.device)

    def test_noncontiguous_fallback(self):
        # Both the transposed leading axes and the strided columns survive slicing.
        x = self._input((3, 4, 36)).transpose(0, 1)[..., ::2]
        weight = self._input((36,))[::2]
        self.assertFalse(x.is_contiguous())
        before = x.clone(), weight.clone()
        gate, value = x.float().chunk(2, dim=-1)
        expected_gate = (gate * gate.sigmoid() * value).to(x.dtype)
        norm = (x.float().square().mean(-1, keepdim=True) + 1e-6).sqrt()
        expected_norm = (x.float() / norm * weight.float()).to(x.dtype)
        self._check(torch.ops.xluda.swiglu(x), expected_gate)
        self._check(torch.ops.xluda.rmsnorm(x, weight), expected_norm)
        self._check((x, weight), before, exact=True)

    def test_transposed_fake_strides(self):
        from torch._subclasses import FakeTensorMode

        x = self._input((3, 4, 64)).transpose(0, 1)
        weight = self._input((64,))
        for op, args in ((torch.ops.xluda.swiglu, (x,)), (torch.ops.xluda.rmsnorm, (x, weight))):
            with self.subTest(op=str(op)):
                real = op(*args)
                with FakeTensorMode() as mode:
                    fake = op(*(mode.from_tensor(t) for t in args))
                self.assertEqual(fake.shape, real.shape)
                self.assertEqual(fake.stride(), real.stride())

    def test_rope_empty_sequences_and_scalar_offset(self):
        q = self._input((4, 5, 64)).transpose(0, 1)
        k = self._input((2, 5, 64)).transpose(0, 1)
        indptr = torch.tensor([0, 0, 2, 2, 5, 5], device=self.device)
        offset = torch.tensor(7, dtype=torch.int32, device="cpu")
        positions = torch.tensor([7, 8, 7, 8, 9], device=self.device)
        for interleave in (False, True):
            with self.subTest(interleave=interleave):
                result = torch.ops.xluda.rope_packed(q, k, indptr, offset, interleave)
                for src, out in zip((q, k), result):
                    self._check(out, _rope_reference(src, positions, interleave, 1.0, 10000.0))

    def test_kv_ten_tokens_padded_cache(self):
        # Positions 3..12 span four logical pages. Include the unused 16 columns
        # of every head in the comparison to catch incorrect cache strides.
        storage = self._input((2, 6, 4, 2, 80))
        expected = storage.clone()
        kc, vc = storage[..., :64].unbind()
        new = self._input((2, 1, 20, 2, 64), torch.float32)[:, :, ::2]
        kn, vn = new.unbind()
        table = torch.tensor([[3, 0, 5, 2]], device=self.device)
        lengths = torch.tensor([3], dtype=torch.int32, device=self.device)
        expected[:, 3, 3, :, :64] = new[:, 0, 0]
        expected[:, 0, :, :, :64] = new[:, 0, 1:5]
        expected[:, 5, :, :, :64] = new[:, 0, 5:9]
        expected[:, 2, 0, :, :64] = new[:, 0, 9]
        after = torch.ops.xluda.kv_append_paged(kc, vc, kn, vn, table, lengths, 10)
        self._check(after, torch.full_like(lengths, 13), exact=True)
        self._check(storage, expected, exact=True)

    def test_kv_sparse_table_cpu_metadata(self):
        kc, vc = self._input((2, 8, 4, 1, 64)).unbind()
        kn, vn = self._input((2, 3, 2, 1, 64)).unbind()
        table = torch.tensor([[5, -1, -1], [4, 2, 7], [3, 6, -1]], device="cpu")
        lengths = torch.tensor([0, 7, 4], dtype=torch.int32, device="cpu")
        original = table.clone(), lengths.clone()
        k_ref, v_ref = kc.clone(), vc.clone()
        for ref, src in ((k_ref, kn), (v_ref, vn)):
            ref[5, :2] = src[0]
            ref[2, 3] = src[1, 0]
            ref[7, 0] = src[1, 1]
            ref[6, :2] = src[2]
        after = torch.ops.xluda.kv_append_paged(kc, vc, kn, vn, table, lengths, 2)
        self._check(after, original[1] + 2, exact=True)
        self._check((kc, vc), (k_ref, v_ref), exact=True)
        self._check((table, lengths), original, exact=True)

    def test_kv_twenty_successive_appends(self):
        pages = [4, 0, 3, 1, 2]
        table = torch.tensor([pages], dtype=torch.int32, device=self.device)
        lengths = torch.zeros(1, dtype=torch.int32, device=self.device)
        kc, vc = self._input((2, 5, 4, 2, 64)).unbind()
        k_ref, v_ref = kc.clone(), vc.clone()
        for step in range(20):
            with self.subTest(step=step):
                kn, vn = self._input((2, 1, 1, 2, 64)).unbind()
                slot = pages[step // 4], step % 4
                k_ref[slot], v_ref[slot] = kn[0, 0], vn[0, 0]
                lengths = torch.ops.xluda.kv_append_paged(kc, vc, kn, vn, table, lengths)
                self._check(lengths, torch.full_like(lengths, step + 1), exact=True)
                self._check((kc, vc), (k_ref, v_ref), exact=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
