"""Numerical, mutation and torch.compile checks for cuda_a770.ops."""

import sys
import unittest
from pathlib import Path

_WORKTREE_PYTHON = Path(__file__).resolve().parents[2] / "python"
sys.path.insert(0, str(_WORKTREE_PYTHON))

import torch
import torch.nn.functional as F

_expected_pkg_init = (_WORKTREE_PYTHON / "cuda_a770" / "__init__.py").resolve()
_cached_pkg = sys.modules.get("cuda_a770")
if _cached_pkg is not None:
    _cached_file = getattr(_cached_pkg, "__file__", None)
    if not _cached_file or Path(_cached_file).resolve() != _expected_pkg_init:
        for _name in [k for k in list(sys.modules) if k == "cuda_a770" or k.startswith("cuda_a770.")]:
            sys.modules.pop(_name, None)

from cuda_a770 import ops
from cuda_a770.shims import esimd_l0


def _paged_decode_reference(q, k_cache, v_cache, indptr, indices, last_page_len, page_size, layout, scale):
    # Independent page-by-page reference using explicit block indices on CPU.
    layout = layout.upper()
    scale_f = (q.shape[-1] ** -0.5) if scale <= 0 else scale
    ip = [int(v) for v in indptr.detach().cpu().reshape(-1).tolist()]
    idx = [int(v) for v in indices.detach().cpu().reshape(-1).tolist()]
    lpl = [int(v) for v in last_page_len.detach().cpu().reshape(-1).tolist()]
    hq, d = int(q.shape[1]), int(q.shape[2])
    hkv = int(k_cache.shape[2] if layout == "NHD" else k_cache.shape[1])
    group = hq // hkv
    outs = []
    for b in range(len(ip) - 1):
        pages = idx[ip[b]:ip[b + 1]]
        length = (len(pages) - 1) * page_size + lpl[b] if pages else 0
        if length <= 0:
            outs.append(torch.zeros((hq, d), dtype=torch.float32))
            continue
        ks, vs = [], []
        for p in pages:
            kb = k_cache[p].detach().cpu().float()
            vb = v_cache[p].detach().cpu().float()
            if layout == "NHD":
                ks.append(kb.permute(1, 0, 2))
                vs.append(vb.permute(1, 0, 2))
            else:
                ks.append(kb)
                vs.append(vb)
        k_all = torch.cat(ks, dim=1)[:, :length, :]
        v_all = torch.cat(vs, dim=1)[:, :length, :]
        qb = q[b].detach().cpu().float().view(hkv, group, d)
        scores = torch.einsum("hgd,hld->ghl", qb, k_all) * scale_f
        probs = torch.softmax(scores, dim=-1)
        ob = torch.einsum("ghl,hld->hgd", probs, v_all).reshape(hq, d)
        outs.append(ob)
    return torch.stack(outs, dim=0).to(q.dtype).to(q.device)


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
            "xluda::layernorm": [],
            "xluda::softmax": [],
            "xluda::linear": [],
            "xluda::paged_decode": [],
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
            w1 = q.new_empty((64,))
            b1 = q.new_empty((64,))
            ln = torch.ops.xluda.layernorm(q, w1, b1)
            sm = torch.ops.xluda.softmax(q, -1)
            wlin = q.new_empty((32, 64))
            lin = torch.ops.xluda.linear(q, wlin)
            qp = q.new_empty((2, 4, 32))
            kcp, vcp = (q.new_empty((7, 4, 2, 32)) for _ in range(2))
            pd = torch.ops.xluda.paged_decode(qp, kcp, vcp, indptr, lengths.int(), lengths.int())
            for out, shape, dt in (
                (ln, q.shape, q.dtype), (sm, q.shape, q.dtype),
                (lin, (6, 4, 32), q.dtype), (pd, qp.shape, q.dtype),
            ):
                self.assertEqual(out.shape, shape)
                self.assertEqual(out.dtype, dt)
                self.assertEqual(out.device, q.device)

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

    def test_layernorm(self):
        eps = 1e-5
        cases = [
            (torch.float16, (7, 1024), True, True),
            (torch.float16, (4, 768), True, False),
            (torch.float16, (4, 512), False, False),
            (torch.bfloat16, (5, 512), True, True),
            (torch.bfloat16, (5, 512), True, False),
            (torch.bfloat16, (5, 512), False, True),
            (torch.bfloat16, (5, 2048), False, False),
            (torch.float32, (3, 256), True, True),
            (torch.float32, (3, 1024), False, False),
        ]
        for dtype, shape, has_w, has_b in cases:
            with self.subTest(dtype=dtype, shape=shape, hw=has_w, hb=has_b):
                cols = shape[-1]
                x = self._input(shape, dtype)
                w = self._input((cols,), dtype) if has_w else None
                b = self._input((cols,), dtype) if has_b else None
                ref = F.layer_norm(x.float(), (cols,), w.float() if w is not None else None,
                                   b.float() if b is not None else None, eps)
                got = torch.ops.xluda.layernorm(x, w, b, eps)
                lim = 1e-4 if dtype == torch.float32 else (2e-2 if dtype == torch.float16 else 4e-2)
                self.assertEqual(got.dtype, dtype)
                self.assertEqual(tuple(got.shape), shape)
                torch.testing.assert_close(got.float(), ref, rtol=0, atol=lim)

        x = self._input((16, 64)).t()
        got_nc = torch.ops.xluda.layernorm(x, None, None, eps)
        torch.testing.assert_close(got_nc.float(), F.layer_norm(x.float(), (x.shape[-1],), None, None, eps), rtol=0, atol=2e-2)
        xc = self._input((4, 60), torch.bfloat16)
        wc = self._input((60,), torch.bfloat16)
        got_c = torch.ops.xluda.layernorm(xc, wc, None, eps)
        torch.testing.assert_close(got_c.float(), F.layer_norm(xc.float(), (60,), wc.float(), None, eps), rtol=0, atol=4e-2)

        if self.device == "xpu":
            cx = torch.randn(4, 1024, dtype=torch.float16)
            cw = torch.ones(1024, dtype=torch.float16)
            self.assertIsNone(esimd_l0.try_layernorm(cx, cw))

    def test_softmax(self):
        for dtype in (torch.float16, torch.bfloat16):
            lim = 3e-3 if dtype == torch.float16 else 1.5e-2
            for shape, dim in (
                ((13, 100), -1), ((13, 512), -1), ((13, 1000), 1),
                ((16, 64), 0), ((4, 37), -1), ((11, 1500), -1),
            ):
                with self.subTest(dtype=dtype, shape=shape, dim=dim):
                    x = self._input(shape, dtype) * 3.0
                    ref = F.softmax(x.float(), dim=dim)
                    got = torch.ops.xluda.softmax(x, dim)
                    self.assertEqual(got.dtype, dtype)
                    torch.testing.assert_close(got.float(), ref, rtol=0, atol=lim)
        x_nc = self._input((32, 64)).t()
        got = torch.ops.xluda.softmax(x_nc, -1)
        torch.testing.assert_close(got.float(), F.softmax(x_nc.float(), dim=-1), rtol=0, atol=3e-3)
        if self.device == "xpu":
            self.assertIsNone(esimd_l0.try_softmax(torch.randn(8, 64, dtype=torch.float16), -1))

    def test_linear(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for b_rows in (1, 3, 6):
                with self.subTest(dtype=dtype, b=b_rows):
                    w = self._input((1024, 512), dtype) * 0.05
                    x = self._input((b_rows, 512), dtype)
                    ref = F.linear(x.float(), w.float())
                    got = torch.ops.xluda.linear(x, w)
                    self.assertEqual(tuple(got.shape), (b_rows, 1024))
                    self.assertEqual(got.dtype, dtype)
                    lim = 1e-4 if dtype == torch.float32 else 2e-2
                    torch.testing.assert_close(got.float(), ref, rtol=2e-2, atol=lim)

        w = self._input((768, 256), torch.float16) * 0.05
        x1 = self._input((256,), torch.float16)
        got1 = torch.ops.xluda.linear(x1, w)
        self.assertEqual(tuple(got1.shape), (768,))
        torch.testing.assert_close(got1.float(), F.linear(x1.float(), w.float()), rtol=2e-2, atol=2e-2)
        xnc = self._input((256, 4), torch.float16).t()
        got_nc = torch.ops.xluda.linear(xnc, w)
        torch.testing.assert_close(got_nc.float(), F.linear(xnc.float(), w.float()), rtol=2e-2, atol=2e-2)
        if self.device == "xpu":
            self.assertIsNone(esimd_l0.try_gemv(torch.randn(64, 128, dtype=torch.float16), torch.randn(128, dtype=torch.float16)))

    def test_paged_decode(self):
        page_size = 16
        indptr = torch.tensor([0, 2, 3], dtype=torch.int32)
        indices = torch.tensor([3, 1, 5], dtype=torch.int32)
        lpl = torch.tensor([11, 5], dtype=torch.int32)
        for layout in ("NHD", "HND"):
            for hq, hkv in ((2, 2), (4, 2)):
                with self.subTest(layout=layout, hq=hq, hkv=hkv):
                    d = 64
                    kshape = (7, page_size, hkv, d) if layout == "NHD" else (7, hkv, page_size, d)
                    kc = self._input(kshape, torch.float16)
                    vc = self._input(kshape, torch.float16)
                    q = self._input((2, hq, d), torch.float16)
                    for meta_dev in ("cpu", self.device):
                        ip_d, ix_d, lp_d = [t.to(meta_dev) for t in (indptr, indices, lpl)]
                        got = torch.ops.xluda.paged_decode(q, kc, vc, ip_d, ix_d, lp_d, page_size, layout, 0.0)
                        ref = _paged_decode_reference(q, kc, vc, indptr, indices, lpl, page_size, layout, 0.0)
                        self.assertEqual(tuple(got.shape), (2, hq, d))
                        self.assertEqual(got.dtype, torch.float16)
                        torch.testing.assert_close(got.float(), ref.float(), rtol=0, atol=3e-3)
                    qb, kcb, vcb = q.bfloat16(), kc.bfloat16(), vc.bfloat16()
                    got_b = torch.ops.xluda.paged_decode(qb, kcb, vcb, indptr, indices, lpl, page_size, layout, 0.0)
                    ref_b = _paged_decode_reference(qb, kcb, vcb, indptr, indices, lpl, page_size, layout, 0.0)
                    torch.testing.assert_close(got_b.float(), ref_b.float(), rtol=0, atol=2e-2)

    def test_new_ops_compile_eager(self):
        x = self._input((4, 1024), torch.float16)
        w = self._input((1024,), torch.float16)
        b = self._input((1024,), torch.float16)
        wl = self._input((512, 1024), torch.float16) * 0.05

        def fn(t, wt, bt, wlt):
            a = torch.ops.xluda.layernorm(t, wt, bt, 1e-5)
            s = torch.ops.xluda.softmax(a, -1)
            return torch.ops.xluda.linear(s, wlt)

        expected = fn(x, w, b, wl)
        compiled = torch.compile(fn, backend="eager", fullgraph=True)
        got = compiled(x, w, b, wl)
        self._check(got, expected, exact=True)

    def test_fast_dispatch_toggle_parity(self):
        saved = ops._OPS_FD_ENABLED
        try:
            x = self._input((4, 512), torch.bfloat16)
            w = self._input((512,), torch.bfloat16)
            b = self._input((512,), torch.bfloat16)
            xs = self._input((8, 256), torch.float16)
            xg = self._input((1, 256), torch.float16)
            wg = self._input((512, 256), torch.float16) * 0.05
            for enabled in (True, False):
                ops._OPS_FD_ENABLED = enabled
                ln = torch.ops.xluda.layernorm(x, w, b, 1e-5)
                sm = torch.ops.xluda.softmax(xs, -1)
                lin = torch.ops.xluda.linear(xg, wg)
                rm = torch.ops.xluda.rmsnorm(x.to(torch.float16), w.to(torch.float16), 1e-6)
                torch.testing.assert_close(ln.float(), torch.nn.functional.layer_norm(x.float(), (512,), w.float(), b.float(), 1e-5), rtol=0, atol=4e-2)
                torch.testing.assert_close(sm.float(), torch.nn.functional.softmax(xs.float(), -1), rtol=0, atol=3e-3)
                torch.testing.assert_close(lin.float(), torch.nn.functional.linear(xg.float(), wg.float()), rtol=2e-2, atol=2e-2)
                rm_ref = (x.to(torch.float16).float() * torch.rsqrt(x.to(torch.float16).float().square().mean(-1, keepdim=True) + 1e-6) * w.to(torch.float16).float()).to(torch.float16)
                torch.testing.assert_close(rm.float(), rm_ref.float(), rtol=0, atol=3e-3)
            if self.device == "xpu":
                ops._OPS_FD_ENABLED = True
                self.assertIsNotNone(ops._get_fast_dispatch())
                before = esimd_l0.get_stats()["launches_native_total"]
                torch.ops.xluda.layernorm(x, w, b, 1e-5)
                torch.xpu.synchronize()
                self.assertGreater(esimd_l0.get_stats()["launches_native_total"], before)
        finally:
            ops._OPS_FD_ENABLED = saved

    def test_fast_dispatch_nonwhitelist_fallback_still_exact(self):
        saved = ops._OPS_FD_ENABLED
        ops._OPS_FD_ENABLED = True
        try:
            # Non-contiguous LN -> FastDispatch declines, must still hit fallback and be correct.
            x_nc = self._input((64, 32), torch.float16).t()
            self.assertFalse(x_nc.is_contiguous())
            got = torch.ops.xluda.layernorm(x_nc, None, None, 1e-5)
            ref = torch.nn.functional.layer_norm(x_nc.float(), (x_nc.shape[-1],), None, None, 1e-5)
            torch.testing.assert_close(got.float(), ref, rtol=0, atol=2e-2)
            # col%8 != 0 LN -> declines fast & try paths, FP32 formula runs.
            xc = self._input((3, 100), torch.bfloat16)
            got_c = torch.ops.xluda.layernorm(xc, None, None, 1e-5)
            torch.testing.assert_close(got_c.float(), torch.nn.functional.layer_norm(xc.float(), (100,), None, None, 1e-5), rtol=0, atol=4e-2)
            # Non-last-dim softmax -> fallback softmax along dim=0.
            s0 = torch.ops.xluda.softmax(xs0 := self._input((16, 32), torch.bfloat16), 0)
            torch.testing.assert_close(s0.float(), torch.nn.functional.softmax(xs0.float(), dim=0), rtol=0, atol=1.5e-2)
        finally:
            ops._OPS_FD_ENABLED = saved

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
