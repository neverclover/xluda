"""Production tests for L0 replay / policy-driven decode fast paths on real A770 (0 SKIP).

Covers:
  - esimd_l0.try_paged_sdpa_decode (pos_encoding_mode=NONE 2-node replay/direct chain)
  - esimd_l0.try_kv_append_and_paged_decode (KV append + NHD paged decode 2-node chain)
  - flash_attn_shim.flash_attn_with_kvcache combined fast branch vs legacy fallback
  - flashinfer_shim.BatchDecodeWithPagedKVCacheWrapper.plan/run end-to-end (canonical shape)
  - Stream isolation, pointer/scalar rebind + GC keepalive, non-envelope fallback, fault
    injection across replay -> direct -> legacy _launch tiers, bounded graph eviction,
    native handle spill=0 and arg count, zero internal exceptions.

Run under gpu_lock.py with xpu-daily Python:
  python -B -m unittest discover -s tests/esimd_bridge -p "test_decode_replay_prod.py" -v
"""

from __future__ import annotations

import ctypes as C
import gc
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
KERNEL_DIR = ROOT / "python/cuda_a770/kernels_dg2"


def _setup_env():
    os.environ["CUDA_A770_DISABLE"] = "1"
    os.environ["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "1"
    os.environ["CUDA_A770_ESIMD_KERNEL_DIR"] = str(KERNEL_DIR)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    if not os.environ.get("CUDA_A770_LAYERB_L0_DLL"):
        for c in (
            Path(r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"),
            Path(r"G:\cuda-a770-testbed\build\bin\Release\cuda_a770_layerb_l0.dll"),
            ROOT / "build/bin/Release/cuda_a770_layerb_l0.dll",
        ):
            if c.is_file():
                os.environ["CUDA_A770_LAYERB_L0_DLL"] = str(c)
                break


_setup_env()
for _k in list(sys.modules):
    if _k == "cuda_a770" or _k.startswith("cuda_a770."):
        del sys.modules[_k]
sys.path.insert(0, str(ROOT / "python"))


class DecodeReplayProdGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _setup_env()
        import torch
        import cuda_a770
        from cuda_a770.shims import decode_replay as dr
        from cuda_a770.shims import esimd_l0 as es
        from cuda_a770.shims import flash_attn_shim as fa_shim
        from cuda_a770.shims import flashinfer_shim as fi_shim

        cls.torch = torch
        cls.dr = dr
        cls.es = es
        cls.fa_shim = fa_shim
        cls.fi_shim = fi_shim
        torch.manual_seed(20260101)
        torch.xpu.init()

        wt_str = str(ROOT.resolve())
        for mod in (cuda_a770, dr, es, fa_shim, fi_shim):
            assert str(Path(mod.__file__).resolve()).startswith(wt_str), f"wrong module origin: {mod.__file__}"

        cls.lib = es._native_lib()
        assert cls.lib is not None, "native layerb_l0 DLL not available"
        assert es._native_launch_allowed()
        cls._exc0 = int(es._STAT["internal_exceptions"])

    @classmethod
    def tearDownClass(cls):
        try:
            ex = cls.es.get_decode_replay_executor()
            if ex is not None:
                ex.close()
        except Exception:
            pass

    def _make_fi_inputs(self, b=8, hq=32, hkv=8, d=128, ps=16, pps=64, layout="NHD", ragged=False, seed=1):
        torch = self.torch
        g = torch.Generator(device="cpu").manual_seed(seed)
        npg_alloc = b * pps + 32
        if layout == "NHD":
            kc = torch.randn((npg_alloc, ps, hkv, d), generator=g, dtype=torch.float32).half().xpu()
            vc = torch.randn((npg_alloc, ps, hkv, d), generator=g, dtype=torch.float32).half().xpu()
        else:
            kc = torch.randn((npg_alloc, hkv, ps, d), generator=g, dtype=torch.float32).half().xpu()
            vc = torch.randn((npg_alloc, hkv, ps, d), generator=g, dtype=torch.float32).half().xpu()
        total_pages = b * pps
        perm = torch.randperm(npg_alloc, generator=g)[:total_pages].to(torch.int32).xpu().contiguous()
        indptr = torch.arange(0, (b + 1) * pps, pps, device="xpu", dtype=torch.int32)
        if ragged:
            lpl = torch.tensor([1 + ((i * 7 + 3) % ps) for i in range(b)], dtype=torch.int32, device="xpu")
        else:
            lpl = torch.full((b,), ps, dtype=torch.int32, device="xpu")
        q = torch.randn((b, hq, d), generator=g, dtype=torch.float32).half().xpu().contiguous()
        return q, kc, vc, indptr, perm, lpl, ps

    def _run_fi(self, q, kc, vc, ip, ix, lpl, ps, layout, mode, scale=None, pos="NONE"):
        es = self.es
        with patch.object(es, "_DECODE_FAST_PATH_MODE", mode):
            return es.try_paged_sdpa_decode(
                q, kc, vc, ip, ix, lpl, ps, layout,
                scale=scale, pos_encoding_mode=pos,
            )

    def _make_fa_inputs(self, b=8, hq=32, hkv=8, d=128, ps=16, seq_len=1024, sk_new=1, seed=7):
        torch = self.torch
        g = torch.Generator(device="cpu").manual_seed(seed)
        pps_base = (seq_len + ps - 1) // ps
        bt_cols = pps_base + 4
        npg_alloc = b * bt_cols + 16
        kc0 = torch.randn((npg_alloc, ps, hkv, d), generator=g, dtype=torch.float32).half().xpu().contiguous()
        vc0 = torch.randn((npg_alloc, ps, hkv, d), generator=g, dtype=torch.float32).half().xpu().contiguous()
        perm = torch.randperm(npg_alloc, generator=g)[: b * bt_cols].to(torch.int32).view(b, bt_cols).xpu().contiguous()
        q = torch.randn((b, 1, hq, d), generator=g, dtype=torch.float32).half().xpu().contiguous()
        kn = torch.randn((b, sk_new, hkv, d), generator=g, dtype=torch.float32).half().xpu().contiguous()
        vn = torch.randn((b, sk_new, hkv, d), generator=g, dtype=torch.float32).half().xpu().contiguous()
        seq32 = torch.full((b,), seq_len - sk_new, dtype=torch.int32, device="xpu")
        return q, kc0, vc0, kn, vn, perm, seq32

    def test_01_module_origins_specs_and_mode_normalization(self):
        es = self.es
        self.assertEqual(es._normalize_decode_fast_path("0"), "off")
        self.assertEqual(es._normalize_decode_fast_path("OFF"), "off")
        self.assertEqual(es._normalize_decode_fast_path("Replay"), "replay")
        self.assertEqual(es._normalize_decode_fast_path("direct"), "direct")
        self.assertEqual(es._normalize_decode_fast_path("auto"), "auto")
        self.assertEqual(es._normalize_decode_fast_path("unknown"), "auto")
        self.assertEqual(es._KERNEL_SPECS["kv_append_paged_f16"].sig, "p" * 7 + "i" * 14)
        self.assertEqual(len(es._KERNEL_SPECS["kv_append_paged_f16"].sig), 21)
        self.assertEqual(len(es._KERNEL_SPECS["paged_decode_f16_d128"].sig), 12)
        self.assertEqual(len(es._KERNEL_SPECS["paged_decode_f16_d64"].sig), 12)
        self.assertEqual(es._KERNEL_SPECS["seq_lens_from_csr"].sig, "pppii")

    def test_02_native_handles_spill0_and_num_args(self):
        q, kc, vc, ip, ix, lpl, ps = self._make_fi_inputs(b=2, d=128, seed=11)
        self.assertIsNotNone(self._run_fi(q, kc, vc, ip, ix, lpl, ps, "NHD", "direct"))
        q64, kc64, vc64, ip64, ix64, lpl64, ps64 = self._make_fi_inputs(b=2, d=64, ps=16, seed=12)
        self.assertIsNotNone(self._run_fi(q64, kc64, vc64, ip64, ix64, lpl64, ps64, "NHD", "direct"))
        qf, kcf, vcf, kn, vn, bt, seq32 = self._make_fa_inputs(b=2, d=128, ps=16, seed=13)
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "direct"):
            pair = self.es.try_kv_append_and_paged_decode(qf.squeeze(1), kcf, vcf, kn, vn, bt, seq32, 16, None)
        self.assertIsNotNone(pair)
        self.torch.xpu.synchronize()

        for stem in ("seq_lens_from_csr", "paged_decode_f16_d128", "paged_decode_f16_d64", "kv_append_paged_f16"):
            self.assertIn(stem, self.es._NATIVE_HANDLES, f"missing native handle {stem}")
            nk = self.es._NATIVE_HANDLES[stem]
            lm = C.c_uint32(0)
            pm = C.c_uint32(0)
            spm = C.c_uint32(0)
            nprop = self.lib.a770_lb_kernel_properties(
                C.c_void_p(int(nk.h)), C.byref(lm), C.byref(pm), C.byref(spm)
            )
            self.assertEqual(spm.value, 0, f"{stem} spill_mem={spm.value}")
            self.assertEqual(self.lib.a770_lb_num_args(C.c_void_p(int(nk.h))), len(self.es._KERNEL_SPECS[stem].sig))
            self.assertEqual(nprop, len(self.es._KERNEL_SPECS[stem].sig))

    def test_03_fi_try_paged_bit_exact_all_modes_shapes_layouts(self):
        cases = [
            (1, 32, 8, 128, 16, 64, "NHD", False),
            (8, 32, 8, 128, 16, 64, "NHD", False),
            (4, 16, 4, 64, 16, 40, "NHD", True),
            (8, 32, 8, 128, 16, 32, "HND", False),
            (2, 16, 4, 64, 8, 64, "HND", True),
        ]
        ex = self.es.get_decode_replay_executor()
        for idx, (b, hq, hkv, d, ps, pps, layout, ragged) in enumerate(cases):
            q, kc, vc, ip, ix, lpl, ps_v = self._make_fi_inputs(b=b, hq=hq, hkv=hkv, d=d, ps=ps, pps=pps, layout=layout, ragged=ragged, seed=100 + idx)
            ref = self._run_fi(q, kc, vc, ip, ix, lpl, ps_v, layout, "off")
            self.assertIsNotNone(ref)
            for mode in ("auto", "replay", "direct"):
                out1 = self._run_fi(q, kc, vc, ip, ix, lpl, ps_v, layout, mode)
                out2 = self._run_fi(q, kc, vc, ip, ix, lpl, ps_v, layout, mode)
                self.assertIsNotNone(out1, f"{mode} returned None for case {idx}")
                self.assertIsNotNone(out2)
                self.torch.xpu.synchronize()
                self.assertTrue(self.torch.equal(out1, ref), f"FI mismatch case={idx} mode={mode}")
                self.assertTrue(self.torch.equal(out2, ref), f"FI out2 mismatch case={idx} mode={mode}")
                self.assertNotEqual(int(out1.data_ptr()), int(out2.data_ptr()), "output buffer must be fresh per call")
            self.torch.xpu.synchronize()

        # Verify mode-specific tiers actually executed
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "replay"):
            r0 = ex.stats()["replay_runs"]
            self.assertIsNotNone(self._run_fi(*self._make_fi_args_simple(), mode="replay"))
            self.assertGreater(ex.stats()["replay_runs"], r0)
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "direct"):
            d0 = ex.stats()["direct_runs"]
            self.assertIsNotNone(self._run_fi(*self._make_fi_args_simple(), mode="direct"))
            self.assertGreater(ex.stats()["direct_runs"], d0)

    def _make_fi_args_simple(self):
        q, kc, vc, ip, ix, lpl, ps = self._make_fi_inputs(b=4, hq=32, hkv=8, d=128, ps=16, pps=32, layout="NHD", seed=55)
        return q, kc, vc, ip, ix, lpl, ps, "NHD"

    def test_04_fi_canonical_wrapper_end_to_end_and_steady_state(self):
        torch = self.torch
        bsz, hq, hkv, d, ps, seq_len = 8, 32, 8, 128, 16, 1024
        pps = seq_len // ps
        total_pages = bsz * pps
        kc = torch.randn(total_pages, ps, hkv, d, device="xpu", dtype=torch.float16)
        vc = torch.randn(total_pages, ps, hkv, d, device="xpu", dtype=torch.float16)
        indptr = torch.arange(0, (bsz + 1) * pps, pps, device="xpu", dtype=torch.int32)
        indices = torch.arange(total_pages, device="xpu", dtype=torch.int32)
        lpl = torch.full((bsz,), ps, device="xpu", dtype=torch.int32)
        qd = torch.randn(bsz, hq, d, device="xpu", dtype=torch.float16)

        ws = torch.empty(1024 * 1024, device="xpu", dtype=torch.uint8)
        w_dec = self.fi_shim.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
        w_dec.plan(indptr, indices, lpl, hq, hkv, d, ps, pos_encoding_mode="NONE")

        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "off"):
            ref = w_dec.run(qd, (kc, vc))
            torch.xpu.synchronize()

        ex = self.es.get_decode_replay_executor()
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "auto"):
            for _ in range(20):
                o = w_dec.run(qd, (kc, vc))
                self.assertIsNotNone(o)
                torch.xpu.synchronize()
                self.assertTrue(torch.equal(o, ref))
                del o  # release previous output before next allocation so caching allocator reuses block

        # Steady-state fixed inputs with released outputs must not re-record every call
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "replay"):
            rr0 = ex.stats()["graph_rerecords_total_live"]
            for _ in range(30):
                w_dec.run(qd, (kc, vc))
            torch.xpu.synchronize()
            rr1 = ex.stats()["graph_rerecords_total_live"]
        self.assertLessEqual(rr1 - rr0, 2, f"steady-state rerecords too high: {rr1 - rr0}")

    def test_05_fi_rebind_q_rotation_scale_and_gc_keepalive(self):
        torch = self.torch
        b, hq, hkv, d, ps, pps = 4, 16, 4, 128, 16, 32
        q0, kc, vc, ip, ix, lpl, ps_v = self._make_fi_inputs(b=b, hq=hq, hkv=hkv, d=d, ps=ps, pps=pps, seed=201)
        qs = [q0] + [(q0 * (0.5 + 0.25 * i)).contiguous() for i in range(1, 4)]
        refs = []
        for q in qs:
            for sc in (None, 0.07):
                r = self._run_fi(q, kc, vc, ip, ix, lpl, ps_v, "NHD", "off", scale=sc)
                self.assertIsNotNone(r)
                refs.append((q, sc, r))
        torch.xpu.synchronize()

        ex = self.es.get_decode_replay_executor()
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "replay"):
            rr_before = ex.stats()["graph_rerecords_total_live"]
            for it in range(40):
                q, sc, ref = refs[it % len(refs)]
                out = self._run_fi(q, kc, vc, ip, ix, lpl, ps_v, "NHD", "replay", scale=sc)
                self.assertIsNotNone(out)
                if it == 10:
                    gc.collect()
                torch.xpu.synchronize()
                self.assertTrue(torch.equal(out, ref), f"rebind mismatch at iter {it}")
            rr_after = ex.stats()["graph_rerecords_total_live"]
        self.assertGreater(rr_after - rr_before, 4, "expected rebinds on pointer/scale rotation")

    def test_06_fi_rope_llama_bypasses_replay_and_matches_legacy(self):
        q, kc, vc, ip, ix, lpl, ps = self._make_fi_inputs(b=2, hq=16, hkv=4, d=64, seed=301)
        ref = self._run_fi(q, kc, vc, ip, ix, lpl, ps, "NHD", "off", pos="ROPE_LLAMA")
        self.assertIsNotNone(ref)
        ex = self.es.get_decode_replay_executor()
        st0 = ex.stats()
        for mode in ("auto", "replay", "direct"):
            out = self._run_fi(q, kc, vc, ip, ix, lpl, ps, "NHD", mode, pos="ROPE_LLAMA")
            self.assertIsNotNone(out)
            self.torch.xpu.synchronize()
            self.assertTrue(self.torch.equal(out, ref))
        st1 = ex.stats()
        self.assertEqual(st1["replay_runs"], st0["replay_runs"])
        self.assertEqual(st1["direct_runs"], st0["direct_runs"])

    def test_07_guard_rejections_return_none(self):
        es = self.es
        torch = self.torch
        q, kc, vc, ip, ix, lpl, ps = self._make_fi_inputs(b=2, hq=8, hkv=2, d=64, seed=401)
        self.assertIsNone(es.try_paged_sdpa_decode(q.bfloat16(), kc, vc, ip, ix, lpl, ps, "NHD"))
        self.assertIsNone(es.try_paged_sdpa_decode(q, kc, vc, ip, ix, lpl, 8, "NHD"))
        self.assertIsNone(es.try_paged_sdpa_decode(q, kc, vc, ip, ix, lpl, ps, "NHD", pos_encoding_mode="BAD"))
        with patch.object(es, "_DECODE_FAST_PATH_MODE", "off"):
            self.assertIsNotNone(es.try_paged_sdpa_decode(q, kc, vc, ip, ix, lpl, ps, "NHD"))

        qf, kcf, vcf, kn, vn, bt, seq32 = self._make_fa_inputs(b=2, hq=16, hkv=4, d=64, seed=402)
        qe = qf.squeeze(1)
        self.assertIsNone(es.try_kv_append_and_paged_decode(qe, kcf, vcf, kn, vn, bt.to(torch.int64), seq32, 16, None))
        self.assertIsNone(es.try_kv_append_and_paged_decode(qe, kcf, vcf, kn, vn, bt, seq32.to(torch.int64), 16, None))
        self.assertIsNone(es.try_kv_append_and_paged_decode(qe, kcf, vcf, kn, vn, bt, seq32, 16, 0.0))
        self.assertIsNone(es.try_kv_append_and_paged_decode(qe, kcf, vcf, kn, vn, bt, seq32, 16, -0.5))
        kn_nc = kn.repeat_interleave(2, dim=2)[:, :, ::2, :]
        self.assertFalse(kn_nc.is_contiguous())
        self.assertIsNone(es.try_kv_append_and_paged_decode(qe, kcf, vcf, kn_nc, vn, bt, seq32, 16, None))
        with patch.object(es, "_DECODE_FAST_PATH_MODE", "off"):
            self.assertIsNone(es.try_kv_append_and_paged_decode(qe, kcf, vcf, kn, vn, bt, seq32, 16, None))

    def test_08_fa_flash_attn_with_kvcache_bit_exact_out_and_kv_cache(self):
        torch = self.torch
        cases = [
            (8, 32, 8, 128, 16, 1024, 1),
            (1, 32, 8, 128, 16, 1024, 1),
            (4, 16, 4, 64, 8, 512, 1),
            (2, 32, 8, 64, 16, 768, 2),
        ]
        for idx, (b, hq, hkv, d, ps, sl, sk_new) in enumerate(cases):
            q, kc0, vc0, kn, vn, bt, seq32 = self._make_fa_inputs(b=b, hq=hq, hkv=hkv, d=d, ps=ps, seq_len=sl, sk_new=sk_new, seed=500 + idx)
            kc_ref, vc_ref = kc0.clone(), vc0.clone()
            with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "off"):
                out_ref = self.fa_shim.flash_attn_with_kvcache(
                    q, kc_ref, vc_ref, k=kn, v=vn, cache_seqlens=seq32, block_table=bt, causal=True
                )
            self.assertIsNotNone(out_ref)
            torch.xpu.synchronize()

            for mode in ("auto", "replay", "direct"):
                kc_t, vc_t = kc0.clone(), vc0.clone()
                with patch.object(self.es, "_DECODE_FAST_PATH_MODE", mode):
                    out_t = self.fa_shim.flash_attn_with_kvcache(
                        q, kc_t, vc_t, k=kn, v=vn, cache_seqlens=seq32, block_table=bt, causal=True
                    )
                self.assertIsNotNone(out_t)
                torch.xpu.synchronize()
                self.assertEqual(tuple(out_t.shape), (b, 1, hq, d))
                self.assertTrue(torch.equal(out_t, out_ref), f"FA out mismatch case={idx} mode={mode}")
                self.assertTrue(torch.equal(kc_t, kc_ref), f"FA k_cache mismatch case={idx} mode={mode}")
                self.assertTrue(torch.equal(vc_t, vc_ref), f"FA v_cache mismatch case={idx} mode={mode}")

        # Multi-step incremental decode (seq lens updated in new tensor and same tensor in-place)
        q, kc0, vc0, kn, vn, bt, seq0 = self._make_fa_inputs(b=4, hq=16, hkv=4, d=128, ps=16, seq_len=300, seed=599)
        kc_a, vc_a = kc0.clone(), vc0.clone()
        kc_b, vc_b = kc0.clone(), vc0.clone()
        seq_a = seq0.clone()
        seq_b = seq0.clone()
        outs_a, outs_b = [], []
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "off"):
            for step in range(5):
                out_a = self.fa_shim.flash_attn_with_kvcache(q, kc_a, vc_a, k=kn, v=vn, cache_seqlens=seq_a, block_table=bt, causal=True)
                outs_a.append(out_a)
                seq_a.add_(1)
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "auto"):
            for step in range(5):
                out_b = self.fa_shim.flash_attn_with_kvcache(q, kc_b, vc_b, k=kn, v=vn, cache_seqlens=seq_b, block_table=bt, causal=True)
                self.assertIsNotNone(out_b)
                outs_b.append(out_b)
                seq_b.add_(1)
        torch.xpu.synchronize()
        for step in range(5):
            self.assertTrue(torch.equal(outs_a[step], outs_b[step]), f"multi-step out mismatch step={step}")
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(kc_a, kc_b))
        self.assertTrue(torch.equal(vc_a, vc_b))

    def test_09_fa_non_envelope_falls_back_and_matches_legacy(self):
        torch = self.torch
        q, kc0, vc0, kn, vn, bt, seq32 = self._make_fa_inputs(b=2, hq=16, hkv=4, d=64, ps=16, seq_len=256, seed=601)

        def run_pair(mode, **kw):
            kc = kc0.clone()
            vc = vc0.clone()
            with patch.object(self.es, "_DECODE_FAST_PATH_MODE", mode):
                out = self.fa_shim.flash_attn_with_kvcache(
                    q, kc, vc, k=kn, v=vn, cache_seqlens=kw.pop("cache_seqlens", seq32), block_table=kw.pop("block_table", bt), **kw
                )
            torch.xpu.synchronize()
            return out, kc, vc

        # int cache_seqlens
        o0, k0, v0 = run_pair("off", cache_seqlens=200)
        o1, k1, v1 = run_pair("auto", cache_seqlens=200)
        self.assertTrue(torch.equal(o0, o1) and torch.equal(k0, k1) and torch.equal(v0, v1))

        # int64 cache_seqlens
        o0, k0, v0 = run_pair("off", cache_seqlens=seq32.to(torch.int64))
        o1, k1, v1 = run_pair("replay", cache_seqlens=seq32.to(torch.int64))
        self.assertTrue(torch.equal(o0, o1) and torch.equal(k0, k1) and torch.equal(v0, v1))

        # window_size, softcap, non-contiguous block_table, return_softmax_lse
        for extra in (
            {"window_size": (64, -1)},
            {"softcap": 30.0},
            {"return_softmax_lse": True},
            {"block_table": bt.transpose(0, 1).contiguous().transpose(0, 1)},
        ):
            o0, k0, v0 = run_pair("off", **extra)
            o1, k1, v1 = run_pair("auto", **extra)
            if isinstance(o0, tuple):
                self.assertIsInstance(o1, tuple)
                self.assertTrue(torch.equal(o0[0], o1[0]))
                self.assertTrue(torch.equal(o0[1], o1[1]))
            else:
                self.assertTrue(torch.equal(o0, o1), f"out mismatch for extra={extra.keys()}")
            self.assertTrue(torch.equal(k0, k1) and torch.equal(v0, v1))

        # Truly non-contiguous block_table (column stride 2)
        bt_big = torch.cat([bt, bt], dim=1).contiguous()[:, ::2]
        self.assertFalse(bt_big.is_contiguous())
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "auto"):
            self.assertIsNone(self.es.try_kv_append_and_paged_decode(q.squeeze(1), kc0, vc0, kn, vn, bt_big, seq32, int(kc0.shape[1]), None))

    def test_10_stream_isolation_and_interleaved_streams(self):
        torch = self.torch
        s1 = torch.xpu.Stream()
        s2 = torch.xpu.Stream()
        args_a = self._make_fi_inputs(b=2, hq=16, hkv=4, d=128, seed=701)
        args_b = self._make_fi_inputs(b=2, hq=16, hkv=4, d=128, seed=702)
        ref_a = self._run_fi(*args_a, "NHD", "off")
        ref_b = self._run_fi(*args_b, "NHD", "off")
        torch.xpu.synchronize()

        ex = self.es.get_decode_replay_executor()
        outs = {}
        with patch.object(self.es, "_DECODE_FAST_PATH_MODE", "auto"):
            for it in range(6):
                with torch.xpu.stream(s1):
                    outs[("s1", it)] = self.es.try_paged_sdpa_decode(*args_a, kv_layout="NHD")
                with torch.xpu.stream(s2):
                    outs[("s2", it)] = self.es.try_paged_sdpa_decode(*args_b, kv_layout="NHD")
                outs[("s0", it)] = self.es.try_paged_sdpa_decode(*args_a, kv_layout="NHD")
            torch.xpu.synchronize()

        for it in range(6):
            self.assertIsNotNone(outs[("s1", it)])
            self.assertTrue(torch.equal(outs[("s1", it)], ref_a), f"s1 iter {it}")
            self.assertTrue(torch.equal(outs[("s2", it)], ref_b), f"s2 iter {it}")
            self.assertTrue(torch.equal(outs[("s0", it)], ref_a), f"s0 iter {it}")

        st = ex.stats()
        self.assertLessEqual(st["live_graphs"], ex._max_graphs)
        self.assertLessEqual(st["scratch_tensors_cached"], ex._max_graphs * 2)

    def test_11_fault_injection_replay_to_direct_to_legacy(self):
        es = self.es
        torch = self.torch
        args = self._make_fi_args_simple()
        ref = self._run_fi(*args, "off")
        self.assertIsNotNone(ref)

        with patch.object(es, "_DECODE_FAST_PATH_MODE", "replay"):
            out_warm = self._run_fi(*args, "replay")
        self.assertIsNotNone(out_warm)
        torch.xpu.synchronize()
        self.assertTrue(torch.equal(out_warm, ref))

        ex = es.get_decode_replay_executor()
        self.assertGreaterEqual(ex.stats()["replay_runs"], 1)

        dr = self.dr
        ex_iso = dr.DecodeChainExecutor(es, max_graphs=8)
        try:
            q, kc, vc, ip, ix, lpl, ps, layout = args
            gkey = ("iso_fi_test", 1)
            seq_s = ex_iso.get_scratch(gkey, "seq_lens", (q.shape[0],), torch.int32, q.device)
            out = torch.empty_like(q)
            b, hq, d = q.shape
            ps_i = int(ps)
            scale_f = float(d ** -0.5)
            vals_m = (int(ip.data_ptr()), int(lpl.data_ptr()), int(seq_s.data_ptr()), ps_i, int(b))
            vals_p = (int(q.data_ptr()), int(kc.data_ptr()), int(vc.data_ptr()), int(out.data_ptr()), int(seq_s.data_ptr()), int(ip.data_ptr()), int(ix.data_ptr()), ps_i, 0, int(hq), int(kc.shape[2]), scale_f)
            stem = "paged_decode_f16_d128"
            nodes = [("seq_lens_from_csr", (b + 63) // 64, vals_m), (stem, b * hq, vals_p)]

            def fb_into(target):
                v0 = (int(ip.data_ptr()), int(lpl.data_ptr()), int(seq_s.data_ptr()), ps_i, int(b))
                v1 = (int(q.data_ptr()), int(kc.data_ptr()), int(vc.data_ptr()), int(target.data_ptr()), int(seq_s.data_ptr()), int(ip.data_ptr()), int(ix.data_ptr()), ps_i, 0, int(hq), int(kc.shape[2]), scale_f)
                return bool(es._launch("seq_lens_from_csr", (b + 63) // 64, v0, int(ip.data_ptr()), torch)) and bool(es._launch(stem, b * hq, v1, int(q.data_ptr()), torch))

            # Warm graph (create_graph pre-records nodes)
            self.assertTrue(ex_iso.execute(gkey, nodes=nodes, scratch_tensors=(seq_s,), mode="replay", is_immediate_stream=True, device_index=0, fallback_fn=lambda: False))
            torch.xpu.synchronize()
            self.assertTrue(torch.equal(out, ref))
            g = list(ex_iso._graphs.values())[0][0]

            # 1) Replay fails -> direct _submit tier succeeds
            d_before = ex_iso.stats()["direct_runs"]
            with patch.object(g, "run", return_value=False):
                ok_d = ex_iso.execute(gkey, nodes=nodes, scratch_tensors=(seq_s,), mode="replay", is_immediate_stream=True, device_index=0, fallback_fn=lambda: False)
            torch.xpu.synchronize()
            self.assertTrue(ok_d)
            self.assertEqual(ex_iso.stats()["direct_runs"], d_before + 1)
            self.assertTrue(torch.equal(out, ref))

            # 2) Replay fails AND direct _submit fails -> legacy _launch fallback_fn succeeds
            self.assertTrue(ex_iso.execute(gkey, nodes=nodes, scratch_tensors=(seq_s,), mode="replay", is_immediate_stream=True, device_index=0, fallback_fn=lambda: False))
            live_g = list(ex_iso._graphs.values())[0][0]
            fd = ex_iso._fd
            self.assertIsNotNone(fd)
            out3 = torch.empty_like(q)
            with patch.object(live_g, "run", return_value=False), patch.object(fd, "_submit", return_value=False):
                ok_l = ex_iso.execute(gkey, nodes=nodes, scratch_tensors=(seq_s,), mode="replay", is_immediate_stream=True, device_index=0, fallback_fn=lambda: fb_into(out3))
            torch.xpu.synchronize()
            self.assertTrue(ok_l)
            self.assertGreaterEqual(ex_iso.stats()["legacy_fallback_runs"], 1)
            self.assertTrue(torch.equal(out3, ref))
        finally:
            ex_iso.close()

    def test_12_bounded_eviction_on_real_replay_and_close(self):
        torch = self.torch
        dr = self.dr
        es = self.es
        ex_small = dr.DecodeChainExecutor(es, max_graphs=3)
        try:
            q, kc, vc, ip, ix, lpl, ps = self._make_fi_inputs(b=2, hq=16, hkv=4, d=64, ps=16, pps=32, seed=801)
            ref = self._run_fi(q, kc, vc, ip, ix, lpl, ps, "NHD", "off")
            b, hq, d = q.shape
            for k in range(7):
                gkey = ("evict_gpu", k)
                seq_s = ex_small.get_scratch(gkey, "seq_lens", (b,), torch.int32, q.device)
                out = torch.empty((b, hq, d), dtype=torch.float16, device=q.device)
                v0 = (int(ip.data_ptr()), int(lpl.data_ptr()), int(seq_s.data_ptr()), int(ps), int(b))
                v1 = (int(q.data_ptr()), int(kc.data_ptr()), int(vc.data_ptr()), int(out.data_ptr()), int(seq_s.data_ptr()), int(ip.data_ptr()), int(ix.data_ptr()), int(ps), 0, int(hq), int(kc.shape[2]), float(d ** -0.5))
                stem = "paged_decode_f16_d64"
                nodes = [("seq_lens_from_csr", (b + 63) // 64, v0), (stem, b * hq, v1)]

                def fb(_v0=v0, _v1=v1, _stem=stem, _b=b, _hq=hq):
                    return bool(es._launch("seq_lens_from_csr", (_b + 63) // 64, _v0, int(ip.data_ptr()), torch)) and bool(es._launch(_stem, _b * hq, _v1, int(q.data_ptr()), torch))

                ok = ex_small.execute(gkey, nodes=nodes, scratch_tensors=(seq_s,), mode="replay", is_immediate_stream=True, device_index=0, fallback_fn=fb)
                self.assertTrue(ok)
                torch.xpu.synchronize()
                self.assertTrue(torch.equal(out, ref), f"eviction loop mismatch k={k}")
            self.assertLessEqual(ex_small.stats()["live_graphs"], 3)
            self.assertGreaterEqual(ex_small.stats()["graphs_evicted_closed"], 4)
        finally:
            ex_small.close()
            ex_small.close()
        self.assertEqual(ex_small.stats()["live_graphs"], 0)

    def test_13_zero_internal_exceptions_on_positive_fast_paths_and_no_torch_subprocess(self):
        es = self.es
        torch = self.torch
        args = self._make_fi_args_simple()
        qf, kcf, vcf, kn, vn, bt, seq32 = self._make_fa_inputs(b=4, hq=32, hkv=8, d=128, ps=16, seed=901)
        exc_before = int(es._STAT["internal_exceptions"])
        for mode in ("auto", "replay", "direct", "auto", "replay"):
            self.assertIsNotNone(self._run_fi(*args, mode))
            with patch.object(es, "_DECODE_FAST_PATH_MODE", mode):
                pair = es.try_kv_append_and_paged_decode(qf.squeeze(1), kcf, vcf, kn, vn, bt, seq32, 16, None)
            self.assertIsNotNone(pair)
        torch.xpu.synchronize()
        self.assertEqual(int(es._STAT["internal_exceptions"]), exc_before)

        env = dict(os.environ)
        env["CUDA_A770_DISABLE"] = "1"
        env["PYTHONPATH"] = str(ROOT / "python")
        env.pop("PYTHONHOME", None)
        code = (
            "import sys; from cuda_a770.shims import decode_replay as dr;"
            "assert 'torch' not in sys.modules, 'torch imported at module load';"
            "print('GPU_CHILD_NO_TORCH_OK')"
        )
        p = subprocess.run([sys.executable, "-B", "-c", code], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertIn("GPU_CHILD_NO_TORCH_OK", p.stdout)


    def test_14_ur_immediate_command_lists_env_on_and_off_children(self):
        for flag in ("1", "0"):
            env = dict(os.environ)
            env["CUDA_A770_DISABLE"] = "1"
            env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = flag
            env["CUDA_A770_LAYERB_L0_DLL"] = os.environ.get("CUDA_A770_LAYERB_L0_DLL", r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll")
            env["CUDA_A770_ESIMD_NATIVE_LAUNCH"] = "1"
            env["CUDA_A770_ESIMD_KERNEL_DIR"] = str(KERNEL_DIR)
            env["PYTHONPATH"] = str(ROOT / "python")
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            env["PYTHONUTF8"] = "1"
            env.pop("PYTHONHOME", None)
            p = subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--child-imm"],
                env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240,
            )
            self.assertEqual(p.returncode, 0, f"UR_L0_USE_IMMEDIATE_COMMANDLISTS={flag}:\n{(p.stdout or '')[-400:]}\n{(p.stderr or '')[-1600:]}")
            self.assertIn("CHILD_IMM_OK", p.stdout)


def _child_imm_main():
    import torch
    for _k in list(sys.modules):
        if _k == "cuda_a770" or _k.startswith("cuda_a770."):
            del sys.modules[_k]
    sys.path.insert(0, str(ROOT / "python"))
    from cuda_a770.shims import decode_replay as dr  # noqa: F401
    from cuda_a770.shims import esimd_l0 as es
    from cuda_a770.shims import flash_attn_shim as fa_shim
    from cuda_a770.shims import flashinfer_shim as fi_shim

    assert str(Path(es.__file__).resolve()).startswith(str(ROOT.resolve())), es.__file__
    torch.manual_seed(777)
    torch.xpu.init()
    assert es._native_lib() is not None
    _q, _c, _n, is_imm = es._rt()._stream_info(torch)
    exc0 = int(es._STAT["internal_exceptions"])

    b, hq, hkv, d, ps, seq_len = 4, 32, 8, 128, 16, 512
    pps = seq_len // ps
    tp = b * pps
    kc = torch.randn(tp, ps, hkv, d, device="xpu", dtype=torch.float16)
    vc = torch.randn(tp, ps, hkv, d, device="xpu", dtype=torch.float16)
    ip = torch.arange(0, (b + 1) * pps, pps, device="xpu", dtype=torch.int32)
    ix = torch.arange(tp, device="xpu", dtype=torch.int32)
    lpl = torch.full((b,), ps, device="xpu", dtype=torch.int32)
    qd = torch.randn(b, hq, d, device="xpu", dtype=torch.float16)
    ws = torch.empty(1024 * 1024, device="xpu", dtype=torch.uint8)
    w = fi_shim.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD")
    w.plan(ip, ix, lpl, hq, hkv, d, ps)

    with patch.object(es, "_DECODE_FAST_PATH_MODE", "off"):
        ref_fi = w.run(qd, (kc, vc))
    torch.xpu.synchronize()

    q_fa = qd.unsqueeze(1)
    kn = torch.randn(b, 1, hkv, d, device="xpu", dtype=torch.float16)
    vn = torch.randn(b, 1, hkv, d, device="xpu", dtype=torch.float16)
    bt = ix.view(b, pps)
    seq_fa = torch.full((b,), seq_len - 1, device="xpu", dtype=torch.int32)

    kc0, vc0 = kc.clone(), vc.clone()
    with patch.object(es, "_DECODE_FAST_PATH_MODE", "off"):
        ref_fa = fa_shim.flash_attn_with_kvcache(q_fa, kc0, vc0, k=kn, v=vn, cache_seqlens=seq_fa, block_table=bt, causal=True)
    torch.xpu.synchronize()

    ex = es.get_decode_replay_executor()
    with patch.object(es, "_DECODE_FAST_PATH_MODE", "auto"):
        r0 = ex.stats()["replay_runs"]
        d0 = ex.stats()["direct_runs"]
        for _ in range(6):
            o_fi = w.run(qd, (kc, vc))
            kc1, vc1 = kc.clone(), vc.clone()
            o_fa = fa_shim.flash_attn_with_kvcache(q_fa, kc1, vc1, k=kn, v=vn, cache_seqlens=seq_fa, block_table=bt, causal=True)
            torch.xpu.synchronize()
            assert torch.equal(o_fi, ref_fi), "child FI mismatch"
            assert torch.equal(o_fa, ref_fa), "child FA out mismatch"
            assert torch.equal(kc1, kc0) and torch.equal(vc1, vc0), "child KV cache mismatch"
        assert ex.stats()["replay_runs"] > r0 or ex.stats()["direct_runs"] > d0

    with patch.object(es, "_DECODE_FAST_PATH_MODE", "replay"):
        kc2, vc2 = kc.clone(), vc.clone()
        o_fi_r = w.run(qd, (kc, vc))
        o_fa_r = fa_shim.flash_attn_with_kvcache(q_fa, kc2, vc2, k=kn, v=vn, cache_seqlens=seq_fa, block_table=bt, causal=True)
        torch.xpu.synchronize()
        assert torch.equal(o_fi_r, ref_fi) and torch.equal(o_fa_r, ref_fa)
        assert torch.equal(kc2, kc0) and torch.equal(vc2, vc0)

    assert int(es._STAT["internal_exceptions"]) == exc0, "internal exceptions in child"
    print(f"CHILD_IMM_OK UR_L0_USE_IMMEDIATE_COMMANDLISTS={os.environ.get('UR_L0_USE_IMMEDIATE_COMMANDLISTS')} is_imm={is_imm}")


if __name__ == "__main__":
    if "--child-imm" in sys.argv:
        _child_imm_main()
        sys.exit(0)
    unittest.main()
