r"""A770 GDN BTHD fused prep ESIMD lab (one launch -> five head-first FP32 buffers).

Run from worktree root under gpu_lock with xpu-daily and deployed layerb_l0 DLL:
    python -B -X utf8 -m unittest discover -s tests/esimd_bridge -p test_gdn_prep_bthd_f32_lab.py -v

Lab only: builds into G:\xluda-esimd\kernels_lab\gdn_prep_bthd_f32_lab (not
kernels_dg2, not registered in _KERNEL_SPECS, production stems stay 43).
Reference oracle is ssm_shim._gdr_prep_inputs from the deployed mirror
(python/ unchanged). Benchmark layers are labeled explicitly:
  (A) production public wrapper fused_recurrent_gated_delta_rule wall ms;
  (B) Python helper lab wrapper (1 native prep launch + production try_gdn
      wrapper + output layout cast) wall ms on the same 3w10it boundary;
  (C) prep-only pipelined launch loop wall (100 queued native launches, 1 sync)
      vs ssm_shim._gdr_prep_inputs pipelined loop (50 queued iterations, 1 sync).
"""
import ctypes as C
import hashlib
import importlib.util
from pathlib import Path
import statistics
import subprocess
import sys
import time
import unittest


ROOT = Path(__file__).resolve().parents[2]
STEM = "gdn_prep_bthd_f32_lab"
SOURCE = ROOT / "src" / "esimd_kernels" / (STEM + ".cpp")
LAB = Path(r"G:\xluda-esimd\kernels_lab") / STEM
SPEC_SIG = "p" * 10 + "i" * 7 + "fi"
SPEC_BX = 32


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def ensure_compiled() -> Path:
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    stamp = LAB / "source.sha256"
    binary = LAB / (STEM + ".zebin")
    if binary.is_file() and stamp.is_file() and stamp.read_text("ascii").strip() == digest:
        return binary

    LAB.mkdir(parents=True, exist_ok=True)
    tc = _load("_gdn_prep_tools", ROOT / "scripts" / "build_esimd_kernels.py")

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


def _bench_ms(fn, device, warmup=3, iters=10, batches=21):
    vals = []
    for _ in range(batches):
        for _ in range(warmup):
            fn()
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.xpu.synchronize()
        vals.append((time.perf_counter() - t0) * 1000.0 / max(1, iters))
    return round(statistics.median(vals), 6)


class TestGdnPrepBthdF32Lab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob = ensure_compiled().read_bytes()
        global torch
        import torch as _torch

        torch = _torch
        import os
        os.environ["CUDA_A770_LAYERB_L0_DLL"] = (
            r"C:\Users\swh\AppData\Local\cuda-a770\bin\cuda_a770_layerb_l0.dll"
        )
        sys.path.insert(0, r"C:\Users\swh\AppData\Local\cuda-a770\python")
        from cuda_a770.shims import esimd_l0 as es
        from cuda_a770.shims import ssm_shim
        cls.ssm = ssm_shim
        cls.es_l0 = es
        cls.lib = es._native_lib()
        if cls.lib is None:
            raise RuntimeError(es._NATIVE_LIB_ERROR)
        cls.lib.a770_lb_get_stats.argtypes = [C.POINTER(_Stats)]
        cls.lib.a770_lb_get_stats.restype = None
        sample = torch.empty(1, dtype=torch.float32, device="xpu")
        rt = es._rt()
        if rt is None:
            raise RuntimeError("Could not initialize Level Zero runtime")
        _, ze_ctx, _, _ = rt._stream_info(torch)
        ze_dev = rt._device_for_context(ze_ctx, sample.data_ptr())
        sizes = {"p": 8, "i": 4, "f": 4}
        size_array = (C.c_uint32 * len(SPEC_SIG))(*(sizes[ch] for ch in SPEC_SIG))
        status = C.c_int32()
        handle = cls.lib.a770_lb_create_kernel(
            ze_ctx, ze_dev, C.create_string_buffer(blob), len(blob), None,
            size_array, len(SPEC_SIG), SPEC_BX, C.byref(status),
        )
        if not handle or status.value:
            raise RuntimeError(f"create_kernel rc={status.value} {cls.lib.a770_lb_get_last_error()!r}")
        cls.kernel = C.c_void_p(handle)
        cls.addClassCleanup(cls.lib.a770_lb_destroy_kernel, cls.kernel)
        base = cls.lib.a770_lb_arg_storage(cls.kernel)
        if not base:
            raise RuntimeError("Missing native argument storage")
        types = {"p": C.c_uint64, "i": C.c_int32, "f": C.c_float}
        cls.args = []
        for i, ch in enumerate(SPEC_SIG):
            offset = C.c_uint32()
            if cls.lib.a770_lb_arg_offset(cls.kernel, i, C.byref(offset)) != 0:
                raise RuntimeError(f"Missing native arg {i}")
            cls.args.append(types[ch].from_address(base + offset.value))

        cls.lib.a770_lb_kernel_properties.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.POINTER(C.c_uint32), C.POINTER(C.c_uint32)]
        cls.lib.a770_lb_kernel_properties.restype = C.c_uint64
        cls.lib.a770_lb_launch.argtypes = [C.c_void_p, C.c_void_p, C.c_uint32]
        cls.lib.a770_lb_launch.restype = C.c_int32

    def setUp(self):
        local, private, spill = C.c_uint32(), C.c_uint32(), C.c_uint32()
        num_args = self.lib.a770_lb_kernel_properties(
            self.kernel, C.byref(local), C.byref(private), C.byref(spill),
        )
        self.assertEqual(num_args, len(SPEC_SIG))
        self.assertEqual(spill.value, 0)
        self.assertGreaterEqual(local.value, 256)
        self.assertLessEqual(local.value, 4096)
        self.properties = f"num_args={num_args} local={local.value} spill={spill.value}"
        self.gen = torch.Generator().manual_seed(20270102)
        self.before = self._stats()
        self.launches = 0
        self.allow_external_native = False

    def _stats(self):
        s = _Stats()
        self.lib.a770_lb_get_stats(C.byref(s))
        return s

    def tearDown(self):
        after = self._stats()
        self.assertGreater(self.launches, 0)
        if self.allow_external_native:
            self.assertGreaterEqual(after.native - self.before.native, self.launches)
        else:
            self.assertEqual(after.native - self.before.native, self.launches)
        self.assertEqual(after.errors_total, self.before.errors_total)

    def _inputs(self, B, T, Hq, Hv, Hg, K, V, dtype=None):
        if dtype is None:
            dtype = torch.float32
        q = torch.randn((B, T, Hq, K), generator=self.gen).to("xpu", dtype=torch.float32)
        k = torch.randn((B, T, Hq, K), generator=self.gen).to("xpu", dtype=torch.float32)
        v = (torch.randn((B, T, Hv, V), generator=self.gen) * 0.5).to("xpu", dtype=torch.float32)
        g = (-torch.rand((B, T, Hg), generator=self.gen) * 0.3).to("xpu", dtype=torch.float32)
        beta = torch.sigmoid(torch.randn((B, T, Hg), generator=self.gen)).to("xpu", dtype=torch.float32)
        if dtype != torch.float32:
            q, k, v, g, beta = (t.to(dtype) for t in (q, k, v, g, beta))
        return q, k, v, g, beta

    def _launch_prep_into(self, q, k, v, g, beta, qh, kh, vh, gh, bh, scale, flags):
        B, T, Hq, K = q.shape
        Hv = vh.shape[1]
        V = vh.shape[-1]
        Hg = g.shape[-1]
        inp_t = []
        for t in (q, k, v, g, beta):
            tc = t.to(dtype=torch.float32).contiguous()
            inp_t.append(tc)
        qc, kc, vc, gc, bc = inp_t
        outs = (qh, kh, vh, gh, bh)
        for o in outs:
            self.assertTrue(o.is_contiguous() and o.dtype == torch.float32 and o.device.type == "xpu")
        vals = (
            qc.data_ptr(), kc.data_ptr(), vc.data_ptr(), gc.data_ptr(), bc.data_ptr(),
            qh.data_ptr(), kh.data_ptr(), vh.data_ptr(), gh.data_ptr(), bh.data_ptr(),
            B, T, Hq, Hv, Hg, K, V, float(scale), int(flags),
        )
        self.assertEqual(len(vals), len(self.args))
        for slot, val in zip(self.args, vals, strict=True):
            slot.value = val
        queue = C.c_void_p(torch.xpu.current_stream().sycl_queue)
        gx = B * Hv * T
        rc = self.lib.a770_lb_launch(queue, self.kernel, gx)
        if rc:
            self.fail(f"launch rc={rc} {self.lib.a770_lb_get_last_error()!r}")
        self.launches += 1

    def _prep_lab_tensors(self, q, k, v, g, beta, scale=None, use_l2=True, head_first=False):
        if g.ndim == 4 and g.shape[-1] == 1:
            g = g.squeeze(-1)
        if beta.ndim == 4 and beta.shape[-1] == 1:
            beta = beta.squeeze(-1)
        B = q.shape[0]
        T = q.shape[2] if head_first else q.shape[1]
        Hq = q.shape[1] if head_first else q.shape[2]
        Hv = v.shape[1] if head_first else v.shape[2]
        Hg = g.shape[1] if head_first else g.shape[2]
        K = q.shape[-1]
        V = v.shape[-1]
        if scale is None:
            scale = K ** -0.5
        def to_bthd_fp32(t):
            tc = t.transpose(1, 2) if head_first else t
            return tc.to(dtype=torch.float32).contiguous()
        qb_in = to_bthd_fp32(q)
        kb_in = to_bthd_fp32(k)
        vb_in = to_bthd_fp32(v)
        gb_in = to_bthd_fp32(g).view(B, T, Hg)
        bb_in = to_bthd_fp32(beta).view(B, T, Hg)
        qh = torch.empty((B, Hv, T, K), dtype=torch.float32, device=q.device)
        kh = torch.empty((B, Hv, T, K), dtype=torch.float32, device=q.device)
        vh = torch.empty((B, Hv, T, V), dtype=torch.float32, device=q.device)
        gh = torch.empty((B, Hv, T), dtype=torch.float32, device=q.device)
        bh = torch.empty((B, Hv, T), dtype=torch.float32, device=q.device)
        flags = 1 if use_l2 else 0
        self._launch_prep_into(qb_in, kb_in, vb_in, gb_in, bb_in, qh, kh, vh, gh, bh, scale, flags)
        return qh, kh, vh, gh, bh, float(scale)

    def _ref_prep(self, q, k, v, g, beta, scale, use_l2, head_first=False):
        return self.ssm._gdr_prep_inputs(q, k, v, g, beta, scale, use_l2, head_first)

    def _assert_prep_close(self, got, ref, rtol=2e-4, atol=1e-5):
        names = ("qh", "kh", "vh", "gh", "bh")
        for n, g, r in zip(names, got[:5], ref[:5], strict=True):
            self.assertEqual(g.shape, r.shape, f"{n} shape mismatch {g.shape} vs {r.shape}")
            max_diff = float((g.float() - r.float()).abs().max().item())
            self.assertLess(max_diff, atol, f"{n} max abs diff {max_diff} >= {atol} (props {self.properties})")
            torch.testing.assert_close(g.float(), r.float(), rtol=rtol, atol=atol)

    def test_canonical_matches_prep(self):
        q, k, v, g, beta = self._inputs(2, 70, 4, 4, 4, 16, 20)
        scale = 16 ** -0.5
        ref = self._ref_prep(q, k, v, g, beta, scale, True, False)
        got = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
        self._assert_prep_close(got, ref, rtol=2e-4, atol=2e-5)

    def test_l2_flag_off_matches_prep(self):
        q, k, v, g, beta = self._inputs(2, 17, 4, 4, 4, 32, 12)
        scale = 32 ** -0.5
        ref = self._ref_prep(q, k, v, g, beta, scale, False, False)
        got = self._prep_lab_tensors(q, k, v, g, beta, scale, False, False)
        self._assert_prep_close(got, ref, rtol=2e-4, atol=2e-5)

    def test_head_dim_tail_grid(self):
        for K, V in ((1, 1), (7, 5), (15, 20), (31, 33), (32, 64), (33, 17), (63, 63), (64, 64)):
            with self.subTest(K=K, V=V):
                q, k, v, g, beta = self._inputs(1, 9, 2, 2, 2, K, V)
                scale = K ** -0.5
                ref = self._ref_prep(q, k, v, g, beta, scale, True, False)
                got = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
                self._assert_prep_close(got, ref)

    def test_odd_batch_and_sequence_lengths(self):
        for B, T in ((1, 1), (3, 1), (2, 3), (3, 19), (1, 137)):
            with self.subTest(B=B, T=T):
                q, k, v, g, beta = self._inputs(B, T, 4, 4, 4, 24, 28)
                scale = 24 ** -0.5
                ref = self._ref_prep(q, k, v, g, beta, scale, True, False)
                got = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
                self._assert_prep_close(got, ref)

    def test_gqa_head_repeat_mapping(self):
        # Hq=Hk=2, Hv=4 or 8, Hg in {Hq, Hv}
        for Hq, Hv, Hg in ((2, 4, 2), (2, 4, 4), (2, 8, 2), (2, 8, 8), (1, 4, 1), (4, 8, 4)):
            with self.subTest(Hq=Hq, Hv=Hv, Hg=Hg):
                q, k, v, g, beta = self._inputs(2, 11, Hq, Hv, Hg, 16, 24)
                scale = 16 ** -0.5
                ref = self._ref_prep(q, k, v, g, beta, scale, True, False)
                got = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
                self._assert_prep_close(got, ref)

    def test_fp16_input_precision(self):
        q, k, v, g, beta = self._inputs(2, 21, 4, 4, 4, 16, 16, dtype=torch.float16)
        scale = 16 ** -0.5
        ref = self._ref_prep(q, k, v, g, beta, scale, True, False)
        got = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
        self._assert_prep_close(got, ref, rtol=3e-4, atol=2e-5)

    def test_zero_rows_and_extreme_scales(self):
        q, k, v, g, beta = self._inputs(2, 10, 4, 4, 4, 16, 16)
        q[0, :, 0, :] = 0.0
        k[:, :, 1, :] = 0.0
        q[1, 3, :, :] *= 1e4
        q[1, 5, :, :] *= 1e-4
        scale = 1.0
        ref = self._ref_prep(q, k, v, g, beta, scale, True, False)
        got = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
        self._assert_prep_close(got, ref, rtol=5e-4, atol=1e-5)
        self.assertTrue(torch.isfinite(got[0]).all())

    def test_noncontiguous_input_views(self):
        q0, k0, v0, g0, b0 = self._inputs(2, 40, 4, 4, 4, 16, 20)
        # Slice time to get non-contiguous BTHD views
        q = q0[:, ::2, :, :]
        k = k0[:, ::2, :, :]
        v = v0[:, ::2, :, :]
        g = g0[:, ::2, :]
        beta = b0[:, ::2, :]
        self.assertFalse(q.is_contiguous())
        scale = 16 ** -0.5
        ref = self._ref_prep(q, k, v, g, beta, scale, True, False)
        got = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
        self._assert_prep_close(got, ref)

    def test_head_first_true_matches_prep(self):
        B, T, H, K, V = 2, 19, 4, 16, 12
        q, k, v, g, beta = self._inputs(B, T, H, H, H, K, V)
        qh_in, kh_in, vh_in = (t.transpose(1, 2).contiguous() for t in (q, k, v))
        gh_in, bh_in = g.transpose(1, 2).contiguous(), beta.transpose(1, 2).contiguous()
        scale = K ** -0.5
        ref = self._ref_prep(qh_in, kh_in, vh_in, gh_in, bh_in, scale, True, True)
        got = self._prep_lab_tensors(qh_in, kh_in, vh_in, gh_in, bh_in, scale, True, True)
        self._assert_prep_close(got, ref)

    def test_g_beta_4d_singleton_last_dim(self):
        B, T, H, K, V = 2, 15, 4, 16, 20
        q, k, v, g, beta = self._inputs(B, T, H, H, H, K, V)
        g4 = g.unsqueeze(-1)
        b4 = beta.unsqueeze(-1)
        scale = K ** -0.5
        ref = self._ref_prep(q, k, v, g4, b4, scale, True, False)
        got = self._prep_lab_tensors(q, k, v, g4, b4, scale, True, False)
        self._assert_prep_close(got, ref)

    def test_output_tail_sentinel_untouched(self):
        B, T, H, K, V = 2, 7, 4, 16, 20
        q, k, v, g, beta = self._inputs(B, T, H, H, H, K, V)
        scale = 16 ** -0.5
        gh_full = torch.full((B * H * T + 16,), -12345.0, device="xpu", dtype=torch.float32)
        bh_full = torch.full((B * H * T + 16,), -12345.0, device="xpu", dtype=torch.float32)
        qh = torch.empty((B, H, T, K), device="xpu", dtype=torch.float32)
        kh = torch.empty((B, H, T, K), device="xpu", dtype=torch.float32)
        vh = torch.empty((B, H, T, V), device="xpu", dtype=torch.float32)
        gh = gh_full[:B * H * T].view(B, H, T)
        bh = bh_full[:B * H * T].view(B, H, T)
        self._launch_prep_into(q, k, v, g, beta, qh, kh, vh, gh, bh, scale, 1)
        torch.xpu.synchronize()
        self.assertTrue((gh_full[B * H * T:] == -12345.0).all().item())
        self.assertTrue((bh_full[B * H * T:] == -12345.0).all().item())
        self.assertTrue(torch.isfinite(gh).all())

    def test_handle_reuse_200_launches(self):
        B, T, H, K, V = 2, 13, 4, 16, 16
        inputs = [self._inputs(B, T, H, H, H, K, V) for _ in range(4)]
        refs = [self._ref_prep(*inp, 16 ** -0.5, True, False) for inp in inputs]
        outs = [
            (
                torch.empty((B, H, T, K), device="xpu", dtype=torch.float32),
                torch.empty((B, H, T, K), device="xpu", dtype=torch.float32),
                torch.empty((B, H, T, V), device="xpu", dtype=torch.float32),
                torch.empty((B, H, T), device="xpu", dtype=torch.float32),
                torch.empty((B, H, T), device="xpu", dtype=torch.float32),
            )
            for _ in range(4)
        ]
        scale = 16 ** -0.5
        for step in range(200):
            idx = step % 4
            q, k, v, g, beta = inputs[idx]
            self._launch_prep_into(q, k, v, g, beta, *outs[idx], scale, 1)
        torch.xpu.synchronize()
        for idx in range(4):
            self._assert_prep_close(outs[idx] + (scale,), refs[idx], rtol=2e-4, atol=2e-5)

    def test_nondefault_stream(self):
        q, k, v, g, beta = self._inputs(2, 31, 4, 4, 4, 16, 16)
        ref = self._ref_prep(q, k, v, g, beta, 16 ** -0.5, True, False)
        s = torch.xpu.Stream()
        with torch.xpu.stream(s):
            got = self._prep_lab_tensors(q, k, v, g, beta, 16 ** -0.5, True, False)
            s.synchronize()
        self._assert_prep_close(got, ref)

    def test_end_to_end_gdn_parity(self):
        self.allow_external_native = True
        B, T, H, K, V = 2, 70, 4, 16, 20
        q, k, v, g, beta = self._inputs(B, T, H, H, H, K, V)
        scale = K ** -0.5
        ref_out, _ = self.ssm.fused_recurrent_gated_delta_rule(
            q, k, v, g, beta, scale=scale, use_qk_l2norm_in_kernel=True, head_first=False
        )
        # Lab prep -> production GDN wrapper
        def lab_public():
            qh, kh, vh, gh, bh, _ = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
            pair = self.es_l0.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=None, output_final_state=False)
            self.assertIsNotNone(pair)
            out = pair[0].to(q.dtype)
            return self.ssm._from_head_first(out, False)

        lab_out = lab_public()
        err = float((lab_out.float() - ref_out.float()).abs().max().item())
        print(f"\n  end-to-end GDN lab vs production max_abs_err={err:.3e} (props {self.properties})", flush=True)
        self.assertLess(err, 5e-4)

    def test_measured_wrapper_and_prep_speedup(self):
        self.allow_external_native = True
        B, T, H, K, V = 2, 70, 4, 16, 20
        q, k, v, g, beta = self._inputs(B, T, H, H, H, K, V)
        scale = K ** -0.5

        def prod_public():
            return self.ssm.fused_recurrent_gated_delta_rule(
                q, k, v, g, beta, scale=scale, use_qk_l2norm_in_kernel=True, head_first=False
            )

        def lab_public():
            qh, kh, vh, gh, bh, _ = self._prep_lab_tensors(q, k, v, g, beta, scale, True, False)
            pair = self.es_l0.try_gdn_recurrent_f32(qh, kh, vh, gh, bh, initial_state=None, output_final_state=False)
            out = pair[0].to(q.dtype)
            return self.ssm._from_head_first(out, False)

        # Prewarm handles and caches
        for _ in range(5):
            prod_public()
            lab_public()
        torch.xpu.synchronize()
        prod_ms = _bench_ms(prod_public, q.device, warmup=3, iters=10, batches=21)
        lab_ms = _bench_ms(lab_public, q.device, warmup=3, iters=10, batches=21)

        # Prep-only comparison on 50 queued calls, 1 final sync (preallocated buffers)
        prep_buf = (
            torch.empty((B, H, T, K), device="xpu", dtype=torch.float32),
            torch.empty((B, H, T, K), device="xpu", dtype=torch.float32),
            torch.empty((B, H, T, V), device="xpu", dtype=torch.float32),
            torch.empty((B, H, T), device="xpu", dtype=torch.float32),
            torch.empty((B, H, T), device="xpu", dtype=torch.float32),
        )

        def prep_loop_lab(n):
            for _ in range(n):
                self._launch_prep_into(q, k, v, g, beta, *prep_buf, scale, 1)
            torch.xpu.synchronize()

        def prep_loop_ref(n):
            for _ in range(n):
                self.ssm._gdr_prep_inputs(q, k, v, g, beta, scale, True, False)
            torch.xpu.synchronize()

        for _ in range(3):
            prep_loop_lab(5)
            prep_loop_ref(5)
        torch.xpu.synchronize()
        t0 = time.perf_counter(); prep_loop_lab(100); lab_prep_ms = (time.perf_counter() - t0) * 10.0
        t0 = time.perf_counter(); prep_loop_ref(50); ref_prep_ms = (time.perf_counter() - t0) * 20.0

        ratio = prod_ms / lab_ms if lab_ms else 0.0
        prep_ratio = ref_prep_ms / lab_prep_ms if lab_prep_ms else 0.0
        print(
            f"\n  [Wrapper layer, 3w10it median ms] prod_public={prod_ms:.4f} lab_2launch_helper={lab_ms:.4f} ratio={ratio:.2f}x\n"
            f"  [Prep-only loop wall us/call] ref_prep_chain={ref_prep_ms*1000:.1f}us lab_prep_launch={lab_prep_ms*1000:.1f}us ratio={prep_ratio:.2f}x\n"
            f"  properties: {self.properties}",
            flush=True,
        )
        self.assertLess(lab_ms, prod_ms, f"lab wrapper {lab_ms} ms should beat prod {prod_ms} ms")
