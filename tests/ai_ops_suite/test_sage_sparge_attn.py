"""Verification & benchmark suite for SageAttention & SpargeAttn XPU shims.

Tests:
1. Triton-XPU INT8 XMX (``dpas``) ``qk_int8_pv_fp16`` accuracy vs FP32 CPU ref
   (D=64, D=128, S=512, fp16 & bf16, verifying Triton INT8 backend ran) + fp8 aliases.
2. Causal + GQA (H_q=8, H_kv=2) + HND & NHD layouts + ``return_lse=True``.
3. Non-power-of-2 head dimensions: D=160 (LTX-Video) and D=96.
4. ``sageattn_varlen`` packed variable-length sequences (with & without LSE).
5. Autograd backward pass (``requires_grad=True`` on Q, K, V).
6. SpargeAttn (``spas_sage2_attn_meansim_cuda`` & ``spas_sage2_attn_meansim_topk_cuda``)
   accuracy and non-zero sparsity.
7. Latency comparison: Triton INT8 SageAttn vs XPU SDPA at S=2048 and S=4096
   (B=1, H=8, D=128, bf16 & fp16).

Usage:
    python tests/ai_ops_suite/test_sage_sparge_attn.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

# Ensure repository python/ path is importable when invoked standalone
_REPO_ROOT = Path(__file__).resolve().parents[2]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))


def _load_modules():
    """Enable cuda_a770 if present and load sageattention + spas_sage_attn modules."""
    try:
        import cuda_a770  # type: ignore[import-not-found]

        if hasattr(cuda_a770, "enable"):
            cuda_a770.enable()
    except Exception:
        pass

    from cuda_a770.shims import sage_attn_shim  # type: ignore[import-not-found]

    try:
        import sageattention  # type: ignore[import-not-found]
        import sageattention.core as sage_core  # type: ignore[import-not-found]
    except Exception:
        mods = sage_attn_shim.build_sageattention_modules()
        sageattention = mods["sageattention"]
        sage_core = mods["sageattention.core"]

    try:
        import spas_sage_attn  # type: ignore[import-not-found]
        import spas_sage_attn.core as sparge_core  # type: ignore[import-not-found]
    except Exception:
        mods = sage_attn_shim.build_spas_sage_attn_modules()
        spas_sage_attn = mods["spas_sage_attn"]
        sparge_core = mods["spas_sage_attn.core"]

    return sage_attn_shim, sageattention, sage_core, spas_sage_attn, sparge_core


def _xpu_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    raise RuntimeError("Intel XPU device is required for test_sage_sparge_attn.py")


def _sync_xpu() -> None:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        torch.xpu.synchronize()


def _ref_attention_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
):
    """Exact FP32 reference attention computed on CPU."""
    q_c = q.detach().to(device="cpu", dtype=torch.float32)
    k_c = k.detach().to(device="cpu", dtype=torch.float32)
    v_c = v.detach().to(device="cpu", dtype=torch.float32)

    if tensor_layout.upper() == "NHD":
        q_c = q_c.transpose(1, 2)
        k_c = k_c.transpose(1, 2)
        v_c = v_c.transpose(1, 2)

    _, h_q, s_q, d = q_c.shape
    _, h_kv, s_k, _ = k_c.shape
    if h_q != h_kv:
        rep = h_q // h_kv
        k_c = k_c.repeat_interleave(rep, dim=1)
        v_c = v_c.repeat_interleave(rep, dim=1)

    scale = float(sm_scale) if sm_scale is not None else (d ** -0.5)
    scores = torch.matmul(q_c, k_c.transpose(-2, -1)) * scale
    if is_causal:
        row = torch.arange(s_q).unsqueeze(1)
        col = torch.arange(s_k).unsqueeze(0)
        scores = scores.masked_fill((col > row).unsqueeze(0).unsqueeze(0), float("-inf"))

    lse = torch.logsumexp(scores, dim=-1)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v_c)
    if tensor_layout.upper() == "NHD":
        out = out.transpose(1, 2).contiguous()
    if return_lse:
        return out, lse
    return out


def _metrics_vs_ref(out: torch.Tensor, ref: torch.Tensor) -> Tuple[float, float, float]:
    out_f = out.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    ref_f = ref.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
    diff = (out_f - ref_f).abs()
    mae = float(diff.mean().item())
    max_err = float(diff.max().item())
    cos = float(F.cosine_similarity(out_f.unsqueeze(0), ref_f.unsqueeze(0), dim=-1).item())
    return cos, mae, max_err


def _set_backend(backend: str):
    prev = os.environ.get("CUDA_A770_SAGE_BACKEND")
    os.environ["CUDA_A770_SAGE_BACKEND"] = backend
    return prev


def _restore_backend(prev: Optional[str]):
    if prev is None:
        os.environ.pop("CUDA_A770_SAGE_BACKEND", None)
    else:
        os.environ["CUDA_A770_SAGE_BACKEND"] = prev


def _bench_ms(fn: Callable[[], torch.Tensor], warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    _sync_xpu()
    times: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        _sync_xpu()
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    return float(times[len(times) // 2])


def _make_block_structured_qkv(
    bsz: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    block_size: int = 32,
    num_clusters: int = 4,
    seed: int = 123,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate cluster-coherent Q/K/V mimicking video DiT / LLM block sparsity."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    n_blk = (seq_len + block_size - 1) // block_size
    centroids = torch.randn((bsz, heads, num_clusters, head_dim), generator=gen) * 3.0
    q_assign = torch.arange(n_blk) % num_clusters
    k_assign = torch.arange(n_blk) % num_clusters

    q_blk = centroids[:, :, q_assign, :].unsqueeze(3).expand(bsz, heads, n_blk, block_size, head_dim)
    k_blk = centroids[:, :, k_assign, :].unsqueeze(3).expand(bsz, heads, n_blk, block_size, head_dim)
    q = (q_blk.reshape(bsz, heads, n_blk * block_size, head_dim)[:, :, :seq_len, :]
         + torch.randn((bsz, heads, seq_len, head_dim), generator=gen) * 0.25)
    k = (k_blk.reshape(bsz, heads, n_blk * block_size, head_dim)[:, :, :seq_len, :]
         + torch.randn((bsz, heads, seq_len, head_dim), generator=gen) * 0.25)
    v = torch.randn((bsz, heads, seq_len, head_dim), generator=gen) * 0.5
    return (
        q.to(device=device, dtype=dtype),
        k.to(device=device, dtype=dtype),
        v.to(device=device, dtype=dtype),
    )


def run_suite(json_path: Optional[str] = None) -> int:
    device = _xpu_device()
    shim, sageattention, sage_core, spas_sage_attn, sparge_core = _load_modules()

    checks: List[Dict[str, Any]] = []
    metrics: Dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "sage_version": getattr(sageattention, "__version__", ""),
        "sparge_version": getattr(spas_sage_attn, "__version__", ""),
        "benchmarks": {},
    }

    def record(name: str, fn: Callable[[], Dict[str, Any]]):
        try:
            detail = fn()
            ok = bool(detail.pop("ok", True))
            checks.append({"name": name, "ok": ok, "detail": detail})
            status_tag = "PASS" if ok else "FAIL"
            print(f"[{status_tag}] {name}: {detail}")
        except Exception as exc:
            checks.append(
                {
                    "name": name,
                    "ok": False,
                    "detail": {"error": str(exc), "traceback": traceback.format_exc()[-1000:]},
                }
            )
            print(f"[FAIL] {name}: {exc}")

    # 1. Triton INT8 qk_int8_pv_fp16 accuracy (D=64, 128; fp16, bf16; S=512)
    for d in (64, 128):
        for dt in (torch.float16, torch.bfloat16):
            dt_name = "fp16" if dt == torch.float16 else "bf16"

            def _check_int8(head_dim: int = d, dtype: torch.dtype = dt, label: str = dt_name):
                prev = _set_backend("triton_int8")
                try:
                    gen = torch.Generator(device="cpu").manual_seed(42 + head_dim)
                    q = torch.randn((2, 4, 512, head_dim), generator=gen).to(device=device, dtype=dtype)
                    k = torch.randn((2, 4, 512, head_dim), generator=gen).to(device=device, dtype=dtype)
                    v = torch.randn((2, 4, 512, head_dim), generator=gen).to(device=device, dtype=dtype)

                    out = sage_core.sageattn_qk_int8_pv_fp16_triton(
                        q, k, v, tensor_layout="HND", is_causal=False, smooth_k=True
                    )
                    backend_used = shim.get_last_backend_used()
                    _sync_xpu()

                    ref = _ref_attention_cpu(q, k, v, tensor_layout="HND", is_causal=False)
                    cos, mae, max_err = _metrics_vs_ref(out, ref)
                    finite = bool(torch.isfinite(out).all().item())
                    ok = finite and (backend_used == "triton_int8") and (cos > 0.99) and (mae < 3e-2)
                    return {
                        "ok": ok,
                        "backend": backend_used,
                        "dtype": label,
                        "head_dim": head_dim,
                        "cosine_sim": round(cos, 6),
                        "mae": round(mae, 6),
                        "max_err": round(max_err, 6),
                        "finite": finite,
                    }
                finally:
                    _restore_backend(prev)

            record(f"triton_int8_d{d}_{dt_name}_s512", _check_int8)

    # 1b. FP8 entrypoints transparently route to INT8-QK / FP16-PV Triton XPU kernel
    def _check_fp8_route():
        prev = _set_backend("triton_int8")
        try:
            gen = torch.Generator(device="cpu").manual_seed(77)
            q = torch.randn((1, 4, 512, 128), generator=gen).to(device=device, dtype=torch.bfloat16)
            k = torch.randn((1, 4, 512, 128), generator=gen).to(device=device, dtype=torch.bfloat16)
            v = torch.randn((1, 4, 512, 128), generator=gen).to(device=device, dtype=torch.bfloat16)
            out1 = sage_core.sageattn_qk_int8_pv_fp8_cuda(q, k, v, tensor_layout="HND")
            b1 = shim.get_last_backend_used()
            out2 = sage_core.sageattn_qk_int8_pv_fp8_cuda_sm90(q, k, v, tensor_layout="HND")
            b2 = shim.get_last_backend_used()
            _sync_xpu()
            ref = _ref_attention_cpu(q, k, v, tensor_layout="HND")
            cos1, mae1, _ = _metrics_vs_ref(out1, ref)
            cos2, mae2, _ = _metrics_vs_ref(out2, ref)
            ok = (b1 == "triton_int8" and b2 == "triton_int8" and cos1 > 0.99 and cos2 > 0.99
                  and mae1 < 3e-2 and mae2 < 3e-2)
            return {
                "ok": ok,
                "backends": [b1, b2],
                "cos_fp8": round(cos1, 6),
                "mae_fp8": round(mae1, 6),
                "cos_sm90": round(cos2, 6),
                "mae_sm90": round(mae2, 6),
            }
        finally:
            _restore_backend(prev)

    record("fp8_routes_to_triton_int8", _check_fp8_route)

    # 2. Causal + GQA (H_q=8, H_kv=2) + HND & NHD + return_lse=True
    for layout in ("HND", "NHD"):
        def _check_gqa_causal(lay: str = layout):
            prev = _set_backend("triton_int8")
            try:
                gen = torch.Generator(device="cpu").manual_seed(99 if lay == "HND" else 101)
                if lay == "HND":
                    q = torch.randn((2, 8, 512, 128), generator=gen).to(device=device, dtype=torch.float16)
                    k = torch.randn((2, 2, 512, 128), generator=gen).to(device=device, dtype=torch.float16)
                    v = torch.randn((2, 2, 512, 128), generator=gen).to(device=device, dtype=torch.float16)
                else:
                    q = torch.randn((2, 512, 8, 128), generator=gen).to(device=device, dtype=torch.float16)
                    k = torch.randn((2, 512, 2, 128), generator=gen).to(device=device, dtype=torch.float16)
                    v = torch.randn((2, 512, 2, 128), generator=gen).to(device=device, dtype=torch.float16)

                out, lse = sageattention.sageattn(
                    q, k, v, tensor_layout=lay, is_causal=True, return_lse=True
                )
                backend_used = shim.get_last_backend_used()
                _sync_xpu()

                ref, ref_lse = _ref_attention_cpu(
                    q, k, v, tensor_layout=lay, is_causal=True, return_lse=True
                )
                cos, mae, _ = _metrics_vs_ref(out, ref)
                lse_mae = float((lse.detach().cpu().float() - ref_lse).abs().mean().item())
                finite = bool(torch.isfinite(out).all().item() and torch.isfinite(lse).all().item())
                shape_ok = tuple(out.shape) == tuple(q.shape) and tuple(lse.shape) == (2, 8, 512)
                ok = (
                    finite
                    and shape_ok
                    and backend_used == "triton_int8"
                    and cos > 0.99
                    and mae < 3e-2
                    and lse_mae < 5e-2
                )
                return {
                    "ok": ok,
                    "layout": lay,
                    "backend": backend_used,
                    "out_shape": list(out.shape),
                    "lse_shape": list(lse.shape),
                    "cosine_sim": round(cos, 6),
                    "mae": round(mae, 6),
                    "lse_mae": round(lse_mae, 6),
                }
            finally:
                _restore_backend(prev)

        record(f"gqa_causal_lse_{layout.lower()}", _check_gqa_causal)

    # 3. D=160 (LTX-Video) and D=96
    for d, dt in ((160, torch.bfloat16), (96, torch.float16)):
        def _check_non_pow2(head_dim: int = d, dtype: torch.dtype = dt):
            gen = torch.Generator(device="cpu").manual_seed(200 + head_dim)
            q = torch.randn((1, 8, 512, head_dim), generator=gen).to(device=device, dtype=dtype)
            k = torch.randn((1, 8, 512, head_dim), generator=gen).to(device=device, dtype=dtype)
            v = torch.randn((1, 8, 512, head_dim), generator=gen).to(device=device, dtype=dtype)
            out = sageattention.sageattn(q, k, v, tensor_layout="HND", is_causal=False)
            backend_used = shim.get_last_backend_used()
            _sync_xpu()
            ref = _ref_attention_cpu(q, k, v, tensor_layout="HND", is_causal=False)
            cos, mae, _ = _metrics_vs_ref(out, ref)
            finite = bool(torch.isfinite(out).all().item())
            ok = finite and cos > 0.995 and mae < 2e-2
            return {
                "ok": ok,
                "head_dim": head_dim,
                "backend": backend_used,
                "cosine_sim": round(cos, 6),
                "mae": round(mae, 6),
            }

        record(f"head_dim_{d}", _check_non_pow2)

    # 4. sageattn_varlen packed sequences
    def _check_varlen():
        lens = [128, 320, 256]
        total_s = sum(lens)
        h, d = 4, 64
        gen = torch.Generator(device="cpu").manual_seed(314)
        q = torch.randn((total_s, h, d), generator=gen).to(device=device, dtype=torch.float16)
        k = torch.randn((total_s, h, d), generator=gen).to(device=device, dtype=torch.float16)
        v = torch.randn((total_s, h, d), generator=gen).to(device=device, dtype=torch.float16)
        cu = torch.tensor([0, 128, 448, total_s], dtype=torch.int32, device=device)

        out, lse = sage_core.sageattn_varlen(
            q,
            k,
            v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            max_seqlen_q=max(lens),
            max_seqlen_k=max(lens),
            is_causal=True,
            return_lse=True,
        )
        _sync_xpu()

        min_cos = 1.0
        max_mae = 0.0
        max_lse_mae = 0.0
        bounds = [0, 128, 448, total_s]
        for i in range(len(lens)):
            s0, s1 = bounds[i], bounds[i + 1]
            ref_i, ref_lse_i = _ref_attention_cpu(
                q[s0:s1].unsqueeze(0),
                k[s0:s1].unsqueeze(0),
                v[s0:s1].unsqueeze(0),
                tensor_layout="NHD",
                is_causal=True,
                return_lse=True,
            )
            cos_i, mae_i, _ = _metrics_vs_ref(out[s0:s1].unsqueeze(0), ref_i)
            lse_i = lse[:, s0:s1].detach().cpu().float()
            lse_mae_i = float((lse_i - ref_lse_i.squeeze(0)).abs().mean().item())
            min_cos = min(min_cos, cos_i)
            max_mae = max(max_mae, mae_i)
            max_lse_mae = max(max_lse_mae, lse_mae_i)

        shape_ok = tuple(out.shape) == (total_s, h, d) and tuple(lse.shape) == (h, total_s)
        finite = bool(torch.isfinite(out).all().item() and torch.isfinite(lse).all().item())
        ok = finite and shape_ok and min_cos > 0.99 and max_mae < 3e-2 and max_lse_mae < 5e-2
        return {
            "ok": ok,
            "lens": lens,
            "min_cosine_sim": round(min_cos, 6),
            "max_mae": round(max_mae, 6),
            "max_lse_mae": round(max_lse_mae, 6),
            "lse_shape": list(lse.shape),
        }

    record("sageattn_varlen_causal_lse", _check_varlen)

    # 5. Autograd backward
    def _check_autograd():
        gen = torch.Generator(device="cpu").manual_seed(555)
        q_cpu = torch.randn((1, 4, 128, 64), generator=gen, dtype=torch.float32, requires_grad=True)
        k_cpu = torch.randn((1, 4, 128, 64), generator=gen, dtype=torch.float32, requires_grad=True)
        v_cpu = torch.randn((1, 4, 128, 64), generator=gen, dtype=torch.float32, requires_grad=True)
        g_cpu = torch.randn((1, 4, 128, 64), generator=gen, dtype=torch.float32)

        # XPU autograd (fp16)
        q = q_cpu.detach().to(device=device, dtype=torch.float16).requires_grad_(True)
        k = k_cpu.detach().to(device=device, dtype=torch.float16).requires_grad_(True)
        v = v_cpu.detach().to(device=device, dtype=torch.float16).requires_grad_(True)
        g = g_cpu.to(device=device, dtype=torch.float16)

        out = sageattention.sageattn(q, k, v, tensor_layout="HND", is_causal=False)
        (out * g).sum().backward()
        _sync_xpu()

        # CPU FP32 reference autograd
        scores = torch.matmul(q_cpu, k_cpu.transpose(-2, -1)) * (64 ** -0.5)
        ref_out = torch.matmul(torch.softmax(scores, dim=-1), v_cpu)
        (ref_out * g_cpu).sum().backward()

        cos_q, _, _ = _metrics_vs_ref(q.grad, q_cpu.grad)
        cos_k, _, _ = _metrics_vs_ref(k.grad, k_cpu.grad)
        cos_v, _, _ = _metrics_vs_ref(v.grad, v_cpu.grad)
        all_finite = bool(
            torch.isfinite(q.grad).all().item()
            and torch.isfinite(k.grad).all().item()
            and torch.isfinite(v.grad).all().item()
        )
        ok = all_finite and min(cos_q, cos_k, cos_v) > 0.99
        return {
            "ok": ok,
            "backend": shim.get_last_backend_used(),
            "cos_grad_q": round(cos_q, 6),
            "cos_grad_k": round(cos_k, 6),
            "cos_grad_v": round(cos_v, 6),
        }

    record("autograd_backward_fp16", _check_autograd)

    # 6. SpargeAttn accuracy & non-zero sparsity
    def _check_sparge_meansim():
        q, k, v = _make_block_structured_qkv(1, 4, 512, 128, torch.bfloat16, device, block_size=32, num_clusters=4)
        out, sparsity = sparge_core.spas_sage2_attn_meansim_cuda(
            q, k, v, tensor_layout="HND", is_causal=False, cdfthreshd=0.90, return_sparsity=True
        )
        backend_used = shim.get_last_backend_used()
        _sync_xpu()
        ref = _ref_attention_cpu(q, k, v, tensor_layout="HND", is_causal=False)
        cos, mae, _ = _metrics_vs_ref(out, ref)
        finite = bool(torch.isfinite(out).all().item())
        ok = finite and (0.0 < sparsity < 1.0) and (cos > 0.95)
        return {
            "ok": ok,
            "backend": backend_used,
            "sparsity": round(float(sparsity), 4),
            "cosine_sim": round(cos, 6),
            "mae": round(mae, 6),
        }

    record("sparge_meansim_cuda", _check_sparge_meansim)

    def _check_sparge_topk():
        q, k, v = _make_block_structured_qkv(1, 4, 512, 128, torch.bfloat16, device, block_size=32, num_clusters=4, seed=456)
        out, sparsity = sparge_core.spas_sage2_attn_meansim_topk_cuda(
            q, k, v, topk=0.5, tensor_layout="HND", is_causal=False, return_sparsity=True
        )
        backend_used = shim.get_last_backend_used()
        _sync_xpu()
        ref = _ref_attention_cpu(q, k, v, tensor_layout="HND", is_causal=False)
        cos, mae, _ = _metrics_vs_ref(out, ref)
        finite = bool(torch.isfinite(out).all().item())
        ok = finite and (sparsity >= 0.4) and (cos > 0.95)
        return {
            "ok": ok,
            "backend": backend_used,
            "sparsity": round(float(sparsity), 4),
            "cosine_sim": round(cos, 6),
            "mae": round(mae, 6),
        }

    record("sparge_meansim_topk_cuda", _check_sparge_topk)

    # 7. Latency benchmark: Triton INT8 vs XPU SDPA at S=2048 & S=4096 (B=1, H=8, D=128, bf16 & fp16)
    def _check_benchmarks():
        bench_results: Dict[str, Any] = {}
        all_ok = True
        for seq_len in (2048, 4096):
            for dt in (torch.bfloat16, torch.float16):
                dt_name = "bf16" if dt == torch.bfloat16 else "fp16"
                key = f"s{seq_len}_{dt_name}"
                q = torch.randn((1, 8, seq_len, 128), device=device, dtype=dt)
                k = torch.randn((1, 8, seq_len, 128), device=device, dtype=dt)
                v = torch.randn((1, 8, seq_len, 128), device=device, dtype=dt)

                prev = _set_backend("triton_int8")
                try:
                    t_int8 = _bench_ms(lambda: sageattention.sageattn(q, k, v, tensor_layout="HND"))
                    b_int8 = shim.get_last_backend_used()
                finally:
                    _restore_backend(prev)

                prev = _set_backend("sdpa")
                try:
                    t_sdpa = _bench_ms(lambda: sageattention.sageattn(q, k, v, tensor_layout="HND"))
                    b_sdpa = shim.get_last_backend_used()
                finally:
                    _restore_backend(prev)

                speedup = (t_sdpa / t_int8) if t_int8 > 0 else 0.0
                if b_int8 != "triton_int8" or b_sdpa != "sdpa":
                    all_ok = False
                bench_results[key] = {
                    "triton_int8_ms": round(t_int8, 3),
                    "sdpa_ms": round(t_sdpa, 3),
                    "speedup_vs_sdpa": round(speedup, 3),
                    "triton_backend": b_int8,
                    "sdpa_backend": b_sdpa,
                }
        metrics["benchmarks"] = bench_results
        return {"ok": all_ok, "benchmarks": bench_results}

    record("latency_triton_int8_vs_sdpa", _check_benchmarks)

    passed = sum(1 for c in checks if c["ok"])
    total = len(checks)
    status = "PASS" if passed == total else "FAIL"
    report = {
        "suite": "sage_sparge_attn",
        "status": status,
        "passed": passed,
        "total": total,
        "checks": checks,
        "metrics": metrics,
    }

    print(f"\n=== sage_sparge_attn: {status} ({passed}/{total}) ===")
    if json_path:
        out_p = Path(json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON report: {out_p}")

    return 0 if passed == total else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SageAttention & SpargeAttn XPU test suite")
    parser.add_argument("--json", dest="json_path", default=None, help="Optional JSON output path")
    args = parser.parse_args()
    return run_suite(json_path=args.json_path)


if __name__ == "__main__":
    raise SystemExit(main())
