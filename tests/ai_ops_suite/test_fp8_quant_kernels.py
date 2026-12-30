"""Standalone GPU verification & benchmark suite for FP8 & INT4 quant kernels on Arc A770 XPU.

Usage:
    python tests/ai_ops_suite/test_fp8_quant_kernels.py --json results.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

_REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
_PY_DIR = str(_REPO_ROOT / "python")
if _PY_DIR not in sys.path:
    sys.path.insert(0, _PY_DIR)

import torch

from cuda_a770.shims import fp8_ops, quant_kernels_shim

SUITE_NAME = "fp8_quant_kernels"
DEVICE = torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")


def _sync() -> None:
    if DEVICE.type == "xpu":
        torch.xpu.synchronize()


def _is_cpu_fallback_warning(w: warnings.WarningMessage) -> bool:
    msg = str(w.message)
    return "falling back to run on the CPU" in msg or "CPU fallback" in msg


def _awq_cpu_pack_reference(w_uint4_kn: torch.Tensor) -> torch.Tensor:
    """Independent CPU reference packer using AWQ order [0, 2, 4, 6, 1, 3, 5, 7]."""
    k, n = w_uint4_kn.shape
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    w8 = w_uint4_kn.to(torch.int32).reshape(k, n // 8, 8)
    packed = torch.zeros((k, n // 8), dtype=torch.int32)
    for slot, logical_col in enumerate(order):
        packed |= (w8[..., logical_col] & 0xF) << (4 * slot)
    return packed


def _awq_cpu_pack_gemv_reference(w_uint4_nk: torch.Tensor) -> torch.Tensor:
    """Independent CPU reference packer for transposed GEMV layout [N, K//8]."""
    n, k = w_uint4_nk.shape
    order = [0, 2, 4, 6, 1, 3, 5, 7]
    w8 = w_uint4_nk.to(torch.int32).reshape(n, k // 8, 8)
    packed = torch.zeros((n, k // 8), dtype=torch.int32)
    for slot, logical_col in enumerate(order):
        packed |= (w8[..., logical_col] & 0xF) << (4 * slot)
    return packed


def _gptq_cpu_pack_qweight(w_uint4_kn: torch.Tensor) -> torch.Tensor:
    k, n = w_uint4_kn.shape
    w8 = w_uint4_kn.to(torch.int32).reshape(k // 8, 8, n)
    packed = torch.zeros((k // 8, n), dtype=torch.int32)
    for i in range(8):
        packed |= (w8[:, i, :] & 0xF) << (4 * i)
    return packed


def _gptq_cpu_pack_qzeros(z_uint4_gn: torch.Tensor, zero_offset: int = 1) -> torch.Tensor:
    g, n = z_uint4_gn.shape
    z_adj = (z_uint4_gn.to(torch.int32) - zero_offset).clamp(0, 15).reshape(g, n // 8, 8)
    packed = torch.zeros((g, n // 8), dtype=torch.int32)
    for i in range(8):
        packed |= (z_adj[..., i] & 0xF) << (4 * i)
    return packed


def _check_scaled_mm_wrapper(metrics: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Verify ZERO CPU fallback warnings and numerical correctness across dtypes & scale modes."""
    torch.manual_seed(42)
    orig_scaled_mm = torch._scaled_mm
    wrapped = fp8_ops.make_scaled_mm_wrapper(orig_scaled_mm)

    e4m3 = getattr(torch, "float8_e4m3fn")
    e5m2 = getattr(torch, "float8_e5m2")
    details: Dict[str, Any] = {}
    fallback_warnings: List[str] = []
    max_rel_errs: Dict[str, float] = {}

    def _run_case(
        name: str,
        m: int,
        k: int,
        n: int,
        dt_a: torch.dtype,
        dt_b: torch.dtype,
        scale_a: torch.Tensor,
        scale_b: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        scale_result: Optional[torch.Tensor] = None,
        out_dtype: Optional[torch.dtype] = torch.float32,
        col_major_b: bool = True,
        blockwise: bool = False,
    ) -> None:
        a_f = torch.randn((m, k), device=DEVICE, dtype=torch.float32)
        b_nk = torch.randn((n, k), device=DEVICE, dtype=torch.float32)
        # Quantize realistically into FP8 range (scale values stay finite and well-scaled)
        a_q = a_f.clamp(-4.0, 4.0).to(dt_a)
        b_q_nk = b_nk.clamp(-4.0, 4.0).to(dt_b)
        b_q = b_q_nk.t() if col_major_b else b_q_nk.t().contiguous()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = wrapped(
                a_q,
                b_q,
                scale_a,
                scale_b,
                bias=bias,
                scale_result=scale_result,
                out_dtype=out_dtype,
            )
            _sync()

        for w in caught:
            if _is_cpu_fallback_warning(w):
                fallback_warnings.append(f"{name}: {w.message}")

        assert out.device.type == DEVICE.type, f"{name}: output on wrong device {out.device}"
        if out_dtype is not None:
            assert out.dtype == out_dtype, f"{name}: expected dtype {out_dtype}, got {out.dtype}"

        # Independent CPU FP32 reference
        a_ref = a_q.to(torch.float32).cpu()
        b_ref = b_q.to(torch.float32).cpu()
        sa_ref = scale_a.to(torch.float32).cpu()
        sb_ref = scale_b.to(torch.float32).cpu()
        if blockwise:
            if sa_ref.shape[0] != m:
                sa_ref = sa_ref.repeat_interleave(m // sa_ref.shape[0], dim=0)
            if sa_ref.shape[1] != k:
                sa_ref = sa_ref.repeat_interleave(k // sa_ref.shape[1], dim=1)
            if sb_ref.shape[0] != k:
                sb_ref = sb_ref.repeat_interleave(k // sb_ref.shape[0], dim=0)
            if sb_ref.shape[1] != n:
                sb_ref = sb_ref.repeat_interleave(n // sb_ref.shape[1], dim=1)
            ref = torch.mm(a_ref * sa_ref, b_ref * sb_ref)
        else:
            ref = torch.mm(a_ref, b_ref)
            if sa_ref.numel() == 1:
                ref = ref * sa_ref.item()
            elif sa_ref.ndim == 1:
                ref = ref * sa_ref.view(m, 1)
            else:
                ref = ref * sa_ref
            if sb_ref.numel() == 1:
                ref = ref * sb_ref.item()
            elif sb_ref.ndim == 1:
                ref = ref * sb_ref.view(1, n)
            else:
                ref = ref * sb_ref

        if bias is not None:
            ref = ref + bias.to(torch.float32).cpu()
        if scale_result is not None:
            ref = ref / scale_result.to(torch.float32).cpu().item()

        if out_dtype in (e4m3, e5m2):
            fmax = 448.0 if out_dtype == e4m3 else 57344.0
            ref = ref.clamp(-fmax, fmax).to(out_dtype).to(torch.float32)
            out_cmp = out.to(torch.float32).cpu()
        else:
            out_cmp = out.to(torch.float32).cpu()

        assert torch.isfinite(out_cmp).all(), f"{name}: non-finite values in output"
        denom = ref.abs().amax().clamp(min=1e-3).item()
        max_abs = (out_cmp - ref).abs().amax().item()
        rel = max_abs / denom
        max_rel_errs[name] = round(rel, 6)
        tol = 0.08 if out_dtype in (e4m3, e5m2) else 0.03
        assert rel < tol, f"{name}: max_rel_err={rel:.5f} >= {tol} (max_abs={max_abs:.5f})"

    m, k, n = 256, 256, 256
    s_scalar_a = torch.tensor(0.25, device=DEVICE, dtype=torch.float32)
    s_scalar_b = torch.tensor(0.5, device=DEVICE, dtype=torch.float32)
    _run_case("e4m3_scalar_fp32", m, k, n, e4m3, e4m3, s_scalar_a, s_scalar_b, out_dtype=torch.float32)
    _run_case("e4m3_scalar_fp16", m, k, n, e4m3, e4m3, s_scalar_a, s_scalar_b, out_dtype=torch.float16)
    _run_case("e4m3_scalar_bf16", m, k, n, e4m3, e4m3, s_scalar_a, s_scalar_b, out_dtype=torch.bfloat16)
    _run_case("e5m2_scalar_bf16", m, k, n, e5m2, e5m2, s_scalar_a, s_scalar_b, out_dtype=torch.bfloat16)
    _run_case("mixed_e4m3_e5m2", m, k, n, e4m3, e5m2, s_scalar_a, s_scalar_b, out_dtype=torch.float16)

    bias_vec = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    row_s = torch.rand((m, 1), device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
    col_s = torch.rand((1, n), device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
    _run_case("e4m3_row_col_bias", m, k, n, e4m3, e4m3, row_s, col_s, bias=bias_vec, out_dtype=torch.float16)

    row_s_1d = torch.rand((m,), device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
    col_s_1d = torch.rand((n,), device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
    _run_case("e4m3_1d_row_col", m, k, n, e4m3, e4m3, row_s_1d, col_s_1d, out_dtype=torch.bfloat16)

    # 2D blockwise scaling (64x64 blocks)
    blk_sa = torch.rand((m // 64, k // 64), device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
    blk_sb = torch.rand((k // 64, n // 64), device=DEVICE, dtype=torch.float32) * 0.5 + 0.1
    _run_case(
        "e4m3_blockwise_2d",
        m,
        k,
        n,
        e4m3,
        e4m3,
        blk_sa,
        blk_sb,
        bias=bias_vec,
        out_dtype=torch.float32,
        blockwise=True,
    )

    # scale_result -> FP8 output
    sr = torch.tensor(2.0, device=DEVICE, dtype=torch.float32)
    _run_case(
        "e4m3_scale_result_fp8",
        m,
        k,
        n,
        e4m3,
        e4m3,
        s_scalar_a,
        s_scalar_b,
        scale_result=sr,
        out_dtype=e4m3,
    )

    # Default out_dtype=None with and without bias
    a_q = torch.randn((64, 64), device=DEVICE).clamp(-4, 4).to(e4m3)
    b_q = torch.randn((64, 64), device=DEVICE).clamp(-4, 4).to(e4m3).t()
    out_none = wrapped(a_q, b_q, s_scalar_a, s_scalar_b, out_dtype=None)
    assert out_none.dtype in (torch.bfloat16, torch.float16, torch.float32)
    out_bias_dt = wrapped(
        a_q,
        b_q,
        s_scalar_a,
        s_scalar_b,
        bias=torch.zeros((64,), device=DEVICE, dtype=torch.float16),
        out_dtype=None,
    )
    assert out_bias_dt.dtype == torch.float16

    details["cpu_fallback_warnings"] = len(fallback_warnings)
    details["max_rel_errs"] = max_rel_errs
    details["cases_tested"] = len(max_rel_errs) + 2
    metrics["scaled_mm_cpu_fallback_warnings"] = len(fallback_warnings)
    metrics["scaled_mm_max_rel_err"] = max(max_rel_errs.values()) if max_rel_errs else 0.0

    passed = len(fallback_warnings) == 0
    if not passed:
        details["warning_samples"] = fallback_warnings[:3]
    return passed, details


def _check_scaled_mm_benchmark(metrics: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Benchmark xpu_scaled_mm vs stock torch._scaled_mm CPU fallback at 2048 & 4096."""
    e4m3 = getattr(torch, "float8_e4m3fn")
    # Always benchmark against genuine unpatched stock torch._C._VariableFunctions._scaled_mm
    orig_scaled_mm = getattr(torch._C._VariableFunctions, "_scaled_mm", torch._scaled_mm)
    is_already_wrapped = orig_scaled_mm is torch._scaled_mm and bool(
        getattr(torch._scaled_mm, "_cuda_a770_wrapped", False)
    )

    bench: Dict[str, Any] = {}
    for size in (2048, 4096):
        a = torch.randn((size, size), device=DEVICE, dtype=torch.float16).clamp(-4, 4).to(e4m3)
        b = torch.randn((size, size), device=DEVICE, dtype=torch.float16).clamp(-4, 4).to(e4m3).t()
        sa = torch.tensor(0.25, device=DEVICE, dtype=torch.float32)
        sb = torch.tensor(0.5, device=DEVICE, dtype=torch.float32)

        # Warm up XPU kernel
        for _ in range(3):
            _ = fp8_ops.xpu_scaled_mm(a, b, sa, sb, out_dtype=torch.float16)
        _sync()

        n_iters = 10 if size == 2048 else 5
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = fp8_ops.xpu_scaled_mm(a, b, sa, sb, out_dtype=torch.float16)
        _sync()
        xpu_ms = ((time.perf_counter() - t0) * 1000.0) / n_iters

        # Single stock call so CPU fallback does not stall
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            t1 = time.perf_counter()
            _ = orig_scaled_mm(a, b, sa, sb, out_dtype=torch.float16)
            _sync()
            stock_ms = (time.perf_counter() - t1) * 1000.0

        stock_warned = any(_is_cpu_fallback_warning(w) for w in caught)
        speedup = stock_ms / max(xpu_ms, 1e-6)
        bench[f"{size}x{size}"] = {
            "xpu_scaled_mm_ms": round(xpu_ms, 3),
            "stock_scaled_mm_ms": round(stock_ms, 3),
            "speedup": round(speedup, 2),
            "stock_cpu_fallback_warning": stock_warned,
            "stock_was_prewrapped": is_already_wrapped,
        }
        metrics[f"scaled_mm_{size}_xpu_ms"] = round(xpu_ms, 3)
        metrics[f"scaled_mm_{size}_stock_ms"] = round(stock_ms, 3)
        metrics[f"scaled_mm_{size}_speedup"] = round(speedup, 2)

    ok = bench["2048x2048"]["xpu_scaled_mm_ms"] > 0 and bench["4096x4096"]["xpu_scaled_mm_ms"] > 0
    return ok, bench


def _check_awq_kernels(metrics: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Verify AWQ gemm_forward_cuda & gemv_forward_cuda vs CPU FP32 reference."""
    torch.manual_seed(123)
    awq_mod = quant_kernels_shim.build_awq_ext_modules()["awq_ext"]
    assert getattr(awq_mod, "_cuda_a770_shim", False) is True

    m, k, n, g = 16, 512, 128, 64
    n_groups = k // g

    w_u4 = torch.randint(0, 16, (k, n), dtype=torch.int32)
    z_u4 = torch.randint(0, 16, (n_groups, n), dtype=torch.int32)
    scales_cpu = (torch.rand((n_groups, n), dtype=torch.float32) * 0.05 + 0.005).to(torch.float16)
    x_cpu = (torch.randn((m, k), dtype=torch.float32) * 0.5).to(torch.float16)

    qweight_cpu = _awq_cpu_pack_reference(w_u4)
    qzeros_cpu = _awq_cpu_pack_reference(z_u4)

    # Independent FP32 reference
    w_ref = (
        (w_u4.reshape(n_groups, g, n).float() - z_u4.unsqueeze(1).float())
        * scales_cpu.float().unsqueeze(1)
    ).reshape(k, n)
    out_ref = torch.matmul(x_cpu.float(), w_ref)

    x = x_cpu.to(DEVICE)
    qw = qweight_cpu.to(DEVICE)
    qz = qzeros_cpu.to(DEVICE)
    sc = scales_cpu.to(DEVICE)

    out_gemm = awq_mod.gemm_forward_cuda(x, qw, sc, qz, 8)
    out_gemm_new = awq_mod.gemm_forward_cuda_new(x, qw, sc, qz, 8)
    out_gemv_std = awq_mod.gemv_forward_cuda(x[:1], qw, sc, qz, g)
    _sync()

    err_gemm = (out_gemm.float().cpu() - out_ref).abs().amax().item()
    err_gemm_new = (out_gemm_new.float().cpu() - out_ref).abs().amax().item()
    err_gemv_std = (out_gemv_std.float().cpu() - out_ref[:1]).abs().amax().item()

    # Check Triton vs PyTorch vectorized parity explicitly
    deq_vec = quant_kernels_shim.dequant_awq_int4(qw, sc, qz, out_dtype=torch.float16, use_triton=False)
    deq_auto = quant_kernels_shim.dequant_awq_int4(qw, sc, qz, out_dtype=torch.float16, use_triton=True)
    _sync()
    err_triton_parity = (deq_auto.float().cpu() - deq_vec.float().cpu()).abs().amax().item()

    # Also check transposed AutoAWQ GEMV layout [N, K//8]
    w_u4_nk = torch.randint(0, 16, (n, k), dtype=torch.int32)
    z_u4_ng = torch.randint(0, 16, (n, n_groups), dtype=torch.int32)
    scales_ng = (torch.rand((n, n_groups), dtype=torch.float32) * 0.05 + 0.005).to(torch.float16)
    qw_gemv = _awq_cpu_pack_gemv_reference(w_u4_nk).to(DEVICE)
    qz_gemv = _awq_cpu_pack_gemv_reference(z_u4_ng).to(DEVICE)
    sc_gemv = scales_ng.to(DEVICE)
    w_ref_nk = (
        (w_u4_nk.reshape(n, n_groups, g).float() - z_u4_ng.unsqueeze(-1).float())
        * scales_ng.float().unsqueeze(-1)
    ).reshape(n, k)
    out_ref_gemv_t = torch.matmul(x_cpu[:1].float(), w_ref_nk.t())
    out_gemv_t = awq_mod.gemv_forward_cuda(x[:1], qw_gemv, sc_gemv, qz_gemv, g)
    _sync()
    err_gemv_t = (out_gemv_t.float().cpu() - out_ref_gemv_t).abs().amax().item()

    max_err = max(err_gemm, err_gemm_new, err_gemv_std, err_gemv_t)
    metrics["awq_max_err"] = round(max_err, 6)
    metrics["awq_triton_parity_err"] = round(err_triton_parity, 6)
    metrics["awq_triton_active"] = not quant_kernels_shim._TRITON_AWQ_DISABLED

    details = {
        "err_gemm": round(err_gemm, 6),
        "err_gemm_new": round(err_gemm_new, 6),
        "err_gemv_std": round(err_gemv_std, 6),
        "err_gemv_transposed": round(err_gemv_t, 6),
        "err_triton_vs_vec": round(err_triton_parity, 6),
        "triton_active": not quant_kernels_shim._TRITON_AWQ_DISABLED,
    }
    return max_err < 5e-2 and err_triton_parity < 1e-3, details


def _check_gptq_kernels(metrics: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Verify GPTQ dequant_gptq_int4 & gptq_gemm_w4a16 with and without g_idx."""
    torch.manual_seed(456)
    mods = quant_kernels_shim.build_gptq_modules()
    marlin = mods["gptq_marlin"]
    exllama = mods["exllama_kernels"]
    assert getattr(marlin, "_cuda_a770_shim", False) is True
    assert getattr(exllama, "_cuda_a770_shim", False) is True

    m, k, n, g = 16, 512, 128, 64
    n_groups = k // g

    w_u4 = torch.randint(0, 16, (k, n), dtype=torch.int32)
    z_u4 = torch.randint(1, 16, (n_groups, n), dtype=torch.int32)  # >=1 for zero_offset=1
    scales_cpu = (torch.rand((n_groups, n), dtype=torch.float32) * 0.05 + 0.005).to(torch.float16)
    x_cpu = (torch.randn((m, k), dtype=torch.float32) * 0.5).to(torch.float16)
    bias_cpu = torch.randn((n,), dtype=torch.float16) * 0.1

    qw = _gptq_cpu_pack_qweight(w_u4).to(DEVICE)
    qz = _gptq_cpu_pack_qzeros(z_u4, zero_offset=1).to(DEVICE)
    sc = scales_cpu.to(DEVICE)
    x = x_cpu.to(DEVICE)
    b = bias_cpu.to(DEVICE)

    # Case 1: no g_idx
    w_ref = (
        (w_u4.reshape(n_groups, g, n).float() - z_u4.unsqueeze(1).float())
        * scales_cpu.float().unsqueeze(1)
    ).reshape(k, n)
    out_ref = torch.matmul(x_cpu.float(), w_ref) + bias_cpu.float()

    w_deq = marlin.dequant_gptq_int4(qw, qz, sc, g_idx=None, group_size=g, zero_offset=1)
    out_gemm = marlin.gptq_gemm_w4a16(x, qw, qz, sc, g_idx=None, group_size=g, zero_offset=1, bias=b)
    _sync()
    err_deq = (w_deq.float().cpu() - w_ref).abs().amax().item()
    err_gemm = (out_gemm.float().cpu() - out_ref).abs().amax().item()

    # Case 2: random permuted g_idx (desc-act)
    g_idx_cpu = torch.arange(n_groups, dtype=torch.int32).repeat_interleave(g)
    perm = torch.randperm(k)
    g_idx_cpu = g_idx_cpu[perm]
    g_idx = g_idx_cpu.to(DEVICE)

    w_ref_g = (w_u4.float() - z_u4[g_idx_cpu.long()].float()) * scales_cpu.float()[g_idx_cpu.long()]
    out_ref_g = torch.matmul(x_cpu.float(), w_ref_g)

    w_deq_g = exllama.dequant_gptq_int4(qw, qz, sc, g_idx=g_idx, group_size=g, zero_offset=1)
    out_gemm_g = exllama.gptq_gemm_w4a16(x, qw, qz, sc, g_idx=g_idx, group_size=g, zero_offset=1)
    _sync()
    err_deq_g = (w_deq_g.float().cpu() - w_ref_g).abs().amax().item()
    err_gemm_g = (out_gemm_g.float().cpu() - out_ref_g).abs().amax().item()

    max_err = max(err_deq, err_gemm, err_deq_g, err_gemm_g)
    metrics["gptq_max_err"] = round(max_err, 6)
    details = {
        "err_deq": round(err_deq, 6),
        "err_gemm": round(err_gemm, 6),
        "err_deq_g_idx": round(err_deq_g, 6),
        "err_gemm_g_idx": round(err_gemm_g, 6),
    }
    return max_err < 5e-2, details


def _check_nunchaku_svdquant(metrics: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Verify Nunchaku SVDQuantLinear with smooth_factor + rank-32 LoRA branch."""
    torch.manual_seed(789)
    nunchaku_mod = quant_kernels_shim.build_nunchaku_modules()["nunchaku"]
    assert getattr(nunchaku_mod, "_cuda_a770_shim", False) is True

    m, k, n, g, rank = 8, 256, 128, 64, 32
    n_groups = k // g

    w_u4 = torch.randint(0, 16, (k, n), dtype=torch.int32)
    z_u4 = torch.randint(1, 16, (n_groups, n), dtype=torch.int32)
    scales_cpu = (torch.rand((n_groups, n), dtype=torch.float32) * 0.04 + 0.005).to(torch.float16)
    smooth_cpu = (torch.rand((k,), dtype=torch.float32) * 1.5 + 0.5).to(torch.float16)
    lora_down_cpu = (torch.randn((rank, k), dtype=torch.float32) * 0.05).to(torch.float16)
    lora_up_cpu = (torch.randn((n, rank), dtype=torch.float32) * 0.05).to(torch.float16)
    bias_cpu = (torch.randn((n,), dtype=torch.float32) * 0.1).to(torch.float16)
    x_cpu = (torch.randn((m, k), dtype=torch.float32) * 0.5).to(torch.float16)

    layer = nunchaku_mod.SVDQuantLinear(
        in_features=k,
        out_features=n,
        group_size=g,
        rank=rank,
        bias=True,
        pack_format="gptq",
        device=DEVICE,
        dtype=torch.float16,
    )
    with torch.no_grad():
        layer.qweight.copy_(_gptq_cpu_pack_qweight(w_u4).to(DEVICE))
        layer.qzeros.copy_(_gptq_cpu_pack_qzeros(z_u4, zero_offset=1).to(DEVICE))
        layer.scales.copy_(scales_cpu.to(DEVICE))
        layer.smooth_factor.copy_(smooth_cpu.to(DEVICE))
        layer.lora_down.copy_(lora_down_cpu.to(DEVICE))
        layer.lora_up.copy_(lora_up_cpu.to(DEVICE))
        layer.bias.copy_(bias_cpu.to(DEVICE))

    out = layer(x_cpu.to(DEVICE))
    _sync()

    # Independent CPU FP32 reference
    x_s_ref = x_cpu.float() / smooth_cpu.float()
    w_ref = (
        (w_u4.reshape(n_groups, g, n).float() - z_u4.unsqueeze(1).float())
        * scales_cpu.float().unsqueeze(1)
    ).reshape(k, n)
    lora_ref = torch.matmul(torch.matmul(x_s_ref, lora_down_cpu.float().t()), lora_up_cpu.float().t())
    out_ref = torch.matmul(x_s_ref, w_ref) + lora_ref + bias_cpu.float()

    max_err = (out.float().cpu() - out_ref).abs().amax().item()
    metrics["nunchaku_svdquant_max_err"] = round(max_err, 6)
    return max_err < 5e-2, {"max_err": round(max_err, 6), "rank": rank}


def _check_transformer_engine(metrics: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    """Verify transformer_engine.pytorch Linear, LayerNorm, RMSNorm, fp8_autocast fwd+bwd."""
    torch.manual_seed(2025)
    mods = fp8_ops.build_transformer_engine_modules()
    te = mods["transformer_engine"]
    te_pt = mods["transformer_engine.pytorch"]
    recipe_mod = mods["transformer_engine.common.recipe"]

    assert getattr(te, "_cuda_a770_shim", False) is True
    assert getattr(te, "__version__", "") == "1.14.0"

    b, s, h = 4, 16, 128
    recipe = recipe_mod.DelayedScaling(fp8_format=recipe_mod.Format.HYBRID)

    ln = te_pt.LayerNorm(h, device=DEVICE, params_dtype=torch.bfloat16)
    rms = te_pt.RMSNorm(h, device=DEVICE, params_dtype=torch.bfloat16)
    lin = te_pt.Linear(h, h * 2, bias=True, device=DEVICE, params_dtype=torch.bfloat16)

    x = torch.randn((b, s, h), device=DEVICE, dtype=torch.bfloat16, requires_grad=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with te_pt.fp8_autocast(enabled=True, fp8_recipe=recipe):
            assert te_pt.FP8GlobalStateManager.is_fp8_enabled() is True
            y = lin(rms(ln(x)))
        assert te_pt.FP8GlobalStateManager.is_fp8_enabled() is False
        loss = y.float().pow(2).mean()
        loss.backward()
        _sync()

    fallback_warnings = [str(w.message) for w in caught if _is_cpu_fallback_warning(w)]
    assert len(fallback_warnings) == 0, f"CPU fallback warnings in TE: {fallback_warnings}"
    assert y.shape == (b, s, h * 2)
    assert torch.isfinite(y).all()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum().item() > 0
    assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all() and lin.weight.grad.abs().sum().item() > 0
    assert lin.bias.grad is not None and torch.isfinite(lin.bias.grad).all()
    assert ln.weight.grad is not None and rms.weight.grad is not None

    metrics["te_cpu_fallback_warnings"] = len(fallback_warnings)
    return True, {
        "te_version": te.__version__,
        "output_shape": list(y.shape),
        "loss": round(loss.item(), 6),
        "x_grad_norm": round(x.grad.float().norm().item(), 6),
        "w_grad_norm": round(lin.weight.grad.float().norm().item(), 6),
        "cpu_fallback_warnings": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="FP8 & INT4 quant kernel test suite")
    parser.add_argument("--json", type=str, default=None, help="Output JSON report path")
    args = parser.parse_args()

    metrics: Dict[str, Any] = {
        "device": str(DEVICE),
        "torch_version": torch.__version__,
    }
    checks: Dict[str, Dict[str, Any]] = {}

    tests: List[Tuple[str, Callable[[Dict[str, Any]], Tuple[bool, Dict[str, Any]]]]] = [
        ("scaled_mm_zero_fallback_and_accuracy", _check_scaled_mm_wrapper),
        ("scaled_mm_latency_benchmark", _check_scaled_mm_benchmark),
        ("awq_int4_accuracy", _check_awq_kernels),
        ("gptq_int4_accuracy", _check_gptq_kernels),
        ("nunchaku_svdquant_accuracy", _check_nunchaku_svdquant),
        ("transformer_engine_fwd_bwd", _check_transformer_engine),
    ]

    passed_count = 0
    for name, fn in tests:
        t0 = time.perf_counter()
        try:
            ok, details = fn(metrics)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            checks[name] = {
                "passed": bool(ok),
                "elapsed_ms": round(elapsed_ms, 2),
                "details": details,
            }
            if ok:
                passed_count += 1
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            checks[name] = {
                "passed": False,
                "elapsed_ms": round(elapsed_ms, 2),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }

    total = len(tests)
    status = "PASS" if passed_count == total else "FAIL"
    report = {
        "suite": SUITE_NAME,
        "status": status,
        "passed": passed_count,
        "total": total,
        "checks": checks,
        "metrics": metrics,
    }

    if args.json:
        out_path = pathlib.Path(args.json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"[{status}] {SUITE_NAME}: {passed_count}/{total} checks passed (device={DEVICE})")
    for name, info in checks.items():
        mark = "PASS" if info["passed"] else "FAIL"
        extra = f" - {info.get('error', '')}" if not info["passed"] else ""
        print(f"  [{mark}] {name} ({info['elapsed_ms']} ms){extra}")

    return 0 if passed_count == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
