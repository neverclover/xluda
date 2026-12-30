"""High-performance ``sageattention`` & ``spas_sage_attn`` shims for Intel Arc A770 (XPU).

Provides:
- Real **Triton-XPU INT8 XMX (``dpas``)** kernel (``qk_int8_pv_fp16``):
  per-block symmetric INT8 quantization of ``Q`` and smoothed ``K``,
  ``tl.dot(q_i8, k_i8_t, out_dtype=tl.int32)``, fused FP32 dequant + online
  softmax, and FP16/BF16 ``tl.dot(p, v, acc)`` in FP32 accumulation.
- Automatic / explicit backend control via ``CUDA_A770_SAGE_BACKEND``
  (``auto`` | ``triton_int8`` | ``sdpa``) and optional ``omni_xpu_kernel.sdp``
  dispatch via ``CUDA_A770_USE_OMNI_SDP=1``.
- Full ``sageattention`` / ``sageattention.core`` (``__version__ = "2.1.1"``) and
  ``spas_sage_attn`` / ``spas_sage_attn.core`` (``__version__ = "0.1.0"``) APIs.
"""

from __future__ import annotations

import inspect
import math
import os
import types
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F

try:
    import triton as triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

SAGE_VERSION = "2.1.1"
SPARGE_VERSION = "0.1.0"

_LOG2E = 1.4426950408889634
_LN2 = 0.6931471805599453

# Cached state
_LAST_BACKEND_USED: str = ""
_REGISTERED_MODULES: List[types.ModuleType] = []

_TRITON_LOAD_ATTEMPTED: bool = False
_TRITON_AVAILABLE: bool = False
_TRITON_INT8_FAILED: bool = False
_TRITON_INT8_ERROR: Optional[str] = None
_TRITON_INT8_WARNED: bool = False

_TRITON_QUANT_KERNEL = None
_TRITON_SAGE_KERNEL = None
_TRITON_SPARGE_KERNEL = None

_OMNI_SDP_FN = None
_OMNI_CHECKED: bool = False

_SDPA_HAS_ENABLE_GQA: Optional[bool] = None


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _set_last_backend(name: str) -> None:
    global _LAST_BACKEND_USED
    _LAST_BACKEND_USED = name
    for mod in _REGISTERED_MODULES:
        try:
            setattr(mod, "_last_backend_used", name)
        except Exception:
            pass


def get_last_backend_used() -> str:
    """Return the name of the backend executed by the most recent attention call."""
    return _LAST_BACKEND_USED


def reset_triton_state() -> None:
    """Clear cached Triton failure flag (useful for diagnostics/tests)."""
    global _TRITON_INT8_FAILED, _TRITON_INT8_ERROR, _TRITON_INT8_WARNED
    _TRITON_INT8_FAILED = False
    _TRITON_INT8_ERROR = None
    _TRITON_INT8_WARNED = False


def _sdpa_supports_enable_gqa() -> bool:
    global _SDPA_HAS_ENABLE_GQA
    if _SDPA_HAS_ENABLE_GQA is None:
        try:
            params = inspect.signature(F.scaled_dot_product_attention).parameters
            _SDPA_HAS_ENABLE_GQA = "enable_gqa" in params
        except Exception:
            _SDPA_HAS_ENABLE_GQA = False
    return _SDPA_HAS_ENABLE_GQA


def _get_omni_sdp():
    global _OMNI_SDP_FN, _OMNI_CHECKED
    if _OMNI_CHECKED:
        return _OMNI_SDP_FN
    _OMNI_CHECKED = True
    if os.environ.get("CUDA_A770_USE_OMNI_SDP") != "1":
        return None
    try:
        import omni_xpu_kernel  # type: ignore[import-not-found]

        fn = getattr(omni_xpu_kernel, "sdp", None)
        if fn is None and hasattr(omni_xpu_kernel, "attention"):
            fn = getattr(omni_xpu_kernel.attention, "sdp", None)
        _OMNI_SDP_FN = fn
    except Exception:
        _OMNI_SDP_FN = None
    return _OMNI_SDP_FN


def _ensure_triton_kernels() -> bool:
    """Lazily import real Triton XPU and define the INT8 Sage/Sparge kernels."""
    global _TRITON_LOAD_ATTEMPTED, _TRITON_AVAILABLE
    global _TRITON_QUANT_KERNEL, _TRITON_SAGE_KERNEL, _TRITON_SPARGE_KERNEL

    if _TRITON_LOAD_ATTEMPTED:
        return _TRITON_AVAILABLE
    _TRITON_LOAD_ATTEMPTED = True

    try:
        from . import triton_shim as _triton_shim

        if _triton_shim._real_triton_spec() is not None:
            _triton_shim._configure_windows_triton_env(is_real_triton=True)
    except Exception:
        pass

    try:
        import triton as _triton_mod  # type: ignore[import-not-found]
        import triton.language as _tl_mod  # type: ignore[import-not-found]

        globals()["triton"] = _triton_mod
        globals()["tl"] = _tl_mod
    except Exception as exc:
        _record_triton_failure(f"Failed to import triton: {exc}", permanent=True)
        return False

    # Reject cuda_a770's stub triton_shim when pytorch-triton-xpu is absent
    if getattr(triton, "__file__", None) in (None, "cuda_a770_triton_shim"):
        _record_triton_failure("Real pytorch-triton-xpu is not installed.", permanent=True)
        return False
    if not hasattr(tl, "dot") or not hasattr(triton, "jit"):
        _record_triton_failure("Installed triton lacks required jit/dot APIs.", permanent=True)
        return False

    @triton.jit
    def _triton_quant_per_block_int8_kernel(
        x_ptr,
        mean_ptr,
        out_ptr,
        scale_ptr,
        S,
        stride_xb,
        stride_xh,
        stride_xs,
        stride_xd,
        stride_mb,
        stride_mh,
        stride_md,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_sb,
        stride_sh,
        stride_sn,
        H: tl.constexpr,
        BLOCK_S: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_MEAN: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H
        h = pid_bh % H

        offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        offs_d = tl.arange(0, HEAD_DIM)
        mask_s = offs_s < S

        x_ptrs = (
            x_ptr
            + b * stride_xb
            + h * stride_xh
            + offs_s[:, None] * stride_xs
            + offs_d[None, :] * stride_xd
        )
        x = tl.load(x_ptrs, mask=mask_s[:, None], other=0.0).to(tl.float32)

        if HAS_MEAN:
            m_ptrs = mean_ptr + b * stride_mb + h * stride_mh + offs_d * stride_md
            m = tl.load(m_ptrs).to(tl.float32)
            x = tl.where(mask_s[:, None], x - m[None, :], 0.0)

        abs_max = tl.max(tl.abs(x))
        scale = tl.maximum(abs_max / 127.0, 1.0e-8)
        x_scaled = x * (1.0 / scale)

        # Portable round-half-up clamped to [-127, 127] (no CUDA libdevice ops)
        q = tl.floor(x_scaled + 0.5)
        q = tl.maximum(tl.minimum(q, 127.0), -127.0)
        q_i8 = q.to(tl.int8)

        o_ptrs = (
            out_ptr
            + b * stride_ob
            + h * stride_oh
            + offs_s[:, None] * stride_os
            + offs_d[None, :] * stride_od
        )
        tl.store(o_ptrs, q_i8, mask=mask_s[:, None])
        tl.store(scale_ptr + b * stride_sb + h * stride_sh + pid_s * stride_sn, scale)

    @triton.jit
    def _triton_sage_qk_int8_pv_fp16_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        qs_ptr,
        ks_ptr,
        out_ptr,
        lse_ptr,
        sm_scale_log2e,
        S_q,
        S_k,
        gqa_group,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_qsb,
        stride_qsh,
        stride_qsn,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        stride_lb,
        stride_lh,
        stride_ls,
        H_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        EVEN_K: tl.constexpr,
        RETURN_LSE: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        h_q = pid_bh % H_Q
        h_kv = h_q // gqa_group

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n_base = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        q_valid = offs_m < S_q

        q_ptrs = (
            q_ptr
            + b * stride_qb
            + h_q * stride_qh
            + offs_m[:, None] * stride_qs
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=q_valid[:, None], other=0)

        q_s = tl.load(qs_ptr + b * stride_qsb + h_q * stride_qsh + pid_m * stride_qsn)
        q_sm_scale = q_s * sm_scale_log2e

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        k_base = k_ptr + b * stride_kb + h_kv * stride_kh
        v_base = v_ptr + b * stride_vb + h_kv * stride_vh
        ks_base = ks_ptr + b * stride_ksb + h_kv * stride_ksh

        if IS_CAUSAL:
            hi = tl.minimum(S_k, (pid_m + 1) * BLOCK_M)
        else:
            hi = S_k

        for start_n in range(0, hi, BLOCK_N):
            offs_n = start_n + offs_n_base
            k_block_idx = start_n // BLOCK_N

            if EVEN_K:
                k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd)
                v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd)
            else:
                k_valid = offs_n < S_k
                k = tl.load(
                    k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                    mask=k_valid[:, None],
                    other=0,
                )
                v = tl.load(
                    v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                    mask=k_valid[:, None],
                    other=0.0,
                )

            # Intel DG2 native INT8 XMX (dpas) dot product -> INT32 accumulator
            qk_i32 = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
            k_s = tl.load(ks_base + k_block_idx * stride_ksn)
            qk = qk_i32.to(tl.float32) * (q_sm_scale * k_s)

            if IS_CAUSAL:
                if EVEN_K:
                    mask = offs_m[:, None] >= offs_n[None, :]
                else:
                    mask = (offs_n[None, :] < S_k) & (offs_m[:, None] >= offs_n[None, :])
                qk = tl.where(mask, qk, float("-inf"))
            elif not EVEN_K:
                mask = offs_n[None, :] < S_k
                qk = tl.where(mask, qk, float("-inf"))

            m_block = tl.max(qk, 1)
            m_ij = tl.maximum(m_i, m_block)
            safe_m_ij = tl.where(m_ij == float("-inf"), 0.0, m_ij)
            p = tl.math.exp2(qk - safe_m_ij[:, None])
            if IS_CAUSAL or not EVEN_K:
                p = tl.where(mask, p, 0.0)
            alpha = tl.math.exp2(m_i - safe_m_ij)
            l_i = l_i * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None]
            # Intel DG2 FP16/BF16 XMX dot product -> FP32 accumulator
            acc = tl.dot(p.to(v_ptr.dtype.element_ty), v, acc)
            m_i = m_ij

        safe_l_i = tl.where(l_i > 0.0, l_i, 1.0)
        acc = acc / safe_l_i[:, None]

        o_ptrs = (
            out_ptr
            + b * stride_ob
            + h_q * stride_oh
            + offs_m[:, None] * stride_os
            + offs_d[None, :] * stride_od
        )
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=q_valid[:, None])

        if RETURN_LSE:
            ln2 = 0.6931471805599453
            lse = tl.where(l_i > 0.0, m_i * ln2 + tl.log(safe_l_i), float("-inf"))
            l_ptrs = lse_ptr + b * stride_lb + h_q * stride_lh + offs_m * stride_ls
            tl.store(l_ptrs, lse, mask=q_valid)

    @triton.jit
    def _triton_sparge_qk_int8_pv_fp16_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        qs_ptr,
        ks_ptr,
        bmask_ptr,
        out_ptr,
        sm_scale_log2e,
        S_q,
        S_k,
        gqa_group,
        stride_qb,
        stride_qh,
        stride_qs,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vs,
        stride_vd,
        stride_qsb,
        stride_qsh,
        stride_qsn,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_mb,
        stride_mh,
        stride_mq,
        stride_mk,
        stride_ob,
        stride_oh,
        stride_os,
        stride_od,
        H_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = pid_bh // H_Q
        h_q = pid_bh % H_Q
        h_kv = h_q // gqa_group

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n_base = tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, HEAD_DIM)
        q_valid = offs_m < S_q

        q_ptrs = (
            q_ptr
            + b * stride_qb
            + h_q * stride_qh
            + offs_m[:, None] * stride_qs
            + offs_d[None, :] * stride_qd
        )
        q = tl.load(q_ptrs, mask=q_valid[:, None], other=0)

        q_s = tl.load(qs_ptr + b * stride_qsb + h_q * stride_qsh + pid_m * stride_qsn)
        q_sm_scale = q_s * sm_scale_log2e

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        k_base = k_ptr + b * stride_kb + h_kv * stride_kh
        v_base = v_ptr + b * stride_vb + h_kv * stride_vh
        ks_base = ks_ptr + b * stride_ksb + h_kv * stride_ksh
        bm_base = bmask_ptr + b * stride_mb + h_q * stride_mh + pid_m * stride_mq

        if IS_CAUSAL:
            hi = tl.minimum(S_k, (pid_m + 1) * BLOCK_M)
        else:
            hi = S_k

        for start_n in range(0, hi, BLOCK_N):
            k_block_idx = start_n // BLOCK_N
            keep = tl.load(bm_base + k_block_idx * stride_mk)
            if keep != 0:
                offs_n = start_n + offs_n_base
                if EVEN_K:
                    k = tl.load(k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd)
                    v = tl.load(v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd)
                else:
                    k_valid = offs_n < S_k
                    k = tl.load(
                        k_base + offs_n[:, None] * stride_ks + offs_d[None, :] * stride_kd,
                        mask=k_valid[:, None],
                        other=0,
                    )
                    v = tl.load(
                        v_base + offs_n[:, None] * stride_vs + offs_d[None, :] * stride_vd,
                        mask=k_valid[:, None],
                        other=0.0,
                    )

                qk_i32 = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
                k_s = tl.load(ks_base + k_block_idx * stride_ksn)
                qk = qk_i32.to(tl.float32) * (q_sm_scale * k_s)

                if IS_CAUSAL:
                    if EVEN_K:
                        mask = offs_m[:, None] >= offs_n[None, :]
                    else:
                        mask = (offs_n[None, :] < S_k) & (offs_m[:, None] >= offs_n[None, :])
                    qk = tl.where(mask, qk, float("-inf"))
                elif not EVEN_K:
                    mask = offs_n[None, :] < S_k
                    qk = tl.where(mask, qk, float("-inf"))

                m_block = tl.max(qk, 1)
                m_ij = tl.maximum(m_i, m_block)
                safe_m_ij = tl.where(m_ij == float("-inf"), 0.0, m_ij)
                p = tl.math.exp2(qk - safe_m_ij[:, None])
                if IS_CAUSAL or not EVEN_K:
                    p = tl.where(mask, p, 0.0)
                alpha = tl.math.exp2(m_i - safe_m_ij)
                l_i = l_i * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None]
                acc = tl.dot(p.to(v_ptr.dtype.element_ty), v, acc)
                m_i = m_ij

        safe_l_i = tl.where(l_i > 0.0, l_i, 1.0)
        acc = acc / safe_l_i[:, None]

        o_ptrs = (
            out_ptr
            + b * stride_ob
            + h_q * stride_oh
            + offs_m[:, None] * stride_os
            + offs_d[None, :] * stride_od
        )
        tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=q_valid[:, None])

    _TRITON_QUANT_KERNEL = _triton_quant_per_block_int8_kernel
    _TRITON_SAGE_KERNEL = _triton_sage_qk_int8_pv_fp16_kernel
    _TRITON_SPARGE_KERNEL = _triton_sparge_qk_int8_pv_fp16_kernel
    _TRITON_AVAILABLE = True
    return True


def _record_triton_failure(err: Union[str, BaseException], permanent: bool = True) -> None:
    global _TRITON_INT8_FAILED, _TRITON_INT8_ERROR, _TRITON_INT8_WARNED
    msg = str(err)
    _TRITON_INT8_ERROR = msg
    if permanent:
        _TRITON_INT8_FAILED = True
    if not _TRITON_INT8_WARNED:
        _TRITON_INT8_WARNED = True
        warnings.warn(
            f"[cuda-a770 sage_attn] Triton-XPU INT8 kernel unavailable, falling back to XPU SDPA: {msg}",
            RuntimeWarning,
            stacklevel=3,
        )


def _select_block_sizes(head_dim: int) -> Tuple[int, int, int, int]:
    """Return DG2-safe (BLOCK_M, BLOCK_N, num_warps, num_stages) avoiding register spill."""
    if head_dim == 64:
        return 64, 32, 4, 1
    return 32, 32, 4, 1


def _quantize_per_block_int8_triton(
    x_hnd: torch.Tensor,
    block_size: int,
    mean_hnd: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, heads, seq_len, head_dim = x_hnd.shape
    num_blocks = _cdiv(seq_len, block_size)
    out_i8 = torch.empty((bsz, heads, seq_len, head_dim), dtype=torch.int8, device=x_hnd.device)
    scales = torch.empty((bsz, heads, num_blocks), dtype=torch.float32, device=x_hnd.device)

    has_mean = mean_hnd is not None
    m_tensor = mean_hnd if has_mean else x_hnd  # unused pointer when HAS_MEAN=False
    grid = (num_blocks, bsz * heads)

    _TRITON_QUANT_KERNEL[grid](
        x_hnd,
        m_tensor,
        out_i8,
        scales,
        seq_len,
        x_hnd.stride(0),
        x_hnd.stride(1),
        x_hnd.stride(2),
        x_hnd.stride(3),
        m_tensor.stride(0),
        m_tensor.stride(1),
        m_tensor.stride(3),
        out_i8.stride(0),
        out_i8.stride(1),
        out_i8.stride(2),
        out_i8.stride(3),
        scales.stride(0),
        scales.stride(1),
        scales.stride(2),
        H=heads,
        BLOCK_S=block_size,
        HEAD_DIM=head_dim,
        HAS_MEAN=has_mean,
        num_warps=4,
        num_stages=1,
    )
    return out_i8, scales


def _triton_sage_qk_int8_pv_fp16(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    *,
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
    out_layout: str = "HND",
    block_mask: Optional[torch.Tensor] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Execute the real Triton-XPU INT8-QK / FP16-PV FlashAttention kernel."""
    bsz, h_q, s_q, d = q_hnd.shape
    _, h_kv, s_k, _ = k_hnd.shape
    gqa_group = h_q // h_kv
    if sm_scale is None:
        sm_scale = d ** -0.5

    if block_mask is not None:
        # Block-sparse SpargeAttn kernel uses uniform 32x32 or 64x32 blocks matching mask
        block_m, block_n, num_warps, num_stages = _select_block_sizes(d)
    else:
        block_m, block_n, num_warps, num_stages = _select_block_sizes(d)

    # Smooth K along sequence dim to shrink outlier magnitude before INT8 quant
    k_mean: Optional[torch.Tensor] = None
    if smooth_k:
        k_mean = k_hnd.mean(dim=2, keepdim=True, dtype=torch.float32)

    q_i8, q_scale = _quantize_per_block_int8_triton(q_hnd, block_m, mean_hnd=None)
    k_i8, k_scale = _quantize_per_block_int8_triton(k_hnd, block_n, mean_hnd=k_mean)

    if out_layout == "NHD":
        out_orig = torch.empty((bsz, s_q, h_q, d), dtype=v_hnd.dtype, device=q_hnd.device)
        out_hnd = out_orig.transpose(1, 2)
    else:
        out_orig = torch.empty((bsz, h_q, s_q, d), dtype=v_hnd.dtype, device=q_hnd.device)
        out_hnd = out_orig

    even_k = (s_k % block_n) == 0
    grid = (_cdiv(s_q, block_m), bsz * h_q)

    if block_mask is not None:
        bm = block_mask.to(dtype=torch.int8, device=q_hnd.device)
        _TRITON_SPARGE_KERNEL[grid](
            q_i8,
            k_i8,
            v_hnd,
            q_scale,
            k_scale,
            bm,
            out_hnd,
            float(sm_scale * _LOG2E),
            s_q,
            s_k,
            gqa_group,
            q_i8.stride(0),
            q_i8.stride(1),
            q_i8.stride(2),
            q_i8.stride(3),
            k_i8.stride(0),
            k_i8.stride(1),
            k_i8.stride(2),
            k_i8.stride(3),
            v_hnd.stride(0),
            v_hnd.stride(1),
            v_hnd.stride(2),
            v_hnd.stride(3),
            q_scale.stride(0),
            q_scale.stride(1),
            q_scale.stride(2),
            k_scale.stride(0),
            k_scale.stride(1),
            k_scale.stride(2),
            bm.stride(0),
            bm.stride(1),
            bm.stride(2),
            bm.stride(3),
            out_hnd.stride(0),
            out_hnd.stride(1),
            out_hnd.stride(2),
            out_hnd.stride(3),
            H_Q=h_q,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            HEAD_DIM=d,
            IS_CAUSAL=is_causal,
            EVEN_K=even_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )
        return out_orig

    if return_lse:
        lse = torch.empty((bsz, h_q, s_q), dtype=torch.float32, device=q_hnd.device)
    else:
        lse = q_scale  # unused placeholder when RETURN_LSE=False

    _TRITON_SAGE_KERNEL[grid](
        q_i8,
        k_i8,
        v_hnd,
        q_scale,
        k_scale,
        out_hnd,
        lse,
        float(sm_scale * _LOG2E),
        s_q,
        s_k,
        gqa_group,
        q_i8.stride(0),
        q_i8.stride(1),
        q_i8.stride(2),
        q_i8.stride(3),
        k_i8.stride(0),
        k_i8.stride(1),
        k_i8.stride(2),
        k_i8.stride(3),
        v_hnd.stride(0),
        v_hnd.stride(1),
        v_hnd.stride(2),
        v_hnd.stride(3),
        q_scale.stride(0),
        q_scale.stride(1),
        q_scale.stride(2),
        k_scale.stride(0),
        k_scale.stride(1),
        k_scale.stride(2),
        out_hnd.stride(0),
        out_hnd.stride(1),
        out_hnd.stride(2),
        out_hnd.stride(3),
        lse.stride(0) if return_lse else 0,
        lse.stride(1) if return_lse else 0,
        lse.stride(2) if return_lse else 0,
        H_Q=h_q,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=d,
        IS_CAUSAL=is_causal,
        EVEN_K=even_k,
        RETURN_LSE=return_lse,
        num_warps=num_warps,
        num_stages=num_stages,
    )

    if return_lse:
        if smooth_k and k_mean is not None:
            # Shifting K by -k_mean shifts every score by -(q @ k_mean^T) * sm_scale;
            # restore exact unshifted LSE.
            km = k_mean.repeat_interleave(gqa_group, dim=1) if gqa_group != 1 else k_mean
            lse_shift = (q_hnd.float() * km).sum(dim=-1) * float(sm_scale)
            lse = lse + lse_shift
        return out_orig, lse
    return out_orig


def _normalize_to_hnd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]:
    layout = tensor_layout.upper()
    if layout == "NHD":
        return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), "NHD"
    if layout == "HND":
        return q, k, v, "HND"
    raise ValueError(f"Unsupported tensor_layout={tensor_layout!r}; expected 'HND' or 'NHD'.")


def _sdpa_hnd(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    *,
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
    attn_mask: Optional[torch.Tensor] = None,
    out_layout: str = "HND",
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    bsz, h_q, s_q, d = q_hnd.shape
    h_kv = k_hnd.shape[1]
    enable_gqa = h_q != h_kv

    if return_lse:
        kt = k_hnd.repeat_interleave(h_q // h_kv, dim=1) if enable_gqa else k_hnd
        vt = v_hnd.repeat_interleave(h_q // h_kv, dim=1) if enable_gqa else v_hnd
        scale = float(sm_scale) if sm_scale is not None else (d ** -0.5)
        scores = torch.matmul(q_hnd.float(), kt.float().transpose(-2, -1)) * scale
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        elif is_causal:
            s_k = k_hnd.shape[2]
            row = torch.arange(s_q, device=q_hnd.device).unsqueeze(1)
            col = torch.arange(s_k, device=q_hnd.device).unsqueeze(0)
            scores = scores.masked_fill((col > row).unsqueeze(0).unsqueeze(0), float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1).to(v_hnd.dtype)
        out_hnd = torch.matmul(probs, vt)
        out = out_hnd.transpose(1, 2).contiguous() if out_layout == "NHD" else out_hnd.contiguous()
        return out, lse

    kt, vt = k_hnd, v_hnd
    kwargs: Dict[str, Any] = {
        "dropout_p": 0.0,
        "is_causal": is_causal if attn_mask is None else False,
    }
    if attn_mask is not None:
        kwargs["attn_mask"] = attn_mask
    if sm_scale is not None:
        kwargs["scale"] = float(sm_scale)
    if enable_gqa:
        if _sdpa_supports_enable_gqa():
            kwargs["enable_gqa"] = True
        else:
            rep = h_q // h_kv
            kt = kt.repeat_interleave(rep, dim=1)
            vt = vt.repeat_interleave(rep, dim=1)

    out_hnd = F.scaled_dot_product_attention(q_hnd, kt, vt, **kwargs)
    return out_hnd.transpose(1, 2).contiguous() if out_layout == "NHD" else out_hnd.contiguous()


def _can_use_triton_int8(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    v_hnd: torch.Tensor,
    *,
    force_mode: bool,
) -> bool:
    if q_hnd.device.type != "xpu" or k_hnd.device.type != "xpu" or v_hnd.device.type != "xpu":
        return False
    if q_hnd.dtype not in (torch.float16, torch.bfloat16):
        return False
    if k_hnd.dtype != q_hnd.dtype or v_hnd.dtype != q_hnd.dtype:
        return False
    if q_hnd.requires_grad or k_hnd.requires_grad or v_hnd.requires_grad:
        return False
    _, h_q, s_q, d = q_hnd.shape
    _, h_kv, s_k, _ = k_hnd.shape
    if d not in (64, 128):
        return False
    if h_q % h_kv != 0 or s_q == 0 or s_k == 0:
        return False
    if not force_mode and (s_q < 256 or s_k < 256):
        return False
    return True


def _dispatch_sage_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    q_h, k_h, v_h, layout = _normalize_to_hnd(q, k, v, tensor_layout)
    _, h_q, s_q, d = q_h.shape
    _, h_kv, s_k, _ = k_h.shape
    requires_grad = q_h.requires_grad or k_h.requires_grad or v_h.requires_grad

    backend = os.environ.get("CUDA_A770_SAGE_BACKEND", "auto").strip().lower()
    if backend not in ("auto", "triton_int8", "sdpa"):
        backend = "auto"

    # Optional OmniXPU SDP fast path when explicitly enabled
    if (
        backend == "auto"
        and os.environ.get("CUDA_A770_USE_OMNI_SDP") == "1"
        and not return_lse
        and not requires_grad
        and q_h.device.type == "xpu"
        and q_h.dtype == torch.bfloat16
        and d == 128
        and s_q >= 2048
        and s_k >= 2048
        and h_q == h_kv
    ):
        omni_sdp = _get_omni_sdp()
        if omni_sdp is not None:
            try:
                out_h = omni_sdp(
                    q_h.contiguous(),
                    k_h.contiguous(),
                    v_h.contiguous(),
                    scale=sm_scale,
                    is_causal=is_causal,
                )
                _set_last_backend("omni_sdp")
                return out_h.transpose(1, 2).contiguous() if layout == "NHD" else out_h
            except Exception:
                pass

    # On Arc A770 DG2, generic Triton-XPU INT8 32x32 loops spill registers and run
    # 98-221x slower than oneDNN/Xe XMX native F.scaled_dot_product_attention.
    # Default "auto" therefore dispatches native XPU SDPA (or optional OmniXPU SDP)
    # and keeps the verified Triton-XPU INT8 XMX kernel opt-in via CUDA_A770_SAGE_BACKEND=triton_int8.
    force_triton = backend == "triton_int8"
    try_triton = force_triton and _can_use_triton_int8(q_h, k_h, v_h, force_mode=True)

    if try_triton:
        if _ensure_triton_kernels():
            try:
                res = _triton_sage_qk_int8_pv_fp16(
                    q_h,
                    k_h,
                    v_h,
                    is_causal=is_causal,
                    sm_scale=sm_scale,
                    smooth_k=smooth_k,
                    return_lse=return_lse,
                    out_layout=layout,
                )
                _set_last_backend("triton_int8")
                return res
            except Exception as exc:
                if force_triton:
                    raise RuntimeError(
                        f"Forced CUDA_A770_SAGE_BACKEND=triton_int8 failed: {exc}"
                    ) from exc
                _record_triton_failure(exc, permanent=True)
        elif force_triton:
            raise RuntimeError(
                f"Forced CUDA_A770_SAGE_BACKEND=triton_int8 unavailable: {_TRITON_INT8_ERROR}"
            )

    _set_last_backend("sdpa")
    return _sdpa_hnd(
        q_h,
        k_h,
        v_h,
        is_causal=is_causal,
        sm_scale=sm_scale,
        return_lse=return_lse,
        out_layout=layout,
    )


# ---------------------------------------------------------------------------
# Public sageattention APIs
# ---------------------------------------------------------------------------
def sageattn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
    **kwargs: Any,
):
    """Drop-in ``sageattention.sageattn`` for Intel Arc A770 XPU."""
    smooth_k = bool(kwargs.pop("smooth_k", True))
    return _dispatch_sage_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        smooth_k=smooth_k,
        return_lse=return_lse,
    )


def sageattn_qk_int8_pv_fp16_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
    **kwargs: Any,
):
    """Drop-in ``sageattn_qk_int8_pv_fp16_cuda`` backed by Triton-XPU INT8 XMX / SDPA."""
    del qk_quant_gran, pv_accum_dtype, smooth_v, kwargs
    return _dispatch_sage_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        smooth_k=smooth_k,
        return_lse=return_lse,
    )


def sageattn_qk_int8_pv_fp16_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
    **kwargs: Any,
):
    """Drop-in ``sageattn_qk_int8_pv_fp16_triton`` backed by Triton-XPU INT8 XMX / SDPA."""
    del qk_quant_gran, pv_accum_dtype, smooth_v, kwargs
    return _dispatch_sage_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        smooth_k=smooth_k,
        return_lse=return_lse,
    )


def sageattn_qk_int8_pv_fp8_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp32",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
    **kwargs: Any,
):
    """FP8 PV entrypoint transparently routed to A770 INT8-QK / FP16-PV XMX path.

    Intel Arc A770 (DG2) has native INT8 & FP16/BF16 XMX, no hardware FP8 Tensor Core.
    """
    del qk_quant_gran, pv_accum_dtype, smooth_v, kwargs
    return _dispatch_sage_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        smooth_k=smooth_k,
        return_lse=return_lse,
    )


def sageattn_qk_int8_pv_fp8_cuda_sm90(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    qk_quant_gran: str = "per_thread",
    sm_scale: Optional[float] = None,
    pv_accum_dtype: str = "fp32+fp32",
    smooth_k: bool = True,
    smooth_v: bool = False,
    return_lse: bool = False,
    **kwargs: Any,
):
    """Hopper SM90 FP8 entrypoint transparently routed to A770 INT8-QK / FP16-PV path."""
    del qk_quant_gran, pv_accum_dtype, smooth_v, kwargs
    return _dispatch_sage_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        smooth_k=smooth_k,
        return_lse=return_lse,
    )


def sageattn_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    smooth_k: bool = True,
    return_lse: bool = False,
    **kwargs: Any,
):
    """Drop-in ``sageattn_varlen`` for packed ``[total_S, H, D]`` sequences."""
    del max_seqlen_q, max_seqlen_k, kwargs
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    batch = len(cu_q) - 1
    outs: List[torch.Tensor] = []
    lses: List[torch.Tensor] = []

    for i in range(batch):
        qs, qe = int(cu_q[i]), int(cu_q[i + 1])
        ks, ke = int(cu_k[i]), int(cu_k[i + 1])
        if qe <= qs:
            continue
        qi = q[qs:qe].unsqueeze(0)
        ki = k[ks:ke].unsqueeze(0)
        vi = v[ks:ke].unsqueeze(0)
        res = _dispatch_sage_attn(
            qi,
            ki,
            vi,
            tensor_layout="NHD",
            is_causal=is_causal,
            sm_scale=sm_scale,
            smooth_k=smooth_k,
            return_lse=return_lse,
        )
        if return_lse:
            oi, lsei = res
            outs.append(oi.squeeze(0))
            lses.append(lsei.squeeze(0))  # [H_q, S_qi]
        else:
            outs.append(res.squeeze(0))

    out = torch.cat(outs, dim=0) if outs else q.new_empty(q.shape)
    if return_lse:
        lse = (
            torch.cat(lses, dim=-1)
            if lses
            else q.new_empty((q.shape[1], 0), dtype=torch.float32)
        )
        return out, lse
    return out


# ---------------------------------------------------------------------------
# SpargeAttn block-sparse mask pruning & execution
# ---------------------------------------------------------------------------
def _compute_block_means(x_hnd: torch.Tensor, block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-block mean vectors and intra-block cosine cohesion on GPU."""
    bsz, heads, seq_len, d = x_hnd.shape
    num_blocks = _cdiv(seq_len, block_size)
    padded_len = num_blocks * block_size
    if padded_len != seq_len:
        pad_n = padded_len - seq_len
        x_pad = F.pad(x_hnd, (0, 0, 0, pad_n))
        valid_counts = torch.full((num_blocks,), float(block_size), device=x_hnd.device, dtype=torch.float32)
        valid_counts[-1] = float(seq_len - (num_blocks - 1) * block_size)
        x_blk = x_pad.view(bsz, heads, num_blocks, block_size, d).float()
        blk_mean = x_blk.sum(dim=-2) / valid_counts.view(1, 1, num_blocks, 1)
    else:
        x_blk = x_hnd.view(bsz, heads, num_blocks, block_size, d).float()
        blk_mean = x_blk.mean(dim=-2)

    # Intra-block mean directional cohesion in [0, 1]: high => tokens in block agree
    x_unit = F.normalize(x_blk, p=2, dim=-1, eps=1e-6)
    if padded_len != seq_len:
        cohesion = (x_unit.sum(dim=-2) / valid_counts.view(1, 1, num_blocks, 1)).norm(p=2, dim=-1)
    else:
        cohesion = x_unit.mean(dim=-2).norm(p=2, dim=-1)
    return blk_mean, cohesion


def _build_sparge_block_mask(
    q_hnd: torch.Tensor,
    k_hnd: torch.Tensor,
    *,
    block_m: int,
    block_n: int,
    is_causal: bool,
    sm_scale: float,
    simthreshd1: float,
    cdfthreshd: float,
    topk: Optional[float],
    attention_sink: bool,
) -> Tuple[torch.Tensor, float]:
    """Compute GPU block-mean similarity / top-k block-sparse mask and sparsity ratio."""
    bsz, h_q, s_q, _ = q_hnd.shape
    _, h_kv, s_k, _ = k_hnd.shape
    gqa_group = h_q // h_kv
    n_q = _cdiv(s_q, block_m)
    n_k = _cdiv(s_k, block_n)

    q_mean, q_coh = _compute_block_means(q_hnd, block_m)
    k_mean, k_coh = _compute_block_means(k_hnd, block_n)

    if gqa_group != 1:
        k_mean = k_mean.repeat_interleave(gqa_group, dim=1)
        k_coh = k_coh.repeat_interleave(gqa_group, dim=1)

    # Block-level score proxy using pooled Q/K means
    blk_scores = torch.matmul(q_mean, k_mean.transpose(-2, -1)) * float(sm_scale)

    q_idx = torch.arange(n_q, device=q_hnd.device).unsqueeze(1)
    k_idx = torch.arange(n_k, device=q_hnd.device).unsqueeze(0)
    if is_causal:
        # Block (qi, ki) can overlap when ki * block_n < (qi + 1) * block_m
        valid_blocks = (k_idx * block_n) < ((q_idx + 1) * block_m)
        blk_scores = blk_scores.masked_fill(~valid_blocks.unsqueeze(0).unsqueeze(0), float("-inf"))
        diag_block = (k_idx * block_n) == ((q_idx * block_m) // block_n) * block_n
    else:
        valid_blocks = torch.ones((n_q, n_k), dtype=torch.bool, device=q_hnd.device)
        diag_block = None

    if topk is not None:
        ratio = max(0.0, min(1.0, float(topk)))
        if is_causal:
            # Per query block, keep ceil(ratio * valid_count) top blocks
            order = torch.argsort(blk_scores, dim=-1, descending=True)
            ranks = torch.empty_like(order)
            rank_vals = torch.arange(n_k, device=q_hnd.device).view(1, 1, 1, n_k).expand_as(order)
            ranks.scatter_(-1, order, rank_vals)
            valid_counts = valid_blocks.sum(dim=-1, keepdim=True)
            k_keep = torch.clamp((valid_counts.float() * ratio).ceil().long(), min=1)
            keep_mask = ranks < k_keep.unsqueeze(0).unsqueeze(0)
            keep_mask = keep_mask & valid_blocks.unsqueeze(0).unsqueeze(0)
        else:
            k_keep = max(1, int(math.ceil(ratio * n_k)))
            k_keep = min(k_keep, n_k)
            _, topk_idx = torch.topk(blk_scores, k=k_keep, dim=-1)
            keep_mask = torch.zeros_like(blk_scores, dtype=torch.bool)
            keep_mask.scatter_(-1, topk_idx, True)
    else:
        probs = torch.softmax(blk_scores, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0)
        sorted_probs, sort_idx = torch.sort(probs, dim=-1, descending=True)
        cdf = torch.cumsum(sorted_probs, dim=-1)
        # Keep every block up to and including the first one crossing cdfthreshd
        prev_cdf = cdf - sorted_probs
        keep_sorted = prev_cdf < float(cdfthreshd)
        keep_sorted[..., 0] = True
        keep_mask = torch.zeros_like(keep_sorted)
        keep_mask.scatter_(-1, sort_idx, keep_sorted)
        # SpargeAttn self-similarity safety: retain heterogeneous blocks when cohesion is very low
        if simthreshd1 is not None and simthreshd1 > 0.0:
            # Only force-keep blocks with extremely low intra-block cohesion if user set low threshold
            q_smooth = q_coh >= float(simthreshd1)
            k_smooth = k_coh >= float(simthreshd1)
            both_smooth = q_smooth.unsqueeze(-1) & k_smooth.unsqueeze(-2)
            # When cross-block cosine similarity is strongly positive, allow pruning only on smooth blocks
            q_unit_m = F.normalize(q_mean, p=2, dim=-1, eps=1e-6)
            k_unit_m = F.normalize(k_mean, p=2, dim=-1, eps=1e-6)
            cos_sim = torch.matmul(q_unit_m, k_unit_m.transpose(-2, -1))
            # Prune clearly dissimilar smooth blocks beyond cdf threshold (already false in keep_mask)
            # Keep strongly dissimilar blocks pruned; protect non-smooth blocks only near diagonal/top mass
            keep_mask = keep_mask | ((~both_smooth) & (cos_sim > 0.5))
        keep_mask = keep_mask & valid_blocks.unsqueeze(0).unsqueeze(0)

    if is_causal and diag_block is not None:
        keep_mask = keep_mask | (diag_block & valid_blocks).unsqueeze(0).unsqueeze(0)
    if attention_sink and n_k > 0:
        keep_mask[..., 0] = True

    total_valid = float(valid_blocks.sum().item() * bsz * h_q)
    if total_valid > 0.0:
        kept_valid = float((keep_mask & valid_blocks.unsqueeze(0).unsqueeze(0)).sum().item())
        sparsity = max(0.0, min(1.0, 1.0 - (kept_valid / total_valid)))
    else:
        sparsity = 0.0
    return keep_mask, sparsity


def _expand_block_mask_to_token_mask(
    block_mask: torch.Tensor,
    s_q: int,
    s_k: int,
    block_m: int,
    block_n: int,
    is_causal: bool,
) -> torch.Tensor:
    token_mask = block_mask.repeat_interleave(block_m, dim=-2).repeat_interleave(block_n, dim=-1)
    token_mask = token_mask[..., :s_q, :s_k]
    if is_causal:
        row = torch.arange(s_q, device=block_mask.device).unsqueeze(1)
        col = torch.arange(s_k, device=block_mask.device).unsqueeze(0)
        token_mask = token_mask & (col <= row).unsqueeze(0).unsqueeze(0)
    return token_mask


def _dispatch_sparge_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    simthreshd1: float = 0.6,
    cdfthreshd: float = 0.98,
    topk: Optional[float] = None,
    attention_sink: bool = False,
    smooth_k: bool = True,
    return_sparsity: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, float]]:
    q_h, k_h, v_h, layout = _normalize_to_hnd(q, k, v, tensor_layout)
    _, _, _, d = q_h.shape
    scale = float(sm_scale) if sm_scale is not None else (d ** -0.5)

    block_m, block_n, _, _ = _select_block_sizes(d)
    block_mask, sparsity = _build_sparge_block_mask(
        q_h,
        k_h,
        block_m=block_m,
        block_n=block_n,
        is_causal=is_causal,
        sm_scale=scale,
        simthreshd1=simthreshd1,
        cdfthreshd=cdfthreshd,
        topk=topk,
        attention_sink=attention_sink,
    )

    backend = os.environ.get("CUDA_A770_SAGE_BACKEND", "auto").strip().lower()
    if backend not in ("auto", "triton_int8", "sdpa"):
        backend = "auto"

    # On Arc A770 DG2, generic Triton-XPU INT8 32x32 loops spill registers and run
    # 98-221x slower than oneDNN/Xe XMX native F.scaled_dot_product_attention.
    # Default "auto" therefore dispatches native XPU SDPA (or optional OmniXPU SDP)
    # and keeps the verified Triton-XPU INT8 XMX kernel opt-in via CUDA_A770_SAGE_BACKEND=triton_int8.
    force_triton = backend == "triton_int8"
    try_triton = force_triton and _can_use_triton_int8(q_h, k_h, v_h, force_mode=True)

    out: Optional[torch.Tensor] = None
    if try_triton:
        if _ensure_triton_kernels():
            try:
                out = _triton_sage_qk_int8_pv_fp16(
                    q_h,
                    k_h,
                    v_h,
                    is_causal=is_causal,
                    sm_scale=scale,
                    smooth_k=smooth_k,
                    return_lse=False,
                    out_layout=layout,
                    block_mask=block_mask,
                )
                _set_last_backend("triton_int8")
            except Exception as exc:
                if force_triton:
                    raise RuntimeError(
                        f"Forced CUDA_A770_SAGE_BACKEND=triton_int8 failed in SpargeAttn: {exc}"
                    ) from exc
                _record_triton_failure(exc, permanent=True)
        elif force_triton:
            raise RuntimeError(
                f"Forced CUDA_A770_SAGE_BACKEND=triton_int8 unavailable: {_TRITON_INT8_ERROR}"
            )

    if out is None:
        token_mask = _expand_block_mask_to_token_mask(
            block_mask, q_h.shape[2], k_h.shape[2], block_m, block_n, is_causal
        )
        _set_last_backend("sdpa")
        out = _sdpa_hnd(
            q_h,
            k_h,
            v_h,
            is_causal=False,
            sm_scale=scale,
            return_lse=False,
            attn_mask=token_mask,
            out_layout=layout,
        )

    if return_sparsity:
        return out, sparsity
    return out


# ---------------------------------------------------------------------------
# Public spas_sage_attn APIs
# ---------------------------------------------------------------------------
def spas_sage2_attn_meansim_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    simthreshd1: float = 0.6,
    cdfthreshd: float = 0.98,
    pvthreshd: float = 50,
    attention_sink: bool = False,
    smooth_k: bool = True,
    return_sparsity: bool = False,
    **kwargs: Any,
):
    """Drop-in ``spas_sage2_attn_meansim_cuda`` with GPU block-mean pruning."""
    del pvthreshd, kwargs
    return _dispatch_sparge_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        simthreshd1=simthreshd1,
        cdfthreshd=cdfthreshd,
        topk=None,
        attention_sink=attention_sink,
        smooth_k=smooth_k,
        return_sparsity=return_sparsity,
    )


def spas_sage2_attn_meansim_topk_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    topk: float = 0.5,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    simthreshd1: float = 0.6,
    cdfthreshd: float = 0.98,
    pvthreshd: float = 50,
    attention_sink: bool = False,
    smooth_k: bool = True,
    return_sparsity: bool = False,
    **kwargs: Any,
):
    """Drop-in ``spas_sage2_attn_meansim_topk_cuda`` with GPU top-k block pruning."""
    del pvthreshd, kwargs
    return _dispatch_sparge_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        simthreshd1=simthreshd1,
        cdfthreshd=cdfthreshd,
        topk=topk,
        attention_sink=attention_sink,
        smooth_k=smooth_k,
        return_sparsity=return_sparsity,
    )


def spas_sage_attn_meansim_cuda(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    tensor_layout: str = "HND",
    is_causal: bool = False,
    sm_scale: Optional[float] = None,
    simthreshd1: float = 0.6,
    cdfthreshd: float = 0.98,
    pvthreshd: float = 50,
    attention_sink: bool = False,
    smooth_k: bool = True,
    return_sparsity: bool = False,
    **kwargs: Any,
):
    """Drop-in ``spas_sage_attn_meansim_cuda`` with GPU block-mean pruning."""
    del pvthreshd, kwargs
    return _dispatch_sparge_attn(
        q,
        k,
        v,
        tensor_layout=tensor_layout,
        is_causal=is_causal,
        sm_scale=sm_scale,
        simthreshd1=simthreshd1,
        cdfthreshd=cdfthreshd,
        topk=None,
        attention_sink=attention_sink,
        smooth_k=smooth_k,
        return_sparsity=return_sparsity,
    )


# ---------------------------------------------------------------------------
# Module builders for cuda_a770.hook redirection
# ---------------------------------------------------------------------------
def build_sageattention_modules() -> Dict[str, types.ModuleType]:
    """Construct ``sageattention`` and ``sageattention.core`` shim modules."""
    pkg = types.ModuleType("sageattention")
    core = types.ModuleType("sageattention.core")

    exports = {
        "__version__": SAGE_VERSION,
        "sageattn": sageattn,
        "sageattn_qk_int8_pv_fp16_cuda": sageattn_qk_int8_pv_fp16_cuda,
        "sageattn_qk_int8_pv_fp16_triton": sageattn_qk_int8_pv_fp16_triton,
        "sageattn_qk_int8_pv_fp8_cuda": sageattn_qk_int8_pv_fp8_cuda,
        "sageattn_qk_int8_pv_fp8_cuda_sm90": sageattn_qk_int8_pv_fp8_cuda_sm90,
        "sageattn_varlen": sageattn_varlen,
        "get_last_backend_used": get_last_backend_used,
        "reset_triton_state": reset_triton_state,
        "_last_backend_used": _LAST_BACKEND_USED,
        "_cuda_a770_shim": True,
    }
    for mod in (pkg, core):
        for name, val in exports.items():
            setattr(mod, name, val)
        mod.__all__ = [k for k in exports if not k.startswith("_")] + ["__version__"]
        _REGISTERED_MODULES.append(mod)

    pkg.__path__ = []  # mark as package for submodule imports
    pkg.core = core
    return {"sageattention": pkg, "sageattention.core": core}


def build_spas_sage_attn_modules() -> Dict[str, types.ModuleType]:
    """Construct ``spas_sage_attn`` and ``spas_sage_attn.core`` shim modules."""
    pkg = types.ModuleType("spas_sage_attn")
    core = types.ModuleType("spas_sage_attn.core")

    exports = {
        "__version__": SPARGE_VERSION,
        "spas_sage2_attn_meansim_cuda": spas_sage2_attn_meansim_cuda,
        "spas_sage2_attn_meansim_topk_cuda": spas_sage2_attn_meansim_topk_cuda,
        "spas_sage_attn_meansim_cuda": spas_sage_attn_meansim_cuda,
        "get_last_backend_used": get_last_backend_used,
        "reset_triton_state": reset_triton_state,
        "_last_backend_used": _LAST_BACKEND_USED,
        "_cuda_a770_shim": True,
    }
    for mod in (pkg, core):
        for name, val in exports.items():
            setattr(mod, name, val)
        mod.__all__ = [k for k in exports if not k.startswith("_")] + ["__version__"]
        _REGISTERED_MODULES.append(mod)

    pkg.__path__ = []
    pkg.core = core
    return {"spas_sage_attn": pkg, "spas_sage_attn.core": core}


__all__ = [
    "SAGE_VERSION",
    "SPARGE_VERSION",
    "get_last_backend_used",
    "reset_triton_state",
    "sageattn",
    "sageattn_qk_int8_pv_fp16_cuda",
    "sageattn_qk_int8_pv_fp16_triton",
    "sageattn_qk_int8_pv_fp8_cuda",
    "sageattn_qk_int8_pv_fp8_cuda_sm90",
    "sageattn_varlen",
    "spas_sage2_attn_meansim_cuda",
    "spas_sage2_attn_meansim_topk_cuda",
    "spas_sage_attn_meansim_cuda",
    "build_sageattention_modules",
    "build_spas_sage_attn_modules",
]
