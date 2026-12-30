"""GPU-resident INT4 quantization kernel shims (AWQ, GPTQ, Nunchaku SVDQuant) for Arc A770 XPU.

Provides drop-in ``sys.meta_path`` shim builders backed by fast vectorized
PyTorch XPU kernels (plus an optional guarded Triton-XPU fused AWQ dequant
kernel with automatic fallback):

- :func:`build_awq_ext_modules`: ``awq_ext`` with ``gemm_forward_cuda``,
  ``gemv_forward_cuda``, ``gemm_forward_cuda_new`` using exact AWQ uint4
  interleaved packing order ``[0, 2, 4, 6, 1, 3, 5, 7]`` (unpack shifts
  ``[0, 16, 4, 20, 8, 24, 12, 28]``).
- :func:`build_gptq_modules`: ``gptq_marlin`` and ``exllama_kernels`` with
  ``dequant_gptq_int4`` and ``gptq_gemm_w4a16`` using exact GPTQ ``[K//8, N]``
  sequential uint4 packing (shifts ``[0, 4, 8, 12, 16, 20, 24, 28]``),
  ``zero_offset=1``, and optional ``g_idx`` row permutation.
- :func:`build_nunchaku_modules`: ``nunchaku`` with ``svdquant_w4a16_linear``
  and ``SVDQuantLinear`` (``nn.Module``) combining INT4 dequantized GEMM,
  SmoothQuant/SVDQuant activation scaling, and a low-rank LoRA branch.
"""

from __future__ import annotations

import types
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn

__version__ = "0.2.0-a770-shim"

# Exact AWQ uint4 interleaved packing order [0, 2, 4, 6, 1, 3, 5, 7].
# When 8 logical values (c0..c7) are permuted into nibble slots [0, 2, 4, 6, 1, 3, 5, 7]:
#   slot 0 (shift  0) = c0, slot 1 (shift  4) = c2, slot 2 (shift  8) = c4, slot 3 (shift 12) = c6,
#   slot 4 (shift 16) = c1, slot 5 (shift 20) = c3, slot 6 (shift 24) = c5, slot 7 (shift 28) = c7.
# Unpacking in logical column order (c0..c7) therefore uses shifts:
AWQ_ORDER: Tuple[int, ...] = (0, 2, 4, 6, 1, 3, 5, 7)
AWQ_UNPACK_SHIFTS: Tuple[int, ...] = (0, 16, 4, 20, 8, 24, 12, 28)

# Exact GPTQ uint4 sequential packing order.
GPTQ_UNPACK_SHIFTS: Tuple[int, ...] = (0, 4, 8, 12, 16, 20, 24, 28)

_SHIFTS_CACHE: dict[Tuple[str, Tuple[int, ...]], torch.Tensor] = {}

_TRITON_AWQ_INIT_DONE = False
_TRITON_AWQ_KERNEL: Any = None
_TRITON_AWQ_DISABLED = False
_TRITON_MOD: Any = None


def _get_shifts(device: torch.device, shifts: Tuple[int, ...]) -> torch.Tensor:
    key = (str(device), shifts)
    cached = _SHIFTS_CACHE.get(key)
    if cached is None:
        cached = torch.tensor(shifts, dtype=torch.int32, device=device)
        _SHIFTS_CACHE[key] = cached
    return cached


def _maybe_get_triton_awq_kernel() -> Tuple[Any, Any]:
    """Lazily compile the optional Triton-XPU fused AWQ dequant kernel."""
    global _TRITON_AWQ_INIT_DONE, _TRITON_AWQ_KERNEL, _TRITON_AWQ_DISABLED, _TRITON_MOD
    if _TRITON_AWQ_DISABLED:
        return None, None
    if _TRITON_AWQ_INIT_DONE:
        return _TRITON_MOD, _TRITON_AWQ_KERNEL
    _TRITON_AWQ_INIT_DONE = True
    try:
        import triton  # type: ignore[import-not-found]
        import triton.language as tl  # type: ignore[import-not-found]

        if not hasattr(triton, "jit") or not hasattr(tl, "program_id"):
            _TRITON_AWQ_DISABLED = True
            return None, None

        @triton.jit
        def _awq_dequant_triton_kernel(
            qweight_ptr,
            qzeros_ptr,
            scales_ptr,
            out_ptr,
            K: tl.constexpr,
            NP: tl.constexpr,
            GROUP_SIZE: tl.constexpr,
            stride_qk,
            stride_qn,
            stride_zg,
            stride_zn,
            stride_sg,
            stride_sn,
            stride_ok,
            stride_on,
            BLOCK_K: tl.constexpr,
            BLOCK_NP: tl.constexpr,
        ):
            pid_k = tl.program_id(0)
            pid_n = tl.program_id(1)
            k_offs = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
            np_offs = pid_n * BLOCK_NP + tl.arange(0, BLOCK_NP)
            k_mask = k_offs < K
            np_mask = np_offs < NP
            mask = k_mask[:, None] & np_mask[None, :]

            g_offs = k_offs // GROUP_SIZE
            qw = tl.load(
                qweight_ptr + k_offs[:, None] * stride_qk + np_offs[None, :] * stride_qn,
                mask=mask,
                other=0,
            )
            qz = tl.load(
                qzeros_ptr + g_offs[:, None] * stride_zg + np_offs[None, :] * stride_zn,
                mask=mask,
                other=0,
            )

            out_dtype = out_ptr.dtype.element_ty
            # Unroll exact AWQ interleaved unpack shifts [0, 16, 4, 20, 8, 24, 12, 28].
            n_base = np_offs[None, :] * 8
            row_out = k_offs[:, None] * stride_ok
            row_s = g_offs[:, None] * stride_sg

            # c = 0, shift = 0
            c0 = n_base + 0
            s0 = tl.load(scales_ptr + row_s + c0 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v0 = (((qw >> 0) & 0xF).to(tl.float32) - ((qz >> 0) & 0xF).to(tl.float32)) * s0
            tl.store(out_ptr + row_out + c0 * stride_on, v0.to(out_dtype), mask=mask)

            # c = 1, shift = 16
            c1 = n_base + 1
            s1 = tl.load(scales_ptr + row_s + c1 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v1 = (((qw >> 16) & 0xF).to(tl.float32) - ((qz >> 16) & 0xF).to(tl.float32)) * s1
            tl.store(out_ptr + row_out + c1 * stride_on, v1.to(out_dtype), mask=mask)

            # c = 2, shift = 4
            c2 = n_base + 2
            s2 = tl.load(scales_ptr + row_s + c2 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v2 = (((qw >> 4) & 0xF).to(tl.float32) - ((qz >> 4) & 0xF).to(tl.float32)) * s2
            tl.store(out_ptr + row_out + c2 * stride_on, v2.to(out_dtype), mask=mask)

            # c = 3, shift = 20
            c3 = n_base + 3
            s3 = tl.load(scales_ptr + row_s + c3 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v3 = (((qw >> 20) & 0xF).to(tl.float32) - ((qz >> 20) & 0xF).to(tl.float32)) * s3
            tl.store(out_ptr + row_out + c3 * stride_on, v3.to(out_dtype), mask=mask)

            # c = 4, shift = 8
            c4 = n_base + 4
            s4 = tl.load(scales_ptr + row_s + c4 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v4 = (((qw >> 8) & 0xF).to(tl.float32) - ((qz >> 8) & 0xF).to(tl.float32)) * s4
            tl.store(out_ptr + row_out + c4 * stride_on, v4.to(out_dtype), mask=mask)

            # c = 5, shift = 24
            c5 = n_base + 5
            s5 = tl.load(scales_ptr + row_s + c5 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v5 = (((qw >> 24) & 0xF).to(tl.float32) - ((qz >> 24) & 0xF).to(tl.float32)) * s5
            tl.store(out_ptr + row_out + c5 * stride_on, v5.to(out_dtype), mask=mask)

            # c = 6, shift = 12
            c6 = n_base + 6
            s6 = tl.load(scales_ptr + row_s + c6 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v6 = (((qw >> 12) & 0xF).to(tl.float32) - ((qz >> 12) & 0xF).to(tl.float32)) * s6
            tl.store(out_ptr + row_out + c6 * stride_on, v6.to(out_dtype), mask=mask)

            # c = 7, shift = 28
            c7 = n_base + 7
            s7 = tl.load(scales_ptr + row_s + c7 * stride_sn, mask=mask, other=0.0).to(tl.float32)
            v7 = (((qw >> 28) & 0xF).to(tl.float32) - ((qz >> 28) & 0xF).to(tl.float32)) * s7
            tl.store(out_ptr + row_out + c7 * stride_on, v7.to(out_dtype), mask=mask)

        _TRITON_MOD = triton
        _TRITON_AWQ_KERNEL = _awq_dequant_triton_kernel
        return _TRITON_MOD, _TRITON_AWQ_KERNEL
    except Exception:
        _TRITON_AWQ_DISABLED = True
        return None, None


# ---------------------------------------------------------------------------
# AWQ INT4 kernels (exact interleaved order [0, 2, 4, 6, 1, 3, 5, 7])
# ---------------------------------------------------------------------------

def awq_pack_int4(unpacked: torch.Tensor) -> torch.Tensor:
    """Pack uint4 tensor ``[..., M_8 * 8]`` into int32 ``[..., M_8]`` using AWQ order."""
    if unpacked.shape[-1] % 8 != 0:
        raise ValueError(f"Last dim must be divisible by 8, got {tuple(unpacked.shape)}")
    view = unpacked.to(torch.int32).reshape(*unpacked.shape[:-1], unpacked.shape[-1] // 8, 8)
    packed = torch.zeros(view.shape[:-1], dtype=torch.int32, device=unpacked.device)
    for col_idx, shift in enumerate(AWQ_UNPACK_SHIFTS):
        packed |= (view[..., col_idx] & 0xF) << shift
    return packed


def dequant_awq_int4(
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
    out_dtype: Optional[torch.dtype] = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Dequantize AWQ-packed ``[K, N//8]`` int32 weights into ``[K, N]``.

    Args:
        kernel: Packed int32 weights of shape ``[K, N // 8]``.
        scaling_factors: Group scales of shape ``[K // G, N]``.
        zeros: Packed int32 zero-points of shape ``[K // G, N // 8]``.
        out_dtype: Target floating dtype (defaults to ``scaling_factors.dtype``).
        use_triton: Attempt optional Triton-XPU fused kernel on XPU devices.
    """
    global _TRITON_AWQ_DISABLED
    k, n_packed = kernel.shape
    n = n_packed * 8
    n_groups = scaling_factors.shape[0]
    if k % n_groups != 0:
        raise ValueError(f"K={k} is not divisible by num_groups={n_groups}")
    if scaling_factors.shape[1] != n:
        raise ValueError(
            f"Expected scales shape ({n_groups}, {n}), got {tuple(scaling_factors.shape)}"
        )
    if zeros.shape != (n_groups, n_packed):
        raise ValueError(
            f"Expected qzeros shape ({n_groups}, {n_packed}), got {tuple(zeros.shape)}"
        )

    device = kernel.device
    if scaling_factors.device != device:
        scaling_factors = scaling_factors.to(device=device)
    if zeros.device != device:
        zeros = zeros.to(device=device)

    group_size = k // n_groups
    target_dtype = out_dtype if out_dtype is not None else scaling_factors.dtype
    if target_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        target_dtype = torch.float16

    if use_triton and kernel.is_xpu and not _TRITON_AWQ_DISABLED:
        triton_mod, triton_kernel = _maybe_get_triton_awq_kernel()
        if triton_kernel is not None and triton_mod is not None:
            try:
                out = torch.empty((k, n), device=device, dtype=target_dtype)
                block_k = 16
                block_np = 16
                grid = (triton_mod.cdiv(k, block_k), triton_mod.cdiv(n_packed, block_np))
                triton_kernel[grid](
                    kernel,
                    zeros,
                    scaling_factors,
                    out,
                    K=k,
                    NP=n_packed,
                    GROUP_SIZE=group_size,
                    stride_qk=kernel.stride(0),
                    stride_qn=kernel.stride(1),
                    stride_zg=zeros.stride(0),
                    stride_zn=zeros.stride(1),
                    stride_sg=scaling_factors.stride(0),
                    stride_sn=scaling_factors.stride(1),
                    stride_ok=out.stride(0),
                    stride_on=out.stride(1),
                    BLOCK_K=block_k,
                    BLOCK_NP=block_np,
                )
                return out
            except Exception:
                _TRITON_AWQ_DISABLED = True

    shifts = _get_shifts(device, AWQ_UNPACK_SHIFTS)
    w = ((kernel.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF).reshape(k, n)
    z = ((zeros.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF).reshape(n_groups, n)

    w_g = w.reshape(n_groups, group_size, n).to(target_dtype)
    z_g = z.unsqueeze(1).to(target_dtype)
    s_g = scaling_factors.unsqueeze(1).to(target_dtype)
    return ((w_g - z_g) * s_g).reshape(k, n)


def _dequant_awq_gemv_layout(
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize transposed AutoAWQ GEMV layout ``kernel [N, K//8]`` -> ``[N, K]``."""
    n, k_packed = kernel.shape
    k = k_packed * 8
    n_groups = k // group_size
    device = kernel.device
    if scaling_factors.device != device:
        scaling_factors = scaling_factors.to(device=device)
    if zeros.device != device:
        zeros = zeros.to(device=device)

    shifts = _get_shifts(device, AWQ_UNPACK_SHIFTS)
    w = ((kernel.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF).reshape(n, k)
    z = ((zeros.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF).reshape(n, n_groups)

    w_g = w.reshape(n, n_groups, group_size).to(out_dtype)
    z_g = z.unsqueeze(-1).to(out_dtype)
    s_g = scaling_factors.unsqueeze(-1).to(out_dtype)
    return ((w_g - z_g) * s_g).reshape(n, k)


def gemm_forward_cuda(
    in_feats: torch.Tensor,
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
    split_k_iters: int = 8,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in ``awq_ext.gemm_forward_cuda`` executing on XPU."""
    del split_k_iters, args, kwargs
    target_dtype = (
        in_feats.dtype
        if in_feats.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else torch.float16
    )
    w_deq = dequant_awq_int4(kernel, scaling_factors, zeros, out_dtype=target_dtype)
    x = in_feats if in_feats.dtype == target_dtype else in_feats.to(target_dtype)
    return torch.matmul(x, w_deq)


def gemm_forward_cuda_new(
    in_feats: torch.Tensor,
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
    split_k_iters: int = 8,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in ``awq_ext.gemm_forward_cuda_new`` executing on XPU."""
    return gemm_forward_cuda(in_feats, kernel, scaling_factors, zeros, split_k_iters, *args, **kwargs)


def gemv_forward_cuda(
    in_feats: torch.Tensor,
    kernel: torch.Tensor,
    scaling_factors: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int,
    *args: Any,
    **kwargs: Any,
) -> torch.Tensor:
    """Drop-in ``awq_ext.gemv_forward_cuda`` supporting both ``[K, N//8]`` and ``[N, K//8]``."""
    del args, kwargs
    k = in_feats.shape[-1]
    target_dtype = (
        in_feats.dtype
        if in_feats.dtype in (torch.float16, torch.bfloat16, torch.float32)
        else torch.float16
    )
    x = in_feats if in_feats.dtype == target_dtype else in_feats.to(target_dtype)
    expected_groups = k // group_size if group_size > 0 else -1

    # Disambiguate standard GEMM layout [K, N//8] vs transposed GEMV layout [N, K//8].
    if kernel.shape[0] == k and scaling_factors.shape[0] == expected_groups:
        w_deq = dequant_awq_int4(kernel, scaling_factors, zeros, out_dtype=target_dtype)
        return torch.matmul(x, w_deq)
    if kernel.shape[1] * 8 == k and scaling_factors.shape[1] == expected_groups:
        w_deq_nk = _dequant_awq_gemv_layout(
            kernel, scaling_factors, zeros, group_size=group_size, out_dtype=target_dtype
        )
        return torch.matmul(x, w_deq_nk.t())
    # Fallback by first dimension matching K
    if kernel.shape[0] == k:
        w_deq = dequant_awq_int4(kernel, scaling_factors, zeros, out_dtype=target_dtype)
        return torch.matmul(x, w_deq)
    raise ValueError(
        f"Incompatible AWQ GEMV shapes: in_feats={tuple(in_feats.shape)}, "
        f"kernel={tuple(kernel.shape)}, scales={tuple(scaling_factors.shape)}, "
        f"group_size={group_size}"
    )


def build_awq_ext_modules() -> dict[str, types.ModuleType]:
    """Build ``awq_ext`` module dict for ``sys.meta_path`` injection."""
    mod = types.ModuleType("awq_ext")
    mod.__version__ = __version__
    mod.__file__ = __file__
    mod.__package__ = ""
    mod._cuda_a770_shim = True
    mod.AWQ_ORDER = AWQ_ORDER
    mod.AWQ_UNPACK_SHIFTS = AWQ_UNPACK_SHIFTS
    mod.awq_pack_int4 = awq_pack_int4
    mod.dequant_awq_int4 = dequant_awq_int4
    mod.gemm_forward_cuda = gemm_forward_cuda
    mod.gemm_forward_cuda_new = gemm_forward_cuda_new
    mod.gemv_forward_cuda = gemv_forward_cuda
    return {"awq_ext": mod}


# ---------------------------------------------------------------------------
# GPTQ INT4 kernels (exact sequential [K//8, N] packing, optional g_idx)
# ---------------------------------------------------------------------------

def gptq_pack_qweight(w_uint4: torch.Tensor) -> torch.Tensor:
    """Pack uint4 tensor ``[K, N]`` sequentially along K into int32 ``[K//8, N]``."""
    k, n = w_uint4.shape
    if k % 8 != 0:
        raise ValueError(f"K={k} must be divisible by 8")
    view = w_uint4.to(torch.int32).reshape(k // 8, 8, n)
    packed = torch.zeros((k // 8, n), dtype=torch.int32, device=w_uint4.device)
    for idx, shift in enumerate(GPTQ_UNPACK_SHIFTS):
        packed |= (view[:, idx, :] & 0xF) << shift
    return packed


def gptq_pack_qzeros(z_uint4: torch.Tensor, zero_offset: int = 1) -> torch.Tensor:
    """Pack uint4 zero-points ``[K//G, N]`` sequentially along N into int32 ``[K//G, N//8]``."""
    g, n = z_uint4.shape
    if n % 8 != 0:
        raise ValueError(f"N={n} must be divisible by 8")
    z_adj = (z_uint4.to(torch.int32) - zero_offset).clamp(0, 15)
    view = z_adj.reshape(g, n // 8, 8)
    packed = torch.zeros((g, n // 8), dtype=torch.int32, device=z_uint4.device)
    for idx, shift in enumerate(GPTQ_UNPACK_SHIFTS):
        packed |= (view[..., idx] & 0xF) << shift
    return packed


def dequant_gptq_int4(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: Optional[torch.Tensor] = None,
    group_size: int = 128,
    zero_offset: int = 1,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Dequantize GPTQ sequentially packed ``[K//8, N]`` int32 weights into ``[K, N]``.

    Args:
        qweight: Packed int32 weights of shape ``[K // 8, N]`` (shifts ``0..28`` along K).
        qzeros: Packed int32 zero-points of shape ``[K // G, N // 8]`` (shifts ``0..28`` along N).
        scales: Group scales of shape ``[K // G, N]``.
        g_idx: Optional int32/int64 tensor of length ``K`` mapping each row to a group index.
        group_size: Nominal group size (inferred from ``K // scales.shape[0]`` if divisible).
        zero_offset: Offset added to unpacked zero-points (standard GPTQ uses ``1``).
        out_dtype: Target floating dtype (defaults to ``scales.dtype``).
    """
    k_packed, n = qweight.shape
    k = k_packed * 8
    n_groups = scales.shape[0]
    if scales.shape[1] != n:
        raise ValueError(f"Expected scales shape ({n_groups}, {n}), got {tuple(scales.shape)}")
    if qzeros.shape != (n_groups, n // 8):
        raise ValueError(
            f"Expected qzeros shape ({n_groups}, {n // 8}), got {tuple(qzeros.shape)}"
        )

    device = qweight.device
    if qzeros.device != device:
        qzeros = qzeros.to(device=device)
    if scales.device != device:
        scales = scales.to(device=device)

    target_dtype = out_dtype if out_dtype is not None else scales.dtype
    if target_dtype not in (torch.float16, torch.bfloat16, torch.float32):
        target_dtype = torch.float16

    shifts = _get_shifts(device, GPTQ_UNPACK_SHIFTS)
    # [K//8, N, 8] -> [K//8, 8, N] -> [K, N]
    w = ((qweight.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF).permute(0, 2, 1).reshape(k, n)
    z = ((qzeros.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF).reshape(n_groups, n) + zero_offset

    if g_idx is not None:
        g_idx_long = g_idx.to(device=device, dtype=torch.long)
        if g_idx_long.shape != (k,):
            raise ValueError(f"Expected g_idx shape ({k},), got {tuple(g_idx_long.shape)}")
        s_rows = scales.index_select(0, g_idx_long).to(target_dtype)
        z_rows = z.index_select(0, g_idx_long).to(target_dtype)
        return (w.to(target_dtype) - z_rows) * s_rows

    eff_group_size = (k // n_groups) if (k % n_groups == 0) else group_size
    if n_groups * eff_group_size != k:
        raise ValueError(f"K={k} does not match n_groups={n_groups} * group_size={eff_group_size}")

    w_g = w.reshape(n_groups, eff_group_size, n).to(target_dtype)
    z_g = z.unsqueeze(1).to(target_dtype)
    s_g = scales.unsqueeze(1).to(target_dtype)
    return ((w_g - z_g) * s_g).reshape(k, n)


def gptq_gemm_w4a16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: Optional[torch.Tensor] = None,
    group_size: int = 128,
    zero_offset: int = 1,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute W4A16 GPTQ matmul on XPU with optional ``g_idx`` row permutation."""
    target_dtype = (
        x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
    )
    w_deq = dequant_gptq_int4(
        qweight,
        qzeros,
        scales,
        g_idx=g_idx,
        group_size=group_size,
        zero_offset=zero_offset,
        out_dtype=target_dtype,
    )
    x_c = x if x.dtype == target_dtype else x.to(target_dtype)
    out = torch.matmul(x_c, w_deq)
    if bias is not None:
        out = out + bias.to(device=out.device, dtype=out.dtype)
    return out


def build_gptq_modules() -> dict[str, types.ModuleType]:
    """Build ``gptq_marlin`` and ``exllama_kernels`` module dicts."""
    marlin = types.ModuleType("gptq_marlin")
    marlin.__version__ = __version__
    marlin.__file__ = __file__
    marlin.__package__ = ""
    marlin._cuda_a770_shim = True
    marlin.GPTQ_UNPACK_SHIFTS = GPTQ_UNPACK_SHIFTS
    marlin.gptq_pack_qweight = gptq_pack_qweight
    marlin.gptq_pack_qzeros = gptq_pack_qzeros
    marlin.dequant_gptq_int4 = dequant_gptq_int4
    marlin.gptq_gemm_w4a16 = gptq_gemm_w4a16
    marlin.gptq_marlin_gemm = gptq_gemm_w4a16

    exllama = types.ModuleType("exllama_kernels")
    exllama.__version__ = __version__
    exllama.__file__ = __file__
    exllama.__package__ = ""
    exllama._cuda_a770_shim = True
    exllama.GPTQ_UNPACK_SHIFTS = GPTQ_UNPACK_SHIFTS
    exllama.gptq_pack_qweight = gptq_pack_qweight
    exllama.gptq_pack_qzeros = gptq_pack_qzeros
    exllama.dequant_gptq_int4 = dequant_gptq_int4
    exllama.gptq_gemm_w4a16 = gptq_gemm_w4a16
    exllama.q4_matmul = gptq_gemm_w4a16
    exllama.ext_q4_matmul = gptq_gemm_w4a16

    return {
        "gptq_marlin": marlin,
        "exllama_kernels": exllama,
    }


# ---------------------------------------------------------------------------
# Nunchaku SVDQuant INT4 + SmoothFactor + Low-Rank LoRA branch
# ---------------------------------------------------------------------------

def svdquant_w4a16_linear(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    lora_down: Optional[torch.Tensor] = None,
    lora_up: Optional[torch.Tensor] = None,
    smooth_factor: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    group_size: int = 128,
    zero_offset: Optional[int] = None,
) -> torch.Tensor:
    """Nunchaku SVDQuant W4A16 linear with activation smoothing and low-rank LoRA branch.

    Computes the canonical SVDQuant formulation:
        ``x_s = x / smooth_factor`` (when ``smooth_factor`` is provided)
        ``out = x_s @ W_deq + (x_s @ L_down) @ L_up + bias``

    Automatically detects GPTQ ``[K//8, N]`` sequential packing (default
    ``zero_offset=1``) vs AWQ ``[K, N//8]`` interleaved packing (default
    ``zero_offset=0``), and accepts both ``[r, K]/[N, r]`` (``nn.Linear``)
    and ``[K, r]/[r, N]`` (matmul) LoRA factor orientations.
    """
    k = x.shape[-1]
    n = scales.shape[1]
    target_dtype = (
        x.dtype if x.dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float16
    )

    if qweight.shape == (k // 8, n):
        z_off = 1 if zero_offset is None else zero_offset
        w_deq = dequant_gptq_int4(
            qweight,
            qzeros,
            scales,
            g_idx=None,
            group_size=group_size,
            zero_offset=z_off,
            out_dtype=target_dtype,
        )
    elif qweight.shape == (k, n // 8):
        w_deq = dequant_awq_int4(qweight, scales, qzeros, out_dtype=target_dtype)
    else:
        raise ValueError(
            f"Unsupported qweight shape {tuple(qweight.shape)} for K={k}, N={n} "
            f"(expected ({k // 8}, {n}) GPTQ or ({k}, {n // 8}) AWQ)"
        )

    x_s = x if x.dtype == target_dtype else x.to(target_dtype)
    if smooth_factor is not None:
        sf = smooth_factor.to(device=x_s.device, dtype=target_dtype)
        x_s = x_s / sf

    out = torch.matmul(x_s, w_deq)

    if lora_down is not None and lora_up is not None:
        ld = lora_down.to(device=x_s.device, dtype=target_dtype)
        lu = lora_up.to(device=x_s.device, dtype=target_dtype)
        # Support nn.Linear layout ([r, K], [N, r]) and matmul layout ([K, r], [r, N]).
        if ld.shape[1] == k and lu.shape[0] == n and ld.shape[0] == lu.shape[1]:
            lora_out = torch.matmul(torch.matmul(x_s, ld.t()), lu.t())
        elif ld.shape[0] == k and lu.shape[1] == n and ld.shape[1] == lu.shape[0]:
            lora_out = torch.matmul(torch.matmul(x_s, ld), lu)
        else:
            raise ValueError(
                f"Incompatible LoRA shapes lora_down={tuple(ld.shape)}, lora_up={tuple(lu.shape)} "
                f"for K={k}, N={n}"
            )
        out = out + lora_out

    if bias is not None:
        out = out + bias.to(device=out.device, dtype=out.dtype)
    return out


class SVDQuantLinear(nn.Module):
    """Drop-in ``nunchaku.SVDQuantLinear`` combining INT4 W4A16 + SmoothQuant + LoRA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        rank: int = 32,
        bias: bool = True,
        pack_format: str = "gptq",
        zero_offset: Optional[int] = None,
        device: Any = None,
        dtype: torch.dtype = torch.float16,
    ) -> None:
        super().__init__()
        if in_features % 8 != 0 or out_features % 8 != 0:
            raise ValueError(
                f"in_features ({in_features}) and out_features ({out_features}) must be divisible by 8"
            )
        if in_features % group_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by group_size ({group_size})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.rank = rank
        self.pack_format = pack_format.lower()
        self.zero_offset = zero_offset
        n_groups = in_features // group_size

        dev_kw = {"device": device} if device is not None else {}
        if self.pack_format == "gptq":
            qw_shape = (in_features // 8, out_features)
        elif self.pack_format == "awq":
            qw_shape = (in_features, out_features // 8)
        else:
            raise ValueError(f"Unsupported pack_format={pack_format!r} (expected 'gptq' or 'awq')")

        self.register_buffer("qweight", torch.zeros(qw_shape, dtype=torch.int32, **dev_kw))
        self.register_buffer(
            "qzeros", torch.zeros((n_groups, out_features // 8), dtype=torch.int32, **dev_kw)
        )
        self.register_buffer(
            "scales", torch.ones((n_groups, out_features), dtype=dtype, **dev_kw)
        )
        self.register_buffer(
            "smooth_factor", torch.ones((in_features,), dtype=dtype, **dev_kw)
        )

        if rank > 0:
            self.lora_down = nn.Parameter(torch.zeros((rank, in_features), dtype=dtype, **dev_kw))
            self.lora_up = nn.Parameter(torch.zeros((out_features, rank), dtype=dtype, **dev_kw))
        else:
            self.register_parameter("lora_down", None)
            self.register_parameter("lora_up", None)

        if bias:
            self.bias = nn.Parameter(torch.zeros((out_features,), dtype=dtype, **dev_kw))
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return svdquant_w4a16_linear(
            x,
            self.qweight,
            self.qzeros,
            self.scales,
            lora_down=self.lora_down,
            lora_up=self.lora_up,
            smooth_factor=self.smooth_factor,
            bias=self.bias,
            group_size=self.group_size,
            zero_offset=self.zero_offset,
        )


def build_nunchaku_modules() -> dict[str, types.ModuleType]:
    """Build ``nunchaku`` module dict for ``sys.meta_path`` injection."""
    mod = types.ModuleType("nunchaku")
    mod.__version__ = __version__
    mod.__file__ = __file__
    mod.__package__ = "nunchaku"
    mod.__path__ = []
    mod._cuda_a770_shim = True
    mod.svdquant_w4a16_linear = svdquant_w4a16_linear
    mod.SVDQuantLinear = SVDQuantLinear
    return {"nunchaku": mod}


__all__ = [
    "__version__",
    "AWQ_ORDER",
    "AWQ_UNPACK_SHIFTS",
    "GPTQ_UNPACK_SHIFTS",
    "awq_pack_int4",
    "dequant_awq_int4",
    "gemm_forward_cuda",
    "gemm_forward_cuda_new",
    "gemv_forward_cuda",
    "build_awq_ext_modules",
    "gptq_pack_qweight",
    "gptq_pack_qzeros",
    "dequant_gptq_int4",
    "gptq_gemm_w4a16",
    "build_gptq_modules",
    "svdquant_w4a16_linear",
    "SVDQuantLinear",
    "build_nunchaku_modules",
]
