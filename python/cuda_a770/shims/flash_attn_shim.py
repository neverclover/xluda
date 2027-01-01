"""High-performance ``flash_attn`` shim backed by PyTorch XPU SDPA (and optional OmniXPU SDP).

Supports ``[B, S, H, D]`` FlashAttention-2 tensor layout with minimal overhead:
transpose to ``[B, H, S, D]`` -> ``F.scaled_dot_product_attention`` -> transpose back.
When ``CUDA_A770_USE_OMNI_SDP=1`` and ``omni_xpu_kernel`` is installed, matching
Intel Arc A770 DG2 BF16 shapes can optionally dispatch to ``omni_xpu_kernel.sdp``.
"""

from __future__ import annotations

import inspect
import os
import types
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn.functional as F

__version__ = "2.7.4.post1"

_OMNI_SDP_FN = None
_OMNI_CHECKED = False

try:
    _SDPA_SUPPORTS_ENABLE_GQA = "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
except Exception:
    _SDPA_SUPPORTS_ENABLE_GQA = False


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


def _build_window_mask(
    sq: int,
    sk: int,
    window_size: Tuple[int, int],
    causal: bool,
    device: torch.device,
) -> torch.Tensor:
    left, right = window_size
    if causal:
        right = 0
    row = torch.arange(sq, device=device).unsqueeze(1)
    col = torch.arange(sk, device=device).unsqueeze(0)
    # Align bottoms when sq != sk (matches FlashAttention causal semantics)
    offset = sk - sq
    diff = col - (row + offset)
    mask = torch.ones((sq, sk), dtype=torch.bool, device=device)
    if left >= 0:
        mask = mask & (diff >= -left)
    if right >= 0:
        mask = mask & (diff <= right)
    return mask


def _build_alibi_bias(
    alibi_slopes: torch.Tensor,
    sq: int,
    sk: int,
    causal: bool,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    row = torch.arange(sq, device=device, dtype=torch.float32).unsqueeze(1)
    col = torch.arange(sk, device=device, dtype=torch.float32).unsqueeze(0)
    rel_pos = col - (row + (sk - sq))
    bias = -torch.abs(rel_pos).unsqueeze(0) * alibi_slopes.to(device=device, dtype=torch.float32).view(-1, 1, 1)
    if causal:
        causal_mask = rel_pos > 0
        bias = bias.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
    return bias.to(dtype=dtype)


def _sdpa_bshd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, None]]:
    del deterministic  # PyTorch XPU SDPA handles determinism internally
    bsz, sq, hq, d = q.shape
    sk = k.shape[1]
    hk = k.shape[2]
    enable_gqa = hk != hq

    # Fast optional dispatch to OmniXPU kernel on matching A770 DG2 BF16 shapes
    if (
        not return_attn_probs
        and dropout_p == 0.0
        and softcap == 0.0
        and alibi_slopes is None
        and window_size == (-1, -1)
        and q.dtype == torch.bfloat16
        and d == 128
        and sq >= 2048
        and sk >= 2048
        and q.device.type == "xpu"
    ):
        omni_sdp = _get_omni_sdp()
        if omni_sdp is not None and not enable_gqa:
            try:
                q_h = q.transpose(1, 2).contiguous()
                k_h = k.transpose(1, 2).contiguous()
                v_h = v.transpose(1, 2).contiguous()
                out_h = omni_sdp(q_h, k_h, v_h, scale=softmax_scale, is_causal=causal)
                return out_h.transpose(1, 2).contiguous()
            except Exception:
                pass

    # [B, S, H, D] -> [B, H, S, D]
    qt = q.transpose(1, 2)
    kt = k.transpose(1, 2)
    vt = v.transpose(1, 2)

    if enable_gqa and not hasattr(F.scaled_dot_product_attention, "__call__"):
        enable_gqa = False
    use_gqa_arg = enable_gqa
    if enable_gqa:
        # Repeat KV heads only if PyTorch version lacks enable_gqa support
        try:
            import inspect

            if "enable_gqa" not in inspect.signature(F.scaled_dot_product_attention).parameters:
                rep = hq // hk
                kt = kt.repeat_interleave(rep, dim=1)
                vt = vt.repeat_interleave(rep, dim=1)
                use_gqa_arg = False
        except Exception:
            rep = hq // hk
            kt = kt.repeat_interleave(rep, dim=1)
            vt = vt.repeat_interleave(rep, dim=1)
            use_gqa_arg = False

    has_window = window_size != (-1, -1)
    needs_manual = softcap > 0.0 or alibi_slopes is not None or return_attn_probs

    if not needs_manual and not has_window:
        kwargs = {
            "dropout_p": dropout_p,
            "is_causal": causal,
        }
        if softmax_scale is not None:
            kwargs["scale"] = softmax_scale
        if use_gqa_arg:
            kwargs["enable_gqa"] = True
        out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs).transpose(1, 2).contiguous()
        return out

    if not needs_manual and has_window:
        attn_mask = _build_window_mask(sq, sk, window_size, causal, q.device)
        kwargs = {
            "attn_mask": attn_mask,
            "dropout_p": dropout_p,
            "is_causal": False,
        }
        if softmax_scale is not None:
            kwargs["scale"] = softmax_scale
        if use_gqa_arg:
            kwargs["enable_gqa"] = True
        out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs).transpose(1, 2).contiguous()
        return out

    # Fallback path for softcap / alibi / return_attn_probs
    if enable_gqa and use_gqa_arg:
        rep = hq // hk
        kt = kt.repeat_interleave(rep, dim=1)
        vt = vt.repeat_interleave(rep, dim=1)
    scale = softmax_scale if softmax_scale is not None else (d ** -0.5)
    scores = torch.matmul(qt, kt.transpose(-2, -1)) * scale
    if softcap > 0.0:
        scores = torch.tanh(scores / softcap) * softcap
    if alibi_slopes is not None:
        slopes = alibi_slopes
        if slopes.dim() == 2:
            slopes = slopes[0]
        scores = scores + _build_alibi_bias(slopes, sq, sk, causal, scores.dtype, q.device).unsqueeze(0)
    elif causal or has_window:
        mask = _build_window_mask(sq, sk, window_size, causal, q.device)
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
    lse = torch.logsumexp(scores.float(), dim=-1)
    probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    if dropout_p > 0.0:
        probs = F.dropout(probs, p=dropout_p, training=True)
    out = torch.matmul(probs, vt).transpose(1, 2).contiguous()
    if return_attn_probs:
        return out, lse, None
    return out


def flash_attn_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Drop-in FlashAttention-2 ``flash_attn_func`` for ``[B, S, H, D]`` tensors."""
    return _sdpa_bshd(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_qkvpacked_func(
    qkv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Drop-in ``flash_attn_qkvpacked_func`` for ``[B, S, 3, H, D]`` tensors."""
    q, k, v = qkv.unbind(dim=2)
    return _sdpa_bshd(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Drop-in ``flash_attn_kvpacked_func`` for ``q:[B,S,Hq,D], kv:[B,S,2,Hk,D]``."""
    k, v = kv.unbind(dim=2)
    return _sdpa_bshd(
        q,
        k,
        v,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
    block_table: Optional[torch.Tensor] = None,
):
    """Drop-in ``flash_attn_varlen_func`` for packed ``[total_S, H, D]`` tensors."""
    del max_seqlen_q, max_seqlen_k, block_table
    cu_q = cu_seqlens_q.tolist()
    cu_k = cu_seqlens_k.tolist()
    batch = len(cu_q) - 1
    outs = []
    lses = []
    for i in range(batch):
        qs, qe = int(cu_q[i]), int(cu_q[i + 1])
        ks, ke = int(cu_k[i]), int(cu_k[i + 1])
        if qe <= qs:
            continue
        qi = q[qs:qe].unsqueeze(0)
        ki = k[ks:ke].unsqueeze(0)
        vi = v[ks:ke].unsqueeze(0)
        slopes_i = alibi_slopes[i : i + 1] if (alibi_slopes is not None and alibi_slopes.dim() == 2) else alibi_slopes
        res = _sdpa_bshd(
            qi,
            ki,
            vi,
            dropout_p=dropout_p,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            softcap=softcap,
            alibi_slopes=slopes_i,
            deterministic=deterministic,
            return_attn_probs=return_attn_probs,
        )
        if return_attn_probs:
            oi, lsei, _ = res
            outs.append(oi.squeeze(0))
            lses.append(lsei.squeeze(0))
        else:
            outs.append(res.squeeze(0))
    out = torch.cat(outs, dim=0) if outs else q.new_empty(q.shape)
    if return_attn_probs:
        lse = torch.cat(lses, dim=-1) if lses else q.new_empty((q.shape[1], 0), dtype=torch.float32)
        return out, lse, None
    return out


def flash_attn_varlen_qkvpacked_func(
    qkv: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    """Drop-in ``flash_attn_varlen_qkvpacked_func`` for ``[total_S, 3, H, D]``."""
    q, k, v = qkv.unbind(dim=1)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens,
        cu_seqlens_k=cu_seqlens,
        max_seqlen_q=max_seqlen,
        max_seqlen_k=max_seqlen,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def flash_attn_varlen_kvpacked_func(
    q: torch.Tensor,
    kv: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    dropout_p: float = 0.0,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    deterministic: bool = False,
    return_attn_probs: bool = False,
):
    k, v = kv.unbind(dim=1)
    return flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        dropout_p=dropout_p,
        softmax_scale=softmax_scale,
        causal=causal,
        window_size=window_size,
        softcap=softcap,
        alibi_slopes=alibi_slopes,
        deterministic=deterministic,
        return_attn_probs=return_attn_probs,
    )


def _repeat_kv_bhsd(kt: torch.Tensor, vt: torch.Tensor, hq: int) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, hk, sk, d = kt.shape
    if hk == hq:
        return kt, vt
    rep = hq // hk
    kt = kt.unsqueeze(2).expand(bsz, hk, rep, sk, d).reshape(bsz, hq, sk, d)
    vt = vt.unsqueeze(2).expand(bsz, hk, rep, sk, d).reshape(bsz, hq, sk, d)
    return kt, vt


def _positions_from_cu_seqlens(
    cu_seqlens: torch.Tensor,
    total_tokens: int,
    seqlen_offsets: Union[int, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    cu = cu_seqlens.to(device=device, dtype=torch.long)
    seqlens = cu[1:] - cu[:-1]
    batch_size = seqlens.numel()
    batch_ids = torch.repeat_interleave(
        torch.arange(batch_size, device=device, dtype=torch.long),
        seqlens,
        output_size=total_tokens,
    )
    starts = torch.repeat_interleave(cu[:-1], seqlens, output_size=total_tokens)
    pos = torch.arange(total_tokens, device=device, dtype=torch.long) - starts
    if isinstance(seqlen_offsets, torch.Tensor):
        offs = seqlen_offsets.to(device=device, dtype=torch.long)
        if offs.dim() == 0:
            pos = pos + offs
        else:
            pos = pos + offs[batch_ids]
    elif int(seqlen_offsets) != 0:
        pos = pos + int(seqlen_offsets)
    return pos


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleaved: bool = False,
    inplace: bool = False,
    seqlen_offsets: Union[int, torch.Tensor] = 0,
    cu_seqlens: Optional[torch.Tensor] = None,
    max_seqlen: Optional[int] = None,
) -> torch.Tensor:
    """Drop-in ``flash_attn.layers.rotary.apply_rotary_emb``.

    Supports:
      - 4D ``[B, S, H, D]`` (with int or per-batch tensor ``seqlen_offsets``)
      - 3D ``[total_S, H, D]`` with ``cu_seqlens`` (or unbatched ``[S, H, D]``)
      - Partial rotary dimensions (``cos.shape[-1] * 2 <= D``)
      - Both ``interleaved=False`` (NeoX half-split) and ``interleaved=True`` (even/odd pairs)
    """
    del max_seqlen
    d = x.shape[-1]
    rot_half = cos.shape[-1]
    rot_dim = rot_half * 2
    if rot_dim > d:
        raise ValueError(f"Rotary dimension {rot_dim} (2 * {rot_half}) exceeds head_dim {d}")

    cos_f = cos.to(device=x.device, dtype=torch.float32)
    sin_f = sin.to(device=x.device, dtype=torch.float32)

    if x.dim() == 4:
        bsz, seqlen, _, _ = x.shape
        if isinstance(seqlen_offsets, torch.Tensor):
            offs = seqlen_offsets.to(device=x.device, dtype=torch.long)
            if offs.dim() == 0:
                pos = torch.arange(seqlen, device=x.device, dtype=torch.long).unsqueeze(0) + offs
                cos_sel = cos_f[pos].unsqueeze(2)  # [1, S, 1, rot_half]
                sin_sel = sin_f[pos].unsqueeze(2)
            else:
                if offs.shape[0] != bsz:
                    raise ValueError(f"seqlen_offsets length {offs.shape[0]} != batch size {bsz}")
                pos = offs.unsqueeze(1) + torch.arange(seqlen, device=x.device, dtype=torch.long).unsqueeze(0)
                cos_sel = cos_f[pos].unsqueeze(2)  # [B, S, 1, rot_half]
                sin_sel = sin_f[pos].unsqueeze(2)
        else:
            off = int(seqlen_offsets)
            cos_sel = cos_f[off : off + seqlen].view(1, seqlen, 1, rot_half)
            sin_sel = sin_f[off : off + seqlen].view(1, seqlen, 1, rot_half)
    elif x.dim() == 3:
        total_s = x.shape[0]
        if cu_seqlens is not None:
            pos = _positions_from_cu_seqlens(cu_seqlens, total_s, seqlen_offsets, x.device)
            cos_sel = cos_f[pos].unsqueeze(1)  # [total_S, 1, rot_half]
            sin_sel = sin_f[pos].unsqueeze(1)
        else:
            off = int(seqlen_offsets.item()) if isinstance(seqlen_offsets, torch.Tensor) else int(seqlen_offsets)
            cos_sel = cos_f[off : off + total_s].unsqueeze(1)
            sin_sel = sin_f[off : off + total_s].unsqueeze(1)
    else:
        raise ValueError(f"apply_rotary_emb expects 3D or 4D tensor, got shape {tuple(x.shape)}")

    x_rot = x[..., :rot_dim].float()
    if interleaved:
        x1 = x_rot[..., 0::2]
        x2 = x_rot[..., 1::2]
        o1 = x1 * cos_sel - x2 * sin_sel
        o2 = x1 * sin_sel + x2 * cos_sel
        out_rot = torch.stack((o1, o2), dim=-1).flatten(-2).to(x.dtype)
    else:
        x1 = x_rot[..., :rot_half]
        x2 = x_rot[..., rot_half:]
        o1 = x1 * cos_sel - x2 * sin_sel
        o2 = x1 * sin_sel + x2 * cos_sel
        out_rot = torch.cat((o1, o2), dim=-1).to(x.dtype)

    if inplace:
        x[..., :rot_dim].copy_(out_rot)
        return x

    if rot_dim == d:
        return out_rot
    return torch.cat((out_rot, x[..., rot_dim:]), dim=-1)


def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    block_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    alibi_slopes: Optional[torch.Tensor] = None,
    num_splits: int = 0,
    return_softmax_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Drop-in ``flash_attn_with_kvcache`` with GPU-resident XPU KV update & PagedAttention.

    Supports:
      - In-place KV cache write at ``cache_seqlens`` (int or ``[B]`` tensor), honoring ``cache_batch_idx``
      - PagedAttention gather/write via ``block_table`` (cache shape ``[num_blocks, block_size, H_kv, D]``)
      - Optional RoPE via ``rotary_cos``/``rotary_sin`` (``rotary_interleaved=True/False``)
      - Bottom-right aligned ``causal``, ``window_size``, ``softcap``, ``alibi_slopes``, ``cache_leftpad``
      - GQA and ``return_softmax_lse`` (returns ``(out, lse)`` with ``lse`` shape ``[B, H_q, S_q]`` float32)
    """
    del num_splits
    if q.dim() != 4:
        raise ValueError(f"q must be 4D [B, S_q, H_q, D], got {tuple(q.shape)}")
    bsz, sq, hq, d = q.shape
    device = q.device
    has_new_kv = k is not None and v is not None
    if (k is None) != (v is None):
        raise ValueError("k and v must both be provided or both be None")

    # Combined 2-kernel L0-replay / pre-packed KV append + paged decode fast path (strict subset of fast conditions).
    if (
        has_new_kv
        and cache_batch_idx is None
        and rotary_cos is None
        and rotary_sin is None
        and block_table is not None
        and sq == 1
        and cache_leftpad is None
        and alibi_slopes is None
        and not return_softmax_lse
        and (softcap is None or float(softcap) <= 0.0)
        and (window_size is None or len(window_size) < 1 or window_size[0] is None or int(window_size[0]) < 0)
        and q.dtype == torch.float16
        and k_cache.dtype == torch.float16
        and v_cache.dtype == torch.float16
        and q.is_contiguous()
        and not q.requires_grad
        and isinstance(cache_seqlens, torch.Tensor)
        and cache_seqlens.dtype == torch.int32
        and cache_seqlens.device == device
        and cache_seqlens.is_contiguous()
    ):
        try:
            from . import esimd_l0 as _esimd_l0_c
            fast_pair = _esimd_l0_c.try_kv_append_and_paged_decode(
                q.squeeze(1), k_cache, v_cache, k, v, block_table, cache_seqlens, int(k_cache.shape[1]), softmax_scale
            )
        except Exception:
            fast_pair = None
        if fast_pair is not None:
            return fast_pair[0].unsqueeze(1).contiguous()


    # Resolve starting cache sequence lengths (length already present before appending k/v)
    if cache_seqlens is None:
        if has_new_kv:
            seqlens_t = torch.zeros((bsz,), dtype=torch.long, device=device)
        elif block_table is not None:
            seqlens_t = torch.full((bsz,), block_table.shape[1] * k_cache.shape[1], dtype=torch.long, device=device)
        else:
            seqlens_t = torch.full((bsz,), k_cache.shape[1], dtype=torch.long, device=device)
    elif isinstance(cache_seqlens, int):
        seqlens_t = torch.full((bsz,), cache_seqlens, dtype=torch.long, device=device)
    else:
        seqlens_t = cache_seqlens.to(device=device, dtype=torch.long)
        if seqlens_t.dim() == 0:
            seqlens_t = seqlens_t.expand(bsz)

    # Apply optional rotary embedding to q and new k
    q_eff = q
    k_eff = k
    if rotary_cos is not None and rotary_sin is not None:
        q_eff = apply_rotary_emb(
            q,
            rotary_cos,
            rotary_sin,
            interleaved=rotary_interleaved,
            inplace=False,
            seqlen_offsets=seqlens_t,
        )
        if has_new_kv:
            k_eff = apply_rotary_emb(
                k,
                rotary_cos,
                rotary_sin,
                interleaved=rotary_interleaved,
                inplace=False,
                seqlen_offsets=seqlens_t,
            )

    # In-place GPU-resident KV cache update
    seq_after_kv = None
    if has_new_kv and block_table is not None and cache_batch_idx is None:
        try:
            from . import esimd_l0 as _esimd_l0
            seq_after_kv = _esimd_l0.try_kv_append_paged(
                k_cache, v_cache, k_eff, v, block_table, seqlens_t, int(k_eff.shape[1])
            )
        except Exception:
            seq_after_kv = None
    if has_new_kv:
        if seq_after_kv is not None:
            total_seqlens = seq_after_kv
        else:
            sk_new = k_eff.shape[1]
            pos = seqlens_t.unsqueeze(1) + torch.arange(sk_new, device=device, dtype=torch.long).unsqueeze(0)
            if block_table is None:
                batch_idx = (
                    cache_batch_idx.to(device=device, dtype=torch.long)
                    if cache_batch_idx is not None
                    else torch.arange(bsz, device=device, dtype=torch.long)
                )
                b_idx = batch_idx.unsqueeze(1).expand(bsz, sk_new)
                k_cache[b_idx, pos] = k_eff.to(k_cache.dtype)
                v_cache[b_idx, pos] = v.to(v_cache.dtype)
            else:
                block_size = k_cache.shape[1]
                bt = block_table.to(device=device, dtype=torch.long)
                logical_blk = pos // block_size
                blk_offset = pos % block_size
                phys_blk = bt.gather(1, logical_blk)
                k_cache[phys_blk, blk_offset] = k_eff.to(k_cache.dtype)
                v_cache[phys_blk, blk_offset] = v.to(v_cache.dtype)
            total_seqlens = seqlens_t + sk_new
    else:
        total_seqlens = seqlens_t

    if (
        block_table is not None
        and sq == 1
        and cache_leftpad is None
        and alibi_slopes is None
        and not return_softmax_lse
        and (softcap is None or float(softcap) <= 0.0)
        and (window_size is None or len(window_size) < 1 or window_size[0] is None or int(window_size[0]) < 0)
        and q_eff.dtype == torch.float16
        and k_cache.dtype == torch.float16
        and v_cache.dtype == torch.float16
        and q_eff.is_contiguous()
        and not q_eff.requires_grad
    ):
        try:
            from . import esimd_l0 as _esimd_l0
            fa_out = _esimd_l0.try_flash_attn_kvcache_paged(
                q_eff.squeeze(1), k_cache, v_cache, block_table, total_seqlens, int(k_cache.shape[1]), softmax_scale
            )
        except Exception:
            fa_out = None
        if fa_out is not None:
            return fa_out.unsqueeze(1).contiguous()

    max_sk = int(total_seqlens.max().item()) if bsz > 0 else 0
    if max_sk <= 0:
        out_empty = q.new_zeros(q.shape)
        if return_softmax_lse:
            lse_empty = q.new_full((bsz, hq, sq), float("-inf"), dtype=torch.float32)
            return out_empty, lse_empty
        return out_empty

    # Gather active K/V tensor of shape [B, max_sk, H_kv, D]
    if block_table is None:
        if cache_batch_idx is not None:
            b_idx = cache_batch_idx.to(device=device, dtype=torch.long)
            k_full = k_cache[b_idx, :max_sk]
            v_full = v_cache[b_idx, :max_sk]
        else:
            k_full = k_cache[:, :max_sk]
            v_full = v_cache[:, :max_sk]
    else:
        block_size = k_cache.shape[1]
        num_blocks_needed = (max_sk + block_size - 1) // block_size
        bt_safe = block_table[:, :num_blocks_needed].to(device=device, dtype=torch.long).clamp(min=0)
        h_kv = k_cache.shape[2]
        k_full = k_cache[bt_safe].reshape(bsz, num_blocks_needed * block_size, h_kv, d)[:, :max_sk]
        v_full = v_cache[bt_safe].reshape(bsz, num_blocks_needed * block_size, h_kv, d)[:, :max_sk]

    # Convert to [B, H, S, D]
    qt = q_eff.transpose(1, 2)
    kt = k_full.transpose(1, 2).to(q_eff.dtype)
    vt = v_full.transpose(1, 2).to(q_eff.dtype)
    h_kv = kt.shape[1]
    enable_gqa = h_kv != hq

    left, right = window_size
    if causal:
        right = 0
    has_window = left >= 0 or right >= 0
    has_leftpad = cache_leftpad is not None
    uniform_len = bool((total_seqlens == max_sk).all().item())
    needs_manual = softcap > 0.0 or alibi_slopes is not None or return_softmax_lse

    # Fast SDPA path when no softcap/alibi/lse
    if not needs_manual:
        use_gqa_arg = enable_gqa and _SDPA_SUPPORTS_ENABLE_GQA
        if enable_gqa and not use_gqa_arg:
            kt, vt = _repeat_kv_bhsd(kt, vt, hq)

        kwargs = {"dropout_p": 0.0}
        if softmax_scale is not None:
            kwargs["scale"] = softmax_scale
        if use_gqa_arg:
            kwargs["enable_gqa"] = True

        if uniform_len and not has_leftpad and not has_window:
            kwargs["is_causal"] = False
            out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs).transpose(1, 2).contiguous()
            return out

        if uniform_len and not has_leftpad and causal and left < 0 and sq == max_sk:
            kwargs["is_causal"] = True
            out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs).transpose(1, 2).contiguous()
            return out

        # Build exact per-batch bottom-right aligned mask [B, 1, Sq, max_sk]
        col = torch.arange(max_sk, device=device, dtype=torch.long).view(1, 1, max_sk)
        row = torch.arange(sq, device=device, dtype=torch.long).view(1, sq, 1)
        valid = col < total_seqlens.view(bsz, 1, 1)
        if has_leftpad:
            lp = cache_leftpad.to(device=device, dtype=torch.long).view(bsz, 1, 1)
            valid = valid & (col >= lp)
        if causal or has_window:
            q_pos = (total_seqlens - sq).view(bsz, 1, 1) + row
            diff = col - q_pos
            if left >= 0:
                valid = valid & (diff >= -left)
            if right >= 0:
                valid = valid & (diff <= right)
        kwargs["attn_mask"] = valid.unsqueeze(1)
        kwargs["is_causal"] = False
        out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs).transpose(1, 2).contiguous()
        return out

    # Manual float32 path for softcap / alibi_slopes / return_softmax_lse
    if enable_gqa:
        kt, vt = _repeat_kv_bhsd(kt, vt, hq)
    scale = softmax_scale if softmax_scale is not None else (d ** -0.5)
    scores = torch.matmul(qt.float(), kt.float().transpose(-2, -1)) * scale
    if softcap > 0.0:
        scores = torch.tanh(scores / softcap) * softcap

    col = torch.arange(max_sk, device=device, dtype=torch.long).view(1, 1, max_sk)
    row = torch.arange(sq, device=device, dtype=torch.long).view(1, sq, 1)
    q_pos = (total_seqlens - sq).view(bsz, 1, 1) + row
    diff = col - q_pos

    if alibi_slopes is not None:
        slopes = alibi_slopes.to(device=device, dtype=torch.float32)
        if slopes.dim() == 1:
            slopes = slopes.view(1, -1, 1, 1)
        else:
            slopes = slopes.view(bsz, -1, 1, 1)
        scores = scores - torch.abs(diff.float()).unsqueeze(1) * slopes

    valid = col < total_seqlens.view(bsz, 1, 1)
    if has_leftpad:
        lp = cache_leftpad.to(device=device, dtype=torch.long).view(bsz, 1, 1)
        valid = valid & (col >= lp)
    if causal or has_window:
        if left >= 0:
            valid = valid & (diff >= -left)
        if right >= 0:
            valid = valid & (diff <= right)

    scores = scores.masked_fill(~valid.unsqueeze(1), float("-inf"))
    lse = torch.logsumexp(scores, dim=-1)  # [B, H_q, S_q] float32
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, vt.float()).to(q.dtype).transpose(1, 2).contiguous()
    if return_softmax_lse:
        return out, lse
    return out


def index_first_axis(x: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Drop-in ``flash_attn.bert_padding.index_first_axis``."""
    return torch.index_select(x, 0, indices.to(device=x.device, dtype=torch.long))


def unpad_input(
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor,
    unused_mask: Optional[torch.Tensor] = None,
):
    """Drop-in ``flash_attn.bert_padding.unpad_input`` (FA2.7 5-tuple return)."""
    used_seqlens_in_batch = attention_mask.sum(dim=-1, dtype=torch.int32)
    if unused_mask is not None:
        combined_mask = attention_mask.bool() | unused_mask.bool()
        seqlens_in_batch = combined_mask.sum(dim=-1, dtype=torch.int32)
        indices = torch.nonzero(combined_mask.flatten(), as_tuple=False).flatten()
    else:
        seqlens_in_batch = used_seqlens_in_batch
        indices = torch.nonzero(attention_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = int(seqlens_in_batch.max().item()) if seqlens_in_batch.numel() > 0 else 0
    cu_seqlens = F.pad(torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.int32), (1, 0))
    flat = hidden_states.reshape(hidden_states.shape[0] * hidden_states.shape[1], *hidden_states.shape[2:])
    return (
        index_first_axis(flat, indices),
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
        used_seqlens_in_batch,
    )


def pad_input(
    hidden_states: torch.Tensor,
    indices: torch.Tensor,
    batch: int,
    seqlen: int,
) -> torch.Tensor:
    """Drop-in ``flash_attn.bert_padding.pad_input``."""
    other_shape = hidden_states.shape[1:]
    out = hidden_states.new_zeros((batch * seqlen, *other_shape))
    out[indices.to(device=hidden_states.device, dtype=torch.long)] = hidden_states
    return out.reshape(batch, seqlen, *other_shape)


def build_flash_attn_modules() -> Dict[str, types.ModuleType]:
    """Build ``flash_attn`` package & submodule shims marked with ``_cuda_a770_shim = True``."""
    fa = types.ModuleType("flash_attn")
    fa.__version__ = __version__
    fa.__path__ = []
    fa._cuda_a770_shim = True

    fai = types.ModuleType("flash_attn.flash_attn_interface")
    fai.__version__ = __version__
    fai._cuda_a770_shim = True

    layers = types.ModuleType("flash_attn.layers")
    layers.__path__ = []
    layers._cuda_a770_shim = True

    rotary = types.ModuleType("flash_attn.layers.rotary")
    rotary._cuda_a770_shim = True
    rotary.apply_rotary_emb = apply_rotary_emb

    bert_padding = types.ModuleType("flash_attn.bert_padding")
    bert_padding._cuda_a770_shim = True
    bert_padding.unpad_input = unpad_input
    bert_padding.pad_input = pad_input
    bert_padding.index_first_axis = index_first_axis

    iface_fns = {
        "flash_attn_func": flash_attn_func,
        "flash_attn_qkvpacked_func": flash_attn_qkvpacked_func,
        "flash_attn_kvpacked_func": flash_attn_kvpacked_func,
        "flash_attn_varlen_func": flash_attn_varlen_func,
        "flash_attn_varlen_qkvpacked_func": flash_attn_varlen_qkvpacked_func,
        "flash_attn_varlen_kvpacked_func": flash_attn_varlen_kvpacked_func,
        "flash_attn_with_kvcache": flash_attn_with_kvcache,
    }
    for name, fn in iface_fns.items():
        setattr(fa, name, fn)
        setattr(fai, name, fn)

    layers.rotary = rotary
    fa.flash_attn_interface = fai
    fa.layers = layers
    fa.bert_padding = bert_padding

    return {
        "flash_attn": fa,
        "flash_attn.flash_attn_interface": fai,
        "flash_attn.layers": layers,
        "flash_attn.layers.rotary": rotary,
        "flash_attn.bert_padding": bert_padding,
    }


def build_flash_attn_3_modules() -> Dict[str, types.ModuleType]:
    """Build FlashAttention-3 ``flash_attn_interface`` alias shim."""
    fa3 = types.ModuleType("flash_attn_interface")
    fa3.__version__ = "3.0.0b1"
    fa3._cuda_a770_shim = True
    fa3.flash_attn_func = flash_attn_func
    fa3.flash_attn_varlen_func = flash_attn_varlen_func
    fa3.flash_attn_with_kvcache = flash_attn_with_kvcache
    fa3.flash_attn_qkvpacked_func = flash_attn_qkvpacked_func
    fa3.flash_attn_kvpacked_func = flash_attn_kvpacked_func
    fa3.flash_attn_varlen_qkvpacked_func = flash_attn_varlen_qkvpacked_func
    fa3.flash_attn_varlen_kvpacked_func = flash_attn_varlen_kvpacked_func
    return {
        "flash_attn_interface": fa3,
    }


__all__ = [
    "__version__",
    "flash_attn_func",
    "flash_attn_qkvpacked_func",
    "flash_attn_kvpacked_func",
    "flash_attn_varlen_func",
    "flash_attn_varlen_qkvpacked_func",
    "flash_attn_varlen_kvpacked_func",
    "flash_attn_with_kvcache",
    "apply_rotary_emb",
    "unpad_input",
    "pad_input",
    "index_first_axis",
    "build_flash_attn_modules",
    "build_flash_attn_3_modules",
]
