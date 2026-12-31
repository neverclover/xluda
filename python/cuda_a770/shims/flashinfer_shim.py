"""High-performance ``flashinfer`` shim backed by PyTorch XPU ops & SDPA.

Targets ``flashinfer == 0.2.3`` APIs with GPU-resident XPU implementations:
  - ``single_prefill_with_kv_cache`` / ``single_decode_with_kv_cache``
  - ``BatchPrefillWithRaggedKVCacheWrapper``
  - ``BatchPrefillWithPagedKVCacheWrapper``
  - ``BatchDecodeWithPagedKVCacheWrapper``
  - ``rmsnorm`` / ``fused_add_rmsnorm``
  - ``apply_rope`` / ``apply_llama31_rope``
  - ``silu_and_mul`` / ``gelu_and_mul``
  - ``top_p_sampling_from_probs`` / ``top_k_top_p_sampling_from_probs``
  - ``merge_state`` (base-2 LSE online state merging, matching FlashInfer ``cascade``)

LSE convention: all ``return_lse=True`` outputs and ``merge_state`` inputs/outputs
use base-2 log-sum-exp ``log2(sum exp(scores))`` in ``torch.float32``, matching
FlashInfer 0.2.3 CUDA kernels.
"""

from __future__ import annotations

import inspect
import math
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F

__version__ = "0.2.3"

_LOG2E = 1.4426950408889634

try:
    _SDPA_SUPPORTS_ENABLE_GQA = "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
except Exception:
    _SDPA_SUPPORTS_ENABLE_GQA = False


def _validate_kv_layout(kv_layout: str) -> str:
    layout = kv_layout.upper()
    if layout not in ("NHD", "HND"):
        raise ValueError(f"Unsupported kv_layout {kv_layout!r}; expected 'NHD' or 'HND'")
    return layout


def _repeat_kv_bhsd(kt: torch.Tensor, vt: torch.Tensor, hq: int) -> Tuple[torch.Tensor, torch.Tensor]:
    bsz, hk, sk, d = kt.shape
    if hk == hq:
        return kt, vt
    rep = hq // hk
    kt = kt.unsqueeze(2).expand(bsz, hk, rep, sk, d).reshape(bsz, hq, sk, d)
    vt = vt.unsqueeze(2).expand(bsz, hk, rep, sk, d).reshape(bsz, hq, sk, d)
    return kt, vt


def _unpack_paged_kv(
    paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], List[torch.Tensor]],
) -> Tuple[torch.Tensor, torch.Tensor]:
    if isinstance(paged_kv_cache, (tuple, list)):
        if len(paged_kv_cache) != 2:
            raise ValueError(f"paged_kv_cache tuple must have length 2 (k_cache, v_cache), got {len(paged_kv_cache)}")
        return paged_kv_cache[0], paged_kv_cache[1]
    if isinstance(paged_kv_cache, torch.Tensor) and paged_kv_cache.dim() == 5 and paged_kv_cache.shape[1] == 2:
        return paged_kv_cache[:, 0], paged_kv_cache[:, 1]
    raise ValueError("paged_kv_cache must be (k_cache, v_cache) or tensor of shape [num_pages, 2, ...]")


def _build_bool_mask(
    sq: int,
    sk: int,
    causal: bool,
    window_left: int,
    device: torch.device,
) -> torch.Tensor:
    row = torch.arange(sq, device=device, dtype=torch.long).unsqueeze(1)
    col = torch.arange(sk, device=device, dtype=torch.long).unsqueeze(0)
    diff = col - (row + (sk - sq))
    mask = torch.ones((sq, sk), dtype=torch.bool, device=device)
    if causal:
        mask = mask & (diff <= 0)
    if window_left >= 0:
        mask = mask & (diff >= -window_left)
    return mask


def _core_attention_bhsd(
    qt: torch.Tensor,
    kt: torch.Tensor,
    vt: torch.Tensor,
    *,
    causal: bool = False,
    sm_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: float = 0.0,
    custom_mask: Optional[torch.Tensor] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Core batched attention on ``[B, H, S, D]`` tensors.

    Returns ``out: [B, H_q, S_q, D]`` or ``(out, lse_base2: [B, H_q, S_q])``.
    """
    _, hq, sq, d = qt.shape
    hk = kt.shape[1]
    sk = kt.shape[2]
    enable_gqa = hk != hq
    has_window = window_left >= 0
    needs_manual = return_lse or (logits_soft_cap is not None and logits_soft_cap > 0.0)

    if sk == 0:
        out_empty = qt.new_zeros((qt.shape[0], hq, sq, vt.shape[-1]))
        if return_lse:
            lse_empty = qt.new_full((qt.shape[0], hq, sq), float("-inf"), dtype=torch.float32)
            return out_empty, lse_empty
        return out_empty

    if not needs_manual:
        use_gqa_arg = enable_gqa and _SDPA_SUPPORTS_ENABLE_GQA
        if enable_gqa and not use_gqa_arg:
            kt, vt = _repeat_kv_bhsd(kt, vt, hq)

        kwargs: Dict[str, Any] = {"dropout_p": 0.0}
        if sm_scale is not None:
            kwargs["scale"] = sm_scale
        if use_gqa_arg:
            kwargs["enable_gqa"] = True

        if custom_mask is not None:
            cm = custom_mask.to(device=qt.device)
            if cm.dtype != torch.bool and cm.is_floating_point():
                cm = cm.to(dtype=qt.dtype)
            kwargs["attn_mask"] = cm
            kwargs["is_causal"] = False
        elif not has_window and not causal:
            kwargs["is_causal"] = False
        elif not has_window and causal and sq == sk:
            kwargs["is_causal"] = True
        elif not has_window and causal and sq == 1:
            # Bottom-right aligned single query attends to all keys 0..sk-1
            kwargs["is_causal"] = False
        else:
            kwargs["attn_mask"] = _build_bool_mask(sq, sk, causal, window_left, qt.device)
            kwargs["is_causal"] = False

        return F.scaled_dot_product_attention(qt, kt, vt, **kwargs)

    # Manual float32 path for exact LSE (base-2) and/or logits soft-capping
    if enable_gqa:
        kt, vt = _repeat_kv_bhsd(kt, vt, hq)
    scale = sm_scale if sm_scale is not None else (d ** -0.5)
    scores = torch.matmul(qt.float(), kt.float().transpose(-2, -1)) * scale
    if logits_soft_cap is not None and logits_soft_cap > 0.0:
        cap = float(logits_soft_cap)
        scores = torch.tanh(scores / cap) * cap

    if custom_mask is not None:
        cm = custom_mask.to(device=qt.device)
        if cm.dtype == torch.bool:
            scores = scores.masked_fill(~cm, float("-inf"))
        else:
            scores = scores + cm.float()
    elif causal or has_window:
        mask = _build_bool_mask(sq, sk, causal, window_left, qt.device)
        scores = scores.masked_fill(~mask, float("-inf"))

    lse_e = torch.logsumexp(scores, dim=-1)  # [B, H_q, S_q]
    probs = torch.softmax(scores, dim=-1)
    # Guard rows where every key was masked
    probs = torch.nan_to_num(probs, nan=0.0)
    out = torch.matmul(probs, vt.float()).to(qt.dtype)
    lse_base2 = lse_e * _LOG2E
    if return_lse:
        return out, lse_base2
    return out


# ---------------------------------------------------------------------------
# Single-request Prefill & Decode
# ---------------------------------------------------------------------------


def single_prefill_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    custom_mask: Optional[torch.Tensor] = None,
    packed_custom_mask: Optional[torch.Tensor] = None,
    causal: bool = False,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    allow_fp16_qk_reduction: bool = False,
    sm_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: float = 0.0,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Drop-in ``flashinfer.single_prefill_with_kv_cache``.

    Shapes:
      - ``q``: ``[S_q, H_q, D]``
      - ``k``, ``v``: ``[S_k, H_kv, D]`` (``NHD``) or ``[H_kv, S_k, D]`` (``HND``)
      - returns ``out: [S_q, H_q, D]`` (or ``(out, lse: [S_q, H_q])`` in base-2 float32)
    """
    del packed_custom_mask, allow_fp16_qk_reduction
    layout = _validate_kv_layout(kv_layout)
    q_eff, k_eff = q, k
    if pos_encoding_mode and pos_encoding_mode.upper() == "ROPE_LLAMA":
        sq = q.shape[0]
        sk = k.shape[0] if layout == "NHD" else k.shape[1]
        indptr_q = torch.tensor([0, sq], dtype=torch.long, device=q.device)
        off_q = torch.tensor([max(sk - sq, 0)], dtype=torch.long, device=q.device)
        k_nhd = k if layout == "NHD" else k.transpose(0, 1)
        indptr_k = torch.tensor([0, sk], dtype=torch.long, device=q.device)
        off_k = torch.tensor([0], dtype=torch.long, device=q.device)
        r_scale = 1.0 if rope_scale is None else rope_scale
        r_theta = 1e4 if rope_theta is None else rope_theta
        q_eff = _apply_single_rope(q, indptr_q, off_q, rope_scale=r_scale, rope_theta=r_theta)
        k_nhd = _apply_single_rope(k_nhd, indptr_k, off_k, rope_scale=r_scale, rope_theta=r_theta)
        k_eff = k_nhd if layout == "NHD" else k_nhd.transpose(0, 1)

    qt = q_eff.transpose(0, 1).unsqueeze(0)  # [1, H_q, S_q, D]
    if layout == "NHD":
        kt = k_eff.transpose(0, 1).unsqueeze(0)  # [1, H_kv, S_k, D]
        vt = v.transpose(0, 1).unsqueeze(0)
    else:
        kt = k_eff.unsqueeze(0)
        vt = v.unsqueeze(0)

    res = _core_attention_bhsd(
        qt,
        kt.to(qt.dtype),
        vt.to(qt.dtype),
        causal=causal,
        sm_scale=sm_scale,
        window_left=window_left,
        logits_soft_cap=logits_soft_cap,
        custom_mask=custom_mask,
        return_lse=return_lse,
    )
    if return_lse:
        out, lse = res
        return out.squeeze(0).transpose(0, 1).contiguous(), lse.squeeze(0).transpose(0, 1).contiguous()
    return res.squeeze(0).transpose(0, 1).contiguous()


def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: float = 0.0,
    alibi_slopes: Optional[torch.Tensor] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    sm_scale: Optional[float] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Drop-in ``flashinfer.single_decode_with_kv_cache``.

    Shapes:
      - ``q``: ``[H_q, D]``
      - ``k``, ``v``: ``[S_k, H_kv, D]`` (``NHD``) or ``[H_kv, S_k, D]`` (``HND``)
      - returns ``out: [H_q, D]`` (or ``(out, lse: [H_q])`` in base-2 float32)
    """
    layout = _validate_kv_layout(kv_layout)
    scale_eff = sm_scale
    if q_scale is not None or k_scale is not None:
        base = sm_scale if sm_scale is not None else (q.shape[-1] ** -0.5)
        scale_eff = base * (1.0 if q_scale is None else float(q_scale)) * (1.0 if k_scale is None else float(k_scale))

    q_eff, k_eff = q, k
    if pos_encoding_mode and pos_encoding_mode.upper() == "ROPE_LLAMA":
        sk = k.shape[0] if layout == "NHD" else k.shape[1]
        r_scale = 1.0 if rope_scale is None else rope_scale
        r_theta = 1e4 if rope_theta is None else rope_theta
        q_eff = _apply_single_rope(
            q.unsqueeze(0),
            torch.tensor([0, 1], dtype=torch.long, device=q.device),
            torch.tensor([max(sk - 1, 0)], dtype=torch.long, device=q.device),
            rope_scale=r_scale,
            rope_theta=r_theta,
        ).squeeze(0)
        k_nhd = k if layout == "NHD" else k.transpose(0, 1)
        k_nhd = _apply_single_rope(
            k_nhd,
            torch.tensor([0, sk], dtype=torch.long, device=q.device),
            torch.tensor([0], dtype=torch.long, device=q.device),
            rope_scale=r_scale,
            rope_theta=r_theta,
        )
        k_eff = k_nhd if layout == "NHD" else k_nhd.transpose(0, 1)

    qt = q_eff.unsqueeze(1).unsqueeze(0)  # [1, H_q, 1, D]
    if layout == "NHD":
        kt = k_eff.transpose(0, 1).unsqueeze(0)
        vt = v.transpose(0, 1).unsqueeze(0)
    else:
        kt = k_eff.unsqueeze(0)
        vt = v.unsqueeze(0)

    sk = kt.shape[2]
    custom_mask: Optional[torch.Tensor] = None
    if alibi_slopes is not None:
        slopes = alibi_slopes.to(device=qt.device, dtype=torch.float32).view(-1, 1, 1)
        col = torch.arange(sk, device=qt.device, dtype=torch.float32).view(1, 1, sk)
        dist = (sk - 1) - col
        bias = -dist * slopes
        if window_left >= 0:
            bias = bias.masked_fill(dist > window_left, float("-inf"))
        custom_mask = bias.unsqueeze(0)  # [1, H_q, 1, S_k]

    res = _core_attention_bhsd(
        qt,
        kt.to(qt.dtype),
        vt.to(qt.dtype),
        causal=True,
        sm_scale=scale_eff,
        window_left=window_left if custom_mask is None else -1,
        logits_soft_cap=logits_soft_cap,
        custom_mask=custom_mask,
        return_lse=return_lse,
    )
    v_mul = 1.0 if v_scale is None else float(v_scale)
    if return_lse:
        out, lse = res
        out_t = out.squeeze(0).squeeze(1).contiguous()
        if v_mul != 1.0:
            out_t = out_t * v_mul
        return out_t, lse.squeeze(0).squeeze(1).contiguous()
    out_t = res.squeeze(0).squeeze(1).contiguous()
    if v_mul != 1.0:
        out_t = out_t * v_mul
    return out_t


# ---------------------------------------------------------------------------
# Batch Wrappers (Ragged Prefill, Paged Prefill, Paged Decode)
# ---------------------------------------------------------------------------


def _tensor_meta_tag(t: torch.Tensor) -> Tuple[Any, ...]:
    return (
        int(t.data_ptr()),
        int(t._version),
        tuple(int(x) for x in t.shape),
        tuple(int(x) for x in t.stride()),
        str(t.dtype),
    )


def _cached_paged_meta(
    owner: Any,
    kv_indptr: torch.Tensor,
    lpl: torch.Tensor,
    page_size: int,
    qo_indptr: Optional[torch.Tensor] = None,
) -> Optional[Dict[str, Any]]:
    if getattr(owner, "use_cuda_graph", False):
        return None
    key = (
        _tensor_meta_tag(kv_indptr),
        _tensor_meta_tag(lpl),
        int(page_size),
        _tensor_meta_tag(qo_indptr) if qo_indptr is not None else None,
    )
    cache = getattr(owner, "_meta_cache", None)
    if cache is None:
        cache = {}
        owner._meta_cache = cache
    hit = cache.get(key)
    if hit is not None:
        return hit
    kv_ip_l = kv_indptr.detach().to(device="cpu", dtype=torch.long).tolist()
    lpl_l = lpl.detach().to(device="cpu", dtype=torch.long).tolist()
    bsz = max(0, len(kv_ip_l) - 1)
    kv_lens: List[int] = []
    num_pages_l: List[int] = []
    for i in range(bsz):
        npg = max(0, int(kv_ip_l[i + 1]) - int(kv_ip_l[i]))
        num_pages_l.append(npg)
        lp = int(lpl_l[i]) if i < len(lpl_l) else int(page_size)
        kv_lens.append(max(0, (npg - 1) * int(page_size) + lp) if npg > 0 else 0)
    max_pages = max(num_pages_l) if num_pages_l else 0
    max_sk = max(kv_lens) if kv_lens else 0
    out: Dict[str, Any] = {
        "bsz": bsz,
        "kv_lens": kv_lens,
        "max_pages": int(max_pages),
        "max_sk": int(max_sk),
    }
    if qo_indptr is not None:
        qo_l = [int(x) for x in qo_indptr.detach().to(device="cpu", dtype=torch.long).tolist()]
        q_lens = [max(0, qo_l[i + 1] - qo_l[i]) for i in range(max(0, len(qo_l) - 1))]
        out["qo_ip"] = qo_l
        out["q_lens"] = q_lens
        out["bsz_q"] = max(0, len(qo_l) - 1)
    if len(cache) >= 16:
        cache.clear()
    cache[key] = out
    return out




def _gather_paged_kv_for_batch(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    last_page_len: torch.Tensor,
    page_size: int,
    kv_layout: str,
    device: torch.device,
    max_pages_hint: Optional[int] = None,
    max_sk_hint: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Vectorized GPU gather of paged KV cache into ``[B, H_kv, max_sk, D]``."""
    ip = indptr.to(device=device, dtype=torch.long)
    idx = indices.to(device=device, dtype=torch.long)
    lpl = last_page_len.to(device=device, dtype=torch.long)

    bsz = ip.shape[0] - 1
    num_pages = (ip[1:] - ip[:-1]).clamp(min=0)
    seq_lens = torch.where(num_pages > 0, (num_pages - 1) * page_size + lpl, torch.zeros_like(num_pages))
    if max_pages_hint is not None and max_sk_hint is not None:
        max_pages = int(max_pages_hint)
        max_sk = int(max_sk_hint)
    else:
        max_pages = int(num_pages.max().item()) if bsz > 0 else 0
        max_sk = int(seq_lens.max().item()) if bsz > 0 else 0

    if kv_layout == "NHD":
        h_kv = k_cache.shape[2]
        d_k = k_cache.shape[3]
        d_v = v_cache.shape[3]
    else:
        h_kv = k_cache.shape[1]
        d_k = k_cache.shape[3]
        d_v = v_cache.shape[3]

    if bsz == 0 or max_pages <= 0 or max_sk <= 0 or idx.numel() == 0:
        return (
            k_cache.new_zeros((bsz, h_kv, 0, d_k)),
            v_cache.new_zeros((bsz, h_kv, 0, d_v)),
            seq_lens,
            0,
        )

    slot = torch.arange(max_pages, device=device, dtype=torch.long).unsqueeze(0)
    gather_pos = (ip[:-1].unsqueeze(1) + slot).clamp(min=0, max=idx.numel() - 1)
    page_table = idx[gather_pos].clamp(min=0)  # [B, max_pages]

    if kv_layout == "NHD":
        k_seq = k_cache[page_table].reshape(bsz, max_pages * page_size, h_kv, d_k)[:, :max_sk].transpose(1, 2)
        v_seq = v_cache[page_table].reshape(bsz, max_pages * page_size, h_kv, d_v)[:, :max_sk].transpose(1, 2)
    else:
        k_seq = (
            k_cache[page_table]
            .permute(0, 2, 1, 3, 4)
            .reshape(bsz, h_kv, max_pages * page_size, d_k)[:, :, :max_sk]
        )
        v_seq = (
            v_cache[page_table]
            .permute(0, 2, 1, 3, 4)
            .reshape(bsz, h_kv, max_pages * page_size, d_v)[:, :, :max_sk]
        )
    return k_seq, v_seq, seq_lens, max_sk


class BatchPrefillWithRaggedKVCacheWrapper:
    """Drop-in ``flashinfer.BatchPrefillWithRaggedKVCacheWrapper``."""

    def __init__(
        self,
        float_workspace_buffer: Optional[torch.Tensor] = None,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.float_workspace_buffer = float_workspace_buffer
        self.kv_layout = _validate_kv_layout(kv_layout)
        self.use_cuda_graph = use_cuda_graph
        self._plan: Optional[Dict[str, Any]] = None

    def reset_workspace_buffer(
        self,
        new_float_workspace_buffer: torch.Tensor,
        new_int_workspace_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        del new_int_workspace_buffer
        self.float_workspace_buffer = new_float_workspace_buffer

    def plan(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: Optional[int] = None,
        custom_mask: Optional[torch.Tensor] = None,
        packed_custom_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
        pos_encoding_mode: str = "NONE",
        allow_fp16_qk_reduction: bool = False,
        sm_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: float = 0.0,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        q_data_type: Optional[torch.dtype] = None,
        kv_data_type: Optional[torch.dtype] = None,
        **kwargs: Any,
    ) -> None:
        del packed_custom_mask, allow_fp16_qk_reduction, q_data_type, kv_data_type, kwargs
        self._plan = {
            "qo_indptr": qo_indptr,
            "kv_indptr": kv_indptr,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim_qk": int(head_dim_qk),
            "head_dim_vo": int(head_dim_vo if head_dim_vo is not None else head_dim_qk),
            "custom_mask": custom_mask,
            "causal": bool(causal),
            "pos_encoding_mode": pos_encoding_mode,
            "sm_scale": sm_scale,
            "window_left": int(window_left),
            "logits_soft_cap": float(logits_soft_cap),
            "rope_scale": rope_scale,
            "rope_theta": rope_theta,
        }

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        causal: Optional[bool] = None,
        pos_encoding_mode: Optional[str] = None,
        allow_fp16_qk_reduction: bool = False,
        sm_scale: Optional[float] = None,
        window_left: Optional[int] = None,
        logits_soft_cap: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        return_lse: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        del allow_fp16_qk_reduction
        if self._plan is None:
            raise RuntimeError("BatchPrefillWithRaggedKVCacheWrapper.plan() must be called before run()")
        p = self._plan
        causal_eff = p["causal"] if causal is None else bool(causal)
        scale_eff = p["sm_scale"] if sm_scale is None else sm_scale
        win_eff = p["window_left"] if window_left is None else int(window_left)
        cap_eff = p["logits_soft_cap"] if logits_soft_cap is None else float(logits_soft_cap)
        pos_eff = p["pos_encoding_mode"] if pos_encoding_mode is None else pos_encoding_mode
        r_scale = p["rope_scale"] if rope_scale is None else rope_scale
        r_theta = p["rope_theta"] if rope_theta is None else rope_theta

        qo_ip = p["qo_indptr"].tolist()
        kv_ip = p["kv_indptr"].tolist()
        bsz = len(qo_ip) - 1

        q_lens = [int(qo_ip[i + 1] - qo_ip[i]) for i in range(bsz)]
        k_lens = [int(kv_ip[i + 1] - kv_ip[i]) for i in range(bsz)]

        # Fast batched path when all sequences have equal lengths and no custom mask/RoPE
        if (
            bsz > 1
            and p["custom_mask"] is None
            and (not pos_eff or pos_eff.upper() == "NONE")
            and len(set(q_lens)) == 1
            and len(set(k_lens)) == 1
            and q_lens[0] > 0
            and k_lens[0] > 0
        ):
            sq, sk = q_lens[0], k_lens[0]
            hq, d_q = q.shape[1], q.shape[2]
            qt = q.view(bsz, sq, hq, d_q).transpose(1, 2)
            if self.kv_layout == "NHD":
                h_kv, d_k = k.shape[1], k.shape[2]
                d_v = v.shape[2]
                kt = k.view(bsz, sk, h_kv, d_k).transpose(1, 2)
                vt = v.view(bsz, sk, h_kv, d_v).transpose(1, 2)
            else:
                h_kv, d_k = k.shape[0], k.shape[2]
                d_v = v.shape[2]
                kt = k.view(h_kv, bsz, sk, d_k).transpose(0, 1)
                vt = v.view(h_kv, bsz, sk, d_v).transpose(0, 1)
            res = _core_attention_bhsd(
                qt,
                kt.to(qt.dtype),
                vt.to(qt.dtype),
                causal=causal_eff,
                sm_scale=scale_eff,
                window_left=win_eff,
                logits_soft_cap=cap_eff,
                return_lse=return_lse,
            )
            if return_lse:
                out, lse = res
                return (
                    out.transpose(1, 2).reshape(bsz * sq, hq, d_v).contiguous(),
                    lse.transpose(1, 2).reshape(bsz * sq, hq).contiguous(),
                )
            return res.transpose(1, 2).reshape(bsz * sq, hq, d_v).contiguous()

        outs: List[torch.Tensor] = []
        lses: List[torch.Tensor] = []
        for i in range(bsz):
            qs, qe = int(qo_ip[i]), int(qo_ip[i + 1])
            ks, ke = int(kv_ip[i]), int(kv_ip[i + 1])
            if qe <= qs:
                continue
            qi = q[qs:qe]
            if self.kv_layout == "NHD":
                ki = k[ks:ke]
                vi = v[ks:ke]
            else:
                ki = k[:, ks:ke, :]
                vi = v[:, ks:ke, :]
            res = single_prefill_with_kv_cache(
                qi,
                ki,
                vi,
                causal=causal_eff,
                kv_layout=self.kv_layout,
                pos_encoding_mode=pos_eff,
                sm_scale=scale_eff,
                window_left=win_eff,
                logits_soft_cap=cap_eff,
                rope_scale=r_scale,
                rope_theta=r_theta,
                return_lse=return_lse,
            )
            if return_lse:
                oi, lsei = res
                outs.append(oi)
                lses.append(lsei)
            else:
                outs.append(res)

        out = torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v.shape[-1]))
        if return_lse:
            lse = torch.cat(lses, dim=0) if lses else q.new_empty((0, q.shape[1]), dtype=torch.float32)
            return out, lse
        return out


class BatchPrefillWithPagedKVCacheWrapper:
    """Drop-in ``flashinfer.BatchPrefillWithPagedKVCacheWrapper``."""

    def __init__(
        self,
        float_workspace_buffer: Optional[torch.Tensor] = None,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.float_workspace_buffer = float_workspace_buffer
        self.kv_layout = _validate_kv_layout(kv_layout)
        self.use_cuda_graph = use_cuda_graph
        self._plan: Optional[Dict[str, Any]] = None
        self._meta_cache: Dict[Any, Any] = {}

    def reset_workspace_buffer(
        self,
        new_float_workspace_buffer: torch.Tensor,
        new_int_workspace_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        del new_int_workspace_buffer
        self.float_workspace_buffer = new_float_workspace_buffer

    def plan(
        self,
        qo_indptr: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        page_size: int,
        head_dim_vo: Optional[int] = None,
        custom_mask: Optional[torch.Tensor] = None,
        packed_custom_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
        pos_encoding_mode: str = "NONE",
        allow_fp16_qk_reduction: bool = False,
        sm_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: float = 0.0,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        q_data_type: Optional[torch.dtype] = None,
        kv_data_type: Optional[torch.dtype] = None,
        **kwargs: Any,
    ) -> None:
        del allow_fp16_qk_reduction, q_data_type, kv_data_type, kwargs
        self._plan = {
            "qo_indptr": qo_indptr,
            "paged_kv_indptr": paged_kv_indptr,
            "paged_kv_indices": paged_kv_indices,
            "paged_kv_last_page_len": paged_kv_last_page_len,
            "packed_custom_mask": packed_custom_mask,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim_qk": int(head_dim_qk),
            "head_dim_vo": int(head_dim_vo if head_dim_vo is not None else head_dim_qk),
            "page_size": int(page_size),
            "custom_mask": custom_mask,
            "causal": bool(causal),
            "pos_encoding_mode": pos_encoding_mode,
            "sm_scale": sm_scale,
            "window_left": int(window_left),
            "logits_soft_cap": float(logits_soft_cap),
            "rope_scale": rope_scale,
            "rope_theta": rope_theta,
        }

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        causal: Optional[bool] = None,
        pos_encoding_mode: Optional[str] = None,
        allow_fp16_qk_reduction: bool = False,
        sm_scale: Optional[float] = None,
        window_left: Optional[int] = None,
        logits_soft_cap: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        return_lse: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        del allow_fp16_qk_reduction
        if self._plan is None:
            raise RuntimeError("BatchPrefillWithPagedKVCacheWrapper.plan() must be called before run()")
        p = self._plan
        causal_eff = p["causal"] if causal is None else bool(causal)
        scale_eff = p["sm_scale"] if sm_scale is None else sm_scale
        win_eff = p["window_left"] if window_left is None else int(window_left)
        cap_eff = p["logits_soft_cap"] if logits_soft_cap is None else float(logits_soft_cap)
        pos_eff = p["pos_encoding_mode"] if pos_encoding_mode is None else pos_encoding_mode
        r_scale = p["rope_scale"] if rope_scale is None else rope_scale
        r_theta = p["rope_theta"] if rope_theta is None else rope_theta

        k_cache, v_cache = _unpack_paged_kv(paged_kv_cache)
        page_size = p["page_size"]
        device = q.device

        meta = _cached_paged_meta(
            self, p["paged_kv_indptr"], p["paged_kv_last_page_len"], page_size, p["qo_indptr"]
        )
        max_pages_hint = meta["max_pages"] if meta is not None else None
        max_sk_hint = meta["max_sk"] if meta is not None else None
        # Vectorized GPU gather across all sequences in the batch
        k_seq, v_seq, seq_lens, max_sk_g = _gather_paged_kv_for_batch(
            k_cache,
            v_cache,
            p["paged_kv_indptr"],
            p["paged_kv_indices"],
            p["paged_kv_last_page_len"],
            page_size,
            self.kv_layout,
            device,
            max_pages_hint=max_pages_hint,
            max_sk_hint=max_sk_hint,
        )
        max_sk_eff = int(meta["max_sk"]) if meta is not None else int(max_sk_g)

        custom_mask = p.get("custom_mask")
        packed_mask = p.get("packed_custom_mask")
        if packed_mask is not None and custom_mask is None:
            raise ValueError(
                "XLUDA flashinfer shim does not support packed_custom_mask; pass dense custom_mask instead"
            )

        meta_qo_ok = (
            meta is not None
            and int(meta.get("bsz_q", -1)) == len(p["qo_indptr"]) - 1
            and int(meta["bsz"]) == int(k_seq.shape[0])
        )
        if meta_qo_ok:
            qo_ip = meta["qo_ip"]
            kv_lens = meta["kv_lens"]
            q_lens = meta["q_lens"]
            bsz = int(meta["bsz"])
        else:
            qo_ip = [int(x) for x in p["qo_indptr"].tolist()]
            kv_lens = [int(x) for x in seq_lens.tolist()]
            bsz = int(k_seq.shape[0])
            q_lens = [max(0, int(qo_ip[i + 1]) - int(qo_ip[i])) for i in range(min(bsz, len(qo_ip) - 1))]

        pos_upper = pos_eff.upper() if pos_eff else "NONE"
        if (
            bsz > 1
            and len(q_lens) == bsz
            and len(kv_lens) == bsz
            and custom_mask is None
            and packed_mask is None
            and pos_upper in ("NONE", "ROPE_LLAMA")
            and len(set(q_lens)) == 1
            and q_lens[0] > 0
            and min(kv_lens) > 0
            and max_sk_eff > 0
        ):
            sq = q_lens[0]
            sk_cols = int(k_seq.shape[2])
            hq, d_q = q.shape[1], q.shape[2]
            d_v = v_seq.shape[-1]
            k_bhsd = k_seq
            v_bhsd = v_seq
            q_flat = q
            if pos_upper == "ROPE_LLAMA":
                rs = 1.0 if r_scale is None else float(r_scale)
                rt = 1e4 if r_theta is None else float(r_theta)
                off_q = (seq_lens - sq).clamp(min=0).to(dtype=torch.long)
                q_flat = _apply_single_rope(
                    q, p["qo_indptr"], off_q, rope_scale=rs, rope_theta=rt
                )
                h_kv_k = k_seq.shape[1]
                indptr_k = torch.arange(
                    0, (bsz + 1) * sk_cols, sk_cols, device=device, dtype=torch.long
                )
                k_nhd_flat = k_seq.transpose(1, 2).reshape(bsz * sk_cols, h_kv_k, d_v)
                k_rope = _apply_single_rope(
                    k_nhd_flat, indptr_k, 0, rope_scale=rs, rope_theta=rt
                )
                k_bhsd = k_rope.reshape(bsz, sk_cols, h_kv_k, d_v).transpose(1, 2)

            qt = q_flat.reshape(bsz, sq, hq, d_q).transpose(1, 2)
            cm_b = None
            causal_arg = causal_eff
            win_arg = win_eff
            if len(set(kv_lens)) != 1:
                col = torch.arange(sk_cols, device=device, dtype=torch.long).view(1, 1, 1, sk_cols)
                row = torch.arange(sq, device=device, dtype=torch.long).view(1, 1, sq, 1)
                kv_t = seq_lens.to(device=device, dtype=torch.long).view(bsz, 1, 1, 1)
                diff = col - (row + (kv_t - sq))
                m = col < kv_t
                if causal_eff:
                    m = m & (diff <= 0)
                if win_eff >= 0:
                    m = m & (diff >= -win_eff)
                cm_b = m
                causal_arg = False
                win_arg = -1

            res = _core_attention_bhsd(
                qt,
                k_bhsd.to(qt.dtype),
                v_bhsd.to(qt.dtype),
                causal=causal_arg,
                sm_scale=scale_eff,
                window_left=win_arg,
                logits_soft_cap=cap_eff,
                custom_mask=cm_b,
                return_lse=return_lse,
            )
            if return_lse:
                out, lse = res
                return (
                    out.transpose(1, 2).reshape(bsz * sq, hq, d_v).contiguous(),
                    lse.transpose(1, 2).reshape(bsz * sq, hq).contiguous(),
                )
            return res.transpose(1, 2).reshape(bsz * sq, hq, d_v).contiguous()

        cm_t = custom_mask if isinstance(custom_mask, torch.Tensor) else None
        outs: List[torch.Tensor] = []
        lses: List[torch.Tensor] = []
        for i in range(min(bsz, len(qo_ip) - 1, int(k_seq.shape[0]))):
            qs, qe = int(qo_ip[i]), int(qo_ip[i + 1])
            if qe <= qs or i >= len(kv_lens):
                continue
            sk_i = int(kv_lens[i])
            qi = q[qs:qe]
            ki = k_seq[i, :, :sk_i, :]  # [H_kv, sk_i, D]
            vi = v_seq[i, :, :sk_i, :]
            if self.kv_layout == "NHD":
                ki_in = ki.transpose(0, 1)
                vi_in = vi.transpose(0, 1)
            else:
                ki_in = ki
                vi_in = vi
            cm_i = None
            if cm_t is not None:
                if cm_t.ndim == 2:
                    cm_i = cm_t[qs:qe, :sk_i]
                elif cm_t.ndim == 4 and i < int(cm_t.shape[0]):
                    cm_i = cm_t[i][..., :sk_i]
            res = single_prefill_with_kv_cache(
                qi,
                ki_in,
                vi_in,
                custom_mask=cm_i,
                causal=causal_eff,
                kv_layout=self.kv_layout,
                pos_encoding_mode=pos_eff,
                sm_scale=scale_eff,
                window_left=win_eff,
                logits_soft_cap=cap_eff,
                rope_scale=r_scale,
                rope_theta=r_theta,
                return_lse=return_lse,
            )
            if return_lse:
                oi, lsei = res
                outs.append(oi)
                lses.append(lsei)
            else:
                outs.append(res)

        out = torch.cat(outs, dim=0) if outs else q.new_empty((0, q.shape[1], v_cache.shape[-1]))
        if return_lse:
            lse = torch.cat(lses, dim=0) if lses else q.new_empty((0, q.shape[1]), dtype=torch.float32)
            return out, lse
        return out


class BatchDecodeWithPagedKVCacheWrapper:
    """Drop-in ``flashinfer.BatchDecodeWithPagedKVCacheWrapper``."""

    def __init__(
        self,
        float_workspace_buffer: Optional[torch.Tensor] = None,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.float_workspace_buffer = float_workspace_buffer
        self.kv_layout = _validate_kv_layout(kv_layout)
        self.use_cuda_graph = use_cuda_graph
        self._plan: Optional[Dict[str, Any]] = None
        self._meta_cache: Dict[Any, Any] = {}

    def reset_workspace_buffer(
        self,
        new_float_workspace_buffer: torch.Tensor,
        new_int_workspace_buffer: Optional[torch.Tensor] = None,
    ) -> None:
        del new_int_workspace_buffer
        self.float_workspace_buffer = new_float_workspace_buffer

    def plan(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        pos_encoding_mode: str = "NONE",
        data_type: Optional[torch.dtype] = None,
        q_data_type: Optional[torch.dtype] = None,
        kv_data_type: Optional[torch.dtype] = None,
        sm_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: float = 0.0,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        **kwargs: Any,
    ) -> None:
        del data_type, q_data_type, kv_data_type, kwargs
        self._plan = {
            "indptr": indptr,
            "indices": indices,
            "last_page_len": last_page_len,
            "num_qo_heads": int(num_qo_heads),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "page_size": int(page_size),
            "pos_encoding_mode": pos_encoding_mode,
            "sm_scale": sm_scale,
            "window_left": int(window_left),
            "logits_soft_cap": float(logits_soft_cap),
            "rope_scale": rope_scale,
            "rope_theta": rope_theta,
        }

    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        pos_encoding_mode: Optional[str] = None,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        sm_scale: Optional[float] = None,
        window_left: Optional[int] = None,
        logits_soft_cap: Optional[float] = None,
        return_lse: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self._plan is None:
            raise RuntimeError("BatchDecodeWithPagedKVCacheWrapper.plan() must be called before run()")
        p = self._plan
        win_eff = p["window_left"] if window_left is None else int(window_left)
        cap_eff = p["logits_soft_cap"] if logits_soft_cap is None else float(logits_soft_cap)
        base_scale = p["sm_scale"] if sm_scale is None else sm_scale
        if q_scale is not None or k_scale is not None:
            base = base_scale if base_scale is not None else (q.shape[-1] ** -0.5)
            base_scale = base * (1.0 if q_scale is None else float(q_scale)) * (1.0 if k_scale is None else float(k_scale))
        pos_eff = p["pos_encoding_mode"] if pos_encoding_mode is None else pos_encoding_mode

        k_cache, v_cache = _unpack_paged_kv(paged_kv_cache)
        bsz, hq, d = q.shape
        device = q.device

        if (
            not return_lse
            and win_eff < 0
            and (cap_eff is None or float(cap_eff) <= 0.0)
            and (not pos_eff or pos_eff.upper() in ("NONE", "ROPE_LLAMA"))
        ):
            try:
                from . import esimd_l0 as _esimd_l0
                pd_out = _esimd_l0.try_paged_sdpa_decode(
                    q,
                    k_cache,
                    v_cache,
                    p["indptr"],
                    p["indices"],
                    p["last_page_len"],
                    p["page_size"],
                    self.kv_layout,
                    base_scale,
                    num_heads_q=p["num_qo_heads"],
                    num_heads_kv=p["num_kv_heads"],
                    pos_encoding_mode=pos_eff or "NONE",
                    rope_scale=p.get("rope_scale"),
                    rope_theta=p.get("rope_theta"),
                )
            except Exception:
                pd_out = None
            if pd_out is not None:
                v_mul_pd = 1.0 if v_scale is None else float(v_scale)
                if v_mul_pd != 1.0:
                    pd_out = pd_out * v_mul_pd
                return pd_out

        meta_d = _cached_paged_meta(self, p["indptr"], p["last_page_len"], p["page_size"])
        k_seq, v_seq, seq_lens, max_sk = _gather_paged_kv_for_batch(
            k_cache,
            v_cache,
            p["indptr"],
            p["indices"],
            p["last_page_len"],
            p["page_size"],
            self.kv_layout,
            device,
            max_pages_hint=meta_d["max_pages"] if meta_d is not None else None,
            max_sk_hint=meta_d["max_sk"] if meta_d is not None else None,
        )

        if max_sk == 0:
            out_empty = q.new_zeros((bsz, hq, v_cache.shape[-1]))
            if return_lse:
                return out_empty, q.new_full((bsz, hq), float("-inf"), dtype=torch.float32)
            return out_empty

        q_eff = q
        if pos_eff and pos_eff.upper() == "ROPE_LLAMA":
            r_scale = 1.0 if p["rope_scale"] is None else float(p["rope_scale"])
            r_theta = 1e4 if p["rope_theta"] is None else float(p["rope_theta"])
            pos_q = (seq_lens - 1).clamp(min=0)
            indptr_q = torch.arange(bsz + 1, device=device, dtype=torch.long)
            q_eff = _apply_single_rope(q_eff, indptr_q, pos_q, rope_scale=r_scale, rope_theta=r_theta)

        qt = q_eff.unsqueeze(2)  # [B, H_q, 1, D]
        kt = k_seq.to(qt.dtype)
        vt = v_seq.to(qt.dtype)

        # Build exact per-batch validity + window mask [B, 1, 1, max_sk]
        col = torch.arange(max_sk, device=device, dtype=torch.long).view(1, 1, 1, max_sk)
        valid = col < seq_lens.view(bsz, 1, 1, 1)
        if win_eff >= 0:
            min_col = (seq_lens - 1 - win_eff).view(bsz, 1, 1, 1)
            valid = valid & (col >= min_col)

        if win_eff >= 0:
            uniform_no_win = False
        elif meta_d is not None and meta_d["kv_lens"]:
            kv_l = meta_d["kv_lens"]
            uniform_no_win = min(kv_l) == max(kv_l)
        else:
            uniform_no_win = (win_eff < 0) and bool((seq_lens == max_sk).all().item())
        res = _core_attention_bhsd(
            qt,
            kt,
            vt,
            causal=False,
            sm_scale=base_scale,
            window_left=-1,
            logits_soft_cap=cap_eff,
            custom_mask=None if uniform_no_win else valid,
            return_lse=return_lse,
        )
        v_mul = 1.0 if v_scale is None else float(v_scale)
        if return_lse:
            out, lse = res
            out_t = out.squeeze(2).contiguous()
            if v_mul != 1.0:
                out_t = out_t * v_mul
            return out_t, lse.squeeze(2).contiguous()
        out_t = res.squeeze(2).contiguous()
        if v_mul != 1.0:
            out_t = out_t * v_mul
        return out_t


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Drop-in ``flashinfer.norm.rmsnorm`` computed with FP32 accumulation."""
    if input.dtype in (torch.float16, torch.bfloat16):
        try:
            from . import esimd_l0 as _esimd_l0
            res = _esimd_l0.try_rmsnorm(input, weight, eps, out=out)
            if res is not None:
                return res
        except Exception:
            pass
    x = input.float()
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    res = (x * rstd * weight.float()).to(input.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """Drop-in in-place ``flashinfer.norm.fused_add_rmsnorm``.

    Updates ``residual = input + residual`` and ``input = rmsnorm(residual, weight, eps)``.
    """
    if input.dtype in (torch.float16, torch.bfloat16):
        try:
            from . import esimd_l0 as _esimd_l0
            if _esimd_l0.try_fused_add_rmsnorm(input, residual, weight, eps):
                return
        except Exception:
            pass
    r = residual.float() + input.float()
    residual.copy_(r.to(residual.dtype))
    rstd = torch.rsqrt(r.pow(2).mean(dim=-1, keepdim=True) + eps)
    input.copy_((r * rstd * weight.float()).to(input.dtype))


# ---------------------------------------------------------------------------
# Rotary Positional Embeddings (RoPE & Llama 3.1 RoPE)
# ---------------------------------------------------------------------------


def _positions_from_indptr(
    indptr: torch.Tensor,
    offsets: Union[int, torch.Tensor],
    total_tokens: int,
    device: torch.device,
) -> torch.Tensor:
    ip = indptr.to(device=device, dtype=torch.long)
    seqlens = ip[1:] - ip[:-1]
    batch_size = seqlens.numel()
    batch_ids = torch.repeat_interleave(
        torch.arange(batch_size, device=device, dtype=torch.long),
        seqlens,
        output_size=total_tokens,
    )
    starts = torch.repeat_interleave(ip[:-1], seqlens, output_size=total_tokens)
    pos = torch.arange(total_tokens, device=device, dtype=torch.long) - starts
    if isinstance(offsets, torch.Tensor):
        offs = offsets.to(device=device, dtype=torch.long)
        if offs.dim() == 0:
            pos = pos + offs
        else:
            pos = pos + offs[batch_ids]
    else:
        pos = pos + int(offsets)
    return pos


def _rotate_with_cos_sin(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    interleave: bool,
    rotary_dim: int,
) -> torch.Tensor:
    d = x.shape[-1]
    rot_half = rotary_dim // 2
    cos_b = cos.unsqueeze(1)  # [total, 1, rot_half]
    sin_b = sin.unsqueeze(1)
    xr = x[..., :rotary_dim].float()
    if interleave:
        x1 = xr[..., 0::2]
        x2 = xr[..., 1::2]
        o1 = x1 * cos_b - x2 * sin_b
        o2 = x1 * sin_b + x2 * cos_b
        out_rot = torch.stack((o1, o2), dim=-1).flatten(-2).to(x.dtype)
    else:
        x1 = xr[..., :rot_half]
        x2 = xr[..., rot_half:]
        o1 = x1 * cos_b - x2 * sin_b
        o2 = x1 * sin_b + x2 * cos_b
        out_rot = torch.cat((o1, o2), dim=-1).to(x.dtype)
    if rotary_dim == d:
        return out_rot
    return torch.cat((out_rot, x[..., rotary_dim:]), dim=-1)


def _apply_single_rope(
    x: torch.Tensor,
    indptr: torch.Tensor,
    offsets: Union[int, torch.Tensor],
    *,
    rotary_dim: Optional[int] = None,
    interleave: bool = False,
    rope_scale: float = 1.0,
    rope_theta: float = 1e4,
) -> torch.Tensor:
    d = x.shape[-1]
    d_rot = d if rotary_dim is None else int(rotary_dim)
    half = d_rot // 2
    pos = _positions_from_indptr(indptr, offsets, x.shape[0], x.device)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / float(half)))
    freqs = torch.outer(pos.float() / float(rope_scale), inv_freq)
    return _rotate_with_cos_sin(x, torch.cos(freqs), torch.sin(freqs), interleave, d_rot)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    indptr: torch.Tensor,
    offsets: Union[int, torch.Tensor],
    rotary_dim: Optional[int] = None,
    interleave: bool = False,
    rope_scale: float = 1.0,
    rope_theta: float = 1e4,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop-in ``flashinfer.rope.apply_rope`` for packed ``[total, H, D]`` Q/K."""
    if q.dtype == torch.float16 and k.dtype == torch.float16:
        try:
            from . import esimd_l0 as _esimd_l0
            res_l0 = _esimd_l0.try_apply_rope(
                q, k, indptr, offsets, rotary_dim=rotary_dim, interleave=interleave,
                rope_scale=rope_scale, rope_theta=rope_theta,
            )
            if res_l0 is not None:
                return res_l0
        except Exception:
            pass
    d_rot = q.shape[-1] if rotary_dim is None else int(rotary_dim)
    half = d_rot // 2
    pos = _positions_from_indptr(indptr, offsets, q.shape[0], q.device)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    freqs = torch.outer(pos.float() / float(rope_scale), inv_freq)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return (
        _rotate_with_cos_sin(q, cos, sin, interleave, d_rot),
        _rotate_with_cos_sin(k, cos, sin, interleave, d_rot),
    )


def apply_llama31_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    indptr: torch.Tensor,
    offsets: Union[int, torch.Tensor],
    rotary_dim: Optional[int] = None,
    interleave: bool = False,
    rope_scale: float = 8.0,
    rope_theta: float = 5e5,
    low_freq_factor: float = 1.0,
    high_freq_factor: float = 4.0,
    old_context_len: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop-in ``flashinfer.rope.apply_llama31_rope`` with Llama 3.1 smooth scaling."""
    if q.dtype == torch.float16 and k.dtype == torch.float16:
        try:
            from . import esimd_l0 as _esimd_l0
            res_l0 = _esimd_l0.try_apply_llama31_rope(
                q, k, indptr, offsets, rotary_dim=rotary_dim, interleave=interleave,
                rope_scale=rope_scale, rope_theta=rope_theta,
                low_freq_factor=low_freq_factor, high_freq_factor=high_freq_factor,
                old_context_len=old_context_len,
            )
            if res_l0 is not None:
                return res_l0
        except Exception:
            pass
    d_rot = q.shape[-1] if rotary_dim is None else int(rotary_dim)
    half = d_rot // 2
    pos = _positions_from_indptr(indptr, offsets, q.shape[0], q.device)
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    low_freq_wavelen = float(old_context_len) / float(low_freq_factor)
    high_freq_wavelen = float(old_context_len) / float(high_freq_factor)
    wavelen = (2.0 * math.pi) / inv_freq
    inv_freq_scaled = inv_freq / float(rope_scale)
    denom = max(float(high_freq_factor) - float(low_freq_factor), 1e-12)
    smooth = (float(old_context_len) / wavelen - float(low_freq_factor)) / denom
    inv_freq_smooth = (1.0 - smooth) * inv_freq_scaled + smooth * inv_freq
    inv_freq = torch.where(wavelen < high_freq_wavelen, inv_freq, inv_freq_smooth)
    inv_freq = torch.where(wavelen > low_freq_wavelen, inv_freq_scaled, inv_freq)

    freqs = torch.outer(pos.float(), inv_freq)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    return (
        _rotate_with_cos_sin(q, cos, sin, interleave, d_rot),
        _rotate_with_cos_sin(k, cos, sin, interleave, d_rot),
    )


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------


def silu_and_mul(input: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Drop-in ``flashinfer.activation.silu_and_mul``."""
    if input.dtype == torch.float16:
        try:
            from . import esimd_l0 as _esimd_l0
            res_l0 = _esimd_l0.try_silu_and_mul(input, out=out)
            if res_l0 is not None:
                return res_l0
        except Exception:
            pass
    d = input.shape[-1] // 2
    x1 = input[..., :d].float()
    x2 = input[..., d:].float()
    res = (F.silu(x1) * x2).to(input.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def gelu_and_mul(input: torch.Tensor, out: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Drop-in ``flashinfer.activation.gelu_and_mul`` (tanh approximation)."""
    if input.dtype == torch.float16:
        try:
            from . import esimd_l0 as _esimd_l0
            res_l0 = _esimd_l0.try_gelu_and_mul(input, out=out)
            if res_l0 is not None:
                return res_l0
        except Exception:
            pass
    d = input.shape[-1] // 2
    x1 = input[..., :d].float()
    x2 = input[..., d:].float()
    res = (F.gelu(x1, approximate="tanh") * x2).to(input.dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


def top_p_sampling_from_probs(
    probs: torch.Tensor,
    top_p: Union[float, torch.Tensor],
    deterministic: bool = True,
    check_nan: bool = False,
) -> torch.Tensor:
    """Drop-in ``flashinfer.sampling.top_p_sampling_from_probs``."""
    del deterministic
    if check_nan and torch.isnan(probs).any():
        raise ValueError("NaN detected in probabilities passed to top_p_sampling_from_probs")
    is_1d = probs.dim() == 1
    p = probs.unsqueeze(0) if is_1d else probs
    sorted_probs, sorted_indices = torch.sort(p.float(), dim=-1, descending=True)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    if isinstance(top_p, torch.Tensor):
        p_thresh = top_p.to(device=p.device, dtype=torch.float32).view(-1, 1)
    else:
        p_thresh = float(top_p)
    remove = (cum_probs - sorted_probs) >= p_thresh
    remove[..., 0] = False
    filtered = sorted_probs.masked_fill(remove, 0.0)
    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    sampled_rank = torch.multinomial(filtered, num_samples=1)
    out = sorted_indices.gather(-1, sampled_rank).squeeze(-1)
    return out.squeeze(0) if is_1d else out


def top_k_top_p_sampling_from_probs(
    probs: torch.Tensor,
    top_k: Union[int, torch.Tensor],
    top_p: Union[float, torch.Tensor],
    filter_apply_order: str = "top_k_first",
    deterministic: bool = True,
    check_nan: bool = False,
) -> torch.Tensor:
    """Drop-in ``flashinfer.sampling.top_k_top_p_sampling_from_probs``."""
    del deterministic
    if check_nan and torch.isnan(probs).any():
        raise ValueError("NaN detected in probabilities passed to top_k_top_p_sampling_from_probs")
    is_1d = probs.dim() == 1
    p = probs.unsqueeze(0) if is_1d else probs
    vocab = p.shape[-1]
    sorted_probs, sorted_indices = torch.sort(p.float(), dim=-1, descending=True)

    rank = torch.arange(vocab, device=p.device, dtype=torch.long).unsqueeze(0)
    if isinstance(top_k, torch.Tensor):
        k_thresh = top_k.to(device=p.device, dtype=torch.long).view(-1, 1)
    else:
        k_thresh = int(top_k)
    remove_k = (rank >= k_thresh) & (k_thresh > 0)

    if isinstance(top_p, torch.Tensor):
        p_thresh = top_p.to(device=p.device, dtype=torch.float32).view(-1, 1)
    else:
        p_thresh = float(top_p)

    if filter_apply_order == "top_k_first":
        k_filtered = sorted_probs.masked_fill(remove_k, 0.0)
        k_filtered = k_filtered / k_filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        cum_probs = torch.cumsum(k_filtered, dim=-1)
        remove_p = (cum_probs - k_filtered) >= p_thresh
        remove = remove_k | remove_p
        remove[..., 0] = False
        filtered = k_filtered.masked_fill(remove, 0.0)
    else:
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove_p = (cum_probs - sorted_probs) >= p_thresh
        remove = remove_k | remove_p
        remove[..., 0] = False
        filtered = sorted_probs.masked_fill(remove, 0.0)

    filtered = filtered / filtered.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    sampled_rank = torch.multinomial(filtered, num_samples=1)
    out = sorted_indices.gather(-1, sampled_rank).squeeze(-1)
    return out.squeeze(0) if is_1d else out


# ---------------------------------------------------------------------------
# Cascade / Online LSE State Merging
# ---------------------------------------------------------------------------


def merge_state(
    v_a: torch.Tensor,
    s_a: torch.Tensor,
    v_b: torch.Tensor,
    s_b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop-in ``flashinfer.cascade.merge_state`` (base-2 LSE online merge).

    Shapes:
      - ``v_a``, ``v_b``: ``[..., H, D]``
      - ``s_a``, ``s_b``: ``[..., H]`` (base-2 log-sum-exp)
      - returns ``(v_merged, s_merged)`` with ``v_merged.dtype == v_a.dtype`` and ``s_merged.dtype == float32``
    """
    va_f = v_a.float()
    vb_f = v_b.float()
    sa_f = s_a.float()
    sb_f = s_b.float()

    s_max = torch.maximum(sa_f, sb_f)
    both_neg_inf = torch.isneginf(s_max)
    s_max_safe = torch.where(both_neg_inf, torch.zeros_like(s_max), s_max)
    wa = torch.exp2(sa_f - s_max_safe)
    wb = torch.exp2(sb_f - s_max_safe)
    w_sum = wa + wb
    denom = torch.where(w_sum > 0, w_sum, torch.ones_like(w_sum))
    v_merged = (va_f * wa.unsqueeze(-1) + vb_f * wb.unsqueeze(-1)) / denom.unsqueeze(-1)
    s_merged = torch.where(both_neg_inf, s_max, s_max_safe + torch.log2(denom))
    return v_merged.to(v_a.dtype), s_merged.to(torch.float32)


# ---------------------------------------------------------------------------
# Module Builder
# ---------------------------------------------------------------------------


def build_flashinfer_modules() -> Dict[str, types.ModuleType]:
    """Build ``flashinfer`` package & submodule shims marked with ``_cuda_a770_shim = True``."""
    root = types.ModuleType("flashinfer")
    root.__version__ = __version__
    root.__path__ = []
    root._cuda_a770_shim = True

    prefill = types.ModuleType("flashinfer.prefill")
    prefill._cuda_a770_shim = True
    prefill.single_prefill_with_kv_cache = single_prefill_with_kv_cache
    prefill.BatchPrefillWithRaggedKVCacheWrapper = BatchPrefillWithRaggedKVCacheWrapper
    prefill.BatchPrefillWithPagedKVCacheWrapper = BatchPrefillWithPagedKVCacheWrapper

    decode = types.ModuleType("flashinfer.decode")
    decode._cuda_a770_shim = True
    decode.single_decode_with_kv_cache = single_decode_with_kv_cache
    decode.BatchDecodeWithPagedKVCacheWrapper = BatchDecodeWithPagedKVCacheWrapper

    norm = types.ModuleType("flashinfer.norm")
    norm._cuda_a770_shim = True
    norm.rmsnorm = rmsnorm
    norm.fused_add_rmsnorm = fused_add_rmsnorm

    rope = types.ModuleType("flashinfer.rope")
    rope._cuda_a770_shim = True
    rope.apply_rope = apply_rope
    rope.apply_llama31_rope = apply_llama31_rope

    activation = types.ModuleType("flashinfer.activation")
    activation._cuda_a770_shim = True
    activation.silu_and_mul = silu_and_mul
    activation.gelu_and_mul = gelu_and_mul

    sampling = types.ModuleType("flashinfer.sampling")
    sampling._cuda_a770_shim = True
    sampling.top_p_sampling_from_probs = top_p_sampling_from_probs
    sampling.top_k_top_p_sampling_from_probs = top_k_top_p_sampling_from_probs

    cascade = types.ModuleType("flashinfer.cascade")
    cascade._cuda_a770_shim = True
    cascade.merge_state = merge_state

    # Attach submodules and top-level exports
    root.prefill = prefill
    root.decode = decode
    root.norm = norm
    root.rope = rope
    root.activation = activation
    root.sampling = sampling
    root.cascade = cascade

    for mod in (prefill, decode, norm, rope, activation, sampling, cascade):
        for attr in dir(mod):
            if attr.startswith("_"):
                continue
            setattr(root, attr, getattr(mod, attr))

    return {
        "flashinfer": root,
        "flashinfer.prefill": prefill,
        "flashinfer.decode": decode,
        "flashinfer.norm": norm,
        "flashinfer.rope": rope,
        "flashinfer.activation": activation,
        "flashinfer.sampling": sampling,
        "flashinfer.cascade": cascade,
    }


__all__ = [
    "__version__",
    "single_prefill_with_kv_cache",
    "single_decode_with_kv_cache",
    "BatchPrefillWithRaggedKVCacheWrapper",
    "BatchPrefillWithPagedKVCacheWrapper",
    "BatchDecodeWithPagedKVCacheWrapper",
    "rmsnorm",
    "fused_add_rmsnorm",
    "apply_rope",
    "apply_llama31_rope",
    "silu_and_mul",
    "gelu_and_mul",
    "top_p_sampling_from_probs",
    "top_k_top_p_sampling_from_probs",
    "merge_state",
    "build_flashinfer_modules",
]
