"""GPU-resident XPU differentiable shims for SSM & Linear Attention libraries.

Provides drop-in Intel Arc A770 (``torch+xpu``) implementations with full
PyTorch autograd support and zero CPU roundtrips for:

1. ``causal_conv1d`` (``1.5.0``): depthwise causal conv1d & streaming update.
2. ``mamba_ssm`` (``2.2.4``): Mamba-1 ``selective_scan_fn`` (parallel affine
   prefix scan), ``mamba_inner_fn``, Mamba-2 vectorized chunked SSD
   ``mamba_chunk_scan_combined``, and gated RMSNorm/LayerNorm.
3. ``fla`` (``flash-linear-attention`` ``0.2.1``): vectorized chunked
   ``chunk_linear_attn``, ``chunk_gla``, WY-parallel
   ``chunk_gated_delta_rule``, and ``fused_recurrent_gated_delta_rule``.
"""

from __future__ import annotations

import types
from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

CAUSAL_CONV1D_VERSION = "1.5.0"
MAMBA_SSM_VERSION = "2.2.4"
FLA_VERSION = "0.2.1"

__all__ = [
    "CAUSAL_CONV1D_VERSION",
    "MAMBA_SSM_VERSION",
    "FLA_VERSION",
    "causal_conv1d_fn",
    "causal_conv1d_update",
    "selective_scan_fn",
    "mamba_inner_fn",
    "mamba_chunk_scan_combined",
    "rms_norm_fn",
    "layer_norm_fn",
    "RMSNormGated",
    "chunk_linear_attn",
    "chunk_gla",
    "chunk_gated_delta_rule",
    "fused_recurrent_gated_delta_rule",
    "build_causal_conv1d_modules",
    "build_mamba_ssm_modules",
    "build_fla_modules",
]


# =============================================================================
# Shared vectorized helpers (100% GPU-resident, out-of-place for autograd)
# =============================================================================

def _apply_activation(x: torch.Tensor, activation: Optional[str]) -> torch.Tensor:
    if activation is None:
        return x
    act = activation.lower()
    if act in ("silu", "swish"):
        return F.silu(x)
    raise ValueError(f"Unsupported activation: {activation!r}")


def _work_dtype(dtype: torch.dtype) -> torch.dtype:
    """Use FP32 for internal reductions/recurrences when input is low precision."""
    if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if dtype.is_complex:
        return torch.complex64 if dtype == torch.complex32 else dtype
    return dtype


def _parallel_affine_scan_dim2(
    a: torch.Tensor,
    b: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hillis-Steele parallel affine prefix scan along ``dim=2``.

    Computes ``(A_t, B_t)`` representing the composed operator
    ``h_t = A_t * h_{-1} + B_t`` for ``h_t = a_t * h_{t-1} + b_t``.
    Broadcasts ``a`` to ``b``'s trailing dimensions automatically.
    Out-of-place for exact PyTorch autograd.
    """
    length = b.shape[2]
    if a.ndim < b.ndim:
        a = a.reshape(*a.shape, *([1] * (b.ndim - a.ndim)))
    if length <= 1:
        return a, b
    # Materialize expanded a only if needed for concatenation consistency
    if a.shape != b.shape:
        a = a.expand(b.shape)
    stride = 1
    while stride < length:
        a_hi = a[:, :, stride:]
        b_hi = b[:, :, stride:]
        a_lo = a[:, :, :-stride]
        b_lo = b[:, :, :-stride]
        new_a_hi = a_hi * a_lo
        new_b_hi = a_hi * b_lo + b_hi
        a = torch.cat([a[:, :, :stride], new_a_hi], dim=2)
        b = torch.cat([b[:, :, :stride], new_b_hi], dim=2)
        stride <<= 1
    return a, b


def _unit_tril_inv_pow2(mat: torch.Tensor) -> torch.Tensor:
    """Exact inverse of unit lower-triangular ``mat [..., C, C]`` (C power of 2).

    Bottom-up block inversion using pure batched matmuls:
    - Zero ``torch.linalg`` calls (no XPU->CPU fallback)
    - Zero powers of ``M`` (numerically safe for arbitrary unnormalized ``k``)
    - Zero in-place writes (exact PyTorch autograd)
    """
    c = mat.shape[-1]
    if c == 1:
        return torch.ones_like(mat)
    if c & (c - 1) != 0:
        raise ValueError(f"Expected power-of-2 block size, got {c}")

    batch_shape = mat.shape[:-2]
    inv = torch.ones((*batch_shape, c, 1, 1), dtype=mat.dtype, device=mat.device)
    b = 1
    while b < c:
        m = c // (2 * b)
        a11_inv = inv[..., 0::2, :, :]  # [..., m, b, b]
        a22_inv = inv[..., 1::2, :, :]  # [..., m, b, b]

        mat_view = mat.reshape(*batch_shape, m, 2 * b, m, 2 * b)
        # Diagonal over the two m axes gives shape [..., 2b, 2b, m]
        mat_diag = torch.diagonal(mat_view, dim1=-4, dim2=-2)
        a21 = mat_diag[..., b:, :b, :].movedim(-1, -3)  # [..., m, b, b]

        off = -torch.matmul(torch.matmul(a22_inv, a21), a11_inv)
        zeros = torch.zeros_like(off)
        top = torch.cat([a11_inv, zeros], dim=-1)
        bot = torch.cat([off, a22_inv], dim=-1)
        inv = torch.cat([top, bot], dim=-2)  # [..., m, 2b, 2b]
        b <<= 1
    return inv.squeeze(-3)


def _safe_causal_exp(diff: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Compute ``exp(diff) * mask`` without overflow/NaN in masked entries."""
    safe_diff = torch.where(mask, diff, torch.zeros_like(diff))
    return torch.exp(safe_diff) * mask.to(diff.dtype)


def _l2_normalize(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x / torch.sqrt((x * x).sum(dim=-1, keepdim=True) + eps)


# =============================================================================
# 1. causal_conv1d (v1.5.0)
# =============================================================================

def causal_conv1d_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    return_final_states: bool = False,
    final_states_out: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Depthwise causal 1D convolution with optional ``seq_idx`` and states.

    Args:
        x: ``[B, D, L]``
        weight: ``[D, W]`` (or ``[D, 1, W]``)
        bias: optional ``[D]``
        seq_idx: optional ``[B, L]`` integer sequence/document IDs.
        initial_states: optional ``[B, D, W - 1]`` (or wider; last ``W - 1`` used).
        return_final_states: if True, returns ``(out, final_states)``.
        final_states_out: optional pre-allocated output tensor for final states.
        activation: ``None``, ``"silu"``, or ``"swish"``.
    """
    if weight.ndim == 3 and weight.shape[1] == 1:
        weight = weight.squeeze(1)
    if x.ndim != 3 or weight.ndim != 2:
        raise ValueError(
            f"Expected x [B, D, L] and weight [D, W], got {tuple(x.shape)} and {tuple(weight.shape)}"
        )

    bsz, dim, seqlen = x.shape
    w_dim, width = weight.shape
    if dim != w_dim:
        raise ValueError(f"Channel mismatch: x has {dim}, weight has {w_dim}")

    dtype = x.dtype
    wdtype = _work_dtype(dtype)
    x_w = x.to(wdtype)
    weight_w = weight.to(device=x.device, dtype=wdtype)
    bias_w = bias.to(device=x.device, dtype=wdtype) if bias is not None else None

    pad_len = width - 1
    if pad_len > 0:
        if initial_states is not None:
            init = initial_states.to(device=x.device, dtype=wdtype)
            if init.shape[-1] > pad_len:
                init = init[:, :, -pad_len:]
            elif init.shape[-1] < pad_len:
                init = F.pad(init, (pad_len - init.shape[-1], 0))
            x_pad = torch.cat([init, x_w], dim=-1)
        else:
            x_pad = F.pad(x_w, (pad_len, 0))
    else:
        x_pad = x_w

    if seqlen == 0:
        out = x_w.new_empty((bsz, dim, 0))
    elif seq_idx is None:
        out = F.conv1d(x_pad, weight_w.unsqueeze(1), bias_w, groups=dim)
    else:
        seq_dev = seq_idx.to(device=x.device)
        if pad_len > 0:
            seq_pad = seq_dev[:, :1].expand(bsz, pad_len)
            init_valid = torch.full(
                (bsz, pad_len),
                fill_value=(initial_states is not None),
                dtype=torch.bool,
                device=x.device,
            )
            full_seq = torch.cat([seq_pad, seq_dev], dim=1)
            valid_pos = torch.cat(
                [init_valid, torch.ones((bsz, seqlen), dtype=torch.bool, device=x.device)],
                dim=1,
            )
        else:
            full_seq = seq_dev
            valid_pos = torch.ones((bsz, seqlen), dtype=torch.bool, device=x.device)

        windows = x_pad.unfold(dimension=-1, size=width, step=1)  # [B, D, L, W]
        seq_win = full_seq.unfold(dimension=1, size=width, step=1)  # [B, L, W]
        valid_win = valid_pos.unfold(dimension=1, size=width, step=1)  # [B, L, W]
        mask = valid_win & (seq_win == seq_dev.unsqueeze(-1))  # [B, L, W]
        masked_win = windows * mask.unsqueeze(1).to(wdtype)
        out = (masked_win * weight_w.view(1, dim, 1, width)).sum(dim=-1)
        if bias_w is not None:
            out = out + bias_w.view(1, dim, 1)

    out = _apply_activation(out, activation).to(dtype)

    if not return_final_states and final_states_out is None:
        return out

    if pad_len > 0:
        final_states = x_pad[:, :, -pad_len:].to(dtype)
    else:
        final_states = x.new_empty((bsz, dim, 0))

    if final_states_out is not None:
        fs_w = final_states_out.shape[-1]
        if fs_w == pad_len:
            src = final_states.to(final_states_out.dtype)
        elif fs_w == 0:
            src = final_states_out
        elif fs_w <= x_pad.shape[-1]:
            src = x_pad[:, :, -fs_w:].to(final_states_out.dtype)
        else:
            src = F.pad(x_pad, (fs_w - x_pad.shape[-1], 0)).to(final_states_out.dtype)
        with torch.no_grad():
            final_states_out.copy_(src)
        final_states = final_states_out

    if return_final_states:
        return out, final_states
    return out


def causal_conv1d_update(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    activation: Optional[str] = None,
    cache_seqlens: Optional[torch.Tensor] = None,
    conv_state_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """In-place streaming causal conv1d state update for decode / chunked prefill.

    Supports single-token ``x: [B, D]`` and multi-token ``x: [B, D, L]``,
    with linear shift mode (``cache_seqlens is None``) or circular buffer mode.
    """
    if weight.ndim == 3 and weight.shape[1] == 1:
        weight = weight.squeeze(1)
    single_token = x.ndim == 2
    if single_token:
        x3 = x.unsqueeze(-1)
    elif x.ndim == 3:
        x3 = x
    else:
        raise ValueError(f"Expected x [B, D] or [B, D, L], got {tuple(x.shape)}")

    bsz, dim, seqlen = x3.shape
    width = weight.shape[-1]
    state_len = conv_state.shape[-1]

    dtype = x.dtype
    wdtype = _work_dtype(dtype)
    weight_w = weight.to(device=x.device, dtype=wdtype)
    bias_w = bias.to(device=x.device, dtype=wdtype) if bias is not None else None

    if conv_state_indices is not None:
        idx = conv_state_indices.to(device=conv_state.device, dtype=torch.long)
        state = conv_state.index_select(0, idx)
    else:
        idx = None
        state = conv_state

    if cache_seqlens is None:
        # Linear shift buffer mode
        cat = torch.cat([state.to(device=x.device, dtype=wdtype), x3.to(wdtype)], dim=-1)
        need = seqlen + width - 1
        if cat.shape[-1] < need:
            conv_in = F.pad(cat, (need - cat.shape[-1], 0))
        else:
            conv_in = cat[:, :, -need:]
        out = F.conv1d(conv_in, weight_w.unsqueeze(1), bias_w, groups=dim)
        new_state = cat[:, :, -state_len:].to(conv_state.dtype) if state_len > 0 else state
    else:
        # Circular ring buffer mode (vectorized gather/scatter)
        seqlens = cache_seqlens.to(device=x.device, dtype=torch.long) % state_len
        t_offsets = torch.arange(seqlen, device=x.device, dtype=torch.long)
        w_offsets = torch.arange(-(width - 1), 1, device=x.device, dtype=torch.long)

        # Write incoming tokens into circular buffer copy
        state_work = state.to(device=x.device, dtype=wdtype).clone()
        write_pos = (seqlens.unsqueeze(1) + t_offsets.unsqueeze(0)) % state_len  # [B, L]
        write_idx = write_pos.unsqueeze(1).expand(bsz, dim, seqlen)
        state_work = state_work.scatter(2, write_idx, x3.to(wdtype))

        # Gather causal windows for each token t in 0..L-1
        read_pos = (
            seqlens.view(bsz, 1, 1) + t_offsets.view(1, seqlen, 1) + w_offsets.view(1, 1, width)
        ) % state_len  # [B, L, W]
        read_flat = read_pos.reshape(bsz, 1, seqlen * width).expand(bsz, dim, seqlen * width)
        windows = state_work.gather(2, read_flat).reshape(bsz, dim, seqlen, width)
        out = (windows * weight_w.view(1, dim, 1, width)).sum(dim=-1)
        if bias_w is not None:
            out = out + bias_w.view(1, dim, 1)
        new_state = state_work.to(conv_state.dtype)

    out = _apply_activation(out, activation).to(dtype)

    with torch.no_grad():
        if idx is not None:
            conv_state.index_copy_(0, idx, new_state.to(conv_state.device))
        else:
            conv_state.copy_(new_state.to(conv_state.device))

    return out.squeeze(-1) if single_token else out


# =============================================================================
# 2. mamba_ssm (v2.2.4)
# =============================================================================

def _expand_ssm_bc(
    bc: torch.Tensor,
    bsz: int,
    dim: int,
    seqlen: int,
    dstate: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """Normalize Mamba-1 B/C tensor to ``[B, D, L, N]``."""
    bc_w = bc.to(device=device, dtype=dtype)
    if bc_w.ndim == 2:
        # [D, N]
        return bc_w.view(1, dim, 1, dstate)
    if bc_w.ndim == 3:
        # [B, N, L]
        return bc_w.permute(0, 2, 1).unsqueeze(1)
    if bc_w.ndim == 4:
        # [B, G, N, L]
        groups = bc_w.shape[1]
        if dim % groups != 0:
            raise ValueError(f"D={dim} not divisible by groups G={groups}")
        bc_p = bc_w.permute(0, 1, 3, 2)  # [B, G, L, N]
        if groups == dim:
            return bc_p
        return bc_p.repeat_interleave(dim // groups, dim=1)
    raise ValueError(f"Unsupported B/C shape for selective_scan_fn: {tuple(bc.shape)}")


def selective_scan_fn(
    u: torch.Tensor,
    delta: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = False,
    return_last_state: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Mamba-1 differentiable selective scan using parallel affine prefix scan.

    Runs in FP32 internally (preserving complex dtype if ``A`` is complex)
    and chunks long sequences to bound peak VRAM while keeping ``O(log C)`` depth.
    """
    if u.ndim != 3:
        raise ValueError(f"Expected u [B, D, L], got {tuple(u.shape)}")
    bsz, dim, seqlen = u.shape
    dstate = A.shape[1]
    is_complex = A.is_complex() or B.is_complex() or C.is_complex()
    real_dtype = torch.float32
    scan_dtype = torch.complex64 if is_complex else torch.float32

    u_w = u.to(real_dtype)
    dt_w = delta.to(device=u.device, dtype=real_dtype)
    if delta_bias is not None:
        dt_w = dt_w + delta_bias.to(device=u.device, dtype=real_dtype).view(1, dim, 1)
    if delta_softplus:
        dt_w = F.softplus(dt_w)

    A_w = A.to(device=u.device, dtype=scan_dtype)
    B_w = _expand_ssm_bc(B, bsz, dim, seqlen, dstate, scan_dtype, u.device)
    C_w = _expand_ssm_bc(C, bsz, dim, seqlen, dstate, scan_dtype, u.device)

    # Bound workspace [B, D, chunk_len, N] to ~16M elements
    elems_per_step = max(1, bsz * dim * dstate)
    chunk_len = max(16, min(seqlen if seqlen > 0 else 16, 16_777_216 // elems_per_step))
    chunk_len = min(chunk_len, 256)

    if seqlen == 0:
        out = u.new_empty((bsz, dim, 0))
        if return_last_state:
            return out, torch.zeros((bsz, dim, dstate), dtype=scan_dtype, device=u.device)
        return out

    h_prev: Optional[torch.Tensor] = None
    ys = []
    dt_u = dt_w * u_w  # [B, D, L]

    for start in range(0, seqlen, chunk_len):
        end = min(start + chunk_len, seqlen)
        dt_c = dt_w[:, :, start:end]
        dt_u_c = dt_u[:, :, start:end]
        b_c = B_w if B_w.shape[2] == 1 else B_w[:, :, start:end, :]
        c_c = C_w if C_w.shape[2] == 1 else C_w[:, :, start:end, :]

        dA_c = torch.exp(dt_c.unsqueeze(-1) * A_w.view(1, dim, 1, dstate))  # [B, D, C, N]
        dB_u_c = dt_u_c.unsqueeze(-1) * b_c  # [B, D, C, N]

        a_cum, b_cum = _parallel_affine_scan_dim2(dA_c, dB_u_c)
        if h_prev is not None:
            h_c = a_cum * h_prev.unsqueeze(2) + b_cum
        else:
            h_c = b_cum
        h_prev = h_c[:, :, -1, :]

        y_c = (h_c * c_c).sum(dim=-1)  # [B, D, C]
        if is_complex:
            y_c = y_c.real * 2.0
        ys.append(y_c)

    out = torch.cat(ys, dim=2)
    if D is not None:
        out = out + u_w * D.to(device=u.device, dtype=real_dtype).view(1, dim, 1)
    if z is not None:
        out = out * F.silu(z.to(device=u.device, dtype=real_dtype))

    out = out.to(u.dtype)
    if return_last_state:
        assert h_prev is not None
        return out, h_prev
    return out


def mamba_inner_fn(
    xz: torch.Tensor,
    conv1d_weight: torch.Tensor,
    conv1d_bias: Optional[torch.Tensor],
    x_proj_weight: torch.Tensor,
    delta_proj_weight: torch.Tensor,
    out_proj_weight: torch.Tensor,
    out_proj_bias: Optional[torch.Tensor],
    A: torch.Tensor,
    B: Optional[torch.Tensor] = None,
    C: Optional[torch.Tensor] = None,
    D: Optional[torch.Tensor] = None,
    delta_bias: Optional[torch.Tensor] = None,
    B_proj_bias: Optional[torch.Tensor] = None,
    C_proj_bias: Optional[torch.Tensor] = None,
    delta_softplus: bool = True,
    checkpoint_lvl: int = 1,
) -> torch.Tensor:
    """Mamba-1 fused block wrapper: causal_conv1d -> projections -> scan -> out_proj."""
    del checkpoint_lvl
    bsz, _, seqlen = xz.shape
    x, z = xz.chunk(2, dim=1)
    conv_w = conv1d_weight.squeeze(1) if conv1d_weight.ndim == 3 else conv1d_weight
    x_conv = causal_conv1d_fn(x, conv_w, conv1d_bias, activation="silu")

    dt_rank = delta_proj_weight.shape[1]
    dstate = A.shape[1]
    x_dbl = F.linear(x_conv.transpose(1, 2).reshape(bsz * seqlen, -1), x_proj_weight)

    delta = (
        F.linear(x_dbl[:, :dt_rank], delta_proj_weight)
        .reshape(bsz, seqlen, -1)
        .transpose(1, 2)
        .contiguous()
    )
    offset = dt_rank
    if B is None:
        b_var = x_dbl[:, offset : offset + dstate]
        if B_proj_bias is not None:
            b_var = b_var + B_proj_bias
        b_var = b_var.reshape(bsz, seqlen, dstate).transpose(1, 2).contiguous()
        offset += dstate
    else:
        b_var = B

    if C is None:
        c_var = x_dbl[:, offset : offset + dstate]
        if C_proj_bias is not None:
            c_var = c_var + C_proj_bias
        c_var = c_var.reshape(bsz, seqlen, dstate).transpose(1, 2).contiguous()
    else:
        c_var = C

    y = selective_scan_fn(
        x_conv,
        delta,
        A,
        b_var,
        c_var,
        D=D,
        z=z,
        delta_bias=delta_bias,
        delta_softplus=delta_softplus,
        return_last_state=False,
    )
    return F.linear(y.transpose(1, 2), out_proj_weight, out_proj_bias)


def _ssd_chunk_single(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Core Mamba-2 vectorized chunked SSD matmul implementation."""
    bsz, seqlen, nheads, headdim = x.shape
    if B.ndim == 3:
        B = B.unsqueeze(2)
        C = C.unsqueeze(2)
    ngroups = B.shape[2]
    dstate = B.shape[3]
    if nheads % ngroups != 0:
        raise ValueError(f"nheads={nheads} not divisible by ngroups={ngroups}")

    if chunk_size <= 0:
        chunk_size = 64

    dtype = x.dtype
    fp32 = torch.float32
    device = x.device

    if seqlen == 0:
        out = x.new_empty((bsz, 0, nheads, headdim))
        if return_final_states:
            fs = (
                initial_states.to(fp32)
                if initial_states is not None
                else torch.zeros((bsz, nheads, headdim, dstate), dtype=fp32, device=device)
            )
            return out, fs
        return out

    x_w = x.to(fp32)
    dt_w = dt.to(device=device, dtype=fp32)
    if dt_bias is not None:
        dt_w = dt_w + dt_bias.to(device=device, dtype=fp32).view(1, 1, nheads)
    if dt_softplus:
        dt_w = F.softplus(dt_w)
    if dt_limit is not None and (dt_limit[0] != 0.0 or dt_limit[1] != float("inf")):
        dt_w = torch.clamp(dt_w, min=dt_limit[0], max=dt_limit[1])

    A_w = A.to(device=device, dtype=fp32)
    a_log = dt_w * A_w.view(1, 1, nheads)  # [B, L, H]
    x_scaled = x_w * dt_w.unsqueeze(-1)  # [B, L, H, P]

    B_w = B.to(device=device, dtype=fp32)
    C_w = C.to(device=device, dtype=fp32)
    if ngroups != nheads:
        rep = nheads // ngroups
        B_w = B_w.repeat_interleave(rep, dim=2)
        C_w = C_w.repeat_interleave(rep, dim=2)

    # Pad sequence length to multiple of chunk_size
    rem = seqlen % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    l_pad = seqlen + pad
    nchunks = l_pad // chunk_size

    if pad > 0:
        x_scaled = F.pad(x_scaled, (0, 0, 0, 0, 0, pad))
        a_log = F.pad(a_log, (0, 0, 0, pad))
        B_w = F.pad(B_w, (0, 0, 0, 0, 0, pad))
        C_w = F.pad(C_w, (0, 0, 0, 0, 0, pad))

    seq_c: Optional[torch.Tensor] = None
    if seq_idx is not None:
        seq_dev = seq_idx.to(device=device)
        if pad > 0:
            # Repeat last valid seq_idx so final_states reflects token seqlen-1
            seq_dev = torch.cat([seq_dev, seq_dev[:, -1:].expand(bsz, pad)], dim=1)
        seq_c = seq_dev.reshape(bsz, nchunks, chunk_size)

    # Reshape to [B, H, NC, Q, ...]
    X_c = x_scaled.permute(0, 2, 1, 3).reshape(bsz, nheads, nchunks, chunk_size, headdim)
    a_c = a_log.permute(0, 2, 1).reshape(bsz, nheads, nchunks, chunk_size)
    B_c = B_w.permute(0, 2, 1, 3).reshape(bsz, nheads, nchunks, chunk_size, dstate)
    C_c = C_w.permute(0, 2, 1, 3).reshape(bsz, nheads, nchunks, chunk_size, dstate)

    A_cumsum = torch.cumsum(a_c, dim=-1)  # [B, H, NC, Q]

    # 1. Intra-chunk (diagonal) blocks: exact causal decay matmul
    causal = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device))
    diff = A_cumsum.unsqueeze(-1) - A_cumsum.unsqueeze(-2)  # [B, H, NC, Q, Q]
    L_mat = _safe_causal_exp(diff, causal)
    if seq_c is not None:
        same_seq = (seq_c.unsqueeze(-1) == seq_c.unsqueeze(-2)).unsqueeze(1).to(fp32)
        L_mat = L_mat * same_seq

    CB = torch.matmul(C_c, B_c.transpose(-1, -2))  # [B, H, NC, Q, Q]
    Y_diag = torch.matmul(CB * L_mat, X_c)  # [B, H, NC, Q, P]

    # 2. Chunk summary states [B, H, NC, P, N]
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)  # [B, H, NC, Q]
    if seq_c is not None:
        same_to_end = (seq_c == seq_c[..., -1:]).unsqueeze(1).to(fp32)
        decay_states = decay_states * same_to_end
    B_decay = B_c * decay_states.unsqueeze(-1)
    states_c = torch.matmul(X_c.transpose(-1, -2), B_decay)  # [B, H, NC, P, N]

    # 3. Inter-chunk parallel scan
    h0 = (
        initial_states.to(device=device, dtype=fp32)
        if initial_states is not None
        else torch.zeros((bsz, nheads, headdim, dstate), dtype=fp32, device=device)
    )
    chunk_decay = torch.exp(A_cumsum[..., -1])  # [B, H, NC]
    if seq_c is not None:
        prev_end = torch.cat([seq_c[:, :1, :1], seq_c[:, :-1, -1:]], dim=1)  # [B, NC, 1]
        same_all = (seq_c == prev_end).all(dim=-1)  # [B, NC]
        chunk_decay = chunk_decay * same_all.unsqueeze(1).to(fp32)

    if initial_states is not None:
        s0 = states_c[:, :, 0] + chunk_decay[:, :, 0, None, None] * h0
        s_in = torch.cat([s0.unsqueeze(2), states_c[:, :, 1:]], dim=2)
    else:
        s_in = states_c

    _, h_ends = _parallel_affine_scan_dim2(chunk_decay, s_in)
    h_prev = torch.cat([h0.unsqueeze(2), h_ends[:, :, :-1]], dim=2)  # [B, H, NC, P, N]
    final_states = h_ends[:, :, -1]

    # 4. Off-diagonal (inter-chunk -> intra-chunk output)
    state_decay_out = torch.exp(A_cumsum)  # [B, H, NC, Q]
    if seq_c is not None:
        prev_end = torch.cat([seq_c[:, :1, :1], seq_c[:, :-1, -1:]], dim=1)  # [B, NC, 1]
        cont = (seq_c == prev_end).to(fp32)
        # Once sequence breaks inside a chunk, previous chunk state stays zeroed
        cont = torch.cumprod(cont, dim=-1)
        state_decay_out = state_decay_out * cont.unsqueeze(1)

    Y_off = torch.matmul(C_c, h_prev.transpose(-1, -2)) * state_decay_out.unsqueeze(-1)

    # 5. Combine, unpad, skip D, gate z
    Y = (Y_diag + Y_off).reshape(bsz, nheads, l_pad, headdim)[:, :, :seqlen, :]
    Y = Y.permute(0, 2, 1, 3)  # [B, L, H, P]

    if D is not None:
        D_w = D.to(device=device, dtype=fp32)
        if D_w.ndim == 1:
            Y = Y + x_w * D_w.view(1, 1, nheads, 1)
        else:
            Y = Y + x_w * D_w.view(1, 1, nheads, headdim)
    if z is not None:
        Y = Y * F.silu(z.to(device=device, dtype=fp32))

    Y = Y.to(dtype)
    if return_final_states:
        return Y, final_states
    return Y


def mamba_chunk_scan_combined(
    x: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int,
    D: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    dt_bias: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    seq_idx: Optional[torch.Tensor] = None,
    cu_seqlens: Optional[torch.Tensor] = None,
    dt_softplus: bool = False,
    dt_limit: Tuple[float, float] = (0.0, float("inf")),
    return_final_states: bool = False,
    return_varlen_states: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
    """Mamba-2 vectorized chunked SSD scan with full autograd on XPU."""
    if cu_seqlens is None:
        return _ssd_chunk_single(
            x=x,
            dt=dt,
            A=A,
            B=B,
            C=C,
            chunk_size=chunk_size,
            D=D,
            z=z,
            dt_bias=dt_bias,
            initial_states=initial_states,
            seq_idx=seq_idx,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=return_final_states,
        )

    cu = cu_seqlens.tolist()
    outs = []
    varlen_states = []
    for i in range(len(cu) - 1):
        s, e = int(cu[i]), int(cu[i + 1])
        init_i = initial_states[i : i + 1] if initial_states is not None else None
        z_i = z[:, s:e] if z is not None else None
        res = _ssd_chunk_single(
            x=x[:, s:e],
            dt=dt[:, s:e],
            A=A,
            B=B[:, s:e],
            C=C[:, s:e],
            chunk_size=chunk_size,
            D=D,
            z=z_i,
            dt_bias=dt_bias,
            initial_states=init_i,
            seq_idx=None,
            dt_softplus=dt_softplus,
            dt_limit=dt_limit,
            return_final_states=(return_final_states or return_varlen_states),
        )
        if isinstance(res, tuple):
            outs.append(res[0])
            varlen_states.append(res[1])
        else:
            outs.append(res)

    out = torch.cat(outs, dim=1)
    if return_varlen_states:
        vs = torch.cat(varlen_states, dim=0)
        if return_final_states:
            return out, vs, vs
        return out, vs
    if return_final_states:
        return out, torch.cat(varlen_states, dim=0)
    return out


def rms_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    is_rms_norm: bool = True,
) -> torch.Tensor:
    """Gated RMSNorm / LayerNorm in FP32 matching ``mamba_ssm.ops.triton.layernorm_gated``."""
    orig_dtype = x.dtype
    orig_shape = x.shape
    dim = orig_shape[-1]
    x_w = x.to(torch.float32)
    z_w = z.to(device=x.device, dtype=torch.float32) if z is not None else None

    if z_w is not None and not norm_before_gate:
        x_w = x_w * F.silu(z_w)

    if group_size is not None and group_size > 0 and group_size < dim:
        if dim % group_size != 0:
            raise ValueError(f"hidden_size={dim} not divisible by group_size={group_size}")
        x_norm_in = x_w.reshape(*orig_shape[:-1], dim // group_size, group_size)
    else:
        x_norm_in = x_w

    if is_rms_norm:
        var = (x_norm_in * x_norm_in).mean(dim=-1, keepdim=True)
        y = x_norm_in * torch.rsqrt(var + eps)
    else:
        mean = x_norm_in.mean(dim=-1, keepdim=True)
        xc = x_norm_in - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        y = xc * torch.rsqrt(var + eps)

    y = y.reshape(orig_shape) * weight.to(device=x.device, dtype=torch.float32)
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=torch.float32)

    if z_w is not None and norm_before_gate:
        y = y * F.silu(z_w)

    return y.to(orig_dtype)


def layer_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    z: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    group_size: Optional[int] = None,
    norm_before_gate: bool = True,
    is_rms_norm: bool = False,
) -> torch.Tensor:
    return rms_norm_fn(
        x=x,
        weight=weight,
        bias=bias,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
    )


class RMSNormGated(nn.Module):
    """Drop-in ``mamba_ssm.ops.triton.layernorm_gated.RMSNorm`` / ``RMSNormGated``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        norm_before_gate: bool = True,
        group_size: Optional[int] = None,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.norm_before_gate = norm_before_gate
        self.group_size = group_size
        self.weight = nn.Parameter(torch.ones(hidden_size, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor, z: Optional[torch.Tensor] = None) -> torch.Tensor:
        return rms_norm_fn(
            x=x,
            weight=self.weight,
            bias=None,
            z=z,
            eps=self.eps,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            is_rms_norm=True,
        )


# =============================================================================
# 3. fla / flash-linear-attention (v0.2.1)
# =============================================================================

def _to_head_first(x: torch.Tensor, head_first: bool) -> torch.Tensor:
    return x if head_first else x.transpose(1, 2).contiguous()


def _from_head_first(x: torch.Tensor, head_first: bool) -> torch.Tensor:
    return x if head_first else x.transpose(1, 2).contiguous()


def _align_gqa_heads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Repeat Q/K heads to match V heads if GQA/GVA is used (expects ``[B, H, T, D]``)."""
    hq, hv = q.shape[1], v.shape[1]
    if hq != hv:
        if hv % hq != 0:
            raise ValueError(f"v heads ({hv}) must be divisible by q/k heads ({hq})")
        rep = hv // hq
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
    return q, k


def chunk_linear_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    normalize: bool = False,
    head_first: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Vectorized chunked linear attention with full autograd on XPU."""
    orig_dtype = q.dtype
    fp32 = torch.float32
    device = q.device

    qh = _to_head_first(q, head_first).to(fp32)
    kh = _to_head_first(k, head_first).to(device=device, dtype=fp32)
    vh = _to_head_first(v, head_first).to(device=device, dtype=fp32)
    qh, kh = _align_gqa_heads(qh, kh, vh)

    bsz, nheads, seqlen, kdim = qh.shape
    vdim = vh.shape[-1]
    if scale is None:
        scale = kdim ** -0.5

    if seqlen == 0:
        out = q.new_empty(v.shape)
        fs = (
            initial_state.to(fp32)
            if (output_final_state and initial_state is not None)
            else (torch.zeros((bsz, nheads, kdim, vdim), dtype=fp32, device=device) if output_final_state else None)
        )
        return out, fs

    q_s = qh * scale
    chunk_size = 64
    rem = seqlen % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    t_pad = seqlen + pad
    nchunks = t_pad // chunk_size

    q_p = F.pad(q_s, (0, 0, 0, pad)) if pad else q_s
    k_p = F.pad(kh, (0, 0, 0, pad)) if pad else kh
    v_p = F.pad(vh, (0, 0, 0, pad)) if pad else vh

    q_c = q_p.reshape(bsz, nheads, nchunks, chunk_size, kdim)
    k_c = k_p.reshape(bsz, nheads, nchunks, chunk_size, kdim)
    v_c = v_p.reshape(bsz, nheads, nchunks, chunk_size, vdim)

    # Parallel intra-chunk causal matmul
    causal = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device))
    qk = torch.matmul(q_c, k_c.transpose(-1, -2)).masked_fill(~causal, 0.0)
    o_intra = torch.matmul(qk, v_c)

    # Parallel inter-chunk prefix sum
    kv = torch.matmul(k_c.transpose(-1, -2), v_c)  # [B, H, NC, K, V]
    h0 = (
        initial_state.to(device=device, dtype=fp32)
        if initial_state is not None
        else torch.zeros((bsz, nheads, kdim, vdim), dtype=fp32, device=device)
    )
    kv_cum = torch.cumsum(kv, dim=2) + h0.unsqueeze(2)
    h_prev = torch.cat([h0.unsqueeze(2), kv_cum[:, :, :-1]], dim=2)
    final_state = kv_cum[:, :, -1]

    o_inter = torch.matmul(q_c, h_prev)
    out = (o_intra + o_inter).reshape(bsz, nheads, t_pad, vdim)[:, :, :seqlen, :]

    if normalize:
        k_cum = torch.cumsum(kh, dim=2)
        denom = (q_s * k_cum).sum(dim=-1, keepdim=True) + 1e-6
        out = out / denom

    out = _from_head_first(out.to(orig_dtype), head_first)
    return out, (final_state if output_final_state else None)


def _gla_intra_chunk_matrix(
    q_c: torch.Tensor,
    k_c: torch.Tensor,
    g_cum: torch.Tensor,
    causal: torch.Tensor,
) -> torch.Tensor:
    """Compute exact causal GLA intra-chunk attention matrix ``[B, H, NC, C, C]``.

    Bounds temporary 6D ``[M, C, C, K]`` tensor memory so large batches never OOM
    and uses ``_safe_causal_exp`` so negative log-decays never overflow/NaN.
    """
    bsz, nheads, nchunks, c, kdim = q_c.shape
    total = bsz * nheads * nchunks
    qf = q_c.reshape(total, c, kdim)
    kf = k_c.reshape(total, c, kdim)
    gf = g_cum.reshape(total, c, kdim)

    max_elems = 16_777_216
    batch_step = max(1, max_elems // max(1, c * c * kdim))
    if batch_step >= total:
        g_diff = gf.unsqueeze(2) - gf.unsqueeze(1)  # [M, C, C, K]
        decay = _safe_causal_exp(g_diff, causal.view(1, c, c, 1))
        return (qf.unsqueeze(2) * kf.unsqueeze(1) * decay).sum(dim=-1).reshape(bsz, nheads, nchunks, c, c)

    parts = []
    mask_view = causal.view(1, c, c, 1)
    for start in range(0, total, batch_step):
        end = min(start + batch_step, total)
        g_diff = gf[start:end].unsqueeze(2) - gf[start:end].unsqueeze(1)
        decay = _safe_causal_exp(g_diff, mask_view)
        parts.append((qf[start:end].unsqueeze(2) * kf[start:end].unsqueeze(1) * decay).sum(dim=-1))
    return torch.cat(parts, dim=0).reshape(bsz, nheads, nchunks, c, c)


def _chunk_gla_single(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    gh: torch.Tensor,
    scale: float,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Core vectorized chunked GLA on ``[B, H, T, D]`` FP32 tensors."""
    bsz, nheads, seqlen, kdim = qh.shape
    vdim = vh.shape[-1]
    device = qh.device
    fp32 = torch.float32

    if seqlen == 0:
        out = qh.new_empty((bsz, nheads, 0, vdim))
        fs = (
            initial_state.to(device=device, dtype=fp32)
            if (output_final_state and initial_state is not None)
            else (torch.zeros((bsz, nheads, kdim, vdim), dtype=fp32, device=device) if output_final_state else None)
        )
        return out, fs

    q_s = qh * scale
    chunk_size = 16
    rem = seqlen % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    t_pad = seqlen + pad
    nchunks = t_pad // chunk_size

    q_p = F.pad(q_s, (0, 0, 0, pad)) if pad else q_s
    k_p = F.pad(kh, (0, 0, 0, pad)) if pad else kh
    v_p = F.pad(vh, (0, 0, 0, pad)) if pad else vh
    g_p = F.pad(gh, (0, 0, 0, pad)) if pad else gh

    q_c = q_p.reshape(bsz, nheads, nchunks, chunk_size, kdim)
    k_c = k_p.reshape(bsz, nheads, nchunks, chunk_size, kdim)
    v_c = v_p.reshape(bsz, nheads, nchunks, chunk_size, vdim)
    g_c = g_p.reshape(bsz, nheads, nchunks, chunk_size, kdim)

    g_cum = torch.cumsum(g_c, dim=3)  # [B, H, NC, C, K]

    # 1. Exact intra-chunk causal gated attention
    causal = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device))
    a_intra = _gla_intra_chunk_matrix(q_c, k_c, g_cum, causal)
    o_intra = torch.matmul(a_intra, v_c)

    # 2. Chunk summary states [B, H, NC, K, V]
    g_end = g_cum[:, :, :, -1:, :]
    k_decay = k_c * torch.exp(g_end - g_cum)
    kv_c = torch.matmul(k_decay.transpose(-1, -2), v_c)
    chunk_decay = torch.exp(g_cum[:, :, :, -1, :])  # [B, H, NC, K]

    # 3. Inter-chunk parallel affine prefix scan
    h0 = (
        initial_state.to(device=device, dtype=fp32)
        if initial_state is not None
        else torch.zeros((bsz, nheads, kdim, vdim), dtype=fp32, device=device)
    )
    if initial_state is not None:
        s0 = kv_c[:, :, 0] + chunk_decay[:, :, 0].unsqueeze(-1) * h0
        s_in = torch.cat([s0.unsqueeze(2), kv_c[:, :, 1:]], dim=2)
    else:
        s_in = kv_c

    _, h_ends = _parallel_affine_scan_dim2(chunk_decay, s_in)
    h_prev = torch.cat([h0.unsqueeze(2), h_ends[:, :, :-1]], dim=2)  # [B, H, NC, K, V]
    final_state = h_ends[:, :, -1]

    # 4. Off-diagonal inter-chunk output
    q_decay = q_c * torch.exp(g_cum)
    o_inter = torch.matmul(q_decay, h_prev)

    out = (o_intra + o_inter).reshape(bsz, nheads, t_pad, vdim)[:, :, :seqlen, :]
    return out, (final_state if output_final_state else None)


def chunk_gla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    head_first: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Vectorized chunked Gated Linear Attention with full autograd on XPU."""
    orig_dtype = q.dtype
    fp32 = torch.float32
    device = q.device

    qh = _to_head_first(q, head_first).to(fp32)
    kh = _to_head_first(k, head_first).to(device=device, dtype=fp32)
    vh = _to_head_first(v, head_first).to(device=device, dtype=fp32)
    gh = _to_head_first(g, head_first).to(device=device, dtype=fp32)
    qh, kh = _align_gqa_heads(qh, kh, vh)
    if gh.shape[1] != vh.shape[1]:
        gh = gh.repeat_interleave(vh.shape[1] // gh.shape[1], dim=1)

    if scale is None:
        scale = qh.shape[-1] ** -0.5

    if cu_seqlens is None:
        out, fs = _chunk_gla_single(qh, kh, vh, gh, scale, initial_state, output_final_state)
        return _from_head_first(out.to(orig_dtype), head_first), fs

    cu = cu_seqlens.tolist()
    outs = []
    states = []
    for i in range(len(cu) - 1):
        s, e = int(cu[i]), int(cu[i + 1])
        init_i = initial_state[i : i + 1] if initial_state is not None else None
        oi, fsi = _chunk_gla_single(
            qh[:, :, s:e], kh[:, :, s:e], vh[:, :, s:e], gh[:, :, s:e],
            scale, init_i, output_final_state,
        )
        outs.append(oi)
        if output_final_state and fsi is not None:
            states.append(fsi)
    out = _from_head_first(torch.cat(outs, dim=2).to(orig_dtype), head_first)
    return out, (torch.cat(states, dim=0) if output_final_state else None)


def _gdr_prep_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float],
    use_qk_l2norm_in_kernel: bool,
    head_first: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    fp32 = torch.float32
    device = q.device

    qh = _to_head_first(q, head_first).to(fp32)
    kh = _to_head_first(k, head_first).to(device=device, dtype=fp32)
    vh = _to_head_first(v, head_first).to(device=device, dtype=fp32)

    if g.ndim == 4 and g.shape[-1] == 1:
        g = g.squeeze(-1)
    if beta.ndim == 4 and beta.shape[-1] == 1:
        beta = beta.squeeze(-1)
    gh = _to_head_first(g, head_first).to(device=device, dtype=fp32)
    bh = _to_head_first(beta, head_first).to(device=device, dtype=fp32)

    qh, kh = _align_gqa_heads(qh, kh, vh)
    if gh.shape[1] != vh.shape[1]:
        gh = gh.repeat_interleave(vh.shape[1] // gh.shape[1], dim=1)
    if bh.shape[1] != vh.shape[1]:
        bh = bh.repeat_interleave(vh.shape[1] // bh.shape[1], dim=1)

    if use_qk_l2norm_in_kernel:
        qh = _l2_normalize(qh)
        kh = _l2_normalize(kh)

    if scale is None:
        scale = qh.shape[-1] ** -0.5
    return qh * scale, kh, vh, gh, bh, scale


def _chunk_gdr_single(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    gh: torch.Tensor,
    bh: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
    chunk_size: int = 32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """WY-representation chunkwise parallel Gated Delta Rule on ``[B, H, T, D]``."""
    bsz, nheads, seqlen, kdim = qh.shape
    vdim = vh.shape[-1]
    device = qh.device
    fp32 = torch.float32

    if seqlen == 0:
        out = qh.new_empty((bsz, nheads, 0, vdim))
        fs = (
            initial_state.to(device=device, dtype=fp32)
            if (output_final_state and initial_state is not None)
            else (torch.zeros((bsz, nheads, kdim, vdim), dtype=fp32, device=device) if output_final_state else None)
        )
        return out, fs

    rem = seqlen % chunk_size
    pad = (chunk_size - rem) if rem != 0 else 0
    t_pad = seqlen + pad
    nchunks = t_pad // chunk_size

    q_p = F.pad(qh, (0, 0, 0, pad)) if pad else qh
    k_p = F.pad(kh, (0, 0, 0, pad)) if pad else kh
    v_p = F.pad(vh, (0, 0, 0, pad)) if pad else vh
    g_p = F.pad(gh, (0, pad)) if pad else gh
    b_p = F.pad(bh, (0, pad)) if pad else bh

    q_c = q_p.reshape(bsz, nheads, nchunks, chunk_size, kdim)
    k_c = k_p.reshape(bsz, nheads, nchunks, chunk_size, kdim)
    v_c = v_p.reshape(bsz, nheads, nchunks, chunk_size, vdim)
    g_c = g_p.reshape(bsz, nheads, nchunks, chunk_size)
    b_c = b_p.reshape(bsz, nheads, nchunks, chunk_size)

    g_cum = torch.cumsum(g_c, dim=-1)  # [B, H, NC, C]
    causal = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device))
    strict_lower = torch.tril(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=device), diagonal=-1)
    eye = torch.eye(chunk_size, dtype=fp32, device=device)

    diff = g_cum.unsqueeze(-1) - g_cum.unsqueeze(-2)  # [B, H, NC, C, C]
    l_mat = _safe_causal_exp(diff, causal)
    l_strict = l_mat * strict_lower.to(fp32)

    # Parallel WY triangular inversion across all chunks
    kk = torch.matmul(k_c, k_c.transpose(-1, -2))
    m_mat = b_c.unsqueeze(-1) * l_strict * kk
    a_inv = _unit_tril_inv_pow2(eye + m_mat)  # [B, H, NC, C, C]

    g_exp = torch.exp(g_cum)  # [B, H, NC, C]
    k_beta = k_c * (b_c * g_exp).unsqueeze(-1)
    v_beta = v_c * b_c.unsqueeze(-1)

    w_chunk = torch.matmul(a_inv, k_beta)  # [B, H, NC, C, K]
    u_chunk = torch.matmul(a_inv, v_beta)  # [B, H, NC, C, V]

    k_end = k_c * torch.exp(g_cum[..., -1:] - g_cum).unsqueeze(-1)  # [B, H, NC, C, K]
    chunk_decay = torch.exp(g_cum[..., -1])  # [B, H, NC]

    # Inter-chunk state propagation (only NC = T // 32 steps)
    state = (
        initial_state.to(device=device, dtype=fp32)
        if initial_state is not None
        else torch.zeros((bsz, nheads, kdim, vdim), dtype=fp32, device=device)
    )
    prev_states = []
    for c in range(nchunks):
        prev_states.append(state)
        u_net_c = u_chunk[:, :, c] - torch.matmul(w_chunk[:, :, c], state)
        state = state * chunk_decay[:, :, c, None, None] + torch.matmul(
            k_end[:, :, c].transpose(-1, -2), u_net_c
        )

    h_prev = torch.stack(prev_states, dim=2)  # [B, H, NC, K, V]
    final_state = state

    # Parallel intra-chunk + inter-chunk outputs across all chunks
    u_net = u_chunk - torch.matmul(w_chunk, h_prev)
    q_decay = q_c * g_exp.unsqueeze(-1)
    qk = torch.matmul(q_c, k_c.transpose(-1, -2))
    o_inter = torch.matmul(q_decay, h_prev)
    o_intra = torch.matmul(qk * l_mat, u_net)

    out = (o_inter + o_intra).reshape(bsz, nheads, t_pad, vdim)[:, :, :seqlen, :]
    return out, (final_state if output_final_state else None)


def chunk_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    head_first: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Vectorized WY-parallel Gated Delta Rule matching ``fla.ops.gated_delta_rule``."""
    orig_dtype = q.dtype
    qh, kh, vh, gh, bh, _ = _gdr_prep_inputs(
        q, k, v, g, beta, scale, use_qk_l2norm_in_kernel, head_first
    )

    if cu_seqlens is None:
        out, fs = _chunk_gdr_single(qh, kh, vh, gh, bh, initial_state, output_final_state)
        return _from_head_first(out.to(orig_dtype), head_first), fs

    cu = cu_seqlens.tolist()
    outs = []
    states = []
    for i in range(len(cu) - 1):
        s, e = int(cu[i]), int(cu[i + 1])
        init_i = initial_state[i : i + 1] if initial_state is not None else None
        oi, fsi = _chunk_gdr_single(
            qh[:, :, s:e], kh[:, :, s:e], vh[:, :, s:e], gh[:, :, s:e], bh[:, :, s:e],
            init_i, output_final_state,
        )
        outs.append(oi)
        if output_final_state and fsi is not None:
            states.append(fsi)
    out = _from_head_first(torch.cat(outs, dim=2).to(orig_dtype), head_first)
    return out, (torch.cat(states, dim=0) if output_final_state else None)


def _recurrent_gdr_single(
    qh: torch.Tensor,
    kh: torch.Tensor,
    vh: torch.Tensor,
    gh: torch.Tensor,
    bh: torch.Tensor,
    initial_state: Optional[torch.Tensor],
    output_final_state: bool,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    bsz, nheads, seqlen, kdim = qh.shape
    vdim = vh.shape[-1]
    device = qh.device
    fp32 = torch.float32

    state = (
        initial_state.to(device=device, dtype=fp32)
        if initial_state is not None
        else torch.zeros((bsz, nheads, kdim, vdim), dtype=fp32, device=device)
    )
    if seqlen == 0:
        return qh.new_empty((bsz, nheads, 0, vdim)), (state if output_final_state else None)

    outs = []
    for t in range(seqlen):
        qt = qh[:, :, t]  # [B, H, K]
        kt = kh[:, :, t]  # [B, H, K]
        vt = vh[:, :, t]  # [B, H, V]
        gt = torch.exp(gh[:, :, t])[..., None, None]  # [B, H, 1, 1]
        bt = bh[:, :, t][..., None]  # [B, H, 1]

        state = state * gt
        v_pred = torch.matmul(kt.unsqueeze(-2), state).squeeze(-2)  # [B, H, V]
        u_t = bt * (vt - v_pred)
        state = state + torch.matmul(kt.unsqueeze(-1), u_t.unsqueeze(-2))
        ot = torch.matmul(qt.unsqueeze(-2), state).squeeze(-2)
        outs.append(ot)

    out = torch.stack(outs, dim=2)  # [B, H, T, V]
    return out, (state if output_final_state else None)


def fused_recurrent_gated_delta_rule(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: Optional[float] = None,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    cu_seqlens: Optional[torch.Tensor] = None,
    use_qk_l2norm_in_kernel: bool = False,
    head_first: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Recurrent Gated Delta Rule matching ``fla.ops.gated_delta_rule``."""
    orig_dtype = q.dtype
    if (
        cu_seqlens is None
        and q.dtype == torch.float32 and k.dtype == torch.float32 and v.dtype == torch.float32
        and g.dtype == torch.float32 and beta.dtype == torch.float32
        and not any(t.requires_grad for t in (q, k, v, g, beta))
        and (initial_state is None or not initial_state.requires_grad)
        and q.device.type == "xpu"
        and q.ndim == 4 and k.ndim == 4 and v.ndim == 4
        and (g.ndim == 3 or (g.ndim == 4 and g.shape[-1] == 1))
        and (beta.ndim == 3 or (beta.ndim == 4 and beta.shape[-1] == 1))
    ):
        try:
            from . import esimd_l0 as _esimd_prep
            prep5 = _esimd_prep.try_gdn_prep_bthd_f32(
                q, k, v, g, beta, scale, use_qk_l2norm_in_kernel, head_first,
            )
        except Exception:
            prep5 = None
        if prep5 is not None:
            try:
                init_prep = initial_state.to(device=q.device, dtype=torch.float32).contiguous() if initial_state is not None else None
                pair = _esimd_prep.try_gdn_recurrent_f32(
                    *prep5, initial_state=init_prep, output_final_state=output_final_state,
                )
            except Exception:
                pair = None
            if pair is not None:
                return _from_head_first(pair[0].to(orig_dtype), head_first), pair[1]
            out, fs = _recurrent_gdr_single(*prep5, initial_state, output_final_state)
            return _from_head_first(out.to(orig_dtype), head_first), fs

    qh, kh, vh, gh, bh, _ = _gdr_prep_inputs(
        q, k, v, g, beta, scale, use_qk_l2norm_in_kernel, head_first
    )

    if cu_seqlens is None:
        if (
            qh.device.type == "xpu"
            and 1 <= int(qh.shape[-1]) <= 64
            and 1 <= int(vh.shape[-1]) <= 64
            and not any(t.requires_grad for t in (q, k, v, g, beta, qh, kh, vh, gh, bh))
            and (initial_state is None or not initial_state.requires_grad)
        ):
            try:
                from . import esimd_l0 as _esimd_l0
                init_prep = initial_state.to(device=qh.device, dtype=torch.float32).contiguous() if initial_state is not None else None
                esim_pair = _esimd_l0.try_gdn_recurrent_f32(
                    qh.contiguous(), kh.contiguous(), vh.contiguous(), gh.contiguous(), bh.contiguous(),
                    initial_state=init_prep, output_final_state=output_final_state,
                )
            except Exception:
                esim_pair = None
            if esim_pair is not None:
                return _from_head_first(esim_pair[0].to(orig_dtype), head_first), esim_pair[1]
        out, fs = _recurrent_gdr_single(qh, kh, vh, gh, bh, initial_state, output_final_state)
        return _from_head_first(out.to(orig_dtype), head_first), fs

    cu = cu_seqlens.tolist()
    outs = []
    states = []
    for i in range(len(cu) - 1):
        s, e = int(cu[i]), int(cu[i + 1])
        init_i = initial_state[i : i + 1] if initial_state is not None else None
        oi, fsi = _recurrent_gdr_single(
            qh[:, :, s:e], kh[:, :, s:e], vh[:, :, s:e], gh[:, :, s:e], bh[:, :, s:e],
            init_i, output_final_state,
        )
        outs.append(oi)
        if output_final_state and fsi is not None:
            states.append(fsi)
    out = _from_head_first(torch.cat(outs, dim=2).to(orig_dtype), head_first)
    return out, (torch.cat(states, dim=0) if output_final_state else None)


# =============================================================================
# Module builders (matching cuda_a770 hook.py registration convention)
# =============================================================================

def _make_shim_module(name: str, version: Optional[str] = None) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod._cuda_a770_shim = True
    if version is not None:
        mod.__version__ = version
    return mod


def build_causal_conv1d_modules() -> Dict[str, types.ModuleType]:
    iface = _make_shim_module("causal_conv1d.causal_conv1d_interface")
    iface.causal_conv1d_fn = causal_conv1d_fn
    iface.causal_conv1d_update = causal_conv1d_update

    root = _make_shim_module("causal_conv1d", CAUSAL_CONV1D_VERSION)
    root.causal_conv1d_fn = causal_conv1d_fn
    root.causal_conv1d_update = causal_conv1d_update
    root.causal_conv1d_interface = iface

    return {
        "causal_conv1d": root,
        "causal_conv1d.causal_conv1d_interface": iface,
    }


def build_mamba_ssm_modules() -> Dict[str, types.ModuleType]:
    scan_iface = _make_shim_module("mamba_ssm.ops.selective_scan_interface")
    scan_iface.selective_scan_fn = selective_scan_fn
    scan_iface.mamba_inner_fn = mamba_inner_fn

    ssd = _make_shim_module("mamba_ssm.ops.triton.ssd_combined")
    ssd.mamba_chunk_scan_combined = mamba_chunk_scan_combined

    ln_gated = _make_shim_module("mamba_ssm.ops.triton.layernorm_gated")
    ln_gated.rms_norm_fn = rms_norm_fn
    ln_gated.layer_norm_fn = layer_norm_fn
    ln_gated.RMSNormGated = RMSNormGated
    ln_gated.RMSNorm = RMSNormGated

    triton_mod = _make_shim_module("mamba_ssm.ops.triton")
    triton_mod.ssd_combined = ssd
    triton_mod.layernorm_gated = ln_gated

    ops = _make_shim_module("mamba_ssm.ops")
    ops.selective_scan_interface = scan_iface
    ops.triton = triton_mod

    root = _make_shim_module("mamba_ssm", MAMBA_SSM_VERSION)
    root.selective_scan_fn = selective_scan_fn
    root.mamba_inner_fn = mamba_inner_fn
    root.mamba_chunk_scan_combined = mamba_chunk_scan_combined
    root.rms_norm_fn = rms_norm_fn
    root.layer_norm_fn = layer_norm_fn
    root.RMSNormGated = RMSNormGated
    root.ops = ops

    return {
        "mamba_ssm": root,
        "mamba_ssm.ops": ops,
        "mamba_ssm.ops.selective_scan_interface": scan_iface,
        "mamba_ssm.ops.triton": triton_mod,
        "mamba_ssm.ops.triton.ssd_combined": ssd,
        "mamba_ssm.ops.triton.layernorm_gated": ln_gated,
    }


def build_fla_modules() -> Dict[str, types.ModuleType]:
    lin_attn = _make_shim_module("fla.ops.linear_attn")
    lin_attn.chunk_linear_attn = chunk_linear_attn

    gla = _make_shim_module("fla.ops.gla")
    gla.chunk_gla = chunk_gla

    gdr = _make_shim_module("fla.ops.gated_delta_rule")
    gdr.chunk_gated_delta_rule = chunk_gated_delta_rule
    gdr.fused_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule

    ops = _make_shim_module("fla.ops")
    ops.linear_attn = lin_attn
    ops.gla = gla
    ops.gated_delta_rule = gdr

    root = _make_shim_module("fla", FLA_VERSION)
    root.chunk_linear_attn = chunk_linear_attn
    root.chunk_gla = chunk_gla
    root.chunk_gated_delta_rule = chunk_gated_delta_rule
    root.fused_recurrent_gated_delta_rule = fused_recurrent_gated_delta_rule
    root.ops = ops

    return {
        "fla": root,
        "fla.ops": ops,
        "fla.ops.linear_attn": lin_attn,
        "fla.ops.gla": gla,
        "fla.ops.gated_delta_rule": gdr,
    }
