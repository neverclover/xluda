"""High-performance ``xformers`` / ``xformers.ops`` shim backed by PyTorch XPU SDPA."""

from __future__ import annotations

import types
from typing import Any, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

__version__ = "0.0.29.post1"


class AttentionBias:
    """Base class matching ``xformers.ops.AttentionBias``."""

    def materialize(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        raise NotImplementedError


class LowerTriangularMask(AttentionBias):
    """Causal attention mask matching ``xformers.ops.LowerTriangularMask``."""

    def materialize(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        sq, sk = shape[-2], shape[-1]
        mask = torch.zeros((sq, sk), dtype=dtype, device=device)
        tri = torch.triu(torch.ones((sq, sk), dtype=torch.bool, device=device), diagonal=1)
        mask.masked_fill_(tri, float("-inf"))
        return mask


class LowerTriangularFromBottomRightMask(LowerTriangularMask):
    def materialize(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        sq, sk = shape[-2], shape[-1]
        row = torch.arange(sq, device=device).unsqueeze(1)
        col = torch.arange(sk, device=device).unsqueeze(0)
        mask = torch.zeros((sq, sk), dtype=dtype, device=device)
        mask.masked_fill_(col > (row + (sk - sq)), float("-inf"))
        return mask


class LocalAttentionFromBottomRightMask(AttentionBias):
    """Windowed attention mask aligned at bottom-right corner."""

    def __init__(self, window_left: int, window_right: Optional[int] = None):
        self.window_left = window_left
        self.window_right = window_right

    def materialize(
        self,
        shape: Tuple[int, ...],
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> torch.Tensor:
        sq, sk = shape[-2], shape[-1]
        row = torch.arange(sq, device=device).unsqueeze(1)
        col = torch.arange(sk, device=device).unsqueeze(0)
        diff = col - (row + (sk - sq))
        blocked = torch.zeros((sq, sk), dtype=torch.bool, device=device)
        if self.window_left is not None and self.window_left >= 0:
            blocked = blocked | (diff < -self.window_left)
        if self.window_right is not None and self.window_right >= 0:
            blocked = blocked | (diff > self.window_right)
        mask = torch.zeros((sq, sk), dtype=dtype, device=device)
        mask.masked_fill_(blocked, float("-inf"))
        return mask


class BlockDiagonalMask(AttentionBias):
    """Lightweight BlockDiagonalMask placeholder preserving sequence offsets."""

    def __init__(self, q_seqinfo: Sequence[int], k_seqinfo: Optional[Sequence[int]] = None):
        self.q_seqlen = list(q_seqinfo)
        self.k_seqlen = list(k_seqinfo) if k_seqinfo is not None else list(q_seqinfo)

    @classmethod
    def from_seqlens(
        cls,
        q_seqlen: Sequence[int],
        kv_seqlen: Optional[Sequence[int]] = None,
    ) -> "BlockDiagonalMask":
        return cls(q_seqlen, kv_seqlen)

    def make_causal(self) -> "BlockDiagonalCausalMask":
        return BlockDiagonalCausalMask(self.q_seqlen, self.k_seqlen)


class BlockDiagonalCausalMask(BlockDiagonalMask):
    pass


class BlockDiagonalCausalWithOffsetPaddedKeysMask(BlockDiagonalMask):
    """Packed queries against padded KV cache blocks with per-sequence offsets."""

    def __init__(
        self,
        q_seqlen: Sequence[int],
        kv_padding: int,
        kv_seqlen: Sequence[int],
    ):
        super().__init__(q_seqlen, [int(kv_padding)] * len(q_seqlen))
        self.kv_padding = int(kv_padding)
        self.kv_seqlen_actual = [int(x) for x in kv_seqlen]

    @classmethod
    def from_seqlens(
        cls,
        q_seqlen: Sequence[int],
        kv_padding: int,
        kv_seqlen: Sequence[int],
    ) -> "BlockDiagonalCausalWithOffsetPaddedKeysMask":
        return cls(q_seqlen, kv_padding, kv_seqlen)


def swiglu(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: Optional[torch.Tensor],
    w2: torch.Tensor,
    b2: Optional[torch.Tensor],
    w3: torch.Tensor,
    b3: Optional[torch.Tensor],
    *,
    op: Any = None,
    packed: bool = False,
) -> torch.Tensor:
    """Drop-in ``xformers.ops.swiglu`` functional op."""
    del op, packed
    x1 = F.linear(x, w1, b1)
    x2 = F.linear(x, w2, b2)
    return F.linear(F.silu(x1) * x2, w3, b3)


class SwiGLU(torch.nn.Module):
    """Drop-in ``xformers.ops.SwiGLU`` module."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: Optional[int] = None,
        bias: bool = True,
        *,
        _pack_weights: bool = True,
    ) -> None:
        super().__init__()
        out_features = out_features or in_features
        self._pack_weights = _pack_weights
        if _pack_weights:
            self.w12: Optional[torch.nn.Linear] = torch.nn.Linear(in_features, 2 * hidden_features, bias=bias)
            self.w1: Optional[torch.nn.Linear] = None
            self.w2: Optional[torch.nn.Linear] = None
        else:
            self.w12 = None
            self.w1 = torch.nn.Linear(in_features, hidden_features, bias=bias)
            self.w2 = torch.nn.Linear(in_features, hidden_features, bias=bias)
        self.w3 = torch.nn.Linear(hidden_features, out_features, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.w12 is not None:
            x1, x2 = self.w12(x).chunk(2, dim=-1)
            return self.w3(F.silu(x1) * x2)
        assert self.w1 is not None and self.w2 is not None
        return swiglu(
            x,
            self.w1.weight,
            self.w1.bias,
            self.w2.weight,
            self.w2.bias,
            self.w3.weight,
            self.w3.bias,
        )


def unbind(x: torch.Tensor, dim: int) -> Tuple[torch.Tensor, ...]:
    return torch.unbind(x, dim=dim)


def memory_efficient_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_bias: Optional[Any] = None,
    p: float = 0.0,
    scale: Optional[float] = None,
    *,
    op: Any = None,
    output_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Drop-in ``xformers.ops.memory_efficient_attention`` for ``[B, S, H, D]`` tensors."""
    del op
    if query.dim() == 3:
        # [B, S, D] -> [B, 1, S, D]
        qt = query.unsqueeze(1)
        kt = key.unsqueeze(1)
        vt = value.unsqueeze(1)
        squeeze_head = True
    else:
        # [B, S, H, D] -> [B, H, S, D]
        qt = query.transpose(1, 2)
        kt = key.transpose(1, 2)
        vt = value.transpose(1, 2)
        squeeze_head = False

    is_causal = False
    mask: Optional[torch.Tensor] = None
    if isinstance(attn_bias, LowerTriangularMask):
        if isinstance(attn_bias, LowerTriangularFromBottomRightMask) and qt.shape[2] != kt.shape[2]:
            mask = attn_bias.materialize((qt.shape[2], kt.shape[2]), dtype=qt.dtype, device=qt.device)
        else:
            is_causal = True
    elif isinstance(attn_bias, BlockDiagonalCausalWithOffsetPaddedKeysMask):
        # Packed queries against fixed-stride padded KV blocks with bottom-right causal alignment
        outs: List[torch.Tensor] = []
        q_off = 0
        k_off = 0
        kp = attn_bias.kv_padding
        for ql, kl_actual in zip(attn_bias.q_seqlen, attn_bias.kv_seqlen_actual):
            qi = qt[:, :, q_off : q_off + ql, :]
            ki = kt[:, :, k_off : k_off + kl_actual, :]
            vi = vt[:, :, k_off : k_off + kl_actual, :]
            kwargs = {"dropout_p": p}
            if scale is not None:
                kwargs["scale"] = scale
            if ql == kl_actual:
                kwargs["is_causal"] = True
            elif ql == 1:
                kwargs["is_causal"] = False
            else:
                row = torch.arange(ql, device=qt.device).unsqueeze(1)
                col = torch.arange(kl_actual, device=qt.device).unsqueeze(0)
                mask_i = col <= (row + (kl_actual - ql))
                kwargs["attn_mask"] = mask_i
                kwargs["is_causal"] = False
            outs.append(F.scaled_dot_product_attention(qi, ki, vi, **kwargs))
            q_off += ql
            k_off += kp
        out = torch.cat(outs, dim=2)
        if output_dtype is not None:
            out = out.to(output_dtype)
        return out.squeeze(1) if squeeze_head else out.transpose(1, 2).contiguous()
    elif isinstance(attn_bias, BlockDiagonalMask):
        # Packed batch B=1 layout
        is_block_causal = isinstance(attn_bias, BlockDiagonalCausalMask)
        outs: List[torch.Tensor] = []
        q_off = 0
        k_off = 0
        for ql, kl in zip(attn_bias.q_seqlen, attn_bias.k_seqlen):
            qi = qt[:, :, q_off : q_off + ql, :]
            ki = kt[:, :, k_off : k_off + kl, :]
            vi = vt[:, :, k_off : k_off + kl, :]
            kwargs: dict[str, Any] = {"dropout_p": p, "is_causal": is_block_causal}
            if scale is not None:
                kwargs["scale"] = scale
            outs.append(F.scaled_dot_product_attention(qi, ki, vi, **kwargs))
            q_off += ql
            k_off += kl
        out = torch.cat(outs, dim=2)
        if output_dtype is not None:
            out = out.to(output_dtype)
        return out.squeeze(1) if squeeze_head else out.transpose(1, 2).contiguous()
    elif isinstance(attn_bias, AttentionBias):
        mask = attn_bias.materialize((qt.shape[0], qt.shape[1], qt.shape[2], kt.shape[2]), dtype=qt.dtype, device=qt.device)
    elif isinstance(attn_bias, torch.Tensor):
        mask = attn_bias.to(device=qt.device, dtype=qt.dtype if attn_bias.is_floating_point() else attn_bias.dtype)

    kwargs = {"dropout_p": p, "is_causal": is_causal}
    if mask is not None:
        kwargs["attn_mask"] = mask
    if scale is not None:
        kwargs["scale"] = scale
    out = F.scaled_dot_product_attention(qt, kt, vt, **kwargs)
    if output_dtype is not None:
        out = out.to(output_dtype)
    if squeeze_head:
        return out.squeeze(1)
    return out.transpose(1, 2).contiguous()


def build_ops_module() -> types.ModuleType:
    ops = types.ModuleType("xformers.ops")
    ops.memory_efficient_attention = memory_efficient_attention
    ops.AttentionBias = AttentionBias
    ops.LowerTriangularMask = LowerTriangularMask
    ops.LowerTriangularFromBottomRightMask = LowerTriangularFromBottomRightMask
    ops.LocalAttentionFromBottomRightMask = LocalAttentionFromBottomRightMask
    ops.BlockDiagonalMask = BlockDiagonalMask
    ops.BlockDiagonalCausalMask = BlockDiagonalCausalMask
    ops.BlockDiagonalCausalWithOffsetPaddedKeysMask = BlockDiagonalCausalWithOffsetPaddedKeysMask
    ops.swiglu = swiglu
    ops.SwiGLU = SwiGLU
    ops.unbind = unbind
    ops.fmha = types.ModuleType("xformers.ops.fmha")
    ops.fmha.attn_bias = types.ModuleType("xformers.ops.fmha.attn_bias")
    ops.fmha.attn_bias.AttentionBias = AttentionBias
    ops.fmha.attn_bias.LowerTriangularMask = LowerTriangularMask
    ops.fmha.attn_bias.LowerTriangularFromBottomRightMask = LowerTriangularFromBottomRightMask
    ops.fmha.attn_bias.LocalAttentionFromBottomRightMask = LocalAttentionFromBottomRightMask
    ops.fmha.attn_bias.BlockDiagonalMask = BlockDiagonalMask
    ops.fmha.attn_bias.BlockDiagonalCausalMask = BlockDiagonalCausalMask
    ops.fmha.attn_bias.BlockDiagonalCausalWithOffsetPaddedKeysMask = BlockDiagonalCausalWithOffsetPaddedKeysMask
    ops.MemoryEfficientAttentionCutlassOp = None
    ops.MemoryEfficientAttentionFlashAttentionOp = None
    ops.MemoryEfficientAttentionOp = None
    ops.scaled_dot_product_attention = memory_efficient_attention
    return ops


def build_xformers_module() -> types.ModuleType:
    mod = types.ModuleType("xformers")
    mod.__version__ = __version__
    ops = build_ops_module()
    mod.ops = ops
    mod._has_cpp_library = False
    mod._is_triton_available = lambda: False
    return mod
