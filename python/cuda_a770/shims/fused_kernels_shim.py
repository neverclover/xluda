"""Liger-Kernel and NVIDIA Apex shims backed by Triton-XPU & vectorized PyTorch XPU.

Provides drop-in replacements for:
1. ``liger_kernel`` (``__version__ = "0.5.4"``):
   - ``LigerRMSNorm`` (real Triton-XPU forward kernel with automatic PyTorch XPU
     FP32 fallback + full differentiable autograd backward)
   - ``LigerLayerNorm``
   - ``LigerSwiGLUMLP``
   - ``LigerGEGLUMLP``
   - ``LigerCrossEntropyLoss``
   - ``liger_rotary_pos_emb``
   - ``LigerFusedLinearCrossEntropyLoss`` (chunked ``torch.autograd.Function``
     avoiding full ``[N, V]`` logits allocation for >50% peak VRAM savings)
2. ``apex`` (``__version__ = "0.1"``):
   - ``apex.normalization``: ``FusedRMSNorm``, ``FusedLayerNorm``,
     ``MixedFusedRMSNorm``, ``MixedFusedLayerNorm``
   - ``apex.optimizers``: ``FusedAdam``, ``FusedSGD``
   - ``apex.amp``: lightweight ``initialize`` and ``scale_loss`` pass-throughs
"""

from __future__ import annotations

import math
import types
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterable, Iterator, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton as triton  # type: ignore[import-not-found]
    import triton.language as tl  # type: ignore[import-not-found]
except Exception:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]

LIGER_VERSION = "0.5.4"
APEX_VERSION = "0.1"

_MAX_TRITON_RMSNORM_COLS = 8192
_TRITON_INIT_DONE = False
_TRITON_RMSNORM_DISABLED = False
_TRITON_RMSNORM_KERNEL = None
_TRITON_MOD = None
_LAST_RMSNORM_BACKEND = "uninitialized"
_TRITON_LAST_ERROR: Optional[str] = None


def get_last_rmsnorm_backend() -> str:
    """Return ``'triton_xpu'`` or ``'torch_xpu'`` from the most recent RMSNorm forward."""
    return _LAST_RMSNORM_BACKEND


def get_triton_last_error() -> Optional[str]:
    """Return the last Triton-XPU RMSNorm error message, if a fallback occurred."""
    return _TRITON_LAST_ERROR


def _make_module(name: str, attrs: Dict[str, Any], is_package: bool = False) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod._cuda_a770_shim = True
    mod.__file__ = __file__
    if is_package:
        mod.__path__ = []
    mod.__dict__.update(attrs)
    return mod


def _load_triton_rmsnorm_kernel():
    """Lazily compile/load the Triton-XPU RMSNorm forward kernel."""
    global _TRITON_INIT_DONE, _TRITON_RMSNORM_DISABLED, _TRITON_RMSNORM_KERNEL
    global _TRITON_MOD, _TRITON_LAST_ERROR

    if _TRITON_INIT_DONE:
        return _TRITON_MOD, _TRITON_RMSNORM_KERNEL

    _TRITON_INIT_DONE = True
    try:
        # Ensure Windows MSVC cl.EXE + intel-sycl-rt env is prepared when running standalone.
        try:
            from . import triton_shim as _triton_shim

            if _triton_shim._real_triton_spec() is not None:
                _triton_shim._configure_windows_triton_env(is_real_triton=True)
        except Exception:
            pass

        import triton as _triton_mod  # type: ignore[import-not-found]
        import triton.language as _tl_mod  # type: ignore[import-not-found]

        globals()["triton"] = _triton_mod
        globals()["tl"] = _tl_mod

        if getattr(triton, "_cuda_a770_shim", False):
            _TRITON_RMSNORM_DISABLED = True
            _TRITON_LAST_ERROR = "Only minimal triton shim is installed (pytorch-triton-xpu missing)."
            return None, None

        @triton.jit
        def _rms_norm_fwd_kernel(
            X_ptr,
            Y_ptr,
            W_ptr,
            RSTD_ptr,
            stride_x,
            stride_y,
            n_cols,
            eps,
            offset,
            BLOCK_SIZE: tl.constexpr,
        ):
            row_idx = tl.program_id(0).to(tl.int64)
            x_row_ptr = X_ptr + row_idx * stride_x
            y_row_ptr = Y_ptr + row_idx * stride_y
            cols = tl.arange(0, BLOCK_SIZE)
            mask = cols < n_cols

            x = tl.load(x_row_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            mean_sq = tl.sum(x * x, axis=0) / n_cols
            rstd = tl.rsqrt(mean_sq + eps)
            tl.store(RSTD_ptr + row_idx, rstd)

            w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            y = (x * rstd) * (w + offset)
            tl.store(y_row_ptr + cols, y.to(Y_ptr.dtype.element_ty), mask=mask)

        _TRITON_MOD = triton
        _TRITON_RMSNORM_KERNEL = _rms_norm_fwd_kernel
        return _TRITON_MOD, _TRITON_RMSNORM_KERNEL
    except Exception as exc:
        _TRITON_RMSNORM_DISABLED = True
        _TRITON_LAST_ERROR = f"{type(exc).__name__}: {exc}"
        return None, None


def _rmsnorm_fwd_torch(
    x_2d: torch.Tensor,
    w_1d: Optional[torch.Tensor],
    eps: float,
    offset: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_f = x_2d.float()
    rstd = torch.rsqrt(x_f.pow(2).mean(dim=-1) + eps)
    x_hat = x_f * rstd.unsqueeze(-1)
    if w_1d is not None:
        y_f = x_hat * (w_1d.float() + offset)
    else:
        y_f = x_hat
    return y_f.to(x_2d.dtype), rstd


def _rmsnorm_fwd_triton_or_torch(
    x_2d: torch.Tensor,
    w_1d: Optional[torch.Tensor],
    eps: float,
    offset: float,
    use_triton: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, str]:
    global _TRITON_RMSNORM_DISABLED, _TRITON_LAST_ERROR, _LAST_RMSNORM_BACKEND

    n_rows, n_cols = x_2d.shape
    can_triton = (
        use_triton
        and not _TRITON_RMSNORM_DISABLED
        and x_2d.is_xpu
        and w_1d is not None
        and w_1d.is_xpu
        and x_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and n_rows > 0
        and 0 < n_cols <= _MAX_TRITON_RMSNORM_COLS
    )
    if can_triton:
        triton_mod, kernel = _load_triton_rmsnorm_kernel()
        if triton_mod is not None and kernel is not None:
            try:
                y_2d = torch.empty_like(x_2d)
                rstd = torch.empty((n_rows,), dtype=torch.float32, device=x_2d.device)
                block_size = triton_mod.next_power_of_2(n_cols)
                num_warps = 2 if block_size <= 512 else (4 if block_size <= 2048 else 8)
                kernel[(n_rows,)](
                    x_2d,
                    y_2d,
                    w_1d,
                    rstd,
                    x_2d.stride(0),
                    y_2d.stride(0),
                    n_cols,
                    float(eps),
                    float(offset),
                    BLOCK_SIZE=block_size,
                    num_warps=num_warps,
                    num_stages=1,
                )
                _LAST_RMSNORM_BACKEND = "triton_xpu"
                return y_2d, rstd, "triton_xpu"
            except Exception as exc:
                _TRITON_RMSNORM_DISABLED = True
                _TRITON_LAST_ERROR = f"{type(exc).__name__}: {exc}"

    y_2d, rstd = _rmsnorm_fwd_torch(x_2d, w_1d, eps, offset)
    _LAST_RMSNORM_BACKEND = "torch_xpu"
    return y_2d, rstd, "torch_xpu"


class _LigerRMSNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: Optional[torch.Tensor],
        eps: float,
        offset: float,
        use_triton: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        x_2d = x.contiguous().view(-1, n_cols)
        w_1d = weight.contiguous().view(-1) if weight is not None else None

        y_2d, rstd, _ = _rmsnorm_fwd_triton_or_torch(
            x_2d, w_1d, eps=eps, offset=offset, use_triton=use_triton
        )
        ctx.save_for_backward(x_2d, w_1d if w_1d is not None else None, rstd)
        ctx.has_weight = w_1d is not None
        ctx.offset = float(offset)
        ctx.orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype if weight is not None else x.dtype
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_2d, w_1d, rstd = ctx.saved_tensors
        dy_2d = grad_output.contiguous().view(-1, x_2d.shape[-1]).float()
        x_f = x_2d.float()
        r = rstd.unsqueeze(-1)
        x_hat = x_f * r

        grad_x = None
        grad_w = None

        if ctx.has_weight and w_1d is not None:
            w_eff = w_1d.float() + ctx.offset
            m = dy_2d * w_eff
            if ctx.needs_input_grad[1]:
                grad_w = (dy_2d * x_hat).sum(dim=0).to(ctx.w_dtype)
        else:
            m = dy_2d

        if ctx.needs_input_grad[0]:
            proj = (m * x_hat).mean(dim=-1, keepdim=True)
            grad_x = (r * (m - x_hat * proj)).to(ctx.x_dtype).view(ctx.orig_shape)

        return grad_x, grad_w, None, None, None


# ---------------------------------------------------------------------------
# 1. liger_kernel implementation
# ---------------------------------------------------------------------------


class LigerRMSNorm(nn.Module):
    """Drop-in ``liger_kernel.transformers.LigerRMSNorm`` with Triton-XPU forward."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        offset: float = 0.0,
        casting_mode: str = "llama",
        init_fn: str = "ones",
        in_place: bool = True,
        row_mode: Optional[bool] = None,
        use_triton: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.offset = float(offset)
        self.casting_mode = casting_mode
        self.in_place = bool(in_place)
        self.row_mode = row_mode
        self.use_triton = bool(use_triton)
        self.last_backend: str = "uninitialized"

        if init_fn == "zeros":
            init_tensor = torch.zeros(self.hidden_size)
        elif init_fn == "ones":
            init_tensor = torch.ones(self.hidden_size)
        else:
            raise ValueError(f"Unsupported init_fn '{init_fn}' for LigerRMSNorm; expected 'ones' or 'zeros'.")
        self.weight = nn.Parameter(init_tensor)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        out = _LigerRMSNormFunction.apply(
            hidden_states, self.weight, self.eps, self.offset, self.use_triton
        )
        self.last_backend = _LAST_RMSNORM_BACKEND
        return out

    def extra_repr(self) -> str:
        return (
            f"{self.hidden_size}, eps={self.eps}, offset={self.offset}, "
            f"casting_mode={self.casting_mode!r}, in_place={self.in_place}"
        )


class LigerLayerNorm(nn.Module):
    """Drop-in ``liger_kernel.transformers.LigerLayerNorm`` (FP32-accumulated XPU)."""

    def __init__(
        self,
        hidden_size: Union[int, Sequence[int]],
        eps: float = 1e-6,
        bias: bool = True,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(hidden_size, int):
            self.hidden_size = hidden_size
            shape: Tuple[int, ...] = (hidden_size,)
        else:
            shape = tuple(int(d) for d in hidden_size)
            self.hidden_size = shape[-1]
        self.normalized_shape = shape
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)

        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(shape))
            if bias:
                self.bias = nn.Parameter(torch.zeros(shape))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        w_f = self.weight.float() if self.weight is not None else None
        b_f = self.bias.float() if self.bias is not None else None
        out = F.layer_norm(
            hidden_states.float(),
            self.normalized_shape,
            w_f,
            b_f,
            self.eps,
        )
        return out.to(hidden_states.dtype)

    def extra_repr(self) -> str:
        return (
            f"{self.normalized_shape}, eps={self.eps}, "
            f"elementwise_affine={self.elementwise_affine}, bias={self.bias is not None}"
        )


class _LigerGatedMLPBase(nn.Module):
    def __init__(
        self,
        config: Any = None,
        *,
        hidden_size: Optional[int] = None,
        intermediate_size: Optional[int] = None,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if config is not None and not isinstance(config, int):
            self.config = config
            self.hidden_size = int(config.hidden_size)
            self.intermediate_size = int(config.intermediate_size)
            bias = bool(getattr(config, "mlp_bias", getattr(config, "bias", bias)))
        else:
            if isinstance(config, int):
                hidden_size = config
            if hidden_size is None or intermediate_size is None:
                raise ValueError("Provide either a config object or (hidden_size, intermediate_size).")
            self.config = None
            self.hidden_size = int(hidden_size)
            self.intermediate_size = int(intermediate_size)

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)


class LigerSwiGLUMLP(_LigerGatedMLPBase):
    """Drop-in ``liger_kernel.transformers.LigerSwiGLUMLP`` (``silu(gate) * up``)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LigerGEGLUMLP(_LigerGatedMLPBase):
    """Drop-in ``liger_kernel.transformers.LigerGEGLUMLP`` (``gelu_tanh(gate) * up``)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x), approximate="tanh") * self.up_proj(x))


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def liger_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Drop-in ``liger_kernel.transformers.liger_rotary_pos_emb`` (FP32-accumulated XPU)."""
    if position_ids is not None:
        if cos.dim() == 2:
            cos = cos[position_ids]
            sin = sin[position_ids]
        elif cos.dim() == 3 and cos.shape[0] == 1:
            cos = cos.squeeze(0)[position_ids]
            sin = sin.squeeze(0)[position_ids]
    cos_u = cos.unsqueeze(unsqueeze_dim).float()
    sin_u = sin.unsqueeze(unsqueeze_dim).float()

    q_f = q.float()
    k_f = k.float()
    q_embed = (q_f * cos_u + _rotate_half(q_f) * sin_u).to(q.dtype)
    k_embed = (k_f * cos_u + _rotate_half(k_f) * sin_u).to(k.dtype)
    return q_embed, k_embed


class LigerCrossEntropyLoss(nn.Module):
    """Drop-in ``liger_kernel.transformers.LigerCrossEntropyLoss``.

    Supports ``ignore_index``, ``label_smoothing``, ``reduction``, ``softcap``,
    ``z_loss_weight`` / ``lse_square_scale``, ``weight``, and ``return_z_loss``.
    """

    def __init__(
        self,
        weight: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        lse_square_scale: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        softcap: Optional[float] = None,
        return_z_loss: bool = False,
        z_loss_weight: Optional[float] = None,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction '{reduction}'; expected 'mean', 'sum', or 'none'.")
        self.ignore_index = int(ignore_index)
        effective_z = float(z_loss_weight) if z_loss_weight is not None else float(lse_square_scale)
        self.lse_square_scale = effective_z
        self.z_loss_weight = effective_z
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction
        self.softcap = float(softcap) if softcap is not None else None
        self.return_z_loss = bool(return_z_loss)
        if weight is not None:
            self.register_buffer("weight", weight)
        else:
            self.weight = None

    def forward(
        self,
        _input: torch.Tensor,
        target: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        orig_target_shape = target.shape
        logits_f = _input.float()
        if logits_f.dim() > 2:
            logits_f = logits_f.reshape(-1, logits_f.shape[-1])
        tgt_flat = target.reshape(-1).long()

        if self.softcap is not None and self.softcap > 0.0:
            logits_f = self.softcap * torch.tanh(logits_f / self.softcap)

        w_arg = weight if weight is not None else self.weight
        w_f = w_arg.to(device=logits_f.device, dtype=torch.float32) if w_arg is not None else None

        valid_mask = tgt_flat != self.ignore_index
        valid_count = valid_mask.sum().to(torch.float32)

        ce_per_tok = F.cross_entropy(
            logits_f,
            tgt_flat,
            weight=w_f,
            ignore_index=self.ignore_index,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )

        if self.lse_square_scale != 0.0:
            lse = torch.logsumexp(logits_f, dim=-1)
            z_per_tok = torch.where(
                valid_mask,
                self.lse_square_scale * lse.square(),
                torch.zeros_like(lse),
            )
        else:
            z_per_tok = torch.zeros_like(ce_per_tok)

        if self.reduction == "none":
            loss = (ce_per_tok + z_per_tok).view(orig_target_shape)
            z_loss = z_per_tok.view(orig_target_shape).detach()
        elif self.reduction == "sum":
            loss = (ce_per_tok + z_per_tok).sum()
            z_loss = z_per_tok.sum().detach()
        else:
            if w_f is not None:
                safe_tgt = torch.where(valid_mask, tgt_flat, torch.zeros_like(tgt_flat))
                if self.label_smoothing > 0.0:
                    w_bar = w_f.sum() / logits_f.shape[-1]
                    tok_w = (1.0 - self.label_smoothing) * w_f[safe_tgt] + self.label_smoothing * w_bar
                else:
                    tok_w = w_f[safe_tgt]
                denom = torch.where(valid_mask, tok_w, torch.zeros_like(tok_w)).sum()
            else:
                denom = valid_count
            ce_loss = ce_per_tok.sum() / denom.clamp_min(1.0)
            z_loss_val = z_per_tok.sum() / valid_count.clamp_min(1.0)
            loss = ce_loss + z_loss_val
            z_loss = z_loss_val.detach()

        if self.return_z_loss:
            return loss, z_loss
        return loss


def _compute_ce_normalization(
    tgt_flat: torch.Tensor,
    vocab_size: int,
    ce_weight: Optional[torch.Tensor],
    ignore_index: int,
    label_smoothing: float,
    device: torch.device,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    valid_all = tgt_flat != ignore_index
    valid_count = valid_all.sum().to(torch.float32)
    if ce_weight is not None:
        w_f = ce_weight.to(device=device, dtype=torch.float32)
        w_bar = w_f.sum() / float(vocab_size)
        safe_all = torch.where(valid_all, tgt_flat, torch.zeros_like(tgt_flat))
        if label_smoothing > 0.0:
            per_tok_w = (1.0 - label_smoothing) * w_f[safe_all] + label_smoothing * w_bar
        else:
            per_tok_w = w_f[safe_all]
        total_denom = torch.where(valid_all, per_tok_w, torch.zeros_like(per_tok_w)).sum()
    else:
        w_f = None
        w_bar = None
        total_denom = valid_count
    return w_f, w_bar, total_denom, valid_count


def _fused_linear_ce_chunked(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    tgt_flat: torch.Tensor,
    bias: Optional[torch.Tensor],
    ce_weight: Optional[torch.Tensor],
    ignore_index: int,
    lse_square_scale: float,
    label_smoothing: float,
    reduction: str,
    softcap: Optional[float],
    chunk_size: int,
    compute_grads: bool,
    need_dx: bool,
    need_dW: bool,
    need_db: bool,
    grad_out_per_tok: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Chunked fused linear + cross-entropy engine.

    Never materializes the full ``[N, V]`` logits tensor; processes chunks of
    ``chunk_size`` rows and performs softmax/dlogits updates in-place inside a
    single FP32 chunk buffer.
    """
    n_tokens, _ = x_2d.shape
    vocab_size = weight.shape[0]
    device = x_2d.device
    has_softcap = softcap is not None and softcap > 0.0

    w_f, w_bar, total_denom, valid_count = _compute_ce_normalization(
        tgt_flat=tgt_flat,
        vocab_size=vocab_size,
        ce_weight=ce_weight,
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
        device=device,
    )

    if reduction == "mean":
        ce_inv_denom = 1.0 / total_denom.clamp_min(1.0)
        z_inv_denom = 1.0 / valid_count.clamp_min(1.0)
    else:
        ce_inv_denom = None
        z_inv_denom = None

    grad_input = torch.empty_like(x_2d) if (compute_grads and need_dx) else None
    grad_weight = torch.zeros_like(weight) if (compute_grads and need_dW) else None
    grad_bias_f = (
        torch.zeros((vocab_size,), dtype=torch.float32, device=device)
        if (compute_grads and need_db and bias is not None)
        else None
    )

    if reduction == "none":
        loss_out = torch.empty((n_tokens,), dtype=torch.float32, device=device)
        z_loss_out = torch.empty((n_tokens,), dtype=torch.float32, device=device)
    else:
        total_ce = torch.zeros((), dtype=torch.float32, device=device)
        total_z = torch.zeros((), dtype=torch.float32, device=device)

    eps_smooth = float(label_smoothing)
    one_minus_eps = 1.0 - eps_smooth
    z_scale = float(lse_square_scale)
    inv_v = 1.0 / float(vocab_size)

    for start in range(0, n_tokens, chunk_size):
        end = min(start + chunk_size, n_tokens)
        x_c = x_2d[start:end]
        tgt_c = tgt_flat[start:end]

        logits_c = F.linear(x_c, weight, bias)
        if logits_c.dtype != torch.float32:
            logits_f = logits_c.float()
            del logits_c
        else:
            logits_f = logits_c

        tanh_c: Optional[torch.Tensor] = None
        if has_softcap:
            assert softcap is not None
            logits_f.div_(softcap)
            logits_f.tanh_()
            if compute_grads:
                # Save tanh output in compact dtype for softcap chain rule.
                # Always clone when dtypes match so subsequent in-place ops on logits_f never corrupt tanh_c.
                tanh_c = logits_f.clone() if logits_f.dtype == x_2d.dtype else logits_f.to(x_2d.dtype)
            logits_f.mul_(softcap)

        valid_mask = tgt_c != ignore_index
        valid_f = valid_mask.to(torch.float32)
        safe_tgt = torch.where(valid_mask, tgt_c, torch.zeros_like(tgt_c))

        lse = torch.logsumexp(logits_f, dim=-1)
        target_logits = logits_f.gather(1, safe_tgt.unsqueeze(1)).squeeze(1)

        if w_f is not None:
            w_tgt = w_f[safe_tgt]
            nll_c = w_tgt * (lse - target_logits)
            if eps_smooth > 0.0:
                weighted_sum = torch.mv(logits_f, w_f)
                assert w_bar is not None
                smooth_c = w_bar * lse - weighted_sum * inv_v
                ce_c = one_minus_eps * nll_c + eps_smooth * smooth_c
            else:
                ce_c = nll_c
        else:
            w_tgt = None
            nll_c = lse - target_logits
            if eps_smooth > 0.0:
                mean_logits = logits_f.mean(dim=-1)
                ce_c = one_minus_eps * nll_c + eps_smooth * (lse - mean_logits)
            else:
                ce_c = nll_c

        ce_c = ce_c * valid_f
        if z_scale != 0.0:
            z_c = (z_scale * lse.square()) * valid_f
        else:
            z_c = torch.zeros_like(ce_c)

        if reduction == "none":
            loss_out[start:end] = ce_c + z_c
            z_loss_out[start:end] = z_c
        else:
            total_ce.add_(ce_c.sum())
            if z_scale != 0.0:
                total_z.add_(z_c.sum())

        if not compute_grads:
            del logits_f, tanh_c
            continue

        # In-place softmax inside logits_f: zero extra [C, V] allocation.
        logits_f.sub_(lse.unsqueeze(1))
        logits_f.exp_()

        if reduction == "none" and grad_out_per_tok is not None:
            ce_scale = valid_f * grad_out_per_tok[start:end].float()
            z_tok_scale = ce_scale
        elif reduction == "mean":
            assert ce_inv_denom is not None and z_inv_denom is not None
            ce_scale = valid_f * ce_inv_denom
            z_tok_scale = valid_f * z_inv_denom
        else:
            ce_scale = valid_f
            z_tok_scale = valid_f

        if w_f is not None:
            assert w_tgt is not None and w_bar is not None
            ce_p_coeff = one_minus_eps * w_tgt + eps_smooth * w_bar
        else:
            ce_p_coeff = torch.ones_like(ce_scale)

        p_coeff = ce_p_coeff * ce_scale
        if z_scale != 0.0:
            p_coeff = p_coeff + (2.0 * z_scale * lse) * z_tok_scale

        logits_f.mul_(p_coeff.unsqueeze(1))

        if eps_smooth > 0.0:
            smooth_scale = eps_smooth * inv_v
            if w_f is not None:
                logits_f.sub_(ce_scale.unsqueeze(1) * (smooth_scale * w_f).unsqueeze(0))
            else:
                logits_f.sub_((ce_scale * smooth_scale).unsqueeze(1))

        if w_f is not None:
            assert w_tgt is not None
            tgt_sub = one_minus_eps * w_tgt * ce_scale
        else:
            tgt_sub = one_minus_eps * ce_scale
        logits_f.scatter_add_(1, safe_tgt.unsqueeze(1), -tgt_sub.unsqueeze(1))

        if has_softcap and tanh_c is not None:
            # Apply d/dz [softcap * tanh(z / softcap)] = 1 - tanh^2(z / softcap).
            # Sub-chunk to keep temporary FP32 footprint small on large chunks.
            sub_step = 256
            for s0 in range(0, end - start, sub_step):
                s1 = min(s0 + sub_step, end - start)
                t_sub = tanh_c[s0:s1].float()
                t_sub.square_()
                t_sub.neg_().add_(1.0)
                logits_f[s0:s1].mul_(t_sub)
                del t_sub
            del tanh_c

        if grad_bias_f is not None:
            grad_bias_f.add_(logits_f.sum(dim=0))

        if logits_f.dtype != x_2d.dtype:
            dlogits_c = logits_f.to(x_2d.dtype)
            del logits_f
        else:
            dlogits_c = logits_f

        if grad_input is not None:
            torch.matmul(dlogits_c, weight, out=grad_input[start:end])

        if grad_weight is not None:
            grad_weight.addmm_(dlogits_c.t(), x_c)

        del dlogits_c

    if reduction == "none":
        loss = loss_out
        z_loss = z_loss_out
    elif reduction == "mean":
        assert ce_inv_denom is not None and z_inv_denom is not None
        loss = total_ce * ce_inv_denom + total_z * z_inv_denom
        z_loss = total_z * z_inv_denom
    else:
        loss = total_ce + total_z
        z_loss = total_z

    grad_bias = grad_bias_f.to(bias.dtype) if (grad_bias_f is not None and bias is not None) else None
    return loss, z_loss, grad_input, grad_weight, grad_bias


class LigerFusedLinearCrossEntropyFunction(torch.autograd.Function):
    """Chunked autograd ``Function`` for fused linear + cross-entropy loss."""

    @staticmethod
    def forward(
        ctx,
        _input: torch.Tensor,
        weight: torch.Tensor,
        target: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        ce_weight: Optional[torch.Tensor] = None,
        ignore_index: int = -100,
        lse_square_scale: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        softcap: Optional[float] = None,
        return_z_loss: bool = False,
        chunk_size: int = 1024,
    ):
        orig_input_shape = _input.shape
        orig_target_shape = target.shape
        x_2d = _input.reshape(-1, orig_input_shape[-1])
        tgt_flat = target.reshape(-1).long()

        need_dx = ctx.needs_input_grad[0]
        need_dW = ctx.needs_input_grad[1]
        need_db = bias is not None and ctx.needs_input_grad[3]
        # Inside torch.autograd.Function.forward, grad mode is disabled by PyTorch.
        any_grad = bool(need_dx or need_dW or need_db)

        ctx.reduction = reduction
        ctx.orig_input_shape = orig_input_shape
        ctx.ignore_index = int(ignore_index)
        ctx.lse_square_scale = float(lse_square_scale)
        ctx.label_smoothing = float(label_smoothing)
        ctx.softcap = float(softcap) if softcap is not None else None
        ctx.chunk_size = max(1, int(chunk_size))
        ctx.return_z_loss = bool(return_z_loss)
        ctx.has_bias = bias is not None
        ctx.has_ce_weight = ce_weight is not None

        if reduction == "none":
            with torch.no_grad():
                loss_flat, z_flat, _, _, _ = _fused_linear_ce_chunked(
                    x_2d=x_2d,
                    weight=weight,
                    tgt_flat=tgt_flat,
                    bias=bias,
                    ce_weight=ce_weight,
                    ignore_index=ctx.ignore_index,
                    lse_square_scale=ctx.lse_square_scale,
                    label_smoothing=ctx.label_smoothing,
                    reduction="none",
                    softcap=ctx.softcap,
                    chunk_size=ctx.chunk_size,
                    compute_grads=False,
                    need_dx=False,
                    need_dW=False,
                    need_db=False,
                )
            save_list = [x_2d, weight, tgt_flat]
            if bias is not None:
                save_list.append(bias)
            if ce_weight is not None:
                save_list.append(ce_weight)
            ctx.save_for_backward(*save_list)
            loss_out = loss_flat.view(orig_target_shape)
            z_out = z_flat.view(orig_target_shape).detach()
        else:
            with torch.no_grad():
                loss_out, z_val, grad_input, grad_weight, grad_bias = _fused_linear_ce_chunked(
                    x_2d=x_2d,
                    weight=weight,
                    tgt_flat=tgt_flat,
                    bias=bias,
                    ce_weight=ce_weight,
                    ignore_index=ctx.ignore_index,
                    lse_square_scale=ctx.lse_square_scale,
                    label_smoothing=ctx.label_smoothing,
                    reduction=reduction,
                    softcap=ctx.softcap,
                    chunk_size=ctx.chunk_size,
                    compute_grads=any_grad,
                    need_dx=need_dx,
                    need_dW=need_dW,
                    need_db=need_db,
                )
            z_out = z_val.detach()
            gi_save = grad_input if grad_input is not None else x_2d.new_empty(0)
            gw_save = grad_weight if grad_weight is not None else weight.new_empty(0)
            if grad_bias is not None:
                gb_save = grad_bias
            elif bias is not None:
                gb_save = bias.new_empty(0)
            else:
                gb_save = x_2d.new_empty(0)
            ctx.save_for_backward(gi_save, gw_save, gb_save)
            ctx.has_gi = grad_input is not None
            ctx.has_gw = grad_weight is not None
            ctx.has_gb = grad_bias is not None

        if return_z_loss:
            ctx.mark_non_differentiable(z_out)
            return loss_out, z_out
        return loss_out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor, grad_z_loss: Optional[torch.Tensor] = None):
        del grad_z_loss
        if ctx.reduction == "none":
            saved = ctx.saved_tensors
            x_2d, weight, tgt_flat = saved[0], saved[1], saved[2]
            idx = 3
            bias = saved[idx] if ctx.has_bias else None
            if ctx.has_bias:
                idx += 1
            ce_weight = saved[idx] if ctx.has_ce_weight else None

            need_dx = ctx.needs_input_grad[0]
            need_dW = ctx.needs_input_grad[1]
            need_db = bias is not None and ctx.needs_input_grad[3]
            with torch.no_grad():
                _, _, grad_input, grad_weight, grad_bias = _fused_linear_ce_chunked(
                    x_2d=x_2d,
                    weight=weight,
                    tgt_flat=tgt_flat,
                    bias=bias,
                    ce_weight=ce_weight,
                    ignore_index=ctx.ignore_index,
                    lse_square_scale=ctx.lse_square_scale,
                    label_smoothing=ctx.label_smoothing,
                    reduction="none",
                    softcap=ctx.softcap,
                    chunk_size=ctx.chunk_size,
                    compute_grads=(need_dx or need_dW or need_db),
                    need_dx=need_dx,
                    need_dW=need_dW,
                    need_db=need_db,
                    grad_out_per_tok=grad_output.reshape(-1),
                )
            grad_x = grad_input.view(ctx.orig_input_shape) if grad_input is not None else None
            return (
                grad_x,
                grad_weight,
                None,
                grad_bias,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
                None,
            )

        gi_save, gw_save, gb_save = ctx.saved_tensors
        g_f = grad_output.to(dtype=torch.float32)
        grad_x = (
            (gi_save * g_f.to(gi_save.dtype)).view(ctx.orig_input_shape) if ctx.has_gi else None
        )
        grad_w = (gw_save * g_f.to(gw_save.dtype)) if ctx.has_gw else None
        grad_b = (gb_save * g_f.to(gb_save.dtype)) if ctx.has_gb else None

        return (
            grad_x,
            grad_w,
            None,
            grad_b,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class LigerFusedLinearCrossEntropyLoss(nn.Module):
    """Drop-in ``liger_kernel.transformers.LigerFusedLinearCrossEntropyLoss``.

    Chunks along ``N = B * S`` (default ``chunk_size=1024``) and computes exact
    loss + ``dx`` + ``dW`` + ``db`` inside ``forward`` without allocating the
    full ``[N, V]`` logits tensor.
    """

    def __init__(
        self,
        ignore_index: int = -100,
        lse_square_scale: float = 0.0,
        label_smoothing: float = 0.0,
        reduction: str = "mean",
        softcap: Optional[float] = None,
        return_z_loss: bool = False,
        chunk_size: int = 1024,
        z_loss_weight: Optional[float] = None,
    ) -> None:
        super().__init__()
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction '{reduction}'; expected 'mean', 'sum', or 'none'.")
        self.ignore_index = int(ignore_index)
        effective_z = float(z_loss_weight) if z_loss_weight is not None else float(lse_square_scale)
        self.lse_square_scale = effective_z
        self.z_loss_weight = effective_z
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction
        self.softcap = float(softcap) if softcap is not None else None
        self.return_z_loss = bool(return_z_loss)
        self.chunk_size = max(1, int(chunk_size))

    def forward(
        self,
        lin_weight: torch.Tensor,
        _input: torch.Tensor,
        target: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        ce_weight: Optional[torch.Tensor] = None,
        ignore_index: Optional[int] = None,
        lse_square_scale: Optional[float] = None,
        label_smoothing: Optional[float] = None,
        reduction: Optional[str] = None,
        softcap: Optional[float] = None,
        return_z_loss: Optional[bool] = None,
    ):
        eff_ignore = self.ignore_index if ignore_index is None else int(ignore_index)
        eff_lse = self.lse_square_scale if lse_square_scale is None else float(lse_square_scale)
        eff_smooth = self.label_smoothing if label_smoothing is None else float(label_smoothing)
        eff_reduction = self.reduction if reduction is None else reduction
        eff_softcap = self.softcap if softcap is None else float(softcap)
        eff_return_z = self.return_z_loss if return_z_loss is None else bool(return_z_loss)
        if eff_reduction not in ("mean", "sum", "none"):
            raise ValueError(f"Unsupported reduction '{eff_reduction}'.")

        return LigerFusedLinearCrossEntropyFunction.apply(
            _input,
            lin_weight,
            target,
            bias,
            ce_weight,
            eff_ignore,
            eff_lse,
            eff_smooth,
            eff_reduction,
            eff_softcap,
            eff_return_z,
            self.chunk_size,
        )


def build_liger_kernel_modules() -> Dict[str, types.ModuleType]:
    """Build and return the complete ``liger_kernel`` shim module dictionary."""
    rms_norm_mod = _make_module(
        "liger_kernel.transformers.rms_norm",
        {
            "LigerRMSNorm": LigerRMSNorm,
            "LigerRMSNormFunction": _LigerRMSNormFunction,
            "__all__": ["LigerRMSNorm", "LigerRMSNormFunction"],
        },
    )
    layer_norm_mod = _make_module(
        "liger_kernel.transformers.layer_norm",
        {
            "LigerLayerNorm": LigerLayerNorm,
            "__all__": ["LigerLayerNorm"],
        },
    )
    swiglu_mod = _make_module(
        "liger_kernel.transformers.swiglu",
        {
            "LigerSwiGLUMLP": LigerSwiGLUMLP,
            "__all__": ["LigerSwiGLUMLP"],
        },
    )
    geglu_mod = _make_module(
        "liger_kernel.transformers.geglu",
        {
            "LigerGEGLUMLP": LigerGEGLUMLP,
            "__all__": ["LigerGEGLUMLP"],
        },
    )
    rope_mod = _make_module(
        "liger_kernel.transformers.rope",
        {
            "liger_rotary_pos_emb": liger_rotary_pos_emb,
            "__all__": ["liger_rotary_pos_emb"],
        },
    )
    ce_mod = _make_module(
        "liger_kernel.transformers.cross_entropy",
        {
            "LigerCrossEntropyLoss": LigerCrossEntropyLoss,
            "__all__": ["LigerCrossEntropyLoss"],
        },
    )
    flce_mod = _make_module(
        "liger_kernel.transformers.fused_linear_cross_entropy",
        {
            "LigerFusedLinearCrossEntropyLoss": LigerFusedLinearCrossEntropyLoss,
            "LigerFusedLinearCrossEntropyFunction": LigerFusedLinearCrossEntropyFunction,
            "__all__": [
                "LigerFusedLinearCrossEntropyLoss",
                "LigerFusedLinearCrossEntropyFunction",
            ],
        },
    )
    ops_mod = _make_module(
        "liger_kernel.ops",
        {
            "LigerRMSNormFunction": _LigerRMSNormFunction,
            "LigerFusedLinearCrossEntropyFunction": LigerFusedLinearCrossEntropyFunction,
            "__all__": [
                "LigerRMSNormFunction",
                "LigerFusedLinearCrossEntropyFunction",
            ],
        },
        is_package=True,
    )
    tf_mod = _make_module(
        "liger_kernel.transformers",
        {
            "LigerRMSNorm": LigerRMSNorm,
            "LigerLayerNorm": LigerLayerNorm,
            "LigerSwiGLUMLP": LigerSwiGLUMLP,
            "LigerGEGLUMLP": LigerGEGLUMLP,
            "liger_rotary_pos_emb": liger_rotary_pos_emb,
            "LigerCrossEntropyLoss": LigerCrossEntropyLoss,
            "LigerFusedLinearCrossEntropyLoss": LigerFusedLinearCrossEntropyLoss,
            "rms_norm": rms_norm_mod,
            "layer_norm": layer_norm_mod,
            "swiglu": swiglu_mod,
            "geglu": geglu_mod,
            "rope": rope_mod,
            "cross_entropy": ce_mod,
            "fused_linear_cross_entropy": flce_mod,
            "__all__": [
                "LigerRMSNorm",
                "LigerLayerNorm",
                "LigerSwiGLUMLP",
                "LigerGEGLUMLP",
                "liger_rotary_pos_emb",
                "LigerCrossEntropyLoss",
                "LigerFusedLinearCrossEntropyLoss",
            ],
        },
        is_package=True,
    )
    root_mod = _make_module(
        "liger_kernel",
        {
            "__version__": LIGER_VERSION,
            "ops": ops_mod,
            "transformers": tf_mod,
            "get_last_rmsnorm_backend": get_last_rmsnorm_backend,
            "get_triton_last_error": get_triton_last_error,
            "__all__": ["__version__", "ops", "transformers"],
        },
        is_package=True,
    )

    return {
        "liger_kernel": root_mod,
        "liger_kernel.ops": ops_mod,
        "liger_kernel.transformers": tf_mod,
        "liger_kernel.transformers.rms_norm": rms_norm_mod,
        "liger_kernel.transformers.layer_norm": layer_norm_mod,
        "liger_kernel.transformers.swiglu": swiglu_mod,
        "liger_kernel.transformers.geglu": geglu_mod,
        "liger_kernel.transformers.rope": rope_mod,
        "liger_kernel.transformers.cross_entropy": ce_mod,
        "liger_kernel.transformers.fused_linear_cross_entropy": flce_mod,
    }


# ---------------------------------------------------------------------------
# 2. apex implementation
# ---------------------------------------------------------------------------


def _normalize_shape(normalized_shape: Union[int, Sequence[int], torch.Size]) -> Tuple[int, ...]:
    if isinstance(normalized_shape, int):
        return (normalized_shape,)
    return tuple(int(d) for d in normalized_shape)


class FusedRMSNorm(nn.Module):
    """Drop-in ``apex.normalization.FusedRMSNorm`` backed by Triton-XPU / FP32 XPU."""

    def __init__(
        self,
        normalized_shape: Union[int, Sequence[int], torch.Size],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.normalized_shape = _normalize_shape(normalized_shape)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
        else:
            self.register_parameter("weight", None)

    def reset_parameters(self) -> None:
        if self.weight is not None:
            nn.init.ones_(self.weight)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if len(self.normalized_shape) == 1 and input.shape[-1] == self.normalized_shape[0]:
            return _LigerRMSNormFunction.apply(input, self.weight, self.eps, 0.0, True)

        dims = tuple(range(-len(self.normalized_shape), 0))
        x_f = input.float()
        rstd = torch.rsqrt(x_f.pow(2).mean(dim=dims, keepdim=True) + self.eps)
        out = x_f * rstd
        if self.weight is not None:
            out = out * self.weight.float()
        return out.to(input.dtype)

    def extra_repr(self) -> str:
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class MixedFusedRMSNorm(FusedRMSNorm):
    """Drop-in ``apex.normalization.MixedFusedRMSNorm``."""


class FusedLayerNorm(nn.Module):
    """Drop-in ``apex.normalization.FusedLayerNorm`` (FP32-accumulated XPU)."""

    def __init__(
        self,
        normalized_shape: Union[int, Sequence[int], torch.Size],
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        self.normalized_shape = _normalize_shape(normalized_shape)
        self.eps = float(eps)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(torch.ones(self.normalized_shape))
            self.bias = nn.Parameter(torch.zeros(self.normalized_shape))
        else:
            self.register_parameter("weight", None)
            self.register_parameter("bias", None)

    def reset_parameters(self) -> None:
        if self.weight is not None:
            nn.init.ones_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        w_f = self.weight.float() if self.weight is not None else None
        b_f = self.bias.float() if self.bias is not None else None
        return F.layer_norm(input.float(), self.normalized_shape, w_f, b_f, self.eps).to(input.dtype)

    def extra_repr(self) -> str:
        return f"{self.normalized_shape}, eps={self.eps}, elementwise_affine={self.elementwise_affine}"


class MixedFusedLayerNorm(FusedLayerNorm):
    """Drop-in ``apex.normalization.MixedFusedLayerNorm``."""


class FusedAdam(torch.optim.Optimizer):
    """GPU-resident XPU drop-in for ``apex.optimizers.FusedAdam``."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        bias_correction: bool = True,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        adam_w_mode: bool = True,
        weight_decay: float = 0.0,
        amsgrad: bool = False,
        set_grad_none: bool = True,
        capturable: bool = False,
        master_weights: bool = False,
        loss_scale: float = 1.0,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if eps < 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        defaults = dict(
            lr=lr,
            bias_correction=bias_correction,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            amsgrad=amsgrad,
        )
        super().__init__(params, defaults)
        self.adam_w_mode = bool(adam_w_mode)
        self.set_grad_none = bool(set_grad_none)
        self.capturable = bool(capturable)
        self.master_weights = bool(master_weights)
        self.loss_scale = float(loss_scale)

    def zero_grad(self, set_to_none: Optional[bool] = None) -> None:
        if set_to_none is None:
            set_to_none = self.set_grad_none
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(
        self,
        closure: Optional[Callable[[], Any]] = None,
        grads: Optional[Sequence[torch.Tensor]] = None,
        output_params: Optional[Sequence[torch.Tensor]] = None,
        scale: Optional[float] = None,
        grad_norms: Optional[Sequence[float]] = None,
        grad_scaler: Any = None,
    ):
        del grads, output_params, grad_norms, grad_scaler
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        inv_scale = 1.0 / (scale if scale is not None else self.loss_scale)

        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            bias_correction = group["bias_correction"]
            amsgrad = group["amsgrad"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("FusedAdam does not support sparse gradients.")
                g = grad if inv_scale == 1.0 else grad.mul(inv_scale)

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if amsgrad:
                        state["max_exp_avg_sq"] = torch.zeros_like(
                            p, memory_format=torch.preserve_format
                        )

                state["step"] += 1
                step_num = state["step"]
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]

                if weight_decay != 0.0:
                    if self.adam_w_mode:
                        p.mul_(1.0 - lr * weight_decay)
                    else:
                        g = g.add(p, alpha=weight_decay)

                exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)

                if amsgrad:
                    max_exp_avg_sq = state["max_exp_avg_sq"]
                    torch.maximum(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    denom_src = max_exp_avg_sq
                else:
                    denom_src = exp_avg_sq

                if bias_correction:
                    bc1 = 1.0 - beta1 ** step_num
                    bc2 = 1.0 - beta2 ** step_num
                    step_size = lr / bc1
                    denom = (denom_src.sqrt() / math.sqrt(bc2)).add_(eps)
                else:
                    step_size = lr
                    denom = denom_src.sqrt().add_(eps)

                p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


class FusedSGD(torch.optim.Optimizer):
    """GPU-resident XPU drop-in for ``apex.optimizers.FusedSGD``."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float,
        momentum: float = 0.0,
        dampening: float = 0.0,
        weight_decay: float = 0.0,
        nesterov: bool = False,
        wd_after_momentum: bool = False,
        materialize_master_grads: bool = True,
        set_grad_none: bool = False,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if nesterov and (momentum <= 0.0 or dampening != 0.0):
            raise ValueError("Nesterov momentum requires a momentum and zero dampening.")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
        super().__init__(params, defaults)
        self.wd_after_momentum = bool(wd_after_momentum)
        self.materialize_master_grads = bool(materialize_master_grads)
        self.set_grad_none = bool(set_grad_none)

    def zero_grad(self, set_to_none: Optional[bool] = None) -> None:
        if set_to_none is None:
            set_to_none = self.set_grad_none
        super().zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], Any]] = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            dampening = group["dampening"]
            weight_decay = group["weight_decay"]
            nesterov = group["nesterov"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad
                if weight_decay != 0.0 and not self.wd_after_momentum:
                    d_p = d_p.add(p, alpha=weight_decay)

                if momentum != 0.0:
                    param_state = self.state[p]
                    if "momentum_buffer" not in param_state:
                        buf = param_state["momentum_buffer"] = torch.clone(d_p).detach()
                    else:
                        buf = param_state["momentum_buffer"]
                        buf.mul_(momentum).add_(d_p, alpha=1.0 - dampening)
                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf

                if weight_decay != 0.0 and self.wd_after_momentum:
                    d_p = d_p.add(p, alpha=weight_decay)

                p.add_(d_p, alpha=-lr)

        return loss


def _amp_initialize(models: Any, optimizers: Any = None, opt_level: str = "O1", **kwargs: Any):
    del opt_level, kwargs
    if optimizers is None:
        return models
    return models, optimizers


@contextmanager
def _amp_scale_loss(
    loss: torch.Tensor,
    optimizers: Any,
    loss_id: int = 0,
    model: Any = None,
    delay_unscale: bool = False,
) -> Iterator[torch.Tensor]:
    del optimizers, loss_id, model, delay_unscale
    yield loss


def _amp_master_params(optimizer: torch.optim.Optimizer):
    for group in optimizer.param_groups:
        for p in group["params"]:
            yield p


def build_apex_modules() -> Dict[str, types.ModuleType]:
    """Build and return the complete ``apex`` shim module dictionary."""
    norm_mod = _make_module(
        "apex.normalization",
        {
            "FusedRMSNorm": FusedRMSNorm,
            "FusedLayerNorm": FusedLayerNorm,
            "MixedFusedRMSNorm": MixedFusedRMSNorm,
            "MixedFusedLayerNorm": MixedFusedLayerNorm,
            "__all__": [
                "FusedRMSNorm",
                "FusedLayerNorm",
                "MixedFusedRMSNorm",
                "MixedFusedLayerNorm",
            ],
        },
    )
    opt_mod = _make_module(
        "apex.optimizers",
        {
            "FusedAdam": FusedAdam,
            "FusedSGD": FusedSGD,
            "__all__": ["FusedAdam", "FusedSGD"],
        },
    )
    amp_mod = _make_module(
        "apex.amp",
        {
            "initialize": _amp_initialize,
            "scale_loss": _amp_scale_loss,
            "master_params": _amp_master_params,
            "state_dict": lambda: {},
            "load_state_dict": lambda _sd: None,
            "__all__": [
                "initialize",
                "scale_loss",
                "master_params",
                "state_dict",
                "load_state_dict",
            ],
        },
    )
    root_mod = _make_module(
        "apex",
        {
            "__version__": APEX_VERSION,
            "normalization": norm_mod,
            "optimizers": opt_mod,
            "amp": amp_mod,
            "__all__": ["__version__", "normalization", "optimizers", "amp"],
        },
        is_package=True,
    )
    return {
        "apex": root_mod,
        "apex.normalization": norm_mod,
        "apex.optimizers": opt_mod,
        "apex.amp": amp_mod,
    }


__all__ = [
    "LIGER_VERSION",
    "APEX_VERSION",
    "get_last_rmsnorm_backend",
    "get_triton_last_error",
    "LigerRMSNorm",
    "LigerLayerNorm",
    "LigerSwiGLUMLP",
    "LigerGEGLUMLP",
    "liger_rotary_pos_emb",
    "LigerCrossEntropyLoss",
    "LigerFusedLinearCrossEntropyFunction",
    "LigerFusedLinearCrossEntropyLoss",
    "build_liger_kernel_modules",
    "FusedRMSNorm",
    "MixedFusedRMSNorm",
    "FusedLayerNorm",
    "MixedFusedLayerNorm",
    "FusedAdam",
    "FusedSGD",
    "build_apex_modules",
]
