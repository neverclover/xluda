"""GPU-resident FP8 scaled matmul and Transformer Engine shim for Intel Arc A770 XPU.

Stock ``torch._scaled_mm`` on ``torch 2.8.0+xpu`` silently falls back to CPU
(75.566 ms at 2048x2048 with ``UserWarning: The operator 'aten::_scaled_mm on
the XPU backend is falling back to run on the CPU``).  This module provides:

- :func:`xpu_scaled_mm`: 100% GPU-resident XPU FP8/BF16/FP16/FP32 scaled matmul
  using XMX-accelerated 16-bit ``torch.mm`` with overflow-safe FP32 scale
  application (scalar, row-wise, col-wise, and 2D blockwise scales).
- :func:`make_scaled_mm_wrapper`: drop-in wrapper for ``torch._scaled_mm`` that
  routes XPU tensors to :func:`xpu_scaled_mm` and delegates other devices to the
  original operator.
- :func:`build_transformer_engine_modules`: lightweight ``transformer_engine``
  and ``transformer_engine.pytorch`` shims (``__version__ = "1.14.0"``,
  ``_cuda_a770_shim = True``) with ``Linear``, ``LayerNorm``, ``RMSNorm``,
  ``fp8_autocast``, ``FP8GlobalStateManager``, and ``recipe`` (``DelayedScaling``,
  ``Format``).
"""

from __future__ import annotations

import contextlib
import dataclasses
import threading
import types
from typing import Any, Iterator, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__version__ = "1.14.0"

_FP8_DTYPES: Tuple[torch.dtype, ...] = tuple(
    dt
    for name in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if (dt := getattr(torch, name, None)) is not None
)

_E4M3_DTYPE: Optional[torch.dtype] = getattr(torch, "float8_e4m3fn", None)
_E5M2_DTYPE: Optional[torch.dtype] = getattr(torch, "float8_e5m2", None)


def _fp8_max_value(dtype: torch.dtype) -> float:
    """Return finite representable max magnitude for an FP8 dtype."""
    if dtype == getattr(torch, "float8_e4m3fn", None):
        return 448.0
    if dtype == getattr(torch, "float8_e4m3fnuz", None):
        return 240.0
    if dtype in (
        getattr(torch, "float8_e5m2", None),
        getattr(torch, "float8_e5m2fnuz", None),
    ):
        return 57344.0
    return float("inf")


def _is_fp8_dtype(dtype: torch.dtype) -> bool:
    return dtype in _FP8_DTYPES


def _as_device_fp32_scale(
    scale: Any,
    device: torch.device,
) -> Optional[torch.Tensor]:
    if scale is None:
        return None
    if isinstance(scale, torch.Tensor):
        t = scale
        if t.device != device:
            t = t.to(device=device)
        if t.dtype != torch.float32:
            t = t.to(torch.float32)
        return t
    return torch.tensor(float(scale), device=device, dtype=torch.float32)


def _prepare_scale_a(
    scale_a: Optional[torch.Tensor],
    m: int,
    k: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Classify ``scale_a`` into ``(pre_expand_mk, post_scale_m1)``."""
    if scale_a is None:
        return None, None
    if scale_a.numel() == 1:
        return None, scale_a.reshape(1, 1)
    if scale_a.ndim == 1:
        if scale_a.shape[0] == m:
            return None, scale_a.reshape(m, 1)
        if k % scale_a.shape[0] == 0:
            rep = k // scale_a.shape[0]
            exp = scale_a.repeat_interleave(rep, dim=0) if rep > 1 else scale_a
            return exp.unsqueeze(0), None
        raise ValueError(
            f"Incompatible 1D scale_a shape {tuple(scale_a.shape)} for mat_a ({m}, {k})"
        )
    if scale_a.ndim == 2:
        sm, sk = scale_a.shape
        if sk == 1:
            if sm == 1:
                return None, scale_a
            if sm == m:
                return None, scale_a
            if m % sm == 0:
                return None, scale_a.repeat_interleave(m // sm, dim=0)
            raise ValueError(
                f"Incompatible scale_a shape {tuple(scale_a.shape)} for M={m}"
            )
        if m % sm != 0 or k % sk != 0:
            raise ValueError(
                f"Incompatible 2D blockwise scale_a shape {tuple(scale_a.shape)} "
                f"for mat_a ({m}, {k})"
            )
        exp = scale_a
        if sm != m:
            exp = exp.repeat_interleave(m // sm, dim=0)
        if sk != k:
            exp = exp.repeat_interleave(k // sk, dim=1)
        return exp, None
    raise ValueError(f"Unsupported scale_a ndim={scale_a.ndim} for shape {tuple(scale_a.shape)}")


def _prepare_scale_b(
    scale_b: Optional[torch.Tensor],
    k: int,
    n: int,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Classify ``scale_b`` into ``(pre_expand_kn, post_scale_1n)``."""
    if scale_b is None:
        return None, None
    if scale_b.numel() == 1:
        return None, scale_b.reshape(1, 1)
    if scale_b.ndim == 1:
        if scale_b.shape[0] == n:
            return None, scale_b.reshape(1, n)
        if k % scale_b.shape[0] == 0:
            rep = k // scale_b.shape[0]
            exp = scale_b.repeat_interleave(rep, dim=0) if rep > 1 else scale_b
            return exp.unsqueeze(1), None
        raise ValueError(
            f"Incompatible 1D scale_b shape {tuple(scale_b.shape)} for mat_b ({k}, {n})"
        )
    if scale_b.ndim == 2:
        sk, sn = scale_b.shape
        if sk == 1:
            if sn == 1:
                return None, scale_b
            if sn == n:
                return None, scale_b
            if n % sn == 0:
                return None, scale_b.repeat_interleave(n // sn, dim=1)
            raise ValueError(
                f"Incompatible scale_b shape {tuple(scale_b.shape)} for N={n}"
            )
        if k % sk != 0 or n % sn != 0:
            raise ValueError(
                f"Incompatible 2D blockwise scale_b shape {tuple(scale_b.shape)} "
                f"for mat_b ({k}, {n})"
            )
        exp = scale_b
        if sk != k:
            exp = exp.repeat_interleave(k // sk, dim=0)
        if sn != n:
            exp = exp.repeat_interleave(n // sn, dim=1)
        return exp, None
    raise ValueError(f"Unsupported scale_b ndim={scale_b.ndim} for shape {tuple(scale_b.shape)}")


def xpu_scaled_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    scale_a: Any,
    scale_b: Any,
    bias: Optional[torch.Tensor] = None,
    scale_result: Any = None,
    out_dtype: Optional[torch.dtype] = None,
    use_fast_accum: bool = False,
) -> torch.Tensor:
    """GPU-resident scaled matrix multiplication for Intel Arc A770 XPU.

    Computes ``((mat_a * scale_a) @ (mat_b * scale_b) + bias) / scale_result``
    and casts to ``out_dtype`` (single ``torch.Tensor`` return, matching
    PyTorch 2.5+ ``torch._scaled_mm``).

    - Uses ``torch.bfloat16`` XMX ``torch.mm`` for FP8 inputs to eliminate
      ``float16`` range overflow when dynamic-range FP8 tensors span
      ``[-448, 448]`` (e4m3fn) or ``[-57344, 57344]`` (e5m2). Both e4m3fn and
      e5m2 convert to bfloat16 with zero mantissa loss.
    - Passes FP16/BF16/FP32 inputs through directly in their native dtype.
    - Handles scalar, row-wise (``[M]`` / ``[M, 1]``), col-wise (``[N]`` /
      ``[1, N]``), and 2D blockwise scales (via ``repeat_interleave``).
    - Preserves non-contiguous column-major ``mat_b`` layouts cleanly without
      forcing unnecessary CPU transfers or copies.
    """
    del use_fast_accum
    if mat_a.ndim != 2 or mat_b.ndim != 2:
        raise ValueError(
            f"xpu_scaled_mm expects 2D tensors, got {tuple(mat_a.shape)} and {tuple(mat_b.shape)}"
        )
    m, k = mat_a.shape
    k2, n = mat_b.shape
    if k != k2:
        raise ValueError(
            f"Incompatible matmul shapes: {tuple(mat_a.shape)} @ {tuple(mat_b.shape)}"
        )

    device = mat_a.device
    if mat_b.device != device:
        mat_b = mat_b.to(device=device)

    target_dtype = out_dtype
    if target_dtype is None:
        if bias is not None:
            target_dtype = bias.dtype
        elif not _is_fp8_dtype(mat_a.dtype):
            target_dtype = mat_a.dtype
        else:
            target_dtype = torch.bfloat16

    sa = _as_device_fp32_scale(scale_a, device)
    sb = _as_device_fp32_scale(scale_b, device)
    pre_a, post_a = _prepare_scale_a(sa, m, k)
    pre_b, post_b = _prepare_scale_b(sb, k, n)

    a_is_fp8 = _is_fp8_dtype(mat_a.dtype)
    b_is_fp8 = _is_fp8_dtype(mat_b.dtype)

    if a_is_fp8 or b_is_fp8:
        # bfloat16 represents every finite e4m3fn & e5m2 value exactly while
        # providing FP32 exponent range so unscaled K-reductions cannot overflow
        # float16 (65504). XMX accelerates bf16 DPAS natively on Arc A770.
        compute_dtype = torch.bfloat16
    elif mat_a.dtype == mat_b.dtype and mat_a.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        compute_dtype = mat_a.dtype
    else:
        compute_dtype = (
            target_dtype
            if target_dtype in (torch.float16, torch.bfloat16, torch.float32)
            else torch.bfloat16
        )

    # Pre-scale in FP32 only when scales vary along K (blockwise scaling).
    if pre_a is not None:
        a_f = (mat_a.to(torch.float32) * pre_a).to(compute_dtype)
    else:
        a_f = mat_a if mat_a.dtype == compute_dtype else mat_a.to(compute_dtype)

    if pre_b is not None:
        b_f = (mat_b.to(torch.float32) * pre_b).to(compute_dtype)
    else:
        b_f = mat_b if mat_b.dtype == compute_dtype else mat_b.to(compute_dtype)

    out = torch.mm(a_f, b_f)

    sr = _as_device_fp32_scale(scale_result, device)
    need_fp32_epilogue = (
        post_a is not None
        or post_b is not None
        or sr is not None
        or _is_fp8_dtype(target_dtype)
        or (bias is not None and (target_dtype == torch.float32 or bias.dtype != out.dtype))
    )

    if need_fp32_epilogue:
        out_f = out.to(torch.float32)
        if post_a is not None and post_b is not None:
            if post_a.numel() == 1 and post_b.numel() == 1:
                out_f = out_f * (post_a * post_b)
            elif post_a.shape[0] == m and post_b.shape[1] == n:
                out_f = out_f * post_a
                out_f = out_f * post_b
            else:
                out_f = out_f * (post_a * post_b)
        elif post_a is not None:
            out_f = out_f * post_a
        elif post_b is not None:
            out_f = out_f * post_b

        if bias is not None:
            out_f = out_f + bias.to(device=device, dtype=torch.float32)

        if sr is not None:
            out_f = out_f / sr

        if _is_fp8_dtype(target_dtype):
            fmax = _fp8_max_value(target_dtype)
            out_f = out_f.clamp(-fmax, fmax)

        return out_f.to(target_dtype)

    if bias is not None:
        out = out + bias.to(device=device, dtype=out.dtype)
    return out if out.dtype == target_dtype else out.to(target_dtype)


def make_scaled_mm_wrapper(orig_scaled_mm: Any) -> Any:
    """Wrap ``torch._scaled_mm`` to divert XPU calls to :func:`xpu_scaled_mm`."""

    def _scaled_mm_wrapper(
        mat_a: torch.Tensor,
        mat_b: torch.Tensor,
        scale_a: Any,
        scale_b: Any,
        bias: Optional[torch.Tensor] = None,
        scale_result: Any = None,
        out_dtype: Optional[torch.dtype] = None,
        use_fast_accum: bool = False,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if mat_a.is_xpu or mat_b.is_xpu:
            out_tensor = kwargs.pop("out", None)
            res = xpu_scaled_mm(
                mat_a,
                mat_b,
                scale_a,
                scale_b,
                bias=bias,
                scale_result=scale_result,
                out_dtype=out_dtype,
                use_fast_accum=use_fast_accum,
            )
            if out_tensor is not None:
                out_tensor.copy_(res)
                return out_tensor
            return res
        return orig_scaled_mm(
            mat_a,
            mat_b,
            scale_a,
            scale_b,
            bias=bias,
            scale_result=scale_result,
            out_dtype=out_dtype,
            use_fast_accum=use_fast_accum,
            *args,
            **kwargs,
        )

    _scaled_mm_wrapper.__name__ = getattr(orig_scaled_mm, "__name__", "_scaled_mm")
    _scaled_mm_wrapper.__qualname__ = getattr(orig_scaled_mm, "__qualname__", "_scaled_mm")
    _scaled_mm_wrapper._cuda_a770_wrapped = True  # type: ignore[attr-defined]
    return _scaled_mm_wrapper


# ---------------------------------------------------------------------------
# Lightweight Transformer Engine shim (transformer_engine / .pytorch / .recipe)
# ---------------------------------------------------------------------------

class Format:
    """Compatibility enum matching ``transformer_engine.common.recipe.Format``."""

    E4M3 = "E4M3"
    E5M2 = "E5M2"
    HYBRID = "HYBRID"


@dataclasses.dataclass
class DelayedScaling:
    """Compatibility dataclass matching ``transformer_engine.common.recipe.DelayedScaling``."""

    margin: int = 0
    interval: int = 1
    fp8_format: str = Format.HYBRID
    amax_history_len: int = 1024
    amax_compute_algo: str = "most_recent"
    scaling_factor_compute_algo: Optional[str] = None
    override_linear_precision: Tuple[bool, bool, bool] = (False, False, False)
    fp8_dpa: bool = False
    fp8_mha: bool = False

    def __init__(
        self,
        margin: int = 0,
        interval: int = 1,
        fp8_format: str = Format.HYBRID,
        amax_history_len: int = 1024,
        amax_compute_algo: str = "most_recent",
        scaling_factor_compute_algo: Optional[str] = None,
        override_linear_precision: Tuple[bool, bool, bool] = (False, False, False),
        fp8_dpa: bool = False,
        fp8_mha: bool = False,
        **kwargs: Any,
    ) -> None:
        del kwargs
        self.margin = margin
        self.interval = interval
        self.fp8_format = fp8_format
        self.amax_history_len = amax_history_len
        self.amax_compute_algo = amax_compute_algo
        self.scaling_factor_compute_algo = scaling_factor_compute_algo
        self.override_linear_precision = override_linear_precision
        self.fp8_dpa = fp8_dpa
        self.fp8_mha = fp8_mha


class FP8GlobalStateManager:
    """Thread-local state stack tracking active ``fp8_autocast`` regions."""

    _tls = threading.local()

    @classmethod
    def _stack(cls) -> list[Tuple[bool, Optional[Any], Optional[Any]]]:
        stack = getattr(cls._tls, "stack", None)
        if stack is None:
            stack = []
            cls._tls.stack = stack
        return stack

    @classmethod
    def is_fp8_enabled(cls) -> bool:
        stack = cls._stack()
        return bool(stack[-1][0]) if stack else False

    @classmethod
    def get_fp8_recipe(cls) -> Optional[Any]:
        stack = cls._stack()
        return stack[-1][1] if stack else None

    @classmethod
    def get_fp8_group(cls) -> Optional[Any]:
        stack = cls._stack()
        return stack[-1][2] if stack else None

    @classmethod
    def get_meta_tensor_key(cls, forward: bool = True) -> str:
        return "forward" if forward else "backward"

    @classmethod
    def push(cls, enabled: bool, fp8_recipe: Optional[Any], fp8_group: Optional[Any]) -> None:
        cls._stack().append((bool(enabled), fp8_recipe, fp8_group))

    @classmethod
    def pop(cls) -> None:
        stack = cls._stack()
        if stack:
            stack.pop()

    @classmethod
    def reset(cls) -> None:
        cls._stack().clear()


@contextlib.contextmanager
def fp8_autocast(
    enabled: bool = True,
    fp8_recipe: Optional[Any] = None,
    fp8_group: Optional[Any] = None,
    _graph: bool = False,
) -> Iterator[None]:
    """Context manager matching ``transformer_engine.pytorch.fp8_autocast``."""
    del _graph
    active_recipe = fp8_recipe if fp8_recipe is not None else DelayedScaling()
    FP8GlobalStateManager.push(enabled=enabled, fp8_recipe=active_recipe, fp8_group=fp8_group)
    try:
        yield
    finally:
        FP8GlobalStateManager.pop()


def _quantize_tensor_fp8(
    x: torch.Tensor,
    fp8_dtype: torch.dtype,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    fmax = _fp8_max_value(fp8_dtype)
    amax = x.detach().abs().amax().to(torch.float32)
    scale = (amax / fmax).clamp(min=eps)
    x_q = (x.to(torch.float32) / scale).clamp(-fmax, fmax).to(fp8_dtype)
    return x_q, scale


class _TELinearFP8Fn(torch.autograd.Function):
    """Autograd bridge running forward via :func:`xpu_scaled_mm` with full-precision backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        fp8_dtype: torch.dtype,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        x_q, scale_x = _quantize_tensor_fp8(x_2d, fp8_dtype)
        w_q, scale_w = _quantize_tensor_fp8(weight, fp8_dtype)
        out_2d = xpu_scaled_mm(
            x_q,
            w_q.t(),
            scale_x,
            scale_w,
            bias=bias,
            out_dtype=x.dtype,
        )
        ctx.save_for_backward(x_2d, weight)
        ctx.has_bias = bias is not None
        ctx.orig_shape = orig_shape
        return out_2d.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
        x_2d, weight = ctx.saved_tensors
        go_2d = grad_out.reshape(-1, weight.shape[0])
        grad_x = None
        grad_w = None
        grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(go_2d.to(weight.dtype), weight).to(x_2d.dtype).reshape(ctx.orig_shape)
        if ctx.needs_input_grad[1]:
            grad_w = torch.mm(go_2d.to(x_2d.dtype).t(), x_2d).to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = go_2d.sum(dim=0)
        return grad_x, grad_w, grad_bias, None


class Linear(nn.Module):
    """Drop-in ``transformer_engine.pytorch.Linear`` accelerated by ``xpu_scaled_mm``."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        init_method: Any = None,
        get_rng_state_tracker: Any = None,
        rng_tracker_name: Optional[str] = None,
        params_dtype: Optional[torch.dtype] = None,
        parallel_mode: Optional[str] = None,
        sequence_parallel: bool = False,
        tp_group: Any = None,
        tp_size: int = 1,
        return_bias: bool = False,
        fuse_wgrad_accumulation: bool = False,
        device: Any = None,
        dtype: Optional[torch.dtype] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del get_rng_state_tracker, rng_tracker_name, parallel_mode
        del sequence_parallel, tp_group, tp_size, fuse_wgrad_accumulation, kwargs
        self.in_features = in_features
        self.out_features = out_features
        self.return_bias = return_bias

        p_dtype = params_dtype if params_dtype is not None else dtype
        factory_kwargs: dict[str, Any] = {}
        if device is not None:
            factory_kwargs["device"] = device
        if p_dtype is not None:
            factory_kwargs["dtype"] = p_dtype

        self.weight = nn.Parameter(torch.empty((out_features, in_features), **factory_kwargs))
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, **factory_kwargs))
        else:
            self.register_parameter("bias", None)

        if init_method is not None:
            init_method(self.weight)
        else:
            nn.init.kaiming_uniform_(self.weight, a=5**0.5)

    def forward(self, inp: torch.Tensor) -> Any:
        use_fp8 = (
            FP8GlobalStateManager.is_fp8_enabled()
            and inp.is_xpu
            and self.weight.is_xpu
            and _E4M3_DTYPE is not None
        )
        if use_fp8:
            recipe = FP8GlobalStateManager.get_fp8_recipe()
            fmt = getattr(recipe, "fp8_format", Format.HYBRID) if recipe is not None else Format.HYBRID
            if fmt == Format.E5M2 and _E5M2_DTYPE is not None:
                fp8_dtype = _E5M2_DTYPE
            else:
                fp8_dtype = _E4M3_DTYPE
            assert fp8_dtype is not None
            out = _TELinearFP8Fn.apply(inp, self.weight, self.bias, fp8_dtype)
        else:
            w = self.weight if self.weight.dtype == inp.dtype else self.weight.to(inp.dtype)
            b = None if self.bias is None else (
                self.bias if self.bias.dtype == inp.dtype else self.bias.to(inp.dtype)
            )
            out = F.linear(inp, w, b)
        if self.return_bias:
            return out, None
        return out


class LayerNorm(nn.Module):
    """Drop-in ``transformer_engine.pytorch.LayerNorm``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        sequence_parallel: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        zero_centered_gamma: bool = False,
        device: Any = None,
        dtype: Optional[torch.dtype] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del sequence_parallel, kwargs
        self.hidden_size = (hidden_size,) if isinstance(hidden_size, int) else tuple(hidden_size)
        self.eps = eps
        self.zero_centered_gamma = zero_centered_gamma
        p_dtype = params_dtype if params_dtype is not None else dtype
        factory_kwargs: dict[str, Any] = {}
        if device is not None:
            factory_kwargs["device"] = device
        if p_dtype is not None:
            factory_kwargs["dtype"] = p_dtype
        init_fn = torch.zeros if zero_centered_gamma else torch.ones
        self.weight = nn.Parameter(init_fn(self.hidden_size, **factory_kwargs))
        self.bias = nn.Parameter(torch.zeros(self.hidden_size, **factory_kwargs))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        w = self.weight + 1.0 if self.zero_centered_gamma else self.weight
        return F.layer_norm(
            inp,
            self.hidden_size,
            w.to(inp.dtype),
            self.bias.to(inp.dtype),
            self.eps,
        )


class RMSNorm(nn.Module):
    """Drop-in ``transformer_engine.pytorch.RMSNorm``."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        sequence_parallel: bool = False,
        params_dtype: Optional[torch.dtype] = None,
        zero_centered_gamma: bool = False,
        device: Any = None,
        dtype: Optional[torch.dtype] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del sequence_parallel, kwargs
        self.hidden_size = hidden_size
        self.eps = eps
        self.zero_centered_gamma = zero_centered_gamma
        p_dtype = params_dtype if params_dtype is not None else dtype
        factory_kwargs: dict[str, Any] = {}
        if device is not None:
            factory_kwargs["device"] = device
        if p_dtype is not None:
            factory_kwargs["dtype"] = p_dtype
        init_fn = torch.zeros if zero_centered_gamma else torch.ones
        self.weight = nn.Parameter(init_fn(hidden_size, **factory_kwargs))

    def forward(self, inp: torch.Tensor) -> torch.Tensor:
        x_f = inp.to(torch.float32)
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        w = self.weight + 1.0 if self.zero_centered_gamma else self.weight
        return (x_f * rms * w.to(torch.float32)).to(inp.dtype)


def build_transformer_engine_modules() -> dict[str, types.ModuleType]:
    """Build ``transformer_engine`` module hierarchy for ``sys.meta_path`` injection."""
    te = types.ModuleType("transformer_engine")
    te.__version__ = __version__
    te.__file__ = __file__
    te.__package__ = "transformer_engine"
    te.__path__ = []
    te._cuda_a770_shim = True

    te_common = types.ModuleType("transformer_engine.common")
    te_common.__version__ = __version__
    te_common.__file__ = __file__
    te_common.__package__ = "transformer_engine.common"
    te_common.__path__ = []
    te_common._cuda_a770_shim = True

    te_recipe = types.ModuleType("transformer_engine.common.recipe")
    te_recipe.__version__ = __version__
    te_recipe.__file__ = __file__
    te_recipe.__package__ = "transformer_engine.common"
    te_recipe._cuda_a770_shim = True
    te_recipe.Format = Format
    te_recipe.DelayedScaling = DelayedScaling

    te_pytorch = types.ModuleType("transformer_engine.pytorch")
    te_pytorch.__version__ = __version__
    te_pytorch.__file__ = __file__
    te_pytorch.__package__ = "transformer_engine.pytorch"
    te_pytorch.__path__ = []
    te_pytorch._cuda_a770_shim = True
    te_pytorch.Linear = Linear
    te_pytorch.LayerNorm = LayerNorm
    te_pytorch.RMSNorm = RMSNorm
    te_pytorch.fp8_autocast = fp8_autocast
    te_pytorch.FP8GlobalStateManager = FP8GlobalStateManager
    te_pytorch.recipe = te_recipe
    te_pytorch.xpu_scaled_mm = xpu_scaled_mm

    te_common.recipe = te_recipe
    te.common = te_common
    te.pytorch = te_pytorch
    te.recipe = te_recipe

    return {
        "transformer_engine": te,
        "transformer_engine.common": te_common,
        "transformer_engine.common.recipe": te_recipe,
        "transformer_engine.pytorch": te_pytorch,
    }


__all__ = [
    "__version__",
    "xpu_scaled_mm",
    "make_scaled_mm_wrapper",
    "Format",
    "DelayedScaling",
    "FP8GlobalStateManager",
    "fp8_autocast",
    "Linear",
    "LayerNorm",
    "RMSNorm",
    "build_transformer_engine_modules",
]
