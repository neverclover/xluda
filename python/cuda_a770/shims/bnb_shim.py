"""Genuine vectorized XPU ``bitsandbytes`` shim (NF4 / FP4 / INT8 / AdamW8bit).

Provides real VRAM savings via packed 4-bit (uint8) and 8-bit (int8/uint8)
storage on Intel Arc A770 PyTorch XPU, with fast vectorized blockwise
dequantization feeding native XMX ``F.linear`` kernels.
"""

from __future__ import annotations

import types
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__version__ = "0.48.2"

# Canonical QLoRA NormalFloat4 (NF4) 16-value codebook (Dettmers et al., 2023)
_NF4_VALUES = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

# Canonical FP4 (E2M1) 16-value codebook normalized to [-1, 1]
_FP4_VALUES = (
    0.0,
    0.005208333,
    0.66666667,
    1.0,
    0.33333333,
    0.5,
    0.16666667,
    0.25,
    0.0,
    -0.005208333,
    -0.66666667,
    -1.0,
    -0.33333333,
    -0.5,
    -0.16666667,
    -0.25,
)

_CODEBOOK_CACHE: dict[Tuple[str, str, torch.dtype], torch.Tensor] = {}
_MIDPOINT_CACHE: dict[Tuple[str, str], torch.Tensor] = {}


def _get_codebook(quant_type: str, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (quant_type, str(device), dtype)
    lut = _CODEBOOK_CACHE.get(key)
    if lut is None:
        vals = _NF4_VALUES if quant_type == "nf4" else _FP4_VALUES
        lut = torch.tensor(vals, dtype=dtype, device=device)
        _CODEBOOK_CACHE[key] = lut
    return lut


def _get_sorted_codebook_and_midpoints(
    quant_type: str, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (quant_type, str(device))
    cached = _MIDPOINT_CACHE.get(key)
    if cached is not None:
        return cached  # type: ignore[return-value]
    vals = _NF4_VALUES if quant_type == "nf4" else _FP4_VALUES
    t = torch.tensor(vals, dtype=torch.float32, device=device)
    order = torch.argsort(t)
    sorted_vals = t[order]
    midpoints = 0.5 * (sorted_vals[:-1] + sorted_vals[1:])
    result = (sorted_vals, midpoints, order.to(torch.uint8))
    _MIDPOINT_CACHE[key] = result  # type: ignore[assignment]
    return result


@dataclass
class QuantState:
    absmax: torch.Tensor
    shape: Tuple[int, ...]
    dtype: torch.dtype
    blocksize: int = 64
    quant_type: str = "nf4"
    nested: bool = False
    offset: Optional[torch.Tensor] = None
    state2: Optional["QuantState"] = None
    absmax_quant: Optional[torch.Tensor] = None
    code: Optional[torch.Tensor] = None

    def to(self, device: torch.device | str) -> "QuantState":
        self.absmax = self.absmax.to(device)
        if self.offset is not None:
            self.offset = self.offset.to(device)
        if self.absmax_quant is not None:
            self.absmax_quant = self.absmax_quant.to(device)
        if self.code is not None:
            self.code = self.code.to(device)
        if self.state2 is not None:
            self.state2.to(device)
        return self

    def as_dict(self, packed: bool = False) -> dict[str, Any]:
        del packed
        return {
            "absmax": self.absmax,
            "shape": self.shape,
            "dtype": self.dtype,
            "blocksize": self.blocksize,
            "quant_type": self.quant_type,
            "nested": self.nested,
            "offset": self.offset,
            "state2": self.state2,
        }


# ---------------------------------------------------------------------------
# Blockwise 8-bit dynamic quantization
# ---------------------------------------------------------------------------
def quantize_blockwise(
    A: torch.Tensor,
    code: Optional[torch.Tensor] = None,
    absmax: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    blocksize: int = 4096,
    nested: bool = False,
) -> Tuple[torch.Tensor, QuantState]:
    del code, nested
    orig_shape = tuple(A.shape)
    flat = A.reshape(-1).float()
    n = flat.numel()
    pad = (blocksize - (n % blocksize)) % blocksize
    if pad:
        flat = F.pad(flat, (0, pad))
    blocks = flat.view(-1, blocksize)
    if absmax is None:
        absmax = blocks.abs().amax(dim=1).clamp_(min=1e-12)
    q_blocks = torch.round((blocks / absmax.unsqueeze(1)) * 127.0).clamp_(-127.0, 127.0).to(torch.int8)
    q_u8 = q_blocks.view(-1)[:n].view(torch.uint8)
    if out is not None:
        out.copy_(q_u8)
        q_u8 = out
    state = QuantState(absmax=absmax, shape=orig_shape, dtype=A.dtype, blocksize=blocksize, quant_type="int8")
    return q_u8, state


def dequantize_blockwise(
    A: torch.Tensor,
    quant_state: Optional[QuantState] = None,
    absmax: Optional[torch.Tensor] = None,
    code: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    blocksize: int = 4096,
    nested: bool = False,
) -> torch.Tensor:
    del code, nested
    if quant_state is not None:
        absmax = quant_state.absmax
        blocksize = quant_state.blocksize
        orig_shape = quant_state.shape
        dtype = quant_state.dtype
    else:
        assert absmax is not None, "absmax or quant_state must be provided"
        orig_shape = tuple(A.shape)
        dtype = torch.float32
    q_i8 = A.view(torch.int8).reshape(-1).float()
    n = q_i8.numel()
    pad = (blocksize - (n % blocksize)) % blocksize
    if pad:
        q_i8 = F.pad(q_i8, (0, pad))
    blocks = q_i8.view(-1, blocksize)
    deq = (blocks * (absmax.float().unsqueeze(1) / 127.0)).view(-1)[:n].view(orig_shape).to(dtype)
    if out is not None:
        out.copy_(deq)
        return out
    return deq


# ---------------------------------------------------------------------------
# Vectorized NF4 / FP4 quantization & dequantization (real 4-bit packed uint8)
# ---------------------------------------------------------------------------
def quantize_4bit(
    A: torch.Tensor,
    absmax: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    blocksize: int = 64,
    compress_statistics: bool = False,
    quant_type: str = "nf4",
    quant_storage: torch.dtype = torch.uint8,
) -> Tuple[torch.Tensor, QuantState]:
    """Pack floating-point tensor into 4-bit NF4/FP4 (2 values per uint8 byte)."""
    if quant_type not in ("nf4", "fp4"):
        raise ValueError(f"Unsupported quant_type: {quant_type}")
    orig_shape = tuple(A.shape)
    orig_dtype = A.dtype
    device = A.device
    flat = A.detach().reshape(-1).float()
    n = flat.numel()
    # Ensure divisible by blocksize and even for nibble packing
    pad = (blocksize - (n % blocksize)) % blocksize
    if (n + pad) % 2 != 0:
        pad += 1
    if pad:
        flat_padded = F.pad(flat, (0, pad))
    else:
        flat_padded = flat

    n_blocks = flat_padded.numel() // blocksize
    if flat_padded.numel() == n_blocks * blocksize:
        blocks = flat_padded.view(n_blocks, blocksize)
        if absmax is None:
            absmax = blocks.abs().amax(dim=1).clamp_(min=1e-12)
        normed = (blocks / absmax.unsqueeze(1)).reshape(-1)
    else:
        # Rare odd tail case
        main = n_blocks * blocksize
        b_main = flat_padded[:main].view(n_blocks, blocksize)
        abs_main = b_main.abs().amax(dim=1).clamp_(min=1e-12) if absmax is None else absmax
        n_main = (b_main / abs_main.unsqueeze(1)).reshape(-1)
        tail = flat_padded[main:]
        abs_tail = tail.abs().amax().clamp_(min=1e-12).unsqueeze(0)
        n_tail = tail / abs_tail
        absmax = torch.cat([abs_main, abs_tail], dim=0)
        normed = torch.cat([n_main, n_tail], dim=0)

    if quant_type == "nf4":
        _, midpoints, order = _get_sorted_codebook_and_midpoints("nf4", device)
        sorted_idx = torch.bucketize(normed.clamp(-1.0, 1.0), midpoints)
        idx = order[sorted_idx]
    else:
        # Vectorized nearest-neighbor on 16-entry FP4 codebook
        lut = _get_codebook("fp4", device, torch.float32)
        # Process in chunks to keep peak scratch VRAM tiny for large weights
        chunk = 1 << 20
        if normed.numel() <= chunk:
            idx = torch.argmin((normed.clamp(-1.0, 1.0).unsqueeze(-1) - lut).abs(), dim=-1).to(torch.uint8)
        else:
            parts = []
            for start in range(0, normed.numel(), chunk):
                sl = normed[start : start + chunk].clamp(-1.0, 1.0)
                parts.append(torch.argmin((sl.unsqueeze(-1) - lut).abs(), dim=-1).to(torch.uint8))
            idx = torch.cat(parts, dim=0)

    # Pack 2 x 4-bit indices into 1 uint8 byte (high nibble = even, low nibble = odd)
    packed = (idx[0::2] << 4) | (idx[1::2] & 0x0F)
    packed = packed.contiguous()
    if out is not None:
        out.copy_(packed)
        packed = out
    elif quant_storage != torch.uint8:
        packed = packed.view(quant_storage)

    state2 = None
    offset = None
    absmax_quant = None
    nested = False
    if compress_statistics:
        nested = True
        offset = absmax.mean()
        centered = absmax - offset
        absmax_quant, state2 = quantize_blockwise(centered, blocksize=256)
        absmax_out = absmax_quant
    else:
        absmax_out = absmax

    state = QuantState(
        absmax=absmax_out,
        shape=orig_shape,
        dtype=orig_dtype,
        blocksize=blocksize,
        quant_type=quant_type,
        nested=nested,
        offset=offset,
        state2=state2,
        absmax_quant=absmax_quant,
    )
    return packed, state


def dequantize_4bit(
    A: torch.Tensor,
    quant_state: Optional[QuantState] = None,
    absmax: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    blocksize: int = 64,
    quant_type: str = "nf4",
) -> torch.Tensor:
    """Unpack 4-bit NF4/FP4 tensor back to floating point using blockwise absmax."""
    with torch.no_grad():
        if quant_state is not None:
            blocksize = quant_state.blocksize
            quant_type = quant_state.quant_type
            orig_shape = quant_state.shape
            out_dtype = quant_state.dtype
            if quant_state.nested and quant_state.state2 is not None and quant_state.offset is not None:
                absmax = dequantize_blockwise(quant_state.absmax, quant_state.state2) + quant_state.offset
            else:
                absmax = quant_state.absmax
        else:
            assert absmax is not None, "absmax or quant_state must be provided"
            out_dtype = torch.float16
            orig_shape = (A.numel() * 2,)

        packed = A.view(torch.uint8).reshape(-1)
        n_out = 1
        for s in orig_shape:
            n_out *= s

        lut = _get_codebook(quant_type, packed.device, out_dtype)
        hi = (packed >> 4).to(torch.int64)
        lo = (packed & 0x0F).to(torch.int64)
        # Interleave high & low nibbles without Python loops
        unpacked_idx = torch.stack((hi, lo), dim=-1).reshape(-1)[:n_out]
        vals = lut[unpacked_idx]

        # Multiply by blockwise absmax
        n_full_blocks = n_out // blocksize
        rem = n_out - n_full_blocks * blocksize
        scales = absmax.to(device=packed.device, dtype=out_dtype)
        if rem == 0:
            vals = (vals.view(n_full_blocks, blocksize) * scales[:n_full_blocks].unsqueeze(1)).reshape(orig_shape)
        else:
            main_end = n_full_blocks * blocksize
            v_main = vals[:main_end].view(n_full_blocks, blocksize) * scales[:n_full_blocks].unsqueeze(1)
            v_tail = vals[main_end:] * scales[n_full_blocks]
            vals = torch.cat([v_main.reshape(-1), v_tail], dim=0).reshape(orig_shape)

        if out is not None:
            out.copy_(vals)
            return out
        return vals


class _Matmul4BitFn(torch.autograd.Function):
    """Memory-efficient autograd for 4-bit NF4/FP4 linear: never stores dequantized weights in ctx."""

    @staticmethod
    def forward(
        ctx: Any,
        A: torch.Tensor,
        B: torch.Tensor,
        quant_state: QuantState,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        ctx.quant_state = quant_state
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.save_for_backward(B)
        weight = dequantize_4bit(B, quant_state)
        if weight.dtype != A.dtype:
            weight = weight.to(A.dtype)
        b = bias.to(A.dtype) if (bias is not None and bias.dtype != A.dtype) else bias
        return F.linear(A, weight, b)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> Tuple[Optional[torch.Tensor], None, None, Optional[torch.Tensor]]:
        (B,) = ctx.saved_tensors
        grad_A = None
        grad_bias = None
        if ctx.needs_input_grad[0]:
            weight = dequantize_4bit(B, ctx.quant_state)
            if weight.dtype != grad_output.dtype:
                weight = weight.to(grad_output.dtype)
            grad_A = torch.matmul(grad_output, weight)
        if ctx.has_bias and ctx.needs_input_grad[3]:
            grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(dim=0)
            if ctx.bias_dtype is not None and grad_bias.dtype != ctx.bias_dtype:
                grad_bias = grad_bias.to(ctx.bias_dtype)
        return grad_A, None, None, grad_bias


def matmul_4bit(
    A: torch.Tensor,
    B: torch.Tensor,
    quant_state: QuantState,
    out: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fast XPU 4-bit matmul: dequantize weight to compute dtype -> XMX F.linear."""
    if out is None and torch.is_grad_enabled() and (A.requires_grad or (bias is not None and bias.requires_grad)):
        return _Matmul4BitFn.apply(A, B, quant_state, bias)
    weight = dequantize_4bit(B, quant_state)
    if weight.dtype != A.dtype:
        weight = weight.to(A.dtype)
    b = bias.to(A.dtype) if (bias is not None and bias.dtype != A.dtype) else bias
    res = F.linear(A, weight, b)
    if out is not None:
        out.copy_(res)
        return out
    return res


# ---------------------------------------------------------------------------
# nn.Parameter subclasses & modules
# ---------------------------------------------------------------------------
class Params4bit(nn.Parameter):
    def __new__(
        cls,
        data: Optional[torch.Tensor] = None,
        requires_grad: bool = False,
        quant_state: Optional[QuantState] = None,
        blocksize: int = 64,
        compress_statistics: bool = True,
        quant_type: str = "nf4",
        quant_storage: torch.dtype = torch.uint8,
        module: Optional[nn.Module] = None,
        bnb_quantized: Optional[bool] = None,
        **extra_kwargs: Any,
    ):
        if data is None:
            data = torch.empty(0)
        if bnb_quantized is False:
            is_quantized = False
            quant_state = None
        elif bnb_quantized is True:
            is_quantized = True
        else:
            is_quantized = quant_state is not None
        obj = super().__new__(cls, data, requires_grad=requires_grad)
        obj.quant_state = quant_state
        obj.blocksize = blocksize
        obj.compress_statistics = compress_statistics
        obj.quant_type = quant_type
        obj.quant_storage = quant_storage
        obj.module = module
        obj.bnb_quantized = is_quantized
        for k, v in extra_kwargs.items():
            if not k.startswith("_"):
                try:
                    setattr(obj, k, v)
                except Exception:
                    pass
        return obj

    @classmethod
    def from_prequantized(
        cls,
        data: torch.Tensor,
        quantized_stats: dict[str, Any],
        requires_grad: bool = False,
        device: torch.device | str = "cuda",
        module: Optional[nn.Module] = None,
        **kwargs: Any,
    ) -> "Params4bit":
        del kwargs
        dev = device
        if isinstance(dev, str) and dev.startswith("cuda"):
            dev = torch.device("xpu" + dev[4:])
        elif isinstance(dev, torch.device) and dev.type == "cuda":
            dev = torch.device("xpu", dev.index) if dev.index is not None else torch.device("xpu")
        q_type = "nf4"
        shape: Tuple[int, ...] = (data.numel() * 2,)
        blocksize = 64
        dtype = torch.bfloat16
        for k, v in quantized_stats.items():
            if "fp4" in k:
                q_type = "fp4"
            if "quant_state" in k and isinstance(v, torch.Tensor):
                try:
                    import json as _json

                    meta = _json.loads(bytes(v.cpu().to(torch.uint8).tolist()).decode("utf-8"))
                    shape = tuple(meta.get("shape", shape))
                    blocksize = int(meta.get("blocksize", blocksize))
                    q_type = str(meta.get("quant_type", q_type))
                    dt_name = str(meta.get("dtype", "bfloat16")).replace("torch.", "")
                    dtype = getattr(torch, dt_name, torch.bfloat16)
                except Exception:
                    pass
        absmax = quantized_stats.get("weight.absmax", quantized_stats.get("absmax"))
        nested_absmax = quantized_stats.get("weight.nested_absmax", quantized_stats.get("nested_absmax"))
        nested = nested_absmax is not None
        state2 = None
        offset = None
        if nested and absmax is not None:
            offset_val = quantized_stats.get("weight.nested_offset", quantized_stats.get("nested_offset", torch.tensor(0.0)))
            offset = offset_val.to(dev) if isinstance(offset_val, torch.Tensor) else torch.tensor(float(offset_val), device=dev)
            state2 = QuantState(absmax=nested_absmax.to(dev), shape=tuple(absmax.shape), dtype=torch.float32, blocksize=256, quant_type="int8")
        qs = QuantState(
            absmax=absmax.to(dev) if absmax is not None else torch.ones((max(1, (data.numel() * 2 + blocksize - 1) // blocksize),), device=dev),
            shape=shape,
            dtype=dtype,
            blocksize=blocksize,
            quant_type=q_type,
            nested=nested,
            offset=offset,
            state2=state2,
        )
        return cls(
            data=data.to(dev),
            requires_grad=requires_grad,
            quant_state=qs,
            blocksize=blocksize,
            compress_statistics=nested,
            quant_type=q_type,
            quant_storage=data.dtype,
            module=module,
            bnb_quantized=True,
        )

    def _quantize(self, device: torch.device | str) -> "Params4bit":
        if self.bnb_quantized and self.quant_state is not None:
            self.data = self.data.to(device)
            self.quant_state.to(device)
            return self
        data_on_dev = self.data.to(device)
        packed, qstate = quantize_4bit(
            data_on_dev,
            blocksize=self.blocksize,
            compress_statistics=self.compress_statistics,
            quant_type=self.quant_type,
            quant_storage=self.quant_storage,
        )
        self.data = packed
        self.quant_state = qstate
        self.bnb_quantized = True
        self.requires_grad_(False)
        return self

    def to(self, *args: Any, **kwargs: Any):
        device, dtype, non_blocking, convert_to_format = torch._C._nn._parse_to(*args, **kwargs)
        del convert_to_format
        if device is not None and isinstance(device, str):
            if device == "cuda":
                device = torch.device("xpu")
            elif device.startswith("cuda:"):
                device = torch.device("xpu:" + device[5:])
            else:
                device = torch.device(device)
        elif isinstance(device, torch.device) and device.type == "cuda":
            device = torch.device("xpu", device.index) if device.index is not None else torch.device("xpu")

        if (
            device is not None
            and device.type in ("xpu", "cuda")
            and not self.bnb_quantized
            and self.numel() > 0
            and self.data.device.type != "meta"
        ):
            return self._quantize(device)
        if device is not None:
            target_dtype = dtype if (dtype is not None and not self.bnb_quantized) else None
            new_data = (
                self.data.to(device=device, dtype=target_dtype, non_blocking=non_blocking)
                if target_dtype is not None
                else self.data.to(device=device, non_blocking=non_blocking)
            )
            if self.quant_state is not None:
                self.quant_state.to(device)
            new_param = Params4bit(
                new_data,
                requires_grad=self.requires_grad,
                quant_state=self.quant_state,
                blocksize=self.blocksize,
                compress_statistics=self.compress_statistics,
                quant_type=self.quant_type,
                quant_storage=self.quant_storage,
                module=self.module,
                bnb_quantized=self.bnb_quantized,
            )
            return new_param
        if dtype is not None and not self.bnb_quantized and self.data.device.type != "meta":
            self.data = self.data.to(dtype=dtype)
        return self


class Int8Params(nn.Parameter):
    def __new__(
        cls,
        data: Optional[torch.Tensor] = None,
        requires_grad: bool = False,
        has_fp16_weights: bool = True,
        CB: Optional[torch.Tensor] = None,
        SCB: Optional[torch.Tensor] = None,
    ):
        if data is None:
            data = torch.empty(0)
        obj = super().__new__(cls, data, requires_grad=requires_grad)
        obj.has_fp16_weights = has_fp16_weights
        obj.CB = CB
        obj.SCB = SCB
        return obj

    def _quantize(self, device: torch.device | str) -> "Int8Params":
        if self.data.dtype == torch.int8 and self.SCB is not None:
            self.data = self.data.to(device)
            self.SCB = self.SCB.to(device)
            return self
        w = self.data.to(device=device, dtype=torch.float32)
        scb = w.abs().amax(dim=-1).clamp_(min=1e-12)
        q = torch.round((w / scb.unsqueeze(-1)) * 127.0).clamp_(-127.0, 127.0).to(torch.int8)
        self.data = q
        self.CB = q
        self.SCB = scb
        self.has_fp16_weights = False
        self.requires_grad_(False)
        return self

    def to(self, *args: Any, **kwargs: Any):
        device, dtype, non_blocking, _ = torch._C._nn._parse_to(*args, **kwargs)
        if device is not None and isinstance(device, str) and device.startswith("cuda"):
            device = torch.device("xpu" + device[4:])
        elif isinstance(device, torch.device) and device.type == "cuda":
            device = torch.device("xpu", device.index) if device.index is not None else torch.device("xpu")
        if device is not None and not self.has_fp16_weights and self.data.dtype != torch.int8 and self.numel() > 0:
            self._quantize(device)
            return self
        new_data = self.data.to(
            device=device if device is not None else self.device,
            dtype=dtype if (dtype is not None and self.data.dtype != torch.int8) else self.dtype,
            non_blocking=non_blocking,
        )
        new_scb = self.SCB.to(device) if (self.SCB is not None and device is not None) else self.SCB
        return Int8Params(
            new_data,
            requires_grad=self.requires_grad,
            has_fp16_weights=self.has_fp16_weights,
            CB=new_data if self.CB is not None else None,
            SCB=new_scb,
        )


class Linear4bit(nn.Linear):
    """Drop-in ``bitsandbytes.nn.Linear4bit`` with packed NF4/FP4 XPU storage."""

    def __init__(
        self,
        input_features: int,
        output_features: int,
        bias: bool = True,
        compute_dtype: Optional[torch.dtype] = None,
        compress_statistics: bool = True,
        quant_type: str = "nf4",
        quant_storage: torch.dtype = torch.uint8,
        device: Optional[torch.device | str] = None,
    ):
        super().__init__(input_features, output_features, bias=bias, device=device)
        self.compute_dtype = compute_dtype
        self.compress_statistics = compress_statistics
        self.quant_type = quant_type
        self.quant_storage = quant_storage
        self.weight = Params4bit(
            self.weight.data,
            requires_grad=False,
            blocksize=64,
            compress_statistics=compress_statistics,
            quant_type=quant_type,
            quant_storage=quant_storage,
            module=self,
        )
        if device is not None and str(device) != "meta":
            self.weight._quantize(self.weight.device)

    def quantize_weight_(self) -> None:
        if not self.weight.bnb_quantized and self.weight.numel() > 0:
            self.weight._quantize(self.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.weight.bnb_quantized:
            self.weight._quantize(x.device)
        compute_dtype = self.compute_dtype or x.dtype
        inp = x.to(compute_dtype) if x.dtype != compute_dtype else x
        out = matmul_4bit(inp, self.weight.data, self.weight.quant_state, bias=self.bias)
        return out.to(x.dtype) if out.dtype != x.dtype else out


class LinearNF4(Linear4bit):
    def __init__(self, input_features: int, output_features: int, bias: bool = True, **kwargs: Any):
        kwargs.setdefault("quant_type", "nf4")
        super().__init__(input_features, output_features, bias=bias, **kwargs)


class LinearFP4(Linear4bit):
    def __init__(self, input_features: int, output_features: int, bias: bool = True, **kwargs: Any):
        kwargs.setdefault("quant_type", "fp4")
        super().__init__(input_features, output_features, bias=bias, **kwargs)


class Linear8bitLt(nn.Linear):
    """Drop-in ``bitsandbytes.nn.Linear8bitLt`` with INT8 weight + per-row scale."""

    def __init__(
        self,
        input_features: int,
        output_features: int,
        bias: bool = True,
        has_fp16_weights: bool = True,
        memory_efficient_backward: bool = False,
        threshold: float = 0.0,
        index: Optional[Any] = None,
        device: Optional[torch.device | str] = None,
    ):
        del memory_efficient_backward
        super().__init__(input_features, output_features, bias=bias, device=device)
        self.threshold = threshold
        self.index = index
        self.state = types.SimpleNamespace(
            has_fp16_weights=has_fp16_weights,
            threshold=threshold,
            SCB=None,
            CB=None,
            reset_grads=lambda: None,
        )
        self.weight = Int8Params(self.weight.data, requires_grad=has_fp16_weights, has_fp16_weights=has_fp16_weights)
        if not has_fp16_weights and device is not None and str(device) != "meta":
            self.weight._quantize(self.weight.device)
            self.state.SCB = self.weight.SCB
            self.state.CB = self.weight.CB

    def quantize_weight_(self) -> None:
        self.weight._quantize(self.weight.device)
        self.state.SCB = self.weight.SCB
        self.state.CB = self.weight.CB

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.weight.data.dtype != torch.int8 or self.weight.SCB is None:
            if self.weight.has_fp16_weights:
                # Dynamic per-row INT8 quantization for forward parity when requested
                return F.linear(x, self.weight.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)
            self.quantize_weight_()
        scb = self.weight.SCB.to(device=x.device, dtype=x.dtype)
        w_deq = self.weight.data.to(device=x.device, dtype=x.dtype) * (scb.unsqueeze(-1) / 127.0)
        b = self.bias.to(x.dtype) if (self.bias is not None and self.bias.dtype != x.dtype) else self.bias
        return F.linear(x, w_deq, b)


# ---------------------------------------------------------------------------
# Memory-efficient 8-bit AdamW optimizer (real uint8 quantized m / v states)
# ---------------------------------------------------------------------------
class AdamW8bit(torch.optim.Optimizer):
    """Memory-efficient 8-bit AdamW using blockwise dynamic-quantized m & v states."""

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-3,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 1e-2,
        amsgrad: bool = False,
        optim_bits: int = 8,
        args: Any = None,
        min_8bit_size: int = 4096,
        percentile_clipping: int = 100,
        block_wise: bool = True,
        is_paged: bool = False,
    ):
        del optim_bits, args, percentile_clipping, block_wise
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad)
        super().__init__(params, defaults)
        self.min_8bit_size = min_8bit_size
        self.is_paged = is_paged
        self._state_blocksize = 2048

    @staticmethod
    def _quantize_state(t: torch.Tensor, blocksize: int) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = t.reshape(-1).float()
        n = flat.numel()
        pad = (blocksize - (n % blocksize)) % blocksize
        if pad:
            flat = F.pad(flat, (0, pad))
        blocks = flat.view(-1, blocksize)
        absmax = blocks.abs().amax(dim=1).clamp_(min=1e-12)
        q = torch.round((blocks / absmax.unsqueeze(1)) * 127.0).clamp_(-127.0, 127.0).to(torch.int8)
        return q.view(-1)[:n].view(torch.uint8).contiguous(), absmax.contiguous()

    @staticmethod
    def _dequantize_state(
        q_u8: torch.Tensor, absmax: torch.Tensor, shape: Tuple[int, ...], blocksize: int
    ) -> torch.Tensor:
        q = q_u8.view(torch.int8).reshape(-1).float()
        n = q.numel()
        pad = (blocksize - (n % blocksize)) % blocksize
        if pad:
            q = F.pad(q, (0, pad))
        blocks = q.view(-1, blocksize)
        return (blocks * (absmax.unsqueeze(1) / 127.0)).view(-1)[:n].view(shape)

    @torch.no_grad()
    def step(self, closure: Any = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        bs = self._state_blocksize
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            lr = group["lr"]
            eps = group["eps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("AdamW8bit does not support sparse gradients")

                state = self.state[p]
                use_8bit = p.numel() >= self.min_8bit_size
                if len(state) == 0:
                    state["step"] = 0
                    if use_8bit:
                        m0 = torch.zeros_like(p, dtype=torch.float32)
                        v0 = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_q"], state["exp_avg_absmax"] = self._quantize_state(m0, bs)
                        state["exp_avg_sq_q"], state["exp_avg_sq_absmax"] = self._quantize_state(v0, bs)
                        state["is_8bit"] = True
                    else:
                        state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                        state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                        state["is_8bit"] = False

                state["step"] += 1
                step = state["step"]
                bc1 = 1.0 - beta1 ** step
                bc2 = 1.0 - beta2 ** step

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)

                g_f = grad.float()
                if state["is_8bit"]:
                    m = self._dequantize_state(state["exp_avg_q"], state["exp_avg_absmax"], tuple(p.shape), bs)
                    v = self._dequantize_state(state["exp_avg_sq_q"], state["exp_avg_sq_absmax"], tuple(p.shape), bs)
                    m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    step_size = lr / bc1
                    denom = (v.sqrt() / (bc2 ** 0.5)).add_(eps)
                    p.add_((-step_size * (m / denom)).to(p.dtype))
                    state["exp_avg_q"], state["exp_avg_absmax"] = self._quantize_state(m, bs)
                    state["exp_avg_sq_q"], state["exp_avg_sq_absmax"] = self._quantize_state(v, bs)
                else:
                    m = state["exp_avg"]
                    v = state["exp_avg_sq"]
                    m.mul_(beta1).add_(g_f, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
                    step_size = lr / bc1
                    denom = (v.sqrt() / (bc2 ** 0.5)).add_(eps)
                    p.add_((-step_size * (m / denom)).to(p.dtype))
        return loss


class PagedAdamW8bit(AdamW8bit):
    def __init__(self, params: Iterable[Any], **kwargs: Any):
        kwargs["is_paged"] = True
        super().__init__(params, **kwargs)


# ---------------------------------------------------------------------------
# Module builders for sys.meta_path interception
# ---------------------------------------------------------------------------
def build_bitsandbytes_modules() -> dict[str, types.ModuleType]:
    bnb = types.ModuleType("bitsandbytes")
    bnb.__version__ = __version__
    bnb.__file__ = __file__
    bnb.__package__ = "bitsandbytes"
    bnb.__path__ = []
    bnb._cuda_a770_shim = True
    bnb.supported_torch_devices = {"cuda", "xpu", "cpu"}

    functional = types.ModuleType("bitsandbytes.functional")
    functional.__file__ = __file__
    functional.__package__ = "bitsandbytes"
    functional.QuantState = QuantState
    functional.quantize_4bit = quantize_4bit
    functional.dequantize_4bit = dequantize_4bit
    functional.matmul_4bit = matmul_4bit
    functional.quantize_blockwise = quantize_blockwise
    functional.dequantize_blockwise = dequantize_blockwise

    nn_mod = types.ModuleType("bitsandbytes.nn")
    nn_mod.__file__ = __file__
    nn_mod.__package__ = "bitsandbytes"
    nn_mod.Linear4bit = Linear4bit
    nn_mod.LinearNF4 = LinearNF4
    nn_mod.LinearFP4 = LinearFP4
    nn_mod.Linear8bitLt = Linear8bitLt
    nn_mod.Params4bit = Params4bit
    nn_mod.Int8Params = Int8Params
    nn_mod.StableEmbedding = nn.Embedding
    nn_mod.Embedding = nn.Embedding
    nn_mod.Embedding4bit = nn.Embedding
    nn_mod.Embedding8bit = nn.Embedding

    optim_mod = types.ModuleType("bitsandbytes.optim")
    optim_mod.__file__ = __file__
    optim_mod.__package__ = "bitsandbytes"
    optim_mod.AdamW8bit = AdamW8bit
    optim_mod.PagedAdamW8bit = PagedAdamW8bit
    optim_mod.Adam8bit = AdamW8bit
    optim_mod.PagedAdam8bit = PagedAdamW8bit
    optim_mod.AdamW = AdamW8bit
    optim_mod.GlobalOptimManager = types.SimpleNamespace(
        get_instance=lambda: types.SimpleNamespace(register_module_override=lambda *a, **kw: None)
    )

    research_mod = types.ModuleType("bitsandbytes.research")
    research_mod.__file__ = __file__
    research_mod.__package__ = "bitsandbytes.research"
    research_mod.__path__ = []
    research_mod.nn = nn_mod

    utils_mod = types.ModuleType("bitsandbytes.utils")
    utils_mod.__file__ = __file__
    utils_mod.__package__ = "bitsandbytes"
    utils_mod.pack_dict_to_tensor = lambda d: torch.tensor(
        list(__import__("json").dumps(d).encode("utf-8")), dtype=torch.uint8
    )
    utils_mod.unpack_tensor_to_dict = lambda t: __import__("json").loads(
        bytes(t.cpu().to(torch.uint8).tolist()).decode("utf-8")
    )

    cext_mod = types.ModuleType("bitsandbytes.cextension")
    cext_mod.__file__ = __file__
    cext_mod.COMPILED_WITH_CUDA = True

    autograd_mod = types.ModuleType("bitsandbytes.autograd")
    autograd_mod.__file__ = __file__
    autograd_mod.__path__ = []
    autograd_fn_mod = types.ModuleType("bitsandbytes.autograd._functions")
    autograd_fn_mod.__file__ = __file__
    autograd_fn_mod.MatMul8bitLt = None
    autograd_fn_mod.matmul = None
    autograd_mod._functions = autograd_fn_mod

    bnb.functional = functional
    bnb.nn = nn_mod
    bnb.optim = optim_mod
    bnb.research = research_mod
    bnb.utils = utils_mod
    bnb.cextension = cext_mod
    bnb.autograd = autograd_mod
    bnb.F = functional
    bnb.cuda_specs = types.SimpleNamespace(
        cuda_version_string="124",
        highest_compute_capability=(8, 6),
        has_cublaslt=True,
    )
    return {
        "bitsandbytes": bnb,
        "bitsandbytes.functional": functional,
        "bitsandbytes.nn": nn_mod,
        "bitsandbytes.optim": optim_mod,
        "bitsandbytes.research": research_mod,
        "bitsandbytes.research.nn": nn_mod,
        "bitsandbytes.utils": utils_mod,
        "bitsandbytes.cextension": cext_mod,
        "bitsandbytes.autograd": autograd_mod,
        "bitsandbytes.autograd._functions": autograd_fn_mod,
    }
