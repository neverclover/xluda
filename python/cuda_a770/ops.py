"""Inference operators for torch.compile and eager PyTorch.

Each operator keeps the Level Zero launcher and its PyTorch fallback inside
one dispatcher call. Import the module once before eager or compiled use::

    import torch
    import cuda_a770.ops

    packed = torch.randn(8, 256, device="xpu", dtype=torch.float16)
    activated = torch.ops.xluda.swiglu(packed)  # [8, 128]
    writes = cuda_a770.ops.get_ops_summary()["mutates_args"]

* swiglu takes packed [..., 2 * cols] (gate followed by value) and returns
  [..., cols]. BF16 tries FastDispatch.swiglu and esimd_l0.try_swiglu self-written
  opt stem on measured envelopes; FP16 uses try_silu_and_mul. The fallback uses
  FP32 arithmetic and restores the input dtype.
* rmsnorm normalizes the last dimension with one weight per column.
* rope_packed rotates all D channels of [tokens, heads, D] Q and K. The
  head counts may differ. indptr holds batch boundaries and offsets holds
  a scalar or one start position per sequence, on CPU or the input device.
* kv_append_paged writes [B, sk_new, heads, D] K and V through block_table
  into [pages, page_size, heads, D] caches. Only these two caches mutate.
  The returned int32 [B] lengths are on seq_lens.device. Callers supply
  valid, non-overlapping slots for all appended tokens.

* layernorm normalizes the last dimension (weight and bias optional). ESIMD
  fast path handles contiguous XPU input with cols % 8 == 0 (FP16 requires weight).
* softmax computes softmax along dim (ESIMD fast path on last dim for FP16/BF16).
* linear computes x @ weight.T for x [..., K] and weight [M, K]. ESIMD GEMV
  fast path handles contiguous inference input with batch rows 1..4 and K % 8 == 0.
* Fast dispatch: rmsnorm/layernorm/softmax/linear try FastDispatch first (when
  CUDA_A770_OPS_FAST_DISPATCH is not '0', read once per process), then fall
  back to the original esimd_l0 try_* whitelist wrapper, then the PyTorch
  reference formula. Switch FastDispatch off by setting it to '0' before import.
* paged_decode runs single-token paged KV decode for q [B, H_q, D] and CSR page
  metadata (indptr, indices, last_page_len). scale <= 0 means 1/sqrt(D).
  Caches and metadata tensors are never mutated.

Fake implementations infer metadata without launching kernels. In particular,
pointwise fallbacks on transposed inputs can produce non-contiguous outputs.

Run tests/esimd_bridge/test_xluda_custom_ops.py with the XPU Python from the
repository root, under gpu_lock.py (--wait-timeout 1800 --cmd-timeout 600).
On Windows, initialize vcvars64.bat and match Triton's SYCL runtime to PyTorch
for the Inductor probe. The suite checks eager and compiled cache writes,
multi-page appends, repeated decoding and fake layouts.
"""

import os
import threading
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .shims import esimd_l0, flashinfer_shim

_FD_LOCK = threading.Lock()
_FAST_DISPATCH = None
_FAST_DISPATCH_TRIED = False
_OPS_FD_ENABLED = os.environ.get("CUDA_A770_OPS_FAST_DISPATCH", "1") != "0"


def _get_fast_dispatch():
    global _FAST_DISPATCH, _FAST_DISPATCH_TRIED
    if _FAST_DISPATCH_TRIED:
        return _FAST_DISPATCH
    with _FD_LOCK:
        if _FAST_DISPATCH_TRIED:
            return _FAST_DISPATCH
        try:
            from .shims import esimd_fastpath_lab
            _FAST_DISPATCH = esimd_fastpath_lab.FastDispatch(esimd_l0, enable_ln_opt=True, enable_gemv_opt=True)
        except Exception:
            _FAST_DISPATCH = None
        _FAST_DISPATCH_TRIED = True
    return _FAST_DISPATCH


@torch.library.custom_op("xluda::swiglu", mutates_args=[])
def swiglu(x: Tensor) -> Tensor:
    if x.ndim == 0 or x.shape[-1] % 2:
        raise ValueError("swiglu expects an even last dimension")
    if x.device.type == "xpu":
        if _OPS_FD_ENABLED and x.dtype == torch.bfloat16:
            fd = _get_fast_dispatch()
            if fd is not None:
                out = fd.swiglu(x)
                if out is not None:
                    return out
        out = esimd_l0.try_swiglu(x)
        if out is not None:
            return out
        if out is not None:
            return out

    cols = x.shape[-1] // 2
    return (F.silu(x[..., :cols].float()) * x[..., cols:].float()).to(x.dtype)


@torch.library.register_fake("xluda::swiglu")
def _swiglu_fake(x: Tensor) -> Tensor:
    # The pointwise result follows the dimension order of the gate slice.
    return torch.empty_like(x[..., : x.shape[-1] // 2])


@torch.library.custom_op("xluda::rmsnorm", mutates_args=[])
def rmsnorm(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    if weight.shape != x.shape[-1:] or x.ndim == 0:
        raise ValueError("rmsnorm expects one weight per column")
    if x.device.type == "xpu" and weight.device == x.device:
        if _OPS_FD_ENABLED:
            fd = _get_fast_dispatch()
            if fd is not None:
                out = fd.rmsnorm(x, weight, eps)
                if out is not None:
                    return out
        out = esimd_l0.try_rmsnorm(x, weight, eps)
        if out is not None:
            return out

    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rstd * weight.float()).to(x.dtype)


@torch.library.register_fake("xluda::rmsnorm")
def _rmsnorm_fake(x: Tensor, weight: Tensor, eps: float = 1e-6) -> Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("xluda::rope_packed", mutates_args=[])
def rope_packed(
    q: Tensor,
    k: Tensor,
    indptr: Tensor,
    offsets: Tensor,
    interleave: bool = False,
    rope_scale: float = 1.0,
    rope_theta: float = 10000.0,
) -> tuple[Tensor, Tensor]:
    if q.device != k.device:
        raise ValueError("rope_packed expects Q and K on the same device")
    out = esimd_l0.try_apply_rope(
        q, k, indptr, offsets, rotary_dim=None, interleave=interleave,
        rope_scale=rope_scale, rope_theta=rope_theta,
    )
    if out is not None:
        return out

    # Share the FP32 angles between Q and K, as in flashinfer_shim.apply_rope.
    dim = q.shape[-1]
    half = dim // 2
    pos = flashinfer_shim._positions_from_indptr(indptr, offsets, q.shape[0], q.device)
    powers = torch.arange(half, device=q.device, dtype=torch.float32) / float(half)
    inv_freq = 1.0 / (rope_theta ** powers)
    freqs = torch.outer(pos.float() / rope_scale, inv_freq)
    cos, sin = freqs.cos(), freqs.sin()
    return (
        flashinfer_shim._rotate_with_cos_sin(q, cos, sin, interleave, dim),
        flashinfer_shim._rotate_with_cos_sin(k, cos, sin, interleave, dim),
    )


@torch.library.register_fake("xluda::rope_packed")
def _rope_packed_fake(
    q: Tensor,
    k: Tensor,
    indptr: Tensor,
    offsets: Tensor,
    interleave: bool = False,
    rope_scale: float = 1.0,
    rope_theta: float = 10000.0,
) -> tuple[Tensor, Tensor]:
    return q.new_empty(q.shape), k.new_empty(k.shape)


# In torch 2.8 schema inference maps Python int to SymInt. Keep sk_new an int.
@torch.library.custom_op(
    "xluda::kv_append_paged",
    mutates_args=["k_cache", "v_cache"],
    schema="(Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor k_new, Tensor v_new, "
           "Tensor block_table, Tensor seq_lens, int sk_new=1) -> Tensor",
)
def kv_append_paged(
    k_cache: Tensor,
    v_cache: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    sk_new: int = 1,
) -> Tensor:
    if k_new.shape[1] != sk_new or v_new.shape != k_new.shape:
        raise ValueError("expected matching K and V with sk_new tokens per sequence")
    after = esimd_l0.try_kv_append_paged(
        k_cache, v_cache, k_new, v_new, block_table, seq_lens, sk_new
    )
    if after is not None:
        return after

    device = k_cache.device
    starts = seq_lens.to(device=device, dtype=torch.long)
    pos = starts.unsqueeze(1) + torch.arange(sk_new, device=device, dtype=torch.long)
    block_size = k_cache.shape[1]
    table = block_table.to(device=device, dtype=torch.long)
    phys_blk = table.gather(1, pos // block_size)
    blk_offset = pos % block_size
    k_cache[phys_blk, blk_offset] = k_new.to(k_cache.dtype)
    v_cache[phys_blk, blk_offset] = v_new.to(v_cache.dtype)
    return seq_lens.to(torch.int32) + sk_new


@torch.library.register_fake("xluda::kv_append_paged")
def _kv_append_paged_fake(
    k_cache: Tensor,
    v_cache: Tensor,
    k_new: Tensor,
    v_new: Tensor,
    block_table: Tensor,
    seq_lens: Tensor,
    sk_new: int = 1,
) -> Tensor:
    return seq_lens.new_empty(seq_lens.shape, dtype=torch.int32)


@torch.library.custom_op("xluda::layernorm", mutates_args=[])
def layernorm(
    x: Tensor,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> Tensor:
    if x.ndim == 0:
        raise ValueError("layernorm expects at least 1D input")
    cols = int(x.shape[-1])
    for name, p in (("weight", weight), ("bias", bias)):
        if p is not None and (tuple(p.shape) != (cols,) or p.device != x.device):
            raise ValueError(f"layernorm {name} must have shape ({cols},) on the input device")
    if x.device.type == "xpu":
        if _OPS_FD_ENABLED:
            fd = _get_fast_dispatch()
            if fd is not None:
                out = fd.layernorm(x, weight, bias, eps)
                if out is not None:
                    return out
        out = esimd_l0.try_layernorm(x, weight, bias, eps)
        if out is not None:
            return out

    xf = x.float()
    mean = xf.mean(dim=-1, keepdim=True)
    var = (xf - mean).square().mean(dim=-1, keepdim=True)
    y = (xf - mean) * torch.rsqrt(var + eps)
    if weight is not None:
        y = y * weight.float()
    if bias is not None:
        y = y + bias.float()
    return y.to(x.dtype)


@torch.library.register_fake("xluda::layernorm")
def _layernorm_fake(
    x: Tensor,
    weight: Optional[Tensor] = None,
    bias: Optional[Tensor] = None,
    eps: float = 1e-5,
) -> Tensor:
    return x.new_empty(x.shape)


@torch.library.custom_op("xluda::softmax", mutates_args=[])
def softmax(x: Tensor, dim: int = -1) -> Tensor:
    if x.ndim == 0:
        raise ValueError("softmax expects at least 1D input")
    nd = x.ndim
    if not (-nd <= dim < nd):
        raise IndexError(f"dim {dim} out of range for {nd}D tensor")
    if x.device.type == "xpu":
        if _OPS_FD_ENABLED:
            fd = _get_fast_dispatch()
            if fd is not None:
                out = fd.softmax(x, dim)
                if out is not None:
                    return out
        out = esimd_l0.try_softmax(x, dim)
        if out is not None:
            return out
    return torch.softmax(x.float(), dim=dim).to(x.dtype)


@torch.library.register_fake("xluda::softmax")
def _softmax_fake(x: Tensor, dim: int = -1) -> Tensor:
    return x.new_empty(x.shape)


@torch.library.custom_op("xluda::linear", mutates_args=[])
def linear(x: Tensor, weight: Tensor) -> Tensor:
    if x.ndim == 0 or weight.ndim != 2 or int(x.shape[-1]) != int(weight.shape[1]):
        raise ValueError("linear expects x [..., K] and weight [M, K] with matching K")
    if x.device.type == "xpu" and weight.device == x.device:
        if _OPS_FD_ENABLED:
            fd = _get_fast_dispatch()
            if fd is not None:
                out = fd.linear(x, weight)
                if out is not None:
                    return out
        out = esimd_l0.try_gemv(weight, x)
        if out is not None:
            return out
    return F.linear(x, weight)


@torch.library.register_fake("xluda::linear")
def _linear_fake(x: Tensor, weight: Tensor) -> Tensor:
    return x.new_empty((*x.shape[:-1], int(weight.shape[0])))


@torch.library.custom_op("xluda::paged_decode", mutates_args=[])
def paged_decode(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    indptr: Tensor,
    indices: Tensor,
    last_page_len: Tensor,
    page_size: int = 16,
    kv_layout: str = "NHD",
    scale: float = 0.0,
) -> Tensor:
    layout = str(kv_layout).upper()
    if layout not in ("NHD", "HND"):
        raise ValueError("kv_layout must be 'NHD' or 'HND'")
    if q.ndim != 3 or int(page_size) <= 0:
        raise ValueError("paged_decode expects q [B, H_q, D] and page_size > 0")
    b, hq, d = int(q.shape[0]), int(q.shape[1]), int(q.shape[2])
    scale_f = (d ** -0.5) if float(scale) <= 0.0 else float(scale)
    if q.device.type == "xpu":
        out = esimd_l0.try_paged_sdpa_decode(
            q, k_cache, v_cache, indptr, indices, last_page_len,
            int(page_size), layout, scale_f, pos_encoding_mode="NONE",
        )
        if out is not None:
            return out

    k_seq, v_seq, seq_lens, max_sk = flashinfer_shim._gather_paged_kv_for_batch(
        k_cache, v_cache, indptr, indices, last_page_len,
        int(page_size), layout, q.device,
    )
    if max_sk == 0:
        return torch.zeros_like(q)
    col = torch.arange(max_sk, device=q.device, dtype=torch.long).view(1, 1, 1, max_sk)
    valid = col < seq_lens.view(b, 1, 1, 1)
    res = flashinfer_shim._core_attention_bhsd(
        q.unsqueeze(2), k_seq, v_seq, causal=False, sm_scale=scale_f, custom_mask=valid,
    )
    return res.squeeze(2).contiguous()


@torch.library.register_fake("xluda::paged_decode")
def _paged_decode_fake(
    q: Tensor,
    k_cache: Tensor,
    v_cache: Tensor,
    indptr: Tensor,
    indices: Tensor,
    last_page_len: Tensor,
    page_size: int = 16,
    kv_layout: str = "NHD",
    scale: float = 0.0,
) -> Tensor:
    return q.new_empty(q.shape)


def get_ops_summary() -> dict:
    """Return a fresh snapshot of the names and writes visible to the dispatcher."""
    writes = {}
    for name in (
        "swiglu", "rmsnorm", "rope_packed", "kv_append_paged",
        "layernorm", "softmax", "linear", "paged_decode",
    ):
        schema = getattr(torch.ops.xluda, name).default._schema
        writes[schema.name] = [
            arg.name for arg in schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        ]
    return {"ops": list(writes), "mutates_args": writes}
