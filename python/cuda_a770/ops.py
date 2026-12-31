"""Inference operators for torch.compile and eager PyTorch.

Each operator keeps the Level Zero launcher and its PyTorch fallback inside
one dispatcher call. Import the module once before eager or compiled use::

    import torch
    import cuda_a770.ops

    packed = torch.randn(8, 256, device="xpu", dtype=torch.float16)
    activated = torch.ops.xluda.swiglu(packed)  # [8, 128]
    writes = cuda_a770.ops.get_ops_summary()["mutates_args"]

* swiglu takes packed [..., 2 * cols] (gate followed by value) and returns
  [..., cols]. ESIMD treats the leading dimensions of contiguous FP16 input
  as rows. The fallback uses FP32 arithmetic and restores the input dtype.
* rmsnorm normalizes the last dimension with one weight per column.
* rope_packed rotates all D channels of [tokens, heads, D] Q and K. The
  head counts may differ. indptr holds batch boundaries and offsets holds
  a scalar or one start position per sequence, on CPU or the input device.
* kv_append_paged writes [B, sk_new, heads, D] K and V through block_table
  into [pages, page_size, heads, D] caches. Only these two caches mutate.
  The returned int32 [B] lengths are on seq_lens.device. Callers supply
  valid, non-overlapping slots for all appended tokens.

Fake implementations infer metadata without launching kernels. In particular,
pointwise fallbacks on transposed inputs can produce non-contiguous outputs.

Run tests/esimd_bridge/test_xluda_custom_ops.py with the XPU Python from the
repository root, under gpu_lock.py (--wait-timeout 1800 --cmd-timeout 600).
On Windows, initialize vcvars64.bat and match Triton's SYCL runtime to PyTorch
for the Inductor probe. The suite checks eager and compiled cache writes,
multi-page appends, repeated decoding and fake layouts.
"""

import torch
import torch.nn.functional as F
from torch import Tensor

from .shims import esimd_l0, flashinfer_shim


@torch.library.custom_op("xluda::swiglu", mutates_args=[])
def swiglu(x: Tensor) -> Tensor:
    if x.ndim == 0 or x.shape[-1] % 2:
        raise ValueError("swiglu expects an even last dimension")
    if x.device.type == "xpu":
        out = esimd_l0.try_silu_and_mul(x)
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


def get_ops_summary() -> dict:
    """Return a fresh snapshot of the names and writes visible to the dispatcher."""
    writes = {}
    for name in ("swiglu", "rmsnorm", "rope_packed", "kv_append_paged"):
        schema = getattr(torch.ops.xluda, name).default._schema
        writes[schema.name] = [
            arg.name for arg in schema.arguments
            if arg.alias_info is not None and arg.alias_info.is_write
        ]
    return {"ops": list(writes), "mutates_args": writes}
