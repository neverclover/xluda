"""Plan a paged KV cache offline for an Arc A770 with 16 GiB by default.

All sizes are integer bytes. Each token stores both K and V, for a total
of 2 * num_layers * num_kv_heads * head_dim elements. Int4 packs two
elements per byte, so a payload of n elements takes (n + 1) // 2 bytes.
The 0.5 in DTYPE_BYTES describes the format only.

Pass whole pages to paged_pool_bytes. For a single sequence of length L,
request (L + block_size - 1) // block_size pages. With scale accounting
enabled, int8 and int4 add one FP16 scale per group, including a partial
group at the end of each page. For E combined K and V elements per page
and group size G, the pool adds num_pages * 2 * ((E + G - 1) // G) bytes.
The budget planner and dtype comparison always include these scales with
G = 32. The raw pool calculator defaults to payload bytes alone.

plan_context_budget reserves weights, activations and runtime storage,
then allocates as many whole pages as fit. If fixed costs exceed VRAM,
the KV budget is zero and physical accounting saturates at total VRAM.
The requested weights_bytes is preserved even if the model cannot fit.
The optional batch probes this pool in order. Each sequence rounds up
independently, so unused slots on its last page cannot serve another
sequence. Dividing capacity by the average length misses this waste.
Admission stops when pages run out or the next complete sequence cannot
fit. The batch does not resize the pool.

compare_kv_dtypes returns one dtype name in recommendations. Choose the
highest precision meeting min_tokens_target, preferring native bf16 on
the A770 over fp16 at the same precision, then int8 and finally int4.
The default target of zero selects bf16. If the target is unreachable,
choose the largest capacity, break ties in the same order and warn.

Examples
--------
>>> model = dict(num_layers=32, num_kv_heads=8, head_dim=128, weights_bytes=8 * 1024**3)
>>> plan = plan_context_budget(**model, target_batch_tokens=[17, 1, 31])
>>> plan["max_tokens"], plan["sequence_admission"]["total_pages_used"]
(57344, 5)
>>> compare_kv_dtypes(**model, min_tokens_target=65536)["recommendations"]
['int8']

Use paged_pool_bytes to model a custom scale group size. Here each page
holds 66 int4 elements and needs two FP16 scales, including the tail.

>>> pool = paged_pool_bytes(num_layers=1, num_kv_heads=1, head_dim=1,
...                         num_pages=3, block_size=33, dtype="int4",
...                         include_scale_overhead=True, scale_group_size=64)
>>> pool["kv_bytes"], pool["scale_overhead_bytes"], pool["total_bytes"]
(99, 12, 111)

Omitting target_batch_tokens skips admission. An explicit empty list
requests an admission report with all pages still available.

>>> empty = plan_context_budget(**model, target_batch_tokens=[])
>>> empty["sequence_admission"]["remaining_pages"] == empty["max_pages"]
True

CPU tests
---------
From the repository root, run the examples and the full planner suite.
Append -k BudgetBoundaryTests to the unittest command for the scale,
empty input, weight monotonicity and precision tie checks alone.

    python -B -m doctest tools/kv_budget_planner.py
    python -B -m unittest discover -s tests/runtime_reliability -p test_kv_budget_planner.py -v
"""

DTYPE_BYTES = {"fp32": 4, "fp16": 2, "bf16": 2, "int8": 1, "fp8": 1, "int4": 0.5}

_PRECISION_ORDER = ("bf16", "fp16", "int8", "int4")
_POLICY = (
    "Choose the first dtype meeting min_tokens_target in order bf16, fp16, int8, int4. "
    "Prefer native bf16 over fp16 on A770. If none fit, warn and choose the largest "
    "max_tokens, breaking ties in the same order."
)


def _check_int(name: str, value: int, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _elements_per_token(num_layers: int, num_kv_heads: int, head_dim: int) -> int:
    _check_int("num_layers", num_layers, 1)
    _check_int("num_kv_heads", num_kv_heads, 1)
    _check_int("head_dim", head_dim, 1)
    return 2 * num_layers * num_kv_heads * head_dim


def _packed_bytes(numel: int, dtype: str) -> int:
    if not isinstance(dtype, str) or dtype not in DTYPE_BYTES:
        raise ValueError("unsupported KV dtype")
    if dtype == "int4":
        return (numel + 1) // 2
    return numel * DTYPE_BYTES[dtype]


def kv_cache_bytes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    total_tokens: int,
    dtype: str = "bf16",
) -> int:
    """Return the unpadded K and V payload size, excluding scales."""
    _check_int("total_tokens", total_tokens)
    numel = _elements_per_token(num_layers, num_kv_heads, head_dim) * total_tokens
    return _packed_bytes(numel, dtype)


def paged_pool_bytes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    num_pages: int,
    block_size: int,
    dtype: str = "bf16",
    include_scale_overhead: bool = False,
    scale_group_size: int = 32,
) -> dict:
    """Size a pool of independently allocated pages, including any partial groups."""
    _check_int("num_pages", num_pages)
    _check_int("block_size", block_size, 1)
    _check_int("scale_group_size", scale_group_size, 1)
    if not isinstance(include_scale_overhead, bool):
        raise ValueError("include_scale_overhead must be a bool")

    page_elements = _elements_per_token(num_layers, num_kv_heads, head_dim) * block_size
    kv_bytes = num_pages * _packed_bytes(page_elements, dtype)
    scale_bytes = 0
    if include_scale_overhead and dtype in ("int8", "int4"):
        groups_per_page = (page_elements + scale_group_size - 1) // scale_group_size
        scale_bytes = num_pages * groups_per_page * 2
    return {
        "num_pages": num_pages,
        "block_size": block_size,
        "padded_tokens_capacity": num_pages * block_size,
        "kv_bytes": kv_bytes,
        "scale_overhead_bytes": scale_bytes,
        "total_bytes": kv_bytes + scale_bytes,
    }


def _admit_sequences(lengths: list[int], max_pages: int, block_size: int) -> dict:
    if not isinstance(lengths, list):
        raise ValueError("target_batch_tokens must be a list")
    # Validate even entries beyond the first sequence that cannot fit.
    for i, length in enumerate(lengths):
        _check_int(f"target_batch_tokens[{i}]", length)

    remaining = max_pages
    served = 0
    tokens = 0
    for length in lengths:
        required = (length + block_size - 1) // block_size
        if remaining == 0 or required > remaining:
            break
        remaining -= required
        served += 1
        tokens += length
    return {
        "served_sequences": served,
        "dropped_sequences": len(lengths) - served,
        "total_pages_used": max_pages - remaining,
        "remaining_pages": remaining,
        "total_tokens_served": tokens,
    }


def plan_context_budget(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    weights_bytes: int,
    vram_total_bytes: int = 16 * 1024**3,
    activation_reserve_bytes: int = 512 * 1024**2,
    runtime_reserve_bytes: int = 512 * 1024**2,
    dtype: str = "bf16",
    block_size: int = 16,
    target_batch_tokens: list[int] | None = None,
) -> dict:
    """Return the largest whole-page pool and optional ordered batch admission."""
    _check_int("weights_bytes", weights_bytes)
    _check_int("vram_total_bytes", vram_total_bytes)
    _check_int("activation_reserve_bytes", activation_reserve_bytes)
    _check_int("runtime_reserve_bytes", runtime_reserve_bytes)
    fixed_bytes = weights_bytes + activation_reserve_bytes + runtime_reserve_bytes
    kv_budget = max(0, vram_total_bytes - fixed_bytes)
    bytes_per_page = paged_pool_bytes(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        num_pages=1,
        block_size=block_size,
        dtype=dtype,
        include_scale_overhead=True,
    )["total_bytes"]
    max_pages = kv_budget // bytes_per_page
    max_tokens = max_pages * block_size
    admission = None
    if target_batch_tokens is not None:
        admission = _admit_sequences(target_batch_tokens, max_pages, block_size)

    resident_fixed = min(fixed_bytes, vram_total_bytes)
    return {
        "kv_budget_bytes": kv_budget,
        "bytes_per_page": bytes_per_page,
        "max_pages": max_pages,
        "max_tokens": max_tokens,
        "dtype": dtype,
        "block_size": block_size,
        "weights_bytes": weights_bytes,
        "fits_single_128k": max_tokens >= 131072,
        "sequence_admission": admission,
        "total_vram_accounted_bytes": resident_fixed + max_pages * bytes_per_page,
    }


def compare_kv_dtypes(
    *,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    weights_bytes: int,
    vram_total_bytes: int = 16 * 1024**3,
    activation_reserve_bytes: int = 512 * 1024**2,
    runtime_reserve_bytes: int = 512 * 1024**2,
    block_size: int = 16,
    min_tokens_target: int = 0,
) -> dict:
    """Recommend the highest precision that fits, warning on a capacity fallback."""
    _check_int("min_tokens_target", min_tokens_target)
    options = {
        dtype: plan_context_budget(
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            weights_bytes=weights_bytes,
            vram_total_bytes=vram_total_bytes,
            activation_reserve_bytes=activation_reserve_bytes,
            runtime_reserve_bytes=runtime_reserve_bytes,
            block_size=block_size,
            dtype=dtype,
        )
        for dtype in _PRECISION_ORDER
    }
    warnings = []
    for dtype, plan in options.items():
        if plan["max_tokens"] >= min_tokens_target:
            selected = dtype
            break
    else:
        selected = max(options, key=lambda dtype: options[dtype]["max_tokens"])
        warnings.append("target_context_exceeds_capacity_best_effort_largest_cache")
    return {
        "options": options,
        "recommendations": [selected],
        "recommendation_policy": _POLICY,
        "warnings": warnings,
    }
