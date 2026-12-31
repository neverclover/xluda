"""Offline DG2 shared local memory (SLM) checks and GEMM tile planning.

ROADMAP.md Phase 1 P1.3 covers the 64 KiB wall and cuFuncSetAttribute errors.
Intel Arc A770 (DG2) has 65536 bytes (64 KiB) of SLM per work-group. An
RTX 3090 (sm_86) can opt in to about 99 KiB (101376 bytes), so a tile built
for it can exceed DG2's limit. This module rejects excess requests and
suggests alternatives for kernels whose tile sizes the caller controls.
The checks run entirely on the CPU. A custom max_slm_bytes models a
different budget. All memory sizes are in bytes.

Public API
----------
validate_dynamic_slm_request(static_slm_bytes, requested_dynamic_slm_bytes, *,
    opt_in_slm_attr_value=None, max_slm_bytes=65536) -> dict
    Model setting MAX_DYNAMIC_SHARED_SIZE_BYTES, if given, then launching.
    Static SLM counts against the device limit in both steps. The launch
    must also respect the function's dynamic limit. Equality is legal.
    Results include ok, error_code, error_name, reason and total_slm_bytes
    (static plus requested dynamic, even on failure). Success adds
    remaining_slm_bytes and returns CUDA_SUCCESS (0). Exceeding a limit
    returns CUDA_ERROR_INVALID_VALUE (1), runtime cudaErrorInvalidValue (1).

compute_gemm_tile_slm_bytes(*, bm, bn, bk, dtype_bytes=2, stages=2,
    c_accum_bytes=4, store_c_in_slm=False, warps=4) -> int
    A/B buffers use stages * (bm * bk + bk * bn) * dtype_bytes.
    Add bm * bn * c_accum_bytes once if store_c_in_slm is True. Warps
    share these buffers. Tiles are positive multiples of 8, dtype_bytes
    is 1, 2 or 4, c_accum_bytes is 2 or 4, and stages and warps are positive.

plan_repacked_tiles(*, orig_bm, orig_bn, orig_bk, dtype_bytes=2, stages=2,
    m, n, k, max_slm_bytes=65536, candidate_tiles=None, allow_tail=True) -> dict
    Validate every supplied (bm, bn, bk) tuple even when the original
    fits. Invalid dimensions raise ValueError. Keep a fitting original
    unchanged. For replacements, None uses the built-in candidates and
    an empty list offers no alternatives. Keep stages and dtype fixed and
    omit the C buffer. Reject over-budget tiles and bk > max(k, 8).
    With allow_tail=False, exclude replacements that need M or N tail
    predication.
    tail_k independently marks a partial K step, including k < 8 and bk = 8.
    Ranking uses a deterministic heuristic without measuring performance.

        waves = ceil(m / bm) * ceil(n / bn)
        k_iters = ceil(k / bk)
        key = (0 if m % bm == 0 and n % bn == 0 else 1,
               waves, k_iters, -(bm * bn), bk)

    Sort ascending, preserving input order for ties. The result reports
    original_fits, original_slm_bytes, max_slm_bytes, candidates and selected
    (original dimensions or best replacement). No feasible replacement
    gives ok=False, selected=None and an empty candidate list.

Invalid arguments raise ValueError. Byte budgets and requests are nonnegative
integers, m, n and k are positive integers, and bool is never a valid integer.

Examples
--------
>>> plan = plan_repacked_tiles(orig_bm=128, orig_bn=128, orig_bk=64,
...                            stages=4, m=4096, n=4096, k=4096)
>>> plan["original_slm_bytes"], plan["selected"]["bk"], plan["selected"]["slm_bytes"]
(131072, 32, 65536)

Use the same 32 KiB budget for planning and launch validation. Here the
entire tile is dynamic, so the static allocation is zero.

>>> budget = 32768
>>> plan = plan_repacked_tiles(orig_bm=128, orig_bn=128, orig_bk=32, stages=4,
...                            m=4096, n=4096, k=4096, max_slm_bytes=budget,
...                            allow_tail=False)
>>> tile = plan["selected"]
>>> tile["bm"], tile["bn"], tile["bk"], tile["slm_bytes"]
(64, 64, 32, 32768)
>>> launch = validate_dynamic_slm_request(0, tile["slm_bytes"],
...                                       opt_in_slm_attr_value=budget,
...                                       max_slm_bytes=budget)
>>> launch["ok"], launch["remaining_slm_bytes"]
(True, 0)

CPU tests from the repository root
----------------------------------
Run the complete suite, the boundary cases alone, or the examples.

    python -B -m unittest discover -s tests/runtime_reliability -p "test_slm_tile_planner.py" -v
    python -B -m unittest discover -s tests/runtime_reliability -k SlmBoundaryTests -v
    python -B -m doctest tools/slm_tile_planner.py
"""

DG2_MAX_SLM_BYTES = 65536
RTX_3090_OPT_IN_SLM_BYTES = 99 * 1024
CUDA_ERROR_INVALID_VALUE = 1
CUDA_SUCCESS = 0

_DEFAULT_TILES = (
    (128, 128, 32),
    (128, 64, 32),
    (64, 128, 32),
    (64, 64, 32),
    (64, 64, 64),
    (32, 64, 32),
    (32, 32, 32),
    (64, 32, 16),
    (32, 32, 16),
)


def _check_int(name: str, value: int, minimum: int = 0) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def validate_dynamic_slm_request(
    static_slm_bytes: int,
    requested_dynamic_slm_bytes: int,
    *,
    opt_in_slm_attr_value: int | None = None,
    max_slm_bytes: int = DG2_MAX_SLM_BYTES,
) -> dict:
    """Check the attribute before the launch, retaining the launch total for diagnostics."""
    _check_int("static_slm_bytes", static_slm_bytes)
    _check_int("requested_dynamic_slm_bytes", requested_dynamic_slm_bytes)
    _check_int("max_slm_bytes", max_slm_bytes)
    total = static_slm_bytes + requested_dynamic_slm_bytes

    def invalid(reason: str) -> dict:
        return {
            "ok": False,
            "error_code": CUDA_ERROR_INVALID_VALUE,
            "error_name": "CUDA_ERROR_INVALID_VALUE",
            "total_slm_bytes": total,
            "reason": reason,
        }

    if opt_in_slm_attr_value is not None:
        _check_int("opt_in_slm_attr_value", opt_in_slm_attr_value)
        if opt_in_slm_attr_value > max_slm_bytes:
            return invalid("attr_value_exceeds_device_max_slm")
        if static_slm_bytes + opt_in_slm_attr_value > max_slm_bytes:
            return invalid("static_plus_attr_exceeds_device_max_slm")
        if requested_dynamic_slm_bytes > opt_in_slm_attr_value:
            return invalid("launch_smem_exceeds_func_attribute")

    if requested_dynamic_slm_bytes > max_slm_bytes:
        return invalid("dynamic_slm_exceeds_device_max_slm")
    if total > max_slm_bytes:
        return invalid("total_slm_exceeds_device_max_slm")
    return {
        "ok": True,
        "error_code": CUDA_SUCCESS,
        "error_name": "CUDA_SUCCESS",
        "total_slm_bytes": total,
        "remaining_slm_bytes": max_slm_bytes - total,
        "reason": "ok",
    }


def compute_gemm_tile_slm_bytes(
    *,
    bm: int,
    bn: int,
    bk: int,
    dtype_bytes: int = 2,
    stages: int = 2,
    c_accum_bytes: int = 4,
    store_c_in_slm: bool = False,
    warps: int = 4,
) -> int:
    """Estimate stages * (bm * bk + bk * bn) * dtype_bytes plus optional C storage."""
    for name, size in (("bm", bm), ("bn", bn), ("bk", bk)):
        _check_int(name, size, 1)
        if size % 8:
            raise ValueError(f"{name} must be a multiple of 8")
    _check_int("stages", stages, 1)
    _check_int("warps", warps, 1)
    _check_int("dtype_bytes", dtype_bytes)
    _check_int("c_accum_bytes", c_accum_bytes)
    if dtype_bytes not in (1, 2, 4):
        raise ValueError("dtype_bytes must be 1, 2 or 4")
    if c_accum_bytes not in (2, 4):
        raise ValueError("c_accum_bytes must be 2 or 4")
    if not isinstance(store_c_in_slm, bool):
        raise ValueError("store_c_in_slm must be a bool")

    total = stages * (bm * bk + bk * bn) * dtype_bytes
    if store_c_in_slm:
        total += bm * bn * c_accum_bytes
    return total


def _tile_rank(tile: dict) -> tuple[int, int, int, int, int]:
    return (
        int(tile["needs_tail_predication"]),
        tile["waves"],
        tile["k_iters"],
        -(tile["bm"] * tile["bn"]),
        tile["bk"],
    )


def plan_repacked_tiles(
    *,
    orig_bm: int,
    orig_bn: int,
    orig_bk: int,
    dtype_bytes: int = 2,
    stages: int = 2,
    m: int,
    n: int,
    k: int,
    max_slm_bytes: int = DG2_MAX_SLM_BYTES,
    candidate_tiles: list[tuple[int, int, int]] | None = None,
    allow_tail: bool = True,
) -> dict:
    """Keep a fitting tile or rank feasible replacements using integer ceiling division."""
    original_slm = compute_gemm_tile_slm_bytes(
        bm=orig_bm, bn=orig_bn, bk=orig_bk, dtype_bytes=dtype_bytes, stages=stages
    )
    _check_int("m", m, 1)
    _check_int("n", n, 1)
    _check_int("k", k, 1)
    _check_int("max_slm_bytes", max_slm_bytes)
    if not isinstance(allow_tail, bool):
        raise ValueError("allow_tail must be a bool")

    def describe(bm: int, bn: int, bk: int, slm_bytes: int) -> dict:
        return {
            "bm": bm,
            "bn": bn,
            "bk": bk,
            "slm_bytes": slm_bytes,
            "waves": ((m + bm - 1) // bm) * ((n + bn - 1) // bn),
            "k_iters": (k + bk - 1) // bk,
            "needs_tail_predication": m % bm != 0 or n % bn != 0,
            "tail_k": k % bk != 0,
        }

    original_fits = original_slm <= max_slm_bytes
    plan = {
        "original_fits": original_fits,
        "original_slm_bytes": original_slm,
        "max_slm_bytes": max_slm_bytes,
    }

    # Always validate caller-supplied tiles, even if no replacement is needed.
    if candidate_tiles is None:
        tiles = () if original_fits else _DEFAULT_TILES
    elif isinstance(candidate_tiles, list):
        tiles = candidate_tiles
    else:
        raise ValueError("candidate_tiles must be a list of (bm, bn, bk) tuples or None")

    candidates = []
    for index, tile in enumerate(tiles):
        if not isinstance(tile, tuple) or len(tile) != 3:
            raise ValueError(f"candidate_tiles[{index}] must be a (bm, bn, bk) tuple")
        bm, bn, bk = tile
        slm_bytes = compute_gemm_tile_slm_bytes(
            bm=bm, bn=bn, bk=bk, dtype_bytes=dtype_bytes, stages=stages
        )
        if original_fits or slm_bytes > max_slm_bytes or bk > max(k, 8):
            continue
        candidate = describe(bm, bn, bk, slm_bytes)
        if candidate["needs_tail_predication"] and not allow_tail:
            continue
        candidates.append(candidate)

    if original_fits:
        return {
            **plan,
            "ok": True,
            "selected": {"bm": orig_bm, "bn": orig_bn, "bk": orig_bk},
            "candidates": [describe(orig_bm, orig_bn, orig_bk, original_slm)],
        }

    candidates.sort(key=_tile_rank)
    return {
        **plan,
        "ok": bool(candidates),
        "selected": candidates[0] if candidates else None,
        "candidates": candidates,
    }
