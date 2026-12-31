"""Filter and rank XMX dpas GEMM tiles for DG2 using CPU-only arithmetic.

ROADMAP.md Track 2B (XMX dpas GEMM) and Principle 4 (DG2 ISA discipline)
motivate this preselection step. A770 is Xe-HPG (DG2). Its SLM limit is
65536 B (64 KiB), so large Battlemage (BMG) tiles need a fresh feasibility
check. A full ACM-G10 has 512 EUs. This module estimates scheduling costs
only. Final selection requires measurements with tools/tune_esimd_kernels.py
in a checkout providing that tuner.

Public API
----------
validate_candidate(cand: dict) -> None
    A CandidateTile is a plain dict with bm, bn, bk, stages, threads, sg_size
    and optional dtype_bytes (default 2) and acc_bytes (default 4). All are
    positive integers excluding bool. Multiples of four in M, N and K are a
    basic XMX/dpas granularity check. k16_aligned flags bk % 16 == 0 separately
    without disqualifying other multiples of four. dtype_bytes is 1, 2 or 4.
    threads must be a multiple of sg_size, which is 8, 16 or 32. Missing or
    invalid fields raise ValueError. Extra metadata is allowed.

estimate_tile_resources(cand: dict) -> dict
    Validate first. With a warp denoting one subgroup, estimate
        slm_bytes = stages * (bm * bk + bk * bn) * dtype_bytes
        warps_per_wg = threads // sg_size
        out_per_warp = (bm * bn) / warps_per_wg
        uneven_c_partition = (bm * bn) % warps_per_wg != 0
        c_regs_per_lane_proxy = (bm * bn * acc_bytes) / (threads * 4)
        ab_regs_proxy = (bm * bk + bk * bn) / threads
    The result includes these estimates, threads, sg_size and k16_aligned.
    Register pressure proxies assume four bytes per accumulator register
    per lane. They do not measure IGC register allocation.

filter_feasible_candidates(cands: Iterable[dict], *, max_slm_bytes=65536,
        max_threads=512, max_c_regs_proxy=128.0,
        reject_uneven_c_partition=True) -> dict
    Materialize a finite iterable once, including a one-shot generator.
    Return its length as total_input and lists of feasible copies with
    _resources, rejected {cand, reason} pairs and invalid {cand, error}
    pairs. Each candidate dict is deep-copied separately so edits to nested
    metadata stay local to that result. Use plain, copyable Python data.
    The first failure wins in SLM, threads, uneven C, register order.
    Equality with a limit passes. Limits must be nonnegative, with integer
    byte and thread limits and a boolean partition switch. Bad options raise
    ValueError. Candidate errors do not interrupt processing of other tiles.

score_and_rank(cands: Iterable[dict], *, m, n, k, num_eus=512,
        max_slm_bytes=65536) -> dict
    Require positive integer dimensions and EU count excluding bool, else
    raise ValueError. Filter first. Model one CTA per work-group, with one
    CTA slot per EU per wave. Use integer ceilings for the tile counts.
        tiles_m, tiles_n, tiles_k = ceil(m / bm), ceil(n / bn), ceil(k / bk)
        total_ctas = tiles_m * tiles_n
        waves = ceil(total_ctas / num_eus)
        last_wave_utilization = total_ctas / (waves * num_eus)
        pad_waste = ((tiles_m * bm) / m) * ((tiles_n * bn) / n) - 1.0
        cost = round((waves / last_wave_utilization) * 1000.0
                     + pad_waste * 500.0 + tiles_k * 0.5 + threads * 0.01, 6)
    last_wave_utilization measures occupied slots across all waves, including
    the tail. The weights penalize utilization-adjusted waves (1000), padded
    M/N area fraction (500), K steps (0.5 each) and threads (0.01 each).
    These are heuristic weights, with no benchmark units. Sort by lower cost,
    then larger output area, then smaller bk, preserving input order on full
    ties. Return ranked, best (None if empty), problem size, num_eus, rejection
    and invalid counts, and is_heuristic_estimate=True. Within a result,
    best refers to ranked[0] when present. Changes to either leave the
    input candidates and subsequent calls unchanged.

Usage from the repository root
------------------------------
    from tools.dpas_tile_select import score_and_rank

    base = dict(bm=64, bn=64, stages=2, threads=256, sg_size=16)
    tiles = (dict(base, bk=bk) for bk in (16, 32))
    result = score_and_rank(tiles, m=768, n=1024, k=64, num_eus=128)
    best = result["best"]  # 192 CTAs, 2 waves, utilization 0.75

Run the full offline CPU suite, or append -k BoundaryTests for just the
generator, wave count, register, nested-copy and extreme GEMV checks.

    python -B -m unittest discover -s tests/runtime_reliability -p "test_dpas_tile_select.py" -v
"""

from collections.abc import Iterable
from copy import deepcopy


DG2_SLM_LIMIT_BYTES = 65536
DEFAULT_NUM_EUS = 512


def _require_positive_int(name: str, value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer (excluding bool)")


def validate_candidate(cand: dict) -> None:
    """Raise ValueError for a malformed tile, independently of resource limits."""
    if not isinstance(cand, dict):
        raise ValueError("candidate must be a dict")
    for name in ("bm", "bn", "bk", "stages", "threads", "sg_size"):
        if name not in cand:
            raise ValueError(f"missing required candidate field: {name}")
        _require_positive_int(name, cand[name])
    for name in ("bm", "bn", "bk"):
        if cand[name] % 4:
            raise ValueError(f"{name} must be a multiple of 4")

    dtype_bytes = cand.get("dtype_bytes", 2)
    _require_positive_int("dtype_bytes", dtype_bytes)
    _require_positive_int("acc_bytes", cand.get("acc_bytes", 4))
    if dtype_bytes not in (1, 2, 4):
        raise ValueError("dtype_bytes must be 1, 2 or 4")
    if cand["sg_size"] not in (8, 16, 32):
        raise ValueError("sg_size must be 8, 16 or 32")
    if cand["threads"] % cand["sg_size"]:
        raise ValueError("threads must be a multiple of sg_size")


def estimate_tile_resources(cand: dict) -> dict:
    """Estimate SLM, subgroup partitioning and register pressure for one tile."""
    validate_candidate(cand)
    bm, bn, bk = cand["bm"], cand["bn"], cand["bk"]
    threads, sg_size = cand["threads"], cand["sg_size"]
    warps_per_wg = threads // sg_size
    ab_elements = bm * bk + bk * bn
    c_elements = bm * bn
    return {
        "slm_bytes": cand["stages"] * ab_elements * cand.get("dtype_bytes", 2),
        "threads": threads,
        "warps_per_wg": warps_per_wg,
        "sg_size": sg_size,
        "out_per_warp": c_elements / warps_per_wg,
        "c_regs_per_lane_proxy": c_elements * cand.get("acc_bytes", 4) / (threads * 4),
        "ab_regs_proxy": ab_elements / threads,
        "uneven_c_partition": c_elements % warps_per_wg != 0,
        "k16_aligned": bk % 16 == 0,
    }


def filter_feasible_candidates(
    cands: Iterable[dict],
    *,
    max_slm_bytes: int = DG2_SLM_LIMIT_BYTES,
    max_threads: int = 512,
    max_c_regs_proxy: float = 128.0,
    reject_uneven_c_partition: bool = True,
) -> dict:
    """Classify each candidate once, recording only its first rejection reason."""
    for name, limit in (("max_slm_bytes", max_slm_bytes), ("max_threads", max_threads)):
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not (
        isinstance(max_c_regs_proxy, (int, float))
        and not isinstance(max_c_regs_proxy, bool)
        and max_c_regs_proxy >= 0
    ):
        raise ValueError("max_c_regs_proxy must be a nonnegative number")
    if not isinstance(reject_uneven_c_partition, bool):
        raise ValueError("reject_uneven_c_partition must be a bool")

    candidates = list(cands)
    feasible, rejected, invalid = [], [], []
    for original in candidates:
        cand = deepcopy(original) if isinstance(original, dict) else original
        try:
            resources = estimate_tile_resources(cand)
        except ValueError as exc:
            invalid.append({"cand": cand, "error": str(exc)})
            continue

        if resources["slm_bytes"] > max_slm_bytes:
            reason = "slm_exceeds_limit"
        elif resources["threads"] > max_threads:
            reason = "threads_exceed_limit"
        elif reject_uneven_c_partition and resources["uneven_c_partition"]:
            reason = "uneven_c_partition"
        elif resources["c_regs_per_lane_proxy"] > max_c_regs_proxy:
            reason = "register_pressure_proxy_too_high"
        else:
            cand["_resources"] = resources
            feasible.append(cand)
            continue
        rejected.append({"cand": cand, "reason": reason})

    return {
        "feasible": feasible,
        "rejected": rejected,
        "invalid": invalid,
        "total_input": len(candidates),
    }


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def score_and_rank(
    cands: Iterable[dict],
    *,
    m: int,
    n: int,
    k: int,
    num_eus: int = DEFAULT_NUM_EUS,
    max_slm_bytes: int = DG2_SLM_LIMIT_BYTES,
) -> dict:
    """Rank feasible copies by heuristic cost, output area and K tile size."""
    for name, value in (("m", m), ("n", n), ("k", k), ("num_eus", num_eus)):
        _require_positive_int(name, value)

    filtered = filter_feasible_candidates(cands, max_slm_bytes=max_slm_bytes)
    ranked = filtered["feasible"]
    for cand in ranked:
        bm, bn, bk = cand["bm"], cand["bn"], cand["bk"]
        tiles_m = _ceil_div(m, bm)
        tiles_n = _ceil_div(n, bn)
        tiles_k = _ceil_div(k, bk)
        total_ctas = tiles_m * tiles_n
        waves = _ceil_div(total_ctas, num_eus)
        last_wave_utilization = total_ctas / (waves * num_eus)
        pad_waste = (tiles_m * bm / m) * (tiles_n * bn / n) - 1.0
        cost = round(
            (waves / last_wave_utilization) * 1000.0
            + pad_waste * 500.0
            + tiles_k * 0.5
            + cand["threads"] * 0.01,
            6,
        )
        cand.update(
            tiles_m=tiles_m,
            tiles_n=tiles_n,
            tiles_k=tiles_k,
            total_ctas=total_ctas,
            waves=waves,
            last_wave_utilization=last_wave_utilization,
            pad_waste=pad_waste,
            cost=cost,
        )

    ranked.sort(key=lambda tile: (tile["cost"], -(tile["bm"] * tile["bn"]), tile["bk"]))
    return {
        "m": m,
        "n": n,
        "k": k,
        "num_eus": num_eus,
        "best": ranked[0] if ranked else None,
        "ranked": ranked,
        "rejected_count": len(filtered["rejected"]),
        "invalid_count": len(filtered["invalid"]),
        "is_heuristic_estimate": True,
    }
