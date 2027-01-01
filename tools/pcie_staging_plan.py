"""Offline PCIe link and pinned staging analysis for ROADMAP.md P3.3.

Supply the negotiated generation and width for one direction of the link.
This CPU-only module performs no discovery, allocation of pinned memory, or
hardware measurement. GT/s counts billions of transfers per second per lane.
For Gen1 through Gen5, multiplying GT/s by the encoding efficiency gives
Gbit/s per lane after line coding. All *_gbps rates use decimal GB/s, where
1 GB/s = 8 Gbit/s = 10**9 bytes/s. Sizes and offsets count bytes. Times
ending in _us count microseconds.

Inputs and interpretation
-------------------------
Invalid arguments raise ValueError except in verify_chunk_schedule. Integers
must be built-in int values. Rates and factors accept finite positive int or
float values. No numeric argument accepts bool.

* pcie_link_ceiling accepts gen 1 through 5, lanes 1 through 64 and a
  practical_factor in (0, 1]. The one-way theoretical_link_ceiling includes
  line coding only. The scaled practical rate is a heuristic.
* plan_staging_chunks requires total_bytes >= 0, chunk_bytes a positive
  multiple of 4096 (default 4 MiB), num_buffers >= 1 and at most 100,000
  chunks. Only the tail may be short. Chunk i uses slot i % num_buffers.
  Its signals_slot_fence_index is i // num_buffers, starting at zero per
  slot. Use k > 0 of slot s must wait for the H2D or D2H DMA completion
  event (s, k - 1) before reusing that pinned buffer. wait_prev_chunk_index
  and depends_on_chunk name the previous chunk, and depends_on_slot_release
  names s. All three are None on first use.
* verify_chunk_schedule checks the plan header, contiguous byte coverage,
  slot order, predecessors and per-slot fence sequence. It returns a list
  of errors for malformed input and an empty list on success.
* model_overlap_bandwidth requires positive DMA and staging rates,
  num_buffers >= 1 and a nonempty string kind_label. One buffer serializes
  staging and DMA at 1 / (1 / dma_gbps + 1 / stage_gbps) GB/s. Two or more
  allow ideal steady-state overlap at the slower rate, an upper bound that
  excludes pipeline fill, drain and synchronization costs.
  Ties select "dma" as the bottleneck. The default label describes the
  input source. Only "theoretical_link_ceiling" sets is_theoretical.
* estimate_transfer_time_us requires nbytes >= 0 and a positive rate.
  Each GB/s delivers 1,000 bytes per microsecond. Conversion rounds only
  the final time to float and returns positive infinity on overflow.
* analyze_transfer_case applies the same link, plan and rate checks. It
  verifies the full plan, returns only its summary and labels the overlap
  estimate "modeled_from_caller_measured_inputs". The link-only time uses
  the theoretical ceiling independently of the supplied measurements.

Examples
--------
>>> pcie_link_ceiling(1, 16)["theoretical_gbps"]
4.0
>>> plan = plan_staging_chunks(8193, chunk_bytes=4096, num_buffers=2)
>>> plan["chunks"][2]["wait_prev_chunk_index"], plan["last_chunk_size"]
(0, 1)
>>> verify_chunk_schedule(plan)
[]

Use the negotiated width and generation and supply the two rates measured
for the same transfer direction. The following rates are example inputs.

>>> case = analyze_transfer_case(
...     gen=4, lanes=16, total_bytes=1_000_000_000,
...     dma_gbps_measured=8.0, stage_gbps_measured=12.0,
... )
>>> model = case["effective_overlap_model"]
>>> model["kind"], model["bottleneck"]
('modeled_from_caller_measured_inputs', 'dma')
>>> case["estimated_transfer_us"], round(case["theoretical_time_us_at_link_ceiling"], 5)
(125000.0, 31738.28125)

CPU tests
---------
Run both commands from the repository root with Python 3.13.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_pcie_staging_plan.py" -v
    python -B -X utf8 -m doctest -v tools/pcie_staging_plan.py
"""

import math


PCIE_GT_PER_LANE = {1: 2.5, 2: 5.0, 3: 8.0, 4: 16.0, 5: 32.0}
PCIE_ENCODING_EFFICIENCY = {1: 0.8, 2: 0.8}
_DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_CHUNKS = 100_000


def _check_int(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


def _positive_float(name: str, value: float) -> float:
    if type(value) not in (int, float) or value <= 0:
        raise ValueError(f"{name} must be a positive number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must fit in a finite float") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def pcie_link_ceiling(gen: int, lanes: int, *, practical_factor: float = 0.85) -> dict:
    """Return the one-way encoding-adjusted ceiling and a scaled heuristic."""
    if type(gen) is not int or gen not in PCIE_GT_PER_LANE:
        raise ValueError("gen must be an integer from 1 through 5")
    if type(lanes) is not int or not 1 <= lanes <= 64:
        raise ValueError("lanes must be an integer from 1 through 64")
    practical_factor = _positive_float("practical_factor", practical_factor)
    if practical_factor > 1.0:
        raise ValueError("practical_factor must be at most 1")

    gt_per_lane = PCIE_GT_PER_LANE[gen]
    efficiency = PCIE_ENCODING_EFFICIENCY.get(gen, 128.0 / 130.0)
    ceiling = gt_per_lane * efficiency * lanes / 8.0
    return {
        "kind": "theoretical_link_ceiling",
        "gen": gen,
        "lanes": lanes,
        "gt_per_lane": gt_per_lane,
        "encoding_efficiency": efficiency,
        "theoretical_gbps": ceiling,
        "practical_factor": practical_factor,
        "heuristic_practical_gbps": ceiling * practical_factor,
    }


def _chunk_layout(total_bytes: int, chunk_bytes: int, num_buffers: int) -> tuple[int, int]:
    """Validate the allocation bounds and compute the count and tail size."""
    _check_int("total_bytes", total_bytes, 0)
    _check_int("chunk_bytes", chunk_bytes, 1)
    _check_int("num_buffers", num_buffers, 1)
    if chunk_bytes % 4096:
        raise ValueError("chunk_bytes must be a multiple of 4096")
    count = (total_bytes + chunk_bytes - 1) // chunk_bytes
    if count > _MAX_CHUNKS:
        raise ValueError(f"plan exceeds {_MAX_CHUNKS} chunks")
    tail = total_bytes - (count - 1) * chunk_bytes if count else 0
    return count, tail


def plan_staging_chunks(
    total_bytes: int, *, chunk_bytes: int = _DEFAULT_CHUNK_BYTES, num_buffers: int = 2
) -> dict:
    """Assign contiguous chunks and DMA completion events to a ring of buffers."""
    count, tail = _chunk_layout(total_bytes, chunk_bytes, num_buffers)
    chunks = []
    for i in range(count):
        fence, slot = divmod(i, num_buffers)
        previous = i - num_buffers if i >= num_buffers else None
        offset = i * chunk_bytes
        chunks.append({
            "index": i,
            "byte_offset": offset,
            "byte_size": min(chunk_bytes, total_bytes - offset),
            "slot": slot,
            "wait_prev_chunk_index": previous,
            "depends_on_chunk": previous,
            "depends_on_slot_release": slot if previous is not None else None,
            "signals_slot_fence_index": fence,
        })
    return {
        "total_bytes": total_bytes,
        "chunk_bytes": chunk_bytes,
        "num_buffers": num_buffers,
        "num_chunks": count,
        "last_chunk_size": tail,
        "chunks": chunks,
    }


def _check_fields(record: dict, location: str, **expected: int | None) -> None:
    """Require every field, distinguishing missing, None, bool and integer values."""
    if not isinstance(record, dict):
        raise ValueError(f"{location} must be a dictionary")
    for name, wanted in expected.items():
        if name not in record or type(record[name]) is not type(wanted) or record[name] != wanted:
            raise ValueError(f"{location}.{name} must be {wanted}")


def verify_chunk_schedule(plan: dict) -> list[str]:
    """Report the first structural error without modifying the plan or raising."""
    try:
        if not isinstance(plan, dict):
            return ["plan must be a dictionary"]
        total = plan.get("total_bytes")
        size = plan.get("chunk_bytes")
        buffers = plan.get("num_buffers")
        count, tail = _chunk_layout(total, size, buffers)
        _check_fields(plan, "plan", num_chunks=count, last_chunk_size=tail)
        chunks = plan.get("chunks")
        if not isinstance(chunks, list) or len(chunks) != count:
            return [f"chunks must be a list of length {count}"]

        offset = 0
        for i, chunk in enumerate(chunks):
            slot = i % buffers
            previous = i - buffers if i >= buffers else None
            _check_fields(
                chunk,
                f"chunks[{i}]",
                index=i,
                byte_offset=offset,
                byte_size=tail if i == count - 1 else size,
                slot=slot,
                wait_prev_chunk_index=previous,
                depends_on_chunk=previous,
                depends_on_slot_release=slot if previous is not None else None,
                signals_slot_fence_index=i // buffers,
            )
            offset += chunk["byte_size"]
        if offset != total:
            return ["chunk coverage does not match total_bytes"]
    except Exception as exc:
        return [f"Invalid schedule ({type(exc).__name__}) {exc}"]
    return []


def model_overlap_bandwidth(
    dma_gbps: float,
    stage_gbps: float,
    *,
    num_buffers: int,
    kind_label: str = "caller_measured_inputs",
) -> dict:
    """Model serial or ideally overlapped steady-state throughput in GB/s."""
    dma_gbps = _positive_float("dma_gbps", dma_gbps)
    stage_gbps = _positive_float("stage_gbps", stage_gbps)
    _check_int("num_buffers", num_buffers, 1)
    if not isinstance(kind_label, str) or not kind_label:
        raise ValueError("kind_label must be a nonempty string")

    effective = min(dma_gbps, stage_gbps)
    if num_buffers == 1:
        # Sum the two times per byte, scaling to avoid overflowing reciprocals.
        effective = effective / (1.0 + effective / max(dma_gbps, stage_gbps))
    return {
        "kind": kind_label,
        "is_theoretical": kind_label == "theoretical_link_ceiling",
        "num_buffers": num_buffers,
        "dma_gbps": dma_gbps,
        "stage_gbps": stage_gbps,
        "effective_overlap_gbps": effective,
        "bottleneck": "dma" if dma_gbps <= stage_gbps else "stage",
    }


def estimate_transfer_time_us(nbytes: int, effective_gbps: float) -> float:
    """Convert a byte count and a decimal GB/s rate to microseconds."""
    _check_int("nbytes", nbytes, 0)
    effective_gbps = _positive_float("effective_gbps", effective_gbps)
    # Keep both operands integral until division so a finite quotient survives
    # even when the byte count or the scaled rate exceeds the float range.
    numerator, denominator = effective_gbps.as_integer_ratio()
    try:
        return (nbytes * denominator) / (1000 * numerator)
    except OverflowError:
        return math.inf


def analyze_transfer_case(
    *,
    gen: int,
    lanes: int,
    total_bytes: int,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    num_buffers: int = 2,
    dma_gbps_measured: float,
    stage_gbps_measured: float,
) -> dict:
    """Compare a caller-supplied throughput model with the one-way link ceiling."""
    link = pcie_link_ceiling(gen, lanes)
    model = model_overlap_bandwidth(
        dma_gbps_measured,
        stage_gbps_measured,
        num_buffers=num_buffers,
        kind_label="modeled_from_caller_measured_inputs",
    )
    plan = plan_staging_chunks(total_bytes, chunk_bytes=chunk_bytes, num_buffers=num_buffers)
    return {
        "link": link,
        "chunk_plan_summary": {
            name: plan[name]
            for name in ("num_chunks", "last_chunk_size", "chunk_bytes", "num_buffers")
        },
        "schedule_errors": verify_chunk_schedule(plan),
        "effective_overlap_model": model,
        "estimated_transfer_us": estimate_transfer_time_us(
            total_bytes, model["effective_overlap_gbps"]
        ),
        "theoretical_time_us_at_link_ceiling": estimate_transfer_time_us(
            total_bytes, link["theoretical_gbps"]
        ),
    }
