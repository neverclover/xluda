"""Estimate SLM bank conflicts and rank row padding for a complete subgroup.

This layout heuristic supports ROADMAP.md Principle 4 on DG2 SLM geometry
and ISA tuning. It measures invariants of an integer modulo model. Actual
bank geometry, compiler vectorization, instruction width and dual pumping
can change hardware behavior. The results are neither hardware counters
nor cycle predictions.

Public API

* validate_params(num_banks=32, bank_width_bytes=4, subgroup_size=32)
  returns the validated geometry as a tuple in argument order.
* lane_bank_indices(byte_offsets, *, num_banks=32, bank_width_bytes=4)
  returns one starting bank per lane, accepting any length including zero.
  An unaligned offset belongs to the word containing that byte. Its bank is
  (offset // bank_width_bytes) % num_banks.
* analyze_access(byte_offsets, *, num_banks=32, bank_width_bytes=4,
  subgroup_size=32, access_bytes_per_lane=4) models one complete subgroup.
  For W = bank_width_bytes and A = access_bytes_per_lane, each lane covers
  every word from offset // W through (offset + A - 1) // W inclusive.
  Word w maps to bank w % num_banks. Each lane counts at most once per bank.
  The model considers all words together, so at the default geometry
  consecutive, non-overlapping 8-byte and 16-byte accesses have degrees
  2 and 4 respectively.

  max_lanes_sharing_bank counts lanes at the busiest bank before broadcast.
  Within each bank, lanes with exactly the same starting byte offset form
  one broadcast group, even for vector accesses. Different starts in the
  same word remain distinct. bank_multiplicity maps active banks in ID
  order to group counts. conflict_degree is the maximum of those counts,
  with 1 meaning conflict-free or fully broadcast. broadcast_detected is
  true exactly when max_lanes_sharing_bank exceeds conflict_degree.
* analyze_2d_tile_access(rows, cols, *, row_stride_elems,
  lane_access_pattern="row_contiguous_32", elem_bytes=4, subgroup_size=32,
  num_banks=32) analyzes one element per lane with 4-byte banks. Lane i
  reads element i in row zero for "row_contiguous_32" or element zero in
  row i for "column_stride". Both generate subgroup_size lanes regardless
  of tile dimensions. The model checks row overlap but does not clip lanes
  or check tile bounds. The report includes pattern, row_stride_elems and
  elem_bytes.
* evaluate_padding_strides(cols, padding_candidates, *, pattern="column_stride",
  elem_bytes=4, subgroup_size=32, num_banks=32) evaluates each distinct
  nonnegative pad once at row_stride = cols + pad. Results are ordered by
  (conflict_degree, pad). best is the first result or None for no candidates.
  All analysis and padding reports include is_model_estimate=True.

Sizes and strides must be positive integers. Booleans are excluded from all
integer inputs. Bank width must be a power of two, subgroup size at most
1024, and row stride at least cols. Invalid parameters, patterns, padding,
negative offsets and incomplete or oversized subgroups raise ValueError.
This includes offset sequences too large for Python's len() to represent.
Offsets must be an ordered sequence of integers. Other containers and
non-integer offsets raise TypeError.

For 32 lanes accessing one aligned word each at positive stride s in words,
the bank indices repeat every B // gcd(s, B) lanes for B banks. When that
period divides 32, the conflict degree is 32 * gcd(s, B) // B. For example,
stride 17 distributes 32 lanes evenly across 16 banks, two lanes per bank.

>>> evaluate_padding_strides(32, [0, 1, 2, 3])["best"]
{'pad': 1, 'row_stride': 33, 'conflict_degree': 1}
>>> report = evaluate_padding_strides(16, [0, 1, 1], num_banks=16)
>>> [(r["row_stride"], r["conflict_degree"]) for r in report["results"]]
[(17, 2), (16, 32)]

Run the CPU tests and examples from the repository root. Add
-k BankBoundaryTests to the unittest command for the boundary cases alone.

python -B -m unittest discover -s tests/runtime_reliability -p "test_slm_bank_conflict.py" -v
python -B -m doctest tools/slm_bank_conflict.py
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence


DEFAULT_BANKS = 32
DEFAULT_WORD_BYTES = 4
DEFAULT_SUBGROUP = 32


def _positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")


def validate_params(
    num_banks: int = DEFAULT_BANKS,
    bank_width_bytes: int = DEFAULT_WORD_BYTES,
    subgroup_size: int = DEFAULT_SUBGROUP,
) -> tuple[int, int, int]:
    """Validate and return the bank count, word width and subgroup size."""
    _positive_int("num_banks", num_banks)
    _positive_int("bank_width_bytes", bank_width_bytes)
    _positive_int("subgroup_size", subgroup_size)
    if bank_width_bytes & (bank_width_bytes - 1):
        raise ValueError("bank_width_bytes must be a power of two")
    if subgroup_size > 1024:
        raise ValueError("subgroup_size must not exceed 1024")
    return num_banks, bank_width_bytes, subgroup_size


def _checked_offsets(
    byte_offsets: Sequence[int], subgroup_size: int | None = None
) -> Iterator[int]:
    if not isinstance(byte_offsets, Sequence) or isinstance(byte_offsets, str):
        raise TypeError("byte_offsets must be a sequence of integers in lane order")
    if subgroup_size is not None:
        try:
            count = len(byte_offsets)
        except OverflowError as exc:
            raise ValueError("byte_offsets exceeds the maximum subgroup size") from exc
        if count != subgroup_size:
            raise ValueError(f"byte_offsets must contain exactly {subgroup_size} offsets")
    for lane, offset in enumerate(byte_offsets):
        if isinstance(offset, bool) or not isinstance(offset, int):
            raise TypeError(f"byte_offsets[{lane}] must be an integer, excluding bool")
        if offset < 0:
            raise ValueError(f"byte_offsets[{lane}] must be nonnegative")
        yield offset


def lane_bank_indices(
    byte_offsets: Sequence[int],
    *,
    num_banks: int = DEFAULT_BANKS,
    bank_width_bytes: int = DEFAULT_WORD_BYTES,
) -> list[int]:
    """Map each starting byte to (offset // bank_width_bytes) % num_banks."""
    validate_params(num_banks, bank_width_bytes)
    return [
        (offset // bank_width_bytes) % num_banks
        for offset in _checked_offsets(byte_offsets)
    ]


def analyze_access(
    byte_offsets: Sequence[int],
    *,
    num_banks: int = DEFAULT_BANKS,
    bank_width_bytes: int = DEFAULT_WORD_BYTES,
    subgroup_size: int = DEFAULT_SUBGROUP,
    access_bytes_per_lane: int = DEFAULT_WORD_BYTES,
) -> dict:
    """Count lanes and distinct starting addresses per bank for one subgroup."""
    validate_params(num_banks, bank_width_bytes, subgroup_size)
    _positive_int("access_bytes_per_lane", access_bytes_per_lane)

    lane_counts: Counter[int] = Counter()
    starts: dict[int, set[int]] = defaultdict(set)
    for offset in _checked_offsets(byte_offsets, subgroup_size):
        first_word = offset // bank_width_bytes
        last_word = (offset + access_bytes_per_lane - 1) // bank_width_bytes
        # After one full bank rotation every further word repeats a bank
        # already counted for this lane, even if the access was unaligned.
        stop = min(last_word + 1, first_word + num_banks)
        for word in range(first_word, stop):
            bank = word % num_banks
            lane_counts[bank] += 1
            starts[bank].add(offset)

    multiplicity = {bank: len(starts[bank]) for bank in sorted(starts)}
    degree = max(multiplicity.values())
    max_lanes = max(lane_counts.values())
    return {
        "num_banks": num_banks,
        "access_bytes_per_lane": access_bytes_per_lane,
        "conflict_degree": degree,
        "max_lanes_sharing_bank": max_lanes,
        "bank_multiplicity": multiplicity,
        "broadcast_detected": max_lanes > degree,
        "is_model_estimate": True,
    }


def _validate_layout(cols: int, elem_bytes: int, pattern: str) -> None:
    _positive_int("cols", cols)
    _positive_int("elem_bytes", elem_bytes)
    if pattern not in ("row_contiguous_32", "column_stride"):
        raise ValueError("pattern must be 'row_contiguous_32' or 'column_stride'")


def analyze_2d_tile_access(
    rows: int,
    cols: int,
    *,
    row_stride_elems: int,
    lane_access_pattern: str = "row_contiguous_32",
    elem_bytes: int = DEFAULT_WORD_BYTES,
    subgroup_size: int = DEFAULT_SUBGROUP,
    num_banks: int = DEFAULT_BANKS,
) -> dict:
    """Model a full subgroup reading across row zero or down column zero."""
    validate_params(num_banks, DEFAULT_WORD_BYTES, subgroup_size)
    _positive_int("rows", rows)
    _validate_layout(cols, elem_bytes, lane_access_pattern)
    _positive_int("row_stride_elems", row_stride_elems)
    if row_stride_elems < cols:
        raise ValueError("row_stride_elems must be at least cols")

    step = row_stride_elems if lane_access_pattern == "column_stride" else 1
    offsets = [lane * step * elem_bytes for lane in range(subgroup_size)]
    report = analyze_access(
        offsets,
        num_banks=num_banks,
        subgroup_size=subgroup_size,
        access_bytes_per_lane=elem_bytes,
    )
    report.update(
        pattern=lane_access_pattern,
        row_stride_elems=row_stride_elems,
        elem_bytes=elem_bytes,
    )
    return report


def evaluate_padding_strides(
    cols: int,
    padding_candidates: Iterable[int],
    *,
    pattern: str = "column_stride",
    elem_bytes: int = DEFAULT_WORD_BYTES,
    subgroup_size: int = DEFAULT_SUBGROUP,
    num_banks: int = DEFAULT_BANKS,
) -> dict:
    """Rank unique pads by conflict degree, breaking ties with smaller pads."""
    validate_params(num_banks, DEFAULT_WORD_BYTES, subgroup_size)
    _validate_layout(cols, elem_bytes, pattern)
    results = []
    seen = set()
    for pad in padding_candidates:
        if isinstance(pad, bool) or not isinstance(pad, int) or pad < 0:
            raise ValueError("each padding candidate must be a nonnegative integer")
        if pad in seen:
            continue
        seen.add(pad)
        stride = cols + pad
        report = analyze_2d_tile_access(
            rows=subgroup_size,
            cols=cols,
            row_stride_elems=stride,
            lane_access_pattern=pattern,
            elem_bytes=elem_bytes,
            subgroup_size=subgroup_size,
            num_banks=num_banks,
        )
        results.append(
            {
                "pad": pad,
                "row_stride": stride,
                "conflict_degree": report["conflict_degree"],
            }
        )

    results.sort(key=lambda result: (result["conflict_degree"], result["pad"]))
    return {
        "best": results[0] if results else None,
        "results": results,
        "is_model_estimate": True,
    }
