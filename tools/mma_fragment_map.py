"""PTX mma.sync warp fragment coordinates for ROADMAP.md Phase 1 P1.2.

Use these PTX coordinates to match elements when lowering mma.sync to DPAS.
The 32 lanes form eight groups of four. Indices count scalar elements in
register order, starting at the low bits of each .b32 register. The f16
layouts also describe bf16 inputs with f32 accumulators. The s8 layout
uses s32 accumulators. D has the same layout as C.

SUPPORTED_KINDS lists the accepted kind strings for all public functions.

* matrix_dims(kind: str) -> tuple[int, int, int] returns (M, N, K).
* fragment_counts_per_lane(kind: str) -> dict returns scalar and .b32
  register counts for A, B and C in one lane.
* register_index(kind: str, operand: str, elem_idx: int) -> tuple[int, int]
  returns the lane-local (.b32 register index, slot within that register).
  Slot zero starts at the least significant bit. Each A or B register has
  two f16 slots or four s8 slots. Each C register has one 32-bit slot.
* a_element_coord(kind: str, lane: int, a_idx: int) -> tuple[int, int]
  returns (m, k) in A.
* b_element_coord(kind: str, lane: int, b_idx: int) -> tuple[int, int]
  returns (k, n) in B.
* c_element_coord(kind: str, lane: int, c_idx: int) -> tuple[int, int]
  returns (m, n) in C or D.
* lane_for_coord(kind: str, matrix: str, row: int, col: int) -> tuple[int, int]
  looks up the unique (lane, element index) in O(1) using a table built
  and checked at import time.
* verify_layout_bijection(kind: str) -> dict rechecks coverage, uniqueness
  and the inverse tables, returning counts or raising RuntimeError on failure.

Unknown kinds and matrix or operand names outside "A", "B", "C" raise ValueError.
All indices are zero-based integers. Invalid lanes (outside 0..31), element
indices or coordinates raise IndexError, including bool and non-integer inputs.

For example, A[8, 9] occupies the high half of lane 0's fourth register.

>>> kind = "f16_m16n8k16"
>>> lane, idx = lane_for_coord(kind, "A", 8, 9)
>>> (lane, idx)
(0, 7)
>>> register_index(kind, "A", idx)
(3, 1)
>>> a_element_coord(kind, lane, idx)
(8, 9)

Run the CPU suite from the repository root. It checks every coordinate,
the lane grid and little-endian byte round trips for all nine input and
accumulator layouts.

python -B -m unittest discover -s tests/runtime_reliability -p "test_mma_fragment_map.py" -v
python -B -m doctest tools/mma_fragment_map.py
"""

from typing import NamedTuple


_WARP_SIZE = 32
_C_ELEMS = 4


class _Spec(NamedTuple):
    k: int
    a_elems: int
    b_elems: int
    inputs_per_reg: int


_SPECS = {
    "f16_m16n8k16": _Spec(k=16, a_elems=8, b_elems=4, inputs_per_reg=2),
    "f16_m16n8k8": _Spec(k=8, a_elems=4, b_elems=2, inputs_per_reg=2),
    "s8_m16n8k16": _Spec(k=16, a_elems=8, b_elems=4, inputs_per_reg=4),
}
SUPPORTED_KINDS = tuple(_SPECS)


def _spec(kind: str) -> _Spec:
    if not isinstance(kind, str) or kind not in _SPECS:
        raise ValueError(
            f"Unsupported mma.sync kind {kind!r}, expected one of {SUPPORTED_KINDS}"
        )
    return _SPECS[kind]


def matrix_dims(kind: str) -> tuple[int, int, int]:
    return 16, 8, _spec(kind).k


def fragment_counts_per_lane(kind: str) -> dict[str, int]:
    spec = _spec(kind)
    return {
        "a_elems": spec.a_elems,
        "b_elems": spec.b_elems,
        "c_elems": _C_ELEMS,
        "a_b32_regs": spec.a_elems // spec.inputs_per_reg,
        "b_b32_regs": spec.b_elems // spec.inputs_per_reg,
        "c_b32_regs": _C_ELEMS,
    }


def _check_index(name: str, value: int, limit: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < limit:
        # Decimal formatting of an arbitrarily large index can raise ValueError.
        raise IndexError(f"{name} must be an integer in [0, {limit})")


def register_index(kind: str, operand: str, elem_idx: int) -> tuple[int, int]:
    spec = _spec(kind)
    if operand == "A":
        count, width = spec.a_elems, spec.inputs_per_reg
    elif operand == "B":
        count, width = spec.b_elems, spec.inputs_per_reg
    elif operand == "C":
        count, width = _C_ELEMS, 1
    else:
        raise ValueError(f"Expected operand A, B or C, got {operand!r}")
    _check_index("elem_idx", elem_idx, count)
    return divmod(elem_idx, width)


def _lane_parts(lane: int) -> tuple[int, int]:
    _check_index("lane", lane, _WARP_SIZE)
    return lane >> 2, lane & 3


def a_element_coord(kind: str, lane: int, a_idx: int) -> tuple[int, int]:
    _check_index("a_idx", a_idx, _spec(kind).a_elems)
    g, t = _lane_parts(lane)
    if kind == "s8_m16n8k16":
        reg, byte = divmod(a_idx, 4)
        return g + 8 * reg, 4 * t + byte

    # Each f16 K block holds two pairs, first at row g and then at g + 8.
    # The k8 shape uses only the first block.
    k_block, offset = divmod(a_idx, 4)
    return g + 8 * (offset // 2), 8 * k_block + 2 * t + offset % 2


def b_element_coord(kind: str, lane: int, b_idx: int) -> tuple[int, int]:
    _check_index("b_idx", b_idx, _spec(kind).b_elems)
    g, t = _lane_parts(lane)
    if kind == "s8_m16n8k16":
        return 4 * t + b_idx, g

    k_block, in_pair = divmod(b_idx, 2)
    return 8 * k_block + 2 * t + in_pair, g


def c_element_coord(kind: str, lane: int, c_idx: int) -> tuple[int, int]:
    _spec(kind)
    _check_index("c_idx", c_idx, _C_ELEMS)
    g, t = _lane_parts(lane)
    return g + 8 * (c_idx // 2), 2 * t + c_idx % 2


def _matrix_shapes(kind: str) -> dict[str, tuple[int, int]]:
    m, n, k = matrix_dims(kind)
    return {"A": (m, k), "B": (k, n), "C": (m, n)}


def _build_inverse(kind: str) -> dict[str, dict[tuple[int, int], tuple[int, int]]]:
    shapes = _matrix_shapes(kind)
    counts = fragment_counts_per_lane(kind)
    tables = {}
    for matrix, coord, per_lane in (
        ("A", a_element_coord, counts["a_elems"]),
        ("B", b_element_coord, counts["b_elems"]),
        ("C", c_element_coord, counts["c_elems"]),
    ):
        rows, cols = shapes[matrix]
        total = _WARP_SIZE * per_lane
        if total != rows * cols:
            raise RuntimeError(f"{kind} {matrix} has {total} lane elements for {rows}x{cols}")

        owners = {
            coord(kind, lane, idx): (lane, idx)
            for lane in range(_WARP_SIZE)
            for idx in range(per_lane)
        }
        actual = set(owners)
        if len(actual) != total:
            raise RuntimeError(
                f"{kind} {matrix} has {len(actual)} unique coordinates for {total} elements"
            )
        expected = {(r, c) for r in range(rows) for c in range(cols)}
        if actual != expected:
            raise RuntimeError(
                f"{kind} {matrix} missing {expected - actual}, unexpected {actual - expected}"
            )
        tables[matrix] = owners
    return tables


_INVERSE = {kind: _build_inverse(kind) for kind in SUPPORTED_KINDS}


def lane_for_coord(kind: str, matrix: str, row: int, col: int) -> tuple[int, int]:
    shapes = _matrix_shapes(kind)
    if not isinstance(matrix, str) or matrix not in shapes:
        raise ValueError(f"Expected matrix A, B or C, got {matrix!r}")
    rows, cols = shapes[matrix]
    _check_index("row", row, rows)
    _check_index("col", col, cols)
    return _INVERSE[kind][matrix][row, col]


def verify_layout_bijection(kind: str) -> dict:
    tables = _build_inverse(kind)
    if tables != _INVERSE[kind]:
        raise RuntimeError(f"{kind} forward mappings disagree with the stored inverse")
    checked = {matrix: len(owners) for matrix, owners in tables.items()}
    return {
        "kind": kind,
        "ok": True,
        "checked_coords": checked,
        "total_lane_elements": sum(checked.values()),
    }
