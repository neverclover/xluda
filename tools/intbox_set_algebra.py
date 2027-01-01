"""Closed integer box set algebra.

A box is a tuple of ``(lo, hi)`` integer pairs and denotes the Cartesian
product of closed integer intervals.  Every dimension has ``lo <= hi`` and a
box therefore contains at least one point.  The empty set is represented by
an empty list of boxes, while an empty tuple, ``None``, and malformed values
are never valid boxes.

All set operations return lexicographically sorted boxes.  ``subtract_box``
uses the standard recursive kd-style split.  At dimension ``d0`` it emits the
left and right pieces that avoid the subtrahend immediately, then recurses
only into the middle cylinder whose preceding dimensions are already fixed to
their intersections.  Once all dimensions are fixed, that cylinder is fully
inside the subtrahend and contributes nothing.  This produces pairwise
disjoint boxes exactly equal to the difference.

Typical use is ``union_boxes([box_a, box_b])`` followed by
``canonicalize_cover`` when deterministic adjacent merging is useful.  The
companion unittest module exercises hand-built cases, closed-boundary
semantics, random point-set comparisons in one through three dimensions, and
larger CPU-only covers.
"""

from __future__ import annotations

Box = tuple[tuple[int, int], ...]


def _fail(message: str) -> None:
    raise ValueError(message)


def validate_box(box: tuple, *, dims: int | None = None) -> None:
    """Validate one non-empty closed integer box without exposing values."""
    if not isinstance(box, (list, tuple)) or len(box) == 0:
        _fail("box must contain at least one dimension")
    if dims is not None and len(box) != dims:
        _fail("box dimensionality mismatch")
    for pair in box:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            _fail("box intervals must have two endpoints")
        lo, hi = pair
        if type(lo) is not int or type(hi) is not int:
            _fail("box endpoints must be integers")
        if lo > hi:
            _fail("box interval is inverted")


def normalize_boxes(boxes: list) -> list[Box]:
    """Validate, deduplicate, and lexicographically sort a box list."""
    if not isinstance(boxes, (list, tuple)):
        _fail("boxes must be a list")
    if not boxes:
        return []
    normalized: list[Box] = []
    dims: int | None = None
    for box in boxes:
        validate_box(box)
        if dims is None:
            dims = len(box)
        elif len(box) != dims:
            _fail("boxes have inconsistent dimensionality")
        normalized.append(tuple((pair[0], pair[1]) for pair in box))
    return sorted(set(normalized))


def box_intersection(a: tuple, b: tuple) -> Box | None:
    """Return the closed-box intersection, or ``None`` when disjoint."""
    validate_box(a)
    validate_box(b)
    if len(a) != len(b):
        _fail("box dimensionality mismatch")
    result = []
    for (alo, ahi), (blo, bhi) in zip(a, b):
        lo = max(alo, blo)
        hi = min(ahi, bhi)
        if lo > hi:
            return None
        result.append((lo, hi))
    return tuple(result)


def boxes_intersect(a: tuple, b: tuple) -> bool:
    """Return whether two closed boxes share an integer point."""
    return box_intersection(a, b) is not None


def box_contains(outer: tuple, inner: tuple) -> bool:
    """Return whether every point of ``inner`` is in ``outer``."""
    validate_box(outer)
    validate_box(inner)
    if len(outer) != len(inner):
        _fail("box dimensionality mismatch")
    return all(
        olo <= ilo and ihi <= ohi
        for (olo, ohi), (ilo, ihi) in zip(outer, inner)
    )


def point_in_box(point: tuple, box: tuple) -> bool:
    """Return whether an integer point belongs to a box."""
    validate_box(box)
    if not isinstance(point, (list, tuple)) or len(point) != len(box):
        _fail("point dimensionality mismatch")
    if any(type(coord) is not int for coord in point):
        _fail("point coordinates must be integers")
    return all(lo <= coord <= hi for coord, (lo, hi) in zip(point, box))


def subtract_box(a: tuple, b: tuple) -> list[Box]:
    """Return pairwise-disjoint boxes exactly representing ``a`` minus ``b``."""
    validate_box(a)
    validate_box(b)
    if len(a) != len(b):
        _fail("box dimensionality mismatch")
    aa: Box = tuple((pair[0], pair[1]) for pair in a)
    bb: Box = tuple((pair[0], pair[1]) for pair in b)
    dims = len(aa)

    def rec(cur: Box, d0: int) -> list[Box]:
        if d0 == dims:
            return []
        clo, chi = cur[d0]
        blo, bhi = bb[d0]
        inter_lo = max(clo, blo)
        inter_hi = min(chi, bhi)
        if inter_lo > inter_hi:
            return [cur]
        pieces: list[Box] = []
        if clo < inter_lo:
            left = list(cur)
            left[d0] = (clo, inter_lo - 1)
            pieces.append(tuple(left))
        if inter_hi < chi:
            right = list(cur)
            right[d0] = (inter_hi + 1, chi)
            pieces.append(tuple(right))
        middle = list(cur)
        middle[d0] = (inter_lo, inter_hi)
        pieces.extend(rec(tuple(middle), d0 + 1))
        return pieces

    return sorted(set(rec(aa, 0)))


def union_boxes(boxes: list) -> list[Box]:
    """Return a pairwise-disjoint exact cover of the input union."""
    ordered = normalize_boxes(boxes)
    result: list[Box] = []
    for box in ordered:
        uncovered = [box]
        for accepted in result:
            next_uncovered: list[Box] = []
            for piece in uncovered:
                next_uncovered.extend(subtract_box(piece, accepted))
            uncovered = next_uncovered
            if not uncovered:
                break
        result.extend(uncovered)
    return sorted(set(result))


def intersect_boxes(a_list: list, b_list: list) -> list[Box]:
    """Return a pairwise-disjoint exact cover of ``union(a) ∩ union(b)``.

    Each side is first normalized to disjoint boxes.  Intersections of those
    boxes remain pairwise disjoint because a common point would contradict
    disjointness on at least one side.
    """
    aa = union_boxes(a_list)
    bb = union_boxes(b_list)
    if not aa or not bb:
        return []
    if len(aa[0]) != len(bb[0]):
        _fail("box dimensionality mismatch")
    result: list[Box] = []
    for left in aa:
        for right in bb:
            inter = box_intersection(left, right)
            if inter is not None:
                result.append(inter)
    return sorted(set(result))


def subtract_boxes(a_list: list, b_list: list) -> list[Box]:
    """Return an exact pairwise-disjoint cover of the first union minus the second."""
    aa = union_boxes(a_list)
    bb = union_boxes(b_list)
    if aa and bb and len(aa[0]) != len(bb[0]):
        _fail("box dimensionality mismatch")
    result: list[Box] = []
    for base in aa:
        pieces = [base]
        for cutter in bb:
            next_pieces: list[Box] = []
            for piece in pieces:
                next_pieces.extend(subtract_box(piece, cutter))
            pieces = next_pieces
            if not pieces:
                break
        result.extend(pieces)
    return sorted(set(result))


def box_volume(box: tuple) -> int:
    """Return the number of integer points in a closed box."""
    validate_box(box)
    volume = 1
    for lo, hi in box:
        volume *= hi - lo + 1
    return volume


def boxes_overlap_any(boxes: list) -> list[tuple[int, int]]:
    """Return all original-index pairs whose boxes have a common point."""
    if not isinstance(boxes, (list, tuple)):
        _fail("boxes must be a list")
    for box in boxes:
        validate_box(box)
    pairs: list[tuple[int, int]] = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if boxes_intersect(boxes[i], boxes[j]):
                pairs.append((i, j))
    return pairs


def canonicalize_cover(boxes: list) -> list[Box]:
    """Normalize a cover and repeatedly merge compatible adjacent boxes.

    The deterministic merge pass preserves the exact cover and disjointness,
    but it is a simple heuristic and does not promise the fewest possible
    boxes.
    """
    current = union_boxes(boxes)
    if not current:
        return []
    dims = len(current[0])
    while True:
        merged = False
        for i in range(len(current)):
            for j in range(i + 1, len(current)):
                first, second = current[i], current[j]
                for d in range(dims):
                    if any(
                        k != d and first[k] != second[k]
                        for k in range(dims)
                    ):
                        continue
                    flo, fhi = first[d]
                    slo, shi = second[d]
                    if fhi + 1 < slo or shi + 1 < flo:
                        continue
                    combined = list(first)
                    combined[d] = (min(flo, slo), max(fhi, shi))
                    current = sorted(current[:i] + current[i + 1 : j] + current[j + 1 :] + [tuple(combined)])
                    merged = True
                    break
                if merged:
                    break
            if merged:
                break
        if not merged:
            return sorted(current)


__all__ = [
    "validate_box",
    "normalize_boxes",
    "box_intersection",
    "boxes_intersect",
    "box_contains",
    "point_in_box",
    "subtract_box",
    "union_boxes",
    "intersect_boxes",
    "subtract_boxes",
    "box_volume",
    "boxes_overlap_any",
    "canonicalize_cover",
]
