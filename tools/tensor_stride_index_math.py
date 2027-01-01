"""CPU reference for tensor indexing, broadcasting and strided views.

Shapes, strides and coordinates are lists or tuples of plain Python integers.
Each argument is read into a tuple for both validation and arithmetic. All
addresses and strides count elements. A scalar has one coordinate () at its
offset. A zero extent gives an empty view with no address bounds. Both
contiguous layouts use pure products, so a zero factor propagates to every
stride that includes it.

Broadcasting starts from a C-contiguous input. For example, the same element
can be located through the expanded strides or through the input coordinate.

    >>> src, dst = (3, 1, 4), (3, 5, 4)
    >>> broadcast_view_spec(src, dst)
    (4, 0, 1)
    >>> linear_offset((2, 3, 1), dst, broadcast_view_spec(src, dst))
    9
    >>> ijk = broadcast_index_map(src, dst, (2, 3, 1))
    >>> linear_offset(ijk, src, contiguous_strides(src))
    9

Exact overlap checks enumerate up to 200,000 elements by default. The limit
counts coordinates, including those that share an address. Pass an inclusive
max_numel_check to as_strided_numel_and_offsets to adjust it. A larger view
raises ValueError. For a check without enumeration, a True result from
conservative_nonoverlap_stride_rule proves uniqueness. False is inconclusive.

Translating a view preserves collisions. Check storage bounds separately.

    >>> view = as_strided_numel_and_offsets((3,), (-1,), offset=2)
    >>> check_view_bounds(view["min_addr"], view["max_addr"], 3)
    True
    >>> view["overlaps_itself"]
    False

Run the CPU tests and examples from the repository root with Python 3.13.

    python -B tests/runtime_reliability/test_tensor_stride_index_math.py -v
    python -B -m doctest tools/tensor_stride_index_math.py
"""

import math
from collections.abc import Sequence
from itertools import product, zip_longest


def _require_int(value: int, name: str, *, nonnegative: bool = False) -> None:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")


def _int_tuple(values: Sequence[int], name: str) -> tuple[int, ...]:
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{name} must be a list or tuple")
    snapshot = tuple(values)
    if any(type(value) is not int for value in snapshot):
        raise ValueError(f"{name} must contain only integers")
    return snapshot


def normalize_shape(shape: Sequence[int], *, name: str = "shape") -> tuple[int, ...]:
    """Return the nonnegative extents, allowing scalar and empty shapes."""
    shape = _int_tuple(shape, name)
    if any(size < 0 for size in shape):
        raise ValueError(f"{name} dimensions must be nonnegative")
    return shape


def normalize_strides(strides: Sequence[int], ndim: int) -> tuple[int, ...]:
    """Require one signed stride per dimension, including zero strides."""
    _require_int(ndim, "ndim", nonnegative=True)
    strides = _int_tuple(strides, "strides")
    if len(strides) != ndim:
        raise ValueError("strides length must match the rank")
    return strides


def normalize_axis(axis: int, ndim: int) -> int:
    """Resolve a possibly negative axis. Scalars have no valid axis."""
    _require_int(ndim, "ndim", nonnegative=True)
    _require_int(axis, "axis")
    if not -ndim <= axis < ndim:
        raise ValueError("axis out of range")
    return axis + ndim if axis < 0 else axis


def _prefix_products(sizes: Sequence[int]) -> tuple[int, ...]:
    strides = []
    step = 1
    for size in sizes:
        strides.append(step)
        step *= size
    return tuple(strides)


def contiguous_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """C order. Each stride is the product of all following extents, zeros included."""
    return _prefix_products(normalize_shape(shape)[::-1])[::-1]


def fortran_strides(shape: Sequence[int]) -> tuple[int, ...]:
    """Fortran order. Each stride is the product of all preceding extents."""
    return _prefix_products(normalize_shape(shape))


def _normalize_indices(indices: Sequence[int], shape: Sequence[int]) -> tuple[int, ...]:
    indices = _int_tuple(indices, "indices")
    if len(indices) != len(shape):
        raise ValueError("indices length must match the rank")
    if any(not 0 <= index < size for index, size in zip(indices, shape)):
        raise ValueError("index out of range")
    return indices


def linear_offset(
    indices: Sequence[int],
    shape: Sequence[int],
    strides: Sequence[int],
    offset: int = 0,
) -> int:
    """Return the signed element address of an in-range coordinate."""
    shape = normalize_shape(shape)
    strides = normalize_strides(strides, len(shape))
    indices = _normalize_indices(indices, shape)
    _require_int(offset, "offset")
    return offset + math.sumprod(indices, strides)


def broadcast_shapes(*shapes: Sequence[int]) -> tuple[int, ...]:
    """Right-align shapes. Each axis can have at most one distinct non-unit size."""
    return _broadcast_result(*(normalize_shape(shape) for shape in shapes))


def _broadcast_result(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    aligned = (reversed(shape) for shape in shapes)
    result = []
    for sizes in zip_longest(*aligned, fillvalue=1):
        non_unit = {size for size in sizes if size != 1}
        if len(non_unit) > 1:
            raise ValueError("shapes are incompatible for broadcasting")
        result.append(next(iter(non_unit), 1))
    return tuple(reversed(result))


def _broadcast_layout(
    in_shape: Sequence[int], out_shape: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    src = normalize_shape(in_shape, name="in_shape")
    dst = normalize_shape(out_shape, name="out_shape")
    if _broadcast_result(src, dst) != dst:
        raise ValueError("input cannot broadcast to the requested output shape")
    return src, dst, len(dst) - len(src)


def broadcast_view_spec(
    in_shape: Sequence[int], out_shape: Sequence[int]
) -> tuple[int, ...]:
    """Expand C-contiguous input strides, zeroing new and expanded axes."""
    in_shape, out_shape, padding = _broadcast_layout(in_shape, out_shape)
    strides = contiguous_strides(in_shape)
    return (0,) * padding + tuple(
        0 if size == 1 and target != 1 else step
        for size, target, step in zip(in_shape, out_shape[padding:], strides)
    )


def broadcast_index_map(
    in_shape: Sequence[int], out_shape: Sequence[int], out_indices: Sequence[int]
) -> tuple[int, ...]:
    """Validate the whole output coordinate and map it to the input."""
    in_shape, out_shape, padding = _broadcast_layout(in_shape, out_shape)
    indices = _normalize_indices(out_indices, out_shape)
    return tuple(
        0 if size == 1 else index
        for size, index in zip(in_shape, indices[padding:])
    )


def as_strided_numel_and_offsets(
    shape: Sequence[int],
    strides: Sequence[int],
    offset: int = 0,
    *,
    max_numel_check: int = 200_000,
) -> dict:
    """Enumerate exact addresses under a size cap. Empty views have no extrema."""
    shape = normalize_shape(shape)
    strides = normalize_strides(strides, len(shape))
    _require_int(offset, "offset")
    _require_int(max_numel_check, "max_numel_check", nonnegative=True)
    numel = math.prod(shape)
    if numel > max_numel_check:
        raise ValueError("view exceeds max_numel_check")

    addresses = set()
    if numel:
        # product pools its inputs, so even constructing it can be costly for
        # an empty view with a very large nonempty axis.
        addresses = {
            offset + math.sumprod(indices, strides)
            for indices in product(*(range(size) for size in shape))
        }
    return {
        "numel": numel,
        "min_addr": min(addresses, default=None),
        "max_addr": max(addresses, default=None),
        "distinct_addr_count": len(addresses),
        "overlaps_itself": len(addresses) < numel,
    }


def check_view_bounds(
    min_addr: int | None, max_addr: int | None, base_storage_size: int
) -> bool:
    """An empty view (both extrema absent) fits even in zero-sized storage."""
    _require_int(base_storage_size, "base_storage_size", nonnegative=True)
    if min_addr is None and max_addr is None:
        return True
    _require_int(min_addr, "min_addr")
    _require_int(max_addr, "max_addr")
    return 0 <= min_addr <= max_addr < base_storage_size


def is_non_overlapping_exact(shape: Sequence[int], strides: Sequence[int]) -> bool:
    """Test address uniqueness by enumeration with the default element cap."""
    return not as_strided_numel_and_offsets(shape, strides)["overlaps_itself"]


def conservative_nonoverlap_stride_rule(
    shape: Sequence[int], strides: Sequence[int]
) -> bool:
    """True proves non-overlap. False is inconclusive and can overreport overlap.

    Sort varying axes by absolute stride. If each step exceeds the entire
    address span of earlier axes, the largest differing axis of any two
    coordinates cannot be cancelled by the others, regardless of sign.
    """
    shape = normalize_shape(shape)
    strides = normalize_strides(strides, len(shape))
    if 0 in shape:
        return True
    axes = sorted(
        (abs(step), size) for size, step in zip(shape, strides) if size > 1
    )
    span = 0
    for step, size in axes:
        if step <= span:
            return False
        span += (size - 1) * step
    return True
