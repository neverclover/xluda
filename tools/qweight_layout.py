"""Bit-exact INT4/FP4 weight layout reference for ROADMAP.md Track 2B.

Use this CPU-only reference to check the nibble order, column interleave and
K-group boundaries of weight-quantized GEMV kernels (Marlin/AWQ/GPTQ). FP4
values are opaque four-bit codes. No rounding, scaling or FP4 arithmetic occurs.

Byte and signed conversions
    pack_uint4(vals) -> bytes consumes an iterable once, little-nibble-first.
    Even indices occupy bits 0..3 and odd indices bits 4..7 of byte i // 2,
    so byte 0 is v0 | (v1 << 4). An odd tail has a zero high nibble.
    unpack_uint4(data, count) -> list[int] needs the original count to strip
    that padding. The byte length must be exactly (count + 1) // 2.
    uint4_to_int4(u) -> int and int4_to_uint4(v) -> int convert between
    raw codes 0..15 and two's-complement integers -8..7.

Unsigned words
    pack_int32_interleaved(vals8, order=INTERLEAVE_ORDER) -> int packs eight
    codes. Each order[j] names the input for output slot j, from low to high:
        w |= (vals8[order[j]] & 0xF) << (4*j)
    unpack_int32_interleaved(w, order=INTERLEAVE_ORDER) -> list[int] writes
    slot j back to index order[j]. The order must permute 0..7 and defaults
    to (0, 4, 1, 5, 2, 6, 3, 7). Bit 31 is data, so words are unsigned
    Python integers in 0..4294967295.

Rectangular matrices
    pack_matrix_uint4_interleaved(rows, *, order=INTERLEAVE_ORDER, pad_value=0)
    -> list[list[int]] groups columns independently per row. The permutation
    of 0..len(order)-1 determines the group width (1..8 codes per word).
    A short last group is padded on the right with pad_value (0..15) before
    permutation. Bits above the group's 4 * len(order) bits must be zero.
    unpack_matrix_uint4_interleaved(packed_rows, orig_cols, *,
    order=INTERLEAVE_ORDER, drop_padding=True) -> list[list[int]] restores
    logical column order, then keeps orig_cols columns or all padded columns
    if drop_padding is false. Empty matrices and zero-width rows are valid.

K groups
    group_index(k, group_size) -> int returns k // group_size.
    build_group_offsets(num_k, group_size) -> list[int] returns every group
    start followed by the exclusive end num_k exactly once, even for num_k=0.

Counts and indices are nonnegative, group_size is positive, and integer
arguments exclude bool. Non-integer pack_uint4 elements, non-bytes data,
incorrect matrix container types and non-boolean drop_padding raise TypeError.
Invalid ranges, permutations, word inputs, ragged rows and length mismatches
raise ValueError.

Keep the original column count alongside packed weights.

    >>> rows = [list(range(11))]
    >>> words = pack_matrix_uint4_interleaved(rows, pad_value=13)
    >>> [hex(w) for w in words[0]]
    ['0x73625140', '0xdddad9d8']
    >>> unpack_matrix_uint4_interleaved(words, orig_cols=11) == rows
    True

For a custom layout, save the order too. Pass the same order to both
functions. The decoder reverses the permutation before removing padding.
Use drop_padding=False to inspect the entire last group.

    >>> order = (2, 5, 0, 7, 1, 4, 6, 3)
    >>> words = pack_matrix_uint4_interleaved(rows, order=order, pad_value=15)
    >>> [hex(w) for w in words[0]]
    ['0x36417052', '0xfff9f8fa']
    >>> unpack_matrix_uint4_interleaved(words, 11, order=order) == rows
    True
    >>> padded = unpack_matrix_uint4_interleaved(
    ...     words, 11, order=order, drop_padding=False
    ... )
    >>> padded[0][8:]
    [8, 9, 10, 15, 15, 15, 15, 15]

Run the examples and the full CPU test suite from the repository root.

    python -B -m doctest tools/qweight_layout.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_qweight_layout.py" -v

Append -k MatrixBoundaryTests to the unittest command to run only the matrix
boundary cases and the 50 reproducible random shapes (seed 2027).
"""

from collections.abc import Iterable, Sequence


INTERLEAVE_ORDER = (0, 4, 1, 5, 2, 6, 3, 7)
INT32_INTERLEAVE = INTERLEAVE_ORDER
assert sorted(INTERLEAVE_ORDER) == list(range(8))


def _is_integer(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_int(
    value: int, name: str, minimum: int = 0, maximum: int | None = None
) -> None:
    if not _is_integer(value):
        raise ValueError(f"{name} must be an integer, excluding bool")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f">= {minimum}" if maximum is None else f"in {minimum}..{maximum}"
        raise ValueError(f"{name} must be {bounds}")


def pack_uint4(vals: Iterable[int]) -> bytes:
    """Pack pairs of raw codes into bytes, low nibble first."""
    data = bytearray()
    for i, value in enumerate(vals):
        if not _is_integer(value):
            raise TypeError(f"vals[{i}] must be an integer, excluding bool")
        if not 0 <= value <= 15:
            raise ValueError(f"vals[{i}] must be in 0..15")
        if i % 2 == 0:
            data.append(value)
        else:
            data[-1] |= value << 4
    return bytes(data)


def unpack_uint4(data: bytes, count: int) -> list[int]:
    """Read count codes, ignoring the unused high nibble for an odd count."""
    _check_int(count, "count")
    if not isinstance(data, bytes):
        raise TypeError("data must be bytes")
    expected = (count + 1) // 2
    if len(data) != expected:
        raise ValueError(
            f"count={count} requires exactly {expected} bytes, got {len(data)}"
        )
    return [(data[i // 2] >> (4 * (i % 2))) & 0xF for i in range(count)]


def uint4_to_int4(u: int) -> int:
    """Interpret a nibble as a signed two's-complement value."""
    _check_int(u, "u", 0, 15)
    return u - 16 if u >= 8 else u


def int4_to_uint4(v: int) -> int:
    """Return the four raw bits of a signed INT4 value."""
    _check_int(v, "v", -8, 7)
    return v & 0xF


def _check_order(order: tuple[int, ...], *, full_word: bool) -> None:
    if not isinstance(order, Sequence) or not 1 <= len(order) <= 8:
        raise ValueError("order must contain 1..8 indices")
    if full_word and len(order) != 8:
        raise ValueError("order must contain exactly 8 indices for a full word")
    expected = list(range(len(order)))
    if not all(_is_integer(i) for i in order) or sorted(order) != expected:
        raise ValueError(f"order must be a permutation of 0..{len(order) - 1}")


def _pack_group(values: Sequence[int], order: tuple[int, ...]) -> int:
    word = 0
    for slot, index in enumerate(order):
        value = values[index]
        _check_int(value, f"values[{index}]", 0, 15)
        word |= value << (4 * slot)
    return word


def _unpack_group(word: int, order: tuple[int, ...]) -> list[int]:
    _check_int(word, "w", 0, (1 << (4 * len(order))) - 1)
    values = [0] * len(order)
    for slot, index in enumerate(order):
        values[index] = (word >> (4 * slot)) & 0xF
    return values


def pack_int32_interleaved(
    vals8: Sequence[int], order: tuple[int, ...] = INTERLEAVE_ORDER
) -> int:
    """Gather eight raw codes in slot order into an unsigned 32-bit word."""
    _check_order(order, full_word=True)
    if not isinstance(vals8, Sequence) or len(vals8) != 8:
        raise ValueError("vals8 must be a sequence of exactly 8 uint4 values")
    return _pack_group(vals8, order)


def unpack_int32_interleaved(
    w: int, order: tuple[int, ...] = INTERLEAVE_ORDER
) -> list[int]:
    """Scatter the eight nibbles of an unsigned word to their input indices."""
    _check_order(order, full_word=True)
    return _unpack_group(w, order)


def _matrix_cols(rows: list[list[int]]) -> int:
    if not isinstance(rows, list) or any(not isinstance(row, list) for row in rows):
        raise TypeError("matrix must be a list of lists")
    cols = len(rows[0]) if rows else 0
    if any(len(row) != cols for row in rows):
        raise ValueError("matrix rows must have equal lengths")
    return cols


def pack_matrix_uint4_interleaved(
    rows: list[list[int]],
    *,
    order: tuple[int, ...] = INTERLEAVE_ORDER,
    pad_value: int = 0,
) -> list[list[int]]:
    """Pad each row in logical column order, then interleave each group."""
    _check_order(order, full_word=False)
    _check_int(pad_value, "pad_value", 0, 15)
    cols = _matrix_cols(rows)
    width = len(order)
    packed_rows = []
    for row in rows:
        words = []
        for start in range(0, cols, width):
            group = row[start : start + width]
            group.extend([pad_value] * (width - len(group)))
            words.append(_pack_group(group, order))
        packed_rows.append(words)
    return packed_rows


def unpack_matrix_uint4_interleaved(
    packed_rows: list[list[int]],
    orig_cols: int,
    *,
    order: tuple[int, ...] = INTERLEAVE_ORDER,
    drop_padding: bool = True,
) -> list[list[int]]:
    """Undo the interleave before optionally removing each row's padding."""
    _check_order(order, full_word=False)
    _check_int(orig_cols, "orig_cols")
    if not isinstance(drop_padding, bool):
        raise TypeError("drop_padding must be a bool")
    available = _matrix_cols(packed_rows) * len(order)
    if orig_cols > available:
        raise ValueError(
            f"orig_cols={orig_cols} exceeds the {available} decoded columns"
        )
    rows = []
    for words in packed_rows:
        row = []
        for word in words:
            row.extend(_unpack_group(word, order))
        rows.append(row[:orig_cols] if drop_padding else row)
    return rows


def group_index(k: int, group_size: int) -> int:
    """Return the zero-based group containing K index k."""
    _check_int(k, "k")
    _check_int(group_size, "group_size", 1)
    return k // group_size


def build_group_offsets(num_k: int, group_size: int) -> list[int]:
    """Return group starts and the exclusive end of the last group."""
    _check_int(num_k, "num_k")
    _check_int(group_size, "group_size", 1)
    offsets = list(range(0, num_k, group_size))
    offsets.append(num_k)
    return offsets
