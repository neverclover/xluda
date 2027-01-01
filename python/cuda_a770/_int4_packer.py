"""Pack W4A16 integer weights, read a prefix and dequantize by group on the CPU.

Byte i holds values 2*i and 2*i+1. In lo_first order the first value
occupies bits 0..3, matching tools/qweight_layout.py. In hi_first order
it occupies bits 4..7. Signed values use four-bit two's complement
(-8..7 encoded as v & 15). Unsigned values are raw codes 0..15.

Keep the original count alongside the (n + 1) // 2 packed bytes. An odd
tail leaves the other nibble zero. Decoding without a count includes that
zero, which is indistinguishable from a real weight. A shorter count ignores
all remaining bits. roundtrip_nibbles returns the canonical bytes for this
prefix, clearing any unused bits even if the source padding was nonzero.
The count limit is always 2 * len(data). Memoryviews supply raw bytes in
logical order. Pass a byte view (e.g. words.cast("B")) to address every
byte of a wider typed buffer.

For positive group_size, group g = i // group_size uses (q - zp) * scale
in Python float arithmetic, with zp = 0 for symmetric weights. Each supplied
parameter vector must have ceil(n / group_size) entries, including one for
a short final group. Empty input or a nonpositive group_size denotes zero
groups and returns [] with empty parameter vectors.

packed_size takes O(1) time. The other operations take O(n) time in the
number of processed weights. Packing uses a bytearray of the output size
before conversion to bytes. Dequantization and decoding ordinary byte streams
use O(1) auxiliary space. Strided views that require format conversion copy
the rows covering the prefix. Round trips materialize the decoded list.

CLI examples from the repository root (hex bytes in stream order)

    python -B python/cuda_a770/_int4_packer.py --unsigned pack 0 1 2 15
    python -B python/cuda_a770/_int4_packer.py unpack "f8 70" --count 3
    python -B python/cuda_a770/_int4_packer.py --order hi_first pack -8 -1 7
    python -B python/cuda_a770/_int4_packer.py unpack f870 --group-size 2 --scales 0.5 2

The first command prints "10 f2". The second prints [-8, -1, 0].

For asymmetric weights, decode only the original values before grouping.
Preserve fractional zero points even in a short final group.

    >>> raw = pack_u4([0, 7, 15, 2, 4], signed=False)
    >>> raw.hex(" ")
    '70 2f 04'
    >>> q = unpack_u4(raw, count=5, signed=False)
    >>> dequantize_groups(q, [0.5, 2.0], 3, zero_points=[7.5, 2.25])
    [-3.75, -0.25, 3.75, -0.5, 3.5]

Run the examples and the full CPU suite from the repository root.

    python -B -X utf8 -m doctest python/cuda_a770/_int4_packer.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_int4_packer.py" -v

Append -k BoundaryAndStressTests to the unittest command for the five
boundary and stress tests. They cover 500 reproducible lengths in all four
formats, invalid inputs, fractional zero points and a 100,000-weight round
trip. The two-second limit covers packing and unpacking together, excluding
input generation and result checks.
"""

from collections.abc import Sequence


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nibble_shifts(signed: bool, order: str) -> tuple[int, int]:
    """Validate the format even for empty streams and return even/odd shifts."""
    if not isinstance(signed, bool):
        raise TypeError("signed must be a bool")
    if order == "lo_first":
        return 0, 4
    if order == "hi_first":
        return 4, 0
    raise ValueError("order must be 'lo_first' or 'hi_first'")


def packed_size(n: int) -> int:
    """Return the byte count for n nibbles, including any final padding."""
    if not _is_int(n):
        raise TypeError("n must be an integer")
    if n < 0:
        raise ValueError("n must be nonnegative")
    return (n + 1) // 2


def pack_u4(
    values: Sequence[int], *, signed: bool = True, order: str = "lo_first"
) -> bytes:
    """Encode checked integers, leaving an unused final nibble at zero."""
    shifts = _nibble_shifts(signed, order)
    low, high = (-8, 7) if signed else (0, 15)
    data = bytearray(packed_size(len(values)))
    for i, value in enumerate(values):
        if not _is_int(value):
            raise TypeError(f"values[{i}] must be an integer, excluding bool")
        if not low <= value <= high:
            raise ValueError(f"values[{i}] must be in {low}..{high}")
        data[i // 2] |= (value & 0xF) << shifts[i % 2]
    return bytes(data)


def unpack_u4(
    data: bytes | bytearray | memoryview,
    count: int | None = None,
    *,
    signed: bool = True,
    order: str = "lo_first",
) -> list[int]:
    """Decode up to count nibbles from a byte stream, defaulting to both per byte."""
    shifts = _nibble_shifts(signed, order)
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("data must be bytes, bytearray or memoryview")
    capacity = 2 * len(data)
    if count is None:
        count = capacity
    elif not _is_int(count) or not 0 <= count <= capacity:
        raise ValueError(f"count must be an integer in 0..{capacity}")
    if count == 0:
        return []

    if isinstance(data, memoryview) and (data.ndim != 1 or data.format != "B"):
        if data.c_contiguous:
            data = data.cast("B")
        else:
            # Strided views cannot be cast. Stop at the last row we need.
            row_bytes = data.nbytes // len(data)
            last_row = (count - 1) // (2 * row_bytes)
            data = data[: last_row + 1].tobytes()

    values = []
    for i in range(count):
        u = (data[i // 2] >> shifts[i % 2]) & 0xF
        values.append(u - 16 if signed and u >= 8 else u)
    return values


def roundtrip_nibbles(
    data: bytes | bytearray | memoryview,
    count: int | None = None,
    *,
    order: str = "lo_first",
) -> bytes:
    """Decode and repack the requested prefix. Signedness preserves the raw bits."""
    codes = unpack_u4(data, count, signed=False, order=order)
    return pack_u4(codes, signed=False, order=order)


def dequantize_groups(
    values_q: Sequence[int],
    scales: Sequence[float],
    group_size: int,
    *,
    zero_points: Sequence[float] | None = None,
) -> list[float]:
    """Apply (q - zero_point) * scale per group, including a short last group."""
    if not _is_int(group_size):
        raise TypeError("group_size must be an integer")
    n = len(values_q)
    groups = (n + group_size - 1) // group_size if group_size > 0 else 0
    if len(scales) != groups:
        raise ValueError(f"expected {groups} scales")
    if zero_points is not None and len(zero_points) != groups:
        raise ValueError(f"expected {groups} zero_points")

    result = []
    for g in range(groups):
        scale = float(scales[g])
        zp = 0.0 if zero_points is None else float(zero_points[g])
        start = g * group_size
        for i in range(start, min(start + group_size, n)):
            q = values_q[i]
            if not _is_int(q):
                raise TypeError(f"values_q[{i}] must be an integer, excluding bool")
            result.append((float(q) - zp) * scale)
    return result


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Pack or decode INT4 weight bytes")
    parser.add_argument("--order", choices=("lo_first", "hi_first"), default="lo_first")
    parser.add_argument("--unsigned", action="store_true", help="use raw codes 0..15")
    commands = parser.add_subparsers(dest="command", required=True)
    pack = commands.add_parser("pack", help="encode decimal integers as hex bytes")
    pack.add_argument("values", nargs="*", type=int)
    unpack = commands.add_parser("unpack", help="decode and optionally rescale weights")
    unpack.add_argument("hex_bytes", help="hex string, optionally space separated")
    unpack.add_argument("--count", type=int)
    unpack.add_argument("--group-size", type=int)
    unpack.add_argument("--scales", type=float, nargs="*")
    unpack.add_argument("--zero-points", type=float, nargs="*")
    args = parser.parse_args()
    signed = not args.unsigned
    try:
        if args.command == "pack":
            print(pack_u4(args.values, signed=signed, order=args.order).hex(" "))
            return
        values = unpack_u4(
            bytes.fromhex(args.hex_bytes), args.count, signed=signed, order=args.order
        )
        if args.group_size is None and args.scales is None and args.zero_points is None:
            print(values)
            return
        if args.group_size is None or args.scales is None:
            parser.error("dequantization requires --group-size and --scales")
        weights = dequantize_groups(
            values, args.scales, args.group_size, zero_points=args.zero_points
        )
        print(weights)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    _main()
