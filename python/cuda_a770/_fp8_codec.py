"""Bit-exact OCP E4M3FN and E5M2 conversion through IEEE binary32.

The low seven bits of a finite FP8 byte increase with magnitude. For m
fraction bits and stored exponent E, the significand is M for E = 0 and
2**m + M otherwise. Multiply it by 2**(max(E, 1) - bias - m). Thus E4M3FN
starts at 2**-9 (0x01), reaches 2**-6 at 0x08 and ends at 1.75 * 2**8
(0x7E). E5M2 starts at 2**-16 (0x01), reaches 2**-14 at 0x04 and ends
at 1.75 * 2**15 (0x7B). All these values are exact in Python floats.

Encoding first converts to binary32. Integer shifts align the significand
to the target spacing, including the fixed spacing below min_normal.
The discarded bits determine round-to-nearest, ties-to-even. Incrementing
the entire magnitude carries across exponent boundaries. Both signed zeros
survive, and every finite byte round-trips through decode and encode.

Finite FP32 magnitudes strictly above max_normal overflow before FP8 rounding.
By default overflow clamps to the signed finite limit. With saturate=False
it yields signed NaN (0x7F/0xFF) for E4M3FN or infinity (0x7C/0xFC) for
E5M2. Input infinities round-trip in E5M2 and overflow in E4M3FN. Decoding
normalizes both E4M3FN NaNs and all six E5M2 NaNs to math.nan, discarding
the sign and payload. Encoding any NaN yields the positive quiet NaN 0x7F.

Scalar conversion uses O(1) time and space for fixed-width inputs. Batch
conversion consumes its iterable once in O(n) time with O(n) output space.
Byte codes must be integers other than bool. Wrong types raise TypeError,
and out-of-range codes or unknown formats raise ValueError.

Batch encoders read numeric values from an iterable. Batch decoders read
one FP8 code per raw byte from bytes, bytearray or memoryview, including
typed views. C-contiguous views need no input copy. Other views are packed
in logical C order before decoding, using O(n) temporary storage.

    data = encode_e4m3_bytes([1.0, -0.0, 448.0])
    decode_e4m3_bytes(memoryview(data)[1:])  # [-0.0, 448.0]

Run directly from the repository root. The default format is e4m3fn.

    python python/cuda_a770/_fp8_codec.py encode 1 -0.0 448
    python python/cuda_a770/_fp8_codec.py decode 0x38 128 0x7E
    python python/cuda_a770/_fp8_codec.py --format e5m2 encode --no-saturate 65536

Use -- before positional values such as -inf. Encoding prints hexadecimal
bytes. Decoding accepts decimal or 0x-prefixed bytes and prints floats.

Run the CPU tests from the repository root. Append -k TestFP8Stress for
the boundary and stress cases only, including 20,000 seeded binary64
samples per format, half-interval error checks and re-encoding stability.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p test_fp8_codec.py -v
"""

import math
import struct
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class FP8Format:
    """Layout and positive limits. nan_code is the canonical NaN byte."""

    name: str
    exp_bits: int
    mant_bits: int
    bias: int
    has_inf: bool
    has_nan: bool
    nan_code: int | None
    max_normal: float
    min_normal: float
    min_subnormal: float


_NAN = 0x7F
_E5M2_INF = 0x7C
E4M3FN = FP8Format(
    name="e4m3fn", exp_bits=4, mant_bits=3, bias=7,
    has_inf=False, has_nan=True, nan_code=_NAN,
    max_normal=448.0, min_normal=2.0**-6, min_subnormal=2.0**-9,
)
E5M2 = FP8Format(
    name="e5m2", exp_bits=5, mant_bits=2, bias=15,
    has_inf=True, has_nan=True, nan_code=_NAN,
    max_normal=57344.0, min_normal=2.0**-14, min_subnormal=2.0**-16,
)

_F32 = struct.Struct("<f")
_U32 = struct.Struct("<I")


def _max_finite_code(fmt: FP8Format) -> int:
    if not isinstance(fmt, FP8Format):
        raise TypeError("fmt must be an FP8Format")
    if fmt == E4M3FN:
        return 0x7E
    if fmt == E5M2:
        return 0x7B
    raise ValueError("unsupported FP8 format")


def _check_code(code: int) -> None:
    if isinstance(code, bool) or not isinstance(code, int):
        raise TypeError("FP8 code must be an integer other than bool")
    if not 0 <= code <= 255:
        raise ValueError("FP8 code must be in [0, 255]")


def is_nan_code(code: int, fmt: FP8Format) -> bool:
    """Return whether the byte is any NaN encoding, ignoring the sign."""
    _check_code(code)
    last = _max_finite_code(fmt)
    # E5M2 reserves one more magnitude for infinity before the NaN range.
    return (code & 0x7F) > (_E5M2_INF if fmt.has_inf else last)


def decode(bits: int, fmt: FP8Format) -> float:
    """Decode one byte. Invalid types raise TypeError, invalid ranges ValueError."""
    _check_code(bits)
    last = _max_finite_code(fmt)
    sign = -1.0 if bits & 0x80 else 1.0
    magnitude = bits & 0x7F
    if magnitude > last:
        if fmt.has_inf and magnitude == _E5M2_INF:
            return math.copysign(math.inf, sign)
        return math.nan

    exponent, fraction = divmod(magnitude, 1 << fmt.mant_bits)
    if exponent:
        fraction |= 1 << fmt.mant_bits
    else:
        exponent = 1
    value = math.ldexp(fraction, exponent - fmt.bias - fmt.mant_bits)
    return math.copysign(value, sign)


def decode_e4m3(code: int) -> float:
    """Decode an E4M3FN byte with the same validation as decode."""
    return decode(code, E4M3FN)


def decode_e5m2(code: int) -> float:
    """Decode an E5M2 byte with the same validation as decode."""
    return decode(code, E5M2)


def _encoding_limits(fmt: FP8Format, saturate: bool) -> tuple[int, int]:
    """Validate the conversion options once, even for an empty batch."""
    if not isinstance(saturate, bool):
        raise TypeError("saturate must be a bool")
    last = _max_finite_code(fmt)
    overflow = last if saturate else (_E5M2_INF if fmt.has_inf else _NAN)
    return last, overflow


def encode(value: float, fmt: FP8Format, *, saturate: bool = True) -> int:
    """Encode an int or float using FP32 and RNE. Booleans mean 0 and 1.

    saturate controls overflow only. A representable infinity stays infinite.
    """
    last, overflow = _encoding_limits(fmt, saturate)
    return _encode_value(value, fmt, last, overflow)


def _encode_value(value: float, fmt: FP8Format, last: int, overflow: int) -> int:
    if not isinstance(value, (int, float)):
        raise TypeError("value must be an int or float")
    try:
        number = float(value)
        word = _U32.unpack(_F32.pack(number))[0]
    except OverflowError:
        # Covers both arbitrary-size Python integers and finite FP64 inputs.
        return (0x80 if value < 0 else 0) | overflow

    sign = (word >> 24) & 0x80
    exponent = (word >> 23) & 0xFF
    fraction = word & 0x7FFFFF
    if exponent == 0xFF:
        if fraction:
            return _NAN
        if fmt.has_inf and math.isinf(number):
            return sign | _E5M2_INF
        return sign | overflow
    if exponent == 0:
        # Even the largest FP32 subnormal is below half an FP8 subnormal.
        return sign

    target_exp = exponent - 127 + fmt.bias
    shift = 23 - fmt.mant_bits
    if target_exp < 1:
        # Align once to the minimum normal exponent to avoid double rounding.
        shift += 1 - target_exp
        target_exp = 1

    unit = 1 << shift
    kept, remainder = divmod((1 << 23) | fraction, unit)
    # The hidden bit in kept supplies one exponent unit for normal values.
    lower = ((target_exp - 1) << fmt.mant_bits) + kept
    if lower > last or (lower == last and remainder):
        return sign | overflow

    halfway = unit >> 1
    if remainder > halfway or (remainder == halfway and lower & 1):
        lower += 1
    return sign | lower


def _encode_bytes(values: Iterable[float], fmt: FP8Format, saturate: bool) -> bytes:
    last, overflow = _encoding_limits(fmt, saturate)
    return bytes(_encode_value(value, fmt, last, overflow) for value in values)


def encode_e4m3_bytes(values: Iterable[float], *, saturate: bool = True) -> bytes:
    """Pack E4M3FN values into one byte per input, in order."""
    return _encode_bytes(values, E4M3FN, saturate)


def encode_e5m2_bytes(values: Iterable[float], *, saturate: bool = True) -> bytes:
    """Pack E5M2 values into one byte per input, in order."""
    return _encode_bytes(values, E5M2, saturate)


def _decode_bytes(data: bytes | bytearray | memoryview, fmt: FP8Format) -> list[float]:
    if isinstance(data, memoryview):
        # Even a contiguous view cannot be cast if a multidimensional axis is empty.
        if data.nbytes == 0:
            return []
        # Iterating a typed view directly could give signed or multibyte values.
        data = data.cast("B") if data.c_contiguous else data.tobytes()
    elif not isinstance(data, (bytes, bytearray)):
        raise TypeError("data must be bytes, bytearray or memoryview")
    return [decode(code, fmt) for code in data]


def decode_e4m3_bytes(data: bytes | bytearray | memoryview) -> list[float]:
    """Unpack an E4M3FN byte sequence into floats."""
    return _decode_bytes(data, E4M3FN)


def decode_e5m2_bytes(data: bytes | bytearray | memoryview) -> list[float]:
    """Unpack an E5M2 byte sequence into floats."""
    return _decode_bytes(data, E5M2)


def to_torch_float8_bits(
    values: Iterable[float], dtype_str: str = "e4m3fn"
) -> list[int]:
    """Return uint8 codes for a short or fully qualified float8 dtype name."""
    if not isinstance(dtype_str, str):
        raise TypeError("dtype_str must be a string")
    name = dtype_str.lower().removeprefix("torch.").removeprefix("float8_")
    if name == E4M3FN.name:
        fmt = E4M3FN
    elif name == E5M2.name:
        fmt = E5M2
    else:
        raise ValueError("expected e4m3fn or e5m2")
    return [encode(value, fmt) for value in values]


def main(argv: list[str] | None = None) -> int:
    """Convert command-line values and print one space-separated line."""
    import argparse

    def byte_code(text: str) -> int:
        return int(text, 16 if text.lower().startswith("0x") else 10)

    parser = argparse.ArgumentParser(description="Convert FP8 codes and floats.")
    formats = {fmt.name: fmt for fmt in (E4M3FN, E5M2)}
    parser.add_argument("--format", choices=formats, default=E4M3FN.name)
    actions = parser.add_subparsers(dest="action", required=True)
    pack = actions.add_parser("encode", help="convert floats to hex bytes")
    pack.add_argument("--no-saturate", action="store_true")
    pack.add_argument("values", nargs="+", type=float)
    unpack = actions.add_parser("decode", help="convert decimal or hex bytes to floats")
    unpack.add_argument("codes", nargs="+", type=byte_code)
    args = parser.parse_args(argv)
    fmt = formats[args.format]
    if args.action == "encode":
        codes = (encode(x, fmt, saturate=not args.no_saturate) for x in args.values)
        print(" ".join(f"0x{code:02X}" for code in codes))
    else:
        try:
            print(" ".join(str(decode(code, fmt)) for code in args.codes))
        except ValueError as exc:
            parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
