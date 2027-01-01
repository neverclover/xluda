"""Bit-exact FP32 to bfloat16 conversion for dtype and quantization tests.

BF16 has one sign bit, eight exponent bits (bias 127) and seven fraction
bits. Its encoding is the high half of an FP32 word. Widening appends 16
zero bits, so both signed zeros, infinities and every finite BF16 value
round-trip exactly. The minimum subnormal is 2**-133, the minimum normal
is 2**-126 and the largest finite magnitude is 255 * 2**120 (code 0x7F7F).

Narrowing uses only integers. Truncation drops the low half toward zero.
RNE increments the retained half above the midpoint or at a midpoint
with odd retained LSB. Carries cross subnormal, exponent and infinity
boundaries naturally, with identical magnitude rules for either sign.
For normal FP32 inputs with a finite RNE result, the relative error is
at most 2**-8 (half the BF16 spacing at 1). Subnormals instead have an
absolute error bound of 2**-134. At FP32 magnitude 0x7F7F8000 and above,
finite inputs round to signed infinity under RNE. Truncation keeps all
finite FP32 inputs finite. Both modes preserve the NaN and Inf classes.

Both rounding modes bypass rounding for NaNs. With the sign preserved
and exponent 0xFF, the BF16 fraction depends on the top seven FP32
fraction bits p and the quiet_nan option.

    quiet_nan       p == 0       p != 0
    True            0x40         p | 0x40
    False           0x01         p

Thus a payload confined to discarded bits can never become infinity.
Use fp32_bits_to_bf16 for signaling NaNs since converting through a Python
float can quiet them. Numeric inputs pass through float and then FP32
before BF16 rounding. Overflow at either conversion gives signed infinity.
The FP32 numeric helper accepts bool as 0 or 1. BF16 numeric inputs and
unsigned bit patterns exclude bool. Byte streams use little-endian words
and the encoder always quiets NaNs.

Scalar conversions take constant time and space for fixed-width inputs.
For n elements, batch conversion takes O(n) time and O(n) output space,
consuming input in one pass.

CLI examples from the repository root (each prints one result)

    python -B python/cuda_a770/_bf16_round.py --value 1.0
    python -B python/cuda_a770/_bf16_round.py --bits 0x3F818000 --rounding truncate
    python -B python/cuda_a770/_bf16_round.py --bits 0x7F800001 --keep-signaling
    python -B python/cuda_a770/_bf16_round.py --decode 0x0001

Run the CPU-only unittest suite from the repository root

    python -B -X utf8 tests/runtime_reliability/test_bf16_round.py -v

Append -k TestBF16Boundaries to run only the five boundary and stress
tests. The full suite also checks all 65,536 BF16 words and compares
100,000 seeded FP32 samples against decoded neighbors.
"""

import struct
from collections.abc import Iterable


def _check_uint(word: int, width: int) -> None:
    if isinstance(word, bool) or not isinstance(word, int):
        raise TypeError(f"expected a uint{width} integer")
    if not 0 <= word < 1 << width:
        raise ValueError(f"word outside uint{width} range")


def _check_rounding(rounding: str) -> None:
    if not isinstance(rounding, str):
        raise TypeError("rounding must be a string")
    if rounding not in ("rne", "truncate"):
        raise ValueError("rounding must be 'rne' or 'truncate'")


def f32_to_bits(x: float) -> int:
    """Return an FP32 word, mapping overflow such as +/-1e300 to signed Inf."""
    if not isinstance(x, (int, float)):
        raise TypeError("expected int, float or bool")
    try:
        packed = struct.pack("<f", float(x))
    except OverflowError:
        return 0xFF800000 if x < 0 else 0x7F800000
    return struct.unpack("<I", packed)[0]


def bits_to_f32(u32: int) -> float:
    """Interpret an unsigned 32-bit word as IEEE 754 binary32."""
    _check_uint(u32, 32)
    return struct.unpack("<f", struct.pack("<I", u32))[0]


def fp32_bits_to_bf16(
    u32: int, *, rounding: str = "rne", quiet_nan: bool = True
) -> int:
    """Narrow a raw FP32 word, preserving the sign and retained NaN payload."""
    _check_uint(u32, 32)
    _check_rounding(rounding)
    if not isinstance(quiet_nan, bool):
        raise TypeError("quiet_nan must be a bool")

    hi = u32 >> 16
    if (u32 & 0x7F800000) == 0x7F800000 and (u32 & 0x007FFFFF):
        if quiet_nan:
            return hi | 0x0040
        return hi if hi & 0x007F else hi | 1

    lo = u32 & 0xFFFF
    if rounding == "rne" and (lo > 0x8000 or (lo == 0x8000 and hi & 1)):
        hi += 1
    return hi


def to_bf16(value: float, *, rounding: str = "rne", quiet_nan: bool = True) -> int:
    """Convert a numeric value via FP32 to an unsigned BF16 code."""
    if isinstance(value, bool):
        raise TypeError("expected a numeric BF16 value, got bool")
    return fp32_bits_to_bf16(
        f32_to_bits(value), rounding=rounding, quiet_nan=quiet_nan
    )


def from_bf16(code: int) -> float:
    """Widen a BF16 code exactly by appending 16 zero bits."""
    _check_uint(code, 16)
    return bits_to_f32(code << 16)


def encode_bf16_bytes(values: Iterable[float], *, rounding: str = "rne") -> bytes:
    """Encode a single pass over numeric values as little-endian BF16 words."""
    _check_rounding(rounding)  # Validate even when the iterable is empty.
    if isinstance(values, str):
        raise TypeError("expected an iterable of numbers")
    result = bytearray()
    for value in values:
        result.extend(struct.pack("<H", to_bf16(value, rounding=rounding)))
    return bytes(result)


def decode_bf16_bytes(data: bytes) -> list[float]:
    """Decode whole little-endian BF16 words, rejecting a trailing byte."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("expected bytes or bytearray")
    if len(data) % 2:
        raise ValueError("BF16 data must have an even byte length")
    return [from_bf16(code) for (code,) in struct.iter_unpack("<H", data)]


def _main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Convert FP32 and BF16 values.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--value", type=float, help="numeric value to encode")
    source.add_argument("--bits", help="FP32 word to encode, e.g. 0x3F800000")
    source.add_argument("--decode", help="BF16 code to decode, e.g. 0x3F80")
    parser.add_argument("--rounding", choices=("rne", "truncate"), default="rne")
    parser.add_argument(
        "--keep-signaling",
        action="store_true",
        help="preserve signaling NaNs in raw FP32 words",
    )
    args = parser.parse_args()
    try:
        if args.decode is not None:
            print(from_bf16(int(args.decode, 0)))
            return
        word = int(args.bits, 0) if args.bits is not None else f32_to_bits(args.value)
        code = fp32_bits_to_bf16(
            word, rounding=args.rounding, quiet_nan=not args.keep_signaling
        )
        print(f"0x{code:04X}")
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    _main()
