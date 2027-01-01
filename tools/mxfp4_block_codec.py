"""CPU reference for the E2M1 elements and shared E8M0 scale of MXFP4.

Use q = quantize_block(values) for 32 finite numbers. Recover the rounded
values with dequantize_block(q["packed_block_bytes"]) or equivalently
dequantize_block_payload(q["payload"], q["scale_byte"]).

E2M1 uses bit 3 for sign, bits 2..1 for the exponent and bit 0 for the
fraction. Bits 2..0 index the positive half of E2M1_LUT.
Byte i of the payload is (codes[2*i+1] << 4) | codes[2*i], even index low.
The 32 nibbles occupy 16 bytes. Scale byte followed by payload therefore
takes 17 bytes. For this module's 33-byte record, pack_mxfp4_block appends
16 zero bytes. Readers ignore the trailing padding. That padding is local
to the record format and is not part of the MXFP4 data.

For a sequence of blocks, use a 33-byte stride to decode block i.

    data = b"".join(quantize_block(v)["packed_block_bytes"] for v in blocks)
    offset = 33 * i
    rounded = dequantize_block(data[offset : offset + 33])

The scale is 2**(scale_byte - 127). Byte 255 is reserved for NaN.
A zero block uses exponent 0. Otherwise use floor(log2(max_abs / 6.0))
clamped to [-127, 127], taking the lower limit if the division underflows.
Floor can leave magnitudes above 6 * scale, which saturate to that limit.

Round the scaled magnitude to the nearest E2M1 magnitude. At the seven
midpoints (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0), choose the smaller
magnitude for either sign. Take the sign before scaling, so a negative
nonzero input keeps code 8 if division underflows to zero. Either exact
zero encodes as 0, while decoding code 8 preserves -0.0.
For abs(x) <= 6 * scale the absolute error is at most scale, half the
largest scaled gap (4 to 6). Saturated inputs have error abs(x) - 6 * scale.

Run the full CPU test suite for this codec from the repository root.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_mxfp4_block_codec.py" -v
"""

import math
from collections.abc import Sequence


BLOCK_SIZE = 32
E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)
E2M1_MAX = 6.0
_PAYLOAD_SIZE = BLOCK_SIZE // 2
_PACKED_SIZE = 33


def _check_int(value: int, low: int, high: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _finite_float(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected a finite int or float")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError("value exceeds the finite float range") from exc
    if not math.isfinite(number):
        raise ValueError("expected a finite int or float")
    return number


def _check_bytes(data: bytes | bytearray, size: int | None = None) -> None:
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError("expected bytes or bytearray")
    if size is not None and len(data) != size:
        raise ValueError(f"expected exactly {size} bytes")


def pack_nibbles(codes: Sequence[int]) -> bytes:
    """Pack any even number of codes, with the first code in the low nibble."""
    if len(codes) % 2:
        raise ValueError("expected an even number of codes")
    data = bytearray()
    for i in range(0, len(codes), 2):
        lo, hi = codes[i], codes[i + 1]
        _check_int(lo, 0, 15, "nibble")
        _check_int(hi, 0, 15, "nibble")
        data.append((hi << 4) | lo)
    return bytes(data)


def unpack_nibbles(data: bytes | bytearray) -> list[int]:
    """Return two codes per byte, low nibble first."""
    _check_bytes(data)
    return [code for b in data for code in (b & 15, b >> 4)]


def decode_e2m1(code: int) -> float:
    _check_int(code, 0, 15, "E2M1 code")
    return E2M1_LUT[code]


def _encode_scaled_e2m1(value: float, scale: float) -> int:
    # Only the original value distinguishes exact zero from an underflow.
    sign = 8 if value < 0.0 else 0
    magnitude = min(abs(value), E2M1_MAX * scale) / scale
    code = min(range(8), key=lambda c: abs(magnitude - E2M1_LUT[c]))
    return sign | code


def encode_e2m1(value: float) -> int:
    """Choose the first (smaller magnitude) code at equal distances."""
    return _encode_scaled_e2m1(_finite_float(value), 1.0)


def encode_e8m0(exponent: int) -> int:
    _check_int(exponent, -127, 127, "E8M0 exponent")
    return exponent + 127


def decode_e8m0(byte_val: int) -> float:
    _check_int(byte_val, 0, 254, "E8M0 scale byte")
    return math.ldexp(1.0, byte_val - 127)


def pack_block_payload(codes: Sequence[int]) -> bytes:
    """Pack exactly one block of 32 E2M1 codes without its scale."""
    if len(codes) != BLOCK_SIZE:
        raise ValueError(f"expected {BLOCK_SIZE} codes")
    return pack_nibbles(codes)


def pack_mxfp4_block(payload16: bytes | bytearray, scale_byte: int) -> bytes:
    """Prefix the payload with its E8M0 byte and pad the record to 33 bytes."""
    _check_bytes(payload16, _PAYLOAD_SIZE)
    _check_int(scale_byte, 0, 254, "E8M0 scale byte")
    return (bytes([scale_byte]) + payload16).ljust(_PACKED_SIZE, b"\0")


def _shared_exponent(max_abs: float) -> int:
    if max_abs == 0.0:
        return 0
    ratio = max_abs / E2M1_MAX
    if ratio == 0.0:  # Division of a nonzero subnormal underflowed.
        return -127
    return max(-127, min(127, math.floor(math.log2(ratio))))


def quantize_block(values: Sequence[float]) -> dict:
    """Return the shared exponent, scale, codes, payload and complete record."""
    if len(values) != BLOCK_SIZE:
        raise ValueError(f"expected {BLOCK_SIZE} values")
    numbers = [_finite_float(v) for v in values]
    exponent = _shared_exponent(max(map(abs, numbers)))
    scale_byte = encode_e8m0(exponent)
    scale = decode_e8m0(scale_byte)
    codes = [_encode_scaled_e2m1(v, scale) for v in numbers]
    payload = pack_block_payload(codes)
    return {
        "scale_byte": scale_byte,
        "exponent": exponent,
        "scale": scale,
        "codes": codes,
        "payload": payload,
        "packed_block_bytes": pack_mxfp4_block(payload, scale_byte),
    }


def dequantize_block_payload(
    payload16: bytes | bytearray, scale_byte: int
) -> list[float]:
    """Decode one 16-byte payload using the supplied E8M0 byte."""
    _check_bytes(payload16, _PAYLOAD_SIZE)
    scale = decode_e8m0(scale_byte)
    return [decode_e2m1(code) * scale for code in unpack_nibbles(payload16)]


def dequantize_block(packed33: bytes | bytearray) -> list[float]:
    """Decode a complete record using byte 0 and the next 16 bytes."""
    _check_bytes(packed33, _PACKED_SIZE)
    return dequantize_block_payload(packed33[1 : 1 + _PAYLOAD_SIZE], packed33[0])
