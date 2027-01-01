"""CPU reference for RoPE frequencies, lookup tables and vector rotations.

For a head of width D >= 2 the rotary prefix has even width d in [2, D].
The default d = D requires even D. An odd D is fine with an even prefix.
For h = d // 2, inv_freq[i] = base ** (-2*i/d), 0 <= i < h.
RoPEConfig stores these frequencies in an immutable tuple. Its angle(pos, i)
returns the unrounded angle in radians. The three scaling modes are

* none    -- base = theta, angle = pos * inv_freq[i]
* linear  -- base = theta, angle = (pos / scaling_factor) * inv_freq[i]
* ntk     -- base = theta * scaling_factor ** (d / (d - 2)),
             angle = pos * inv_freq[i]

Theta and scaling_factor must be finite and positive. Linear requires a
factor >= 1. NTK requires d >= 4 because of the d - 2 denominator. Its
zero exponent keeps inv_freq[0] exactly 1.0. A factor > 1 lengthens the
wavelengths at i > 0, multiplying the last wavelength by the factor.
Specifically, the wavelength at i grows by scaling_factor ** (i / (h - 1)).
Linear scaling stretches every wavelength by scaling_factor while leaving
inv_freq unchanged. Use angle(1, i) for radians per position in either mode.

build_tables(config, max_seq) evaluates positions 0 through max_seq - 1
in Python float precision. Separate flat cos and sin buffers use offset
pos * h + i. Only stored results are rounded, to float32 in array('f')
or float16 in array('e') where available. Otherwise float16 uses lists
of floats rounded through IEEE binary16 via struct. Treat the buffers as
read-only. row(pos) returns independent lists.

For each frequency the Llama half-split pair is (vec[i], vec[i+h]).
The interleaved pair is (vec[2*i], vec[2*i+1]). Both map (x1, x2) to
(x1*cos - x2*sin, x1*sin + x2*cos), so a positive quarter turn gives
(-x2, x1). Only the prefix rotates. The tail vec[d:] is copied unchanged.
Pass *tables.row(pos) after vec to either apply_rope function, or use
rotate_complex_half(vectors, tables, positions) for a [tokens, D] batch.
Positions may repeat or arrive out of order. Both get and row reject negative
indices. For example, given four vectors of width 64, the following rotates
only their first 32 coordinates and reads the requested rows in batch order.

    config = RoPEConfig(64, rotary_dim=32, scaling_type="linear", scaling_factor=2)
    tables = build_tables(config, 100, dtype="float16")
    result = rotate_complex_half(vectors, tables, [5, 0, 99, 2], interleaved=True)

Configuration takes O(h) time and space. Table generation takes O(max_seq*h)
time and space. get is O(1), row is O(h), and rotation costs O(D) time
and output space per vector. The CLI computes just one row in O(h) space
and prints JSON, for example

    python python/cuda_a770/_rotary_tables.py --head-dim 8 --rotary-dim 4 --position 3 --dtype float16
    python python/cuda_a770/_rotary_tables.py --head-dim 16 --scaling-type ntk --scaling-factor 2 --position 5

Run the CPU tests from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_rotary_tables.py" -v

Append -k BoundaryAndStressTests to run just the boundary and stress cases.
The 32768-position test times float32 table construction for d = 64 and
checks the two buffers' storage separately. Their combined payload is 8 MiB.
The test allows 9 MiB including spare array capacity and requires a build
time below 1.5 seconds, measured without memory tracing.
"""

from __future__ import annotations

import math
import struct
from array import array, typecodes
from collections.abc import Sequence
from dataclasses import dataclass, field


_SCALINGS = ("none", "linear", "ntk")
_DTYPES = ("float32", "float16")


def _require_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")


def _positive_float(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} exceeds float range") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def _check_index(name: str, index: int, limit: int) -> None:
    _require_int(name, index)
    if not 0 <= index < limit:
        raise IndexError(f"{name} must be in [0, {limit})")


@dataclass(frozen=True)
class RoPEConfig:
    """Validated dimensions and effective frequencies for a fixed scaling mode."""

    head_dim: int
    rotary_dim: int | None = None
    theta: float = 10000.0
    scaling_type: str = "none"
    scaling_factor: float = 1.0
    inv_freq: tuple[float, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        _require_int("head_dim", self.head_dim)
        if self.head_dim < 2:
            raise ValueError("head_dim must be at least 2")
        d = self.head_dim if self.rotary_dim is None else self.rotary_dim
        _require_int("rotary_dim", d)
        if d < 2 or d > self.head_dim or d % 2:
            raise ValueError("rotary_dim must be even and in [2, head_dim]")
        if self.scaling_type not in _SCALINGS:
            raise ValueError(f"scaling_type must be one of {_SCALINGS}")
        theta = _positive_float("theta", self.theta)
        factor = _positive_float("scaling_factor", self.scaling_factor)
        if self.scaling_type == "linear" and factor < 1:
            raise ValueError("linear scaling requires scaling_factor >= 1")
        if self.scaling_type == "ntk" and d < 4:
            raise ValueError("NTK scaling requires rotary_dim >= 4")

        base = theta
        try:
            if self.scaling_type == "ntk":
                # d/(d-2) = 1 + 2/(d-2). Multiply theta first so a large
                # or tiny factor cannot overflow or underflow in isolation.
                base = (theta * factor) * factor ** (2.0 / (d - 2))
            if not math.isfinite(base) or base == 0:
                raise ValueError("effective theta is outside float range")
            frequencies = tuple(base ** (-2 * i / d) for i in range(d // 2))
        except OverflowError as exc:
            raise ValueError("RoPE frequency calculation exceeds float range") from exc

        object.__setattr__(self, "rotary_dim", d)
        object.__setattr__(self, "theta", theta)
        object.__setattr__(self, "scaling_factor", factor)
        object.__setattr__(self, "inv_freq", frequencies)

    def _scaled_position(self, pos: int) -> float:
        return pos / self.scaling_factor if self.scaling_type == "linear" else pos

    def angle(self, pos: int, i: int) -> float:
        """Return a reference angle before any table storage conversion."""
        _require_int("pos", pos)
        if pos < 0:
            raise IndexError("pos must be nonnegative")
        _check_index("i", i, len(self.inv_freq))
        return self._scaled_position(pos) * self.inv_freq[i]


@dataclass(frozen=True)
class RotaryTables:
    """Two row-major buffers with h = rotary_dim // 2 entries per position."""

    cos: array | list[float]
    sin: array | list[float]
    rotary_dim: int
    max_seq: int
    dtype: str

    def __post_init__(self) -> None:
        _require_int("rotary_dim", self.rotary_dim)
        _require_int("max_seq", self.max_seq)
        if self.rotary_dim < 2 or self.rotary_dim % 2 or self.max_seq < 1:
            raise ValueError("tables require positive max_seq and positive even rotary_dim")
        if self.dtype not in _DTYPES:
            raise ValueError(f"dtype must be one of {_DTYPES}")
        size = self.max_seq * (self.rotary_dim // 2)
        if len(self.cos) != size or len(self.sin) != size:
            raise ValueError("table buffer lengths do not match dimensions")

    def get(self, pos: int, i: int) -> tuple[float, float]:
        """Read one frequency pair, rejecting negative and out-of-range indices."""
        half = self.rotary_dim // 2
        _check_index("pos", pos, self.max_seq)
        _check_index("i", i, half)
        index = pos * half + i
        return self.cos[index], self.sin[index]

    def row(self, pos: int) -> tuple[list[float], list[float]]:
        """Copy one row so the caller may modify either result independently."""
        _check_index("pos", pos, self.max_seq)
        half = self.rotary_dim // 2
        start = pos * half
        stop = start + half
        return list(self.cos[start:stop]), list(self.sin[start:stop])


def _buffers(config: RoPEConfig, positions: Sequence[int], dtype: str):
    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be one of {_DTYPES}")
    code = "f" if dtype == "float32" else "e"
    if code in typecodes:
        cos, sin = array(code), array(code)
        binary16 = None
    else:
        cos, sin = [], []
        binary16 = struct.Struct("<ee")

    for pos in positions:
        scaled = config._scaled_position(pos)
        for freq in config.inv_freq:
            angle = scaled * freq
            c, s = math.cos(angle), math.sin(angle)
            if binary16 is not None:
                c, s = binary16.unpack(binary16.pack(c, s))
            cos.append(c)
            sin.append(s)
    return cos, sin


def build_tables(
    config: RoPEConfig, max_seq: int, *, dtype: str = "float32"
) -> RotaryTables:
    """Build the two flat lookup buffers for positions in range(max_seq)."""
    if not isinstance(config, RoPEConfig):
        raise TypeError("config must be a RoPEConfig")
    _require_int("max_seq", max_seq)
    if max_seq < 1:
        raise ValueError("max_seq must be positive")
    cos, sin = _buffers(config, range(max_seq), dtype)
    return RotaryTables(cos, sin, config.rotary_dim, max_seq, dtype)


def _rotate(
    vec: Sequence[float],
    cos_row: Sequence[float],
    sin_row: Sequence[float],
    rotary_dim: int | None,
    interleaved: bool,
) -> list[float]:
    half = len(cos_row)
    if half == 0 or len(sin_row) != half:
        raise ValueError("cos_row and sin_row must have the same positive length")
    if rotary_dim is not None:
        _require_int("rotary_dim", rotary_dim)
        if rotary_dim != 2 * half:
            raise ValueError("rotary_dim must equal twice the row length")
    if 2 * half > len(vec):
        raise ValueError("rotary prefix exceeds vector length")

    out = list(vec)
    step, offset = (2, 1) if interleaved else (1, half)
    for i in range(half):
        j = step * i
        k = j + offset
        x1, x2 = vec[j], vec[k]
        c, s = cos_row[i], sin_row[i]
        out[j] = x1 * c - x2 * s
        out[k] = x1 * s + x2 * c
    return out


def apply_rope_half_split(
    vec: Sequence[float],
    cos_row: Sequence[float],
    sin_row: Sequence[float],
    *,
    rotary_dim: int | None = None,
) -> list[float]:
    """Rotate corresponding coordinates in the two halves of the prefix."""
    return _rotate(vec, cos_row, sin_row, rotary_dim, False)


def apply_rope_interleaved(
    vec: Sequence[float],
    cos_row: Sequence[float],
    sin_row: Sequence[float],
    *,
    rotary_dim: int | None = None,
) -> list[float]:
    """Rotate adjacent coordinate pairs in the prefix."""
    return _rotate(vec, cos_row, sin_row, rotary_dim, True)


def rotate_complex_half(
    vecs_2d: Sequence[Sequence[float]],
    tables: RotaryTables,
    positions: Sequence[int],
    *,
    interleaved: bool = False,
) -> list[list[float]]:
    """Rotate each token at its supplied position, allowing repeats and reordering."""
    if len(vecs_2d) != len(positions):
        raise ValueError("each vector requires one position")
    if not isinstance(interleaved, bool):
        raise TypeError("interleaved must be a bool")
    rotate = apply_rope_interleaved if interleaved else apply_rope_half_split
    result = []
    for vec, pos in zip(vecs_2d, positions):
        if len(vec) != len(vecs_2d[0]):
            raise ValueError("all vectors must have the same head dimension")
        result.append(rotate(vec, *tables.row(pos), rotary_dim=tables.rotary_dim))
    return result


def _main() -> None:
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Inspect one RoPE lookup row as JSON.")
    parser.add_argument("--head-dim", required=True, type=int)
    parser.add_argument("--rotary-dim", type=int)
    parser.add_argument("--theta", type=float, default=10000.0)
    parser.add_argument("--scaling-type", choices=_SCALINGS, default="none")
    parser.add_argument("--scaling-factor", type=float, default=1.0)
    parser.add_argument("--position", type=int, default=0)
    parser.add_argument("--dtype", choices=_DTYPES, default="float32")
    args = parser.parse_args()
    if args.position < 0:
        parser.error("position must be nonnegative")
    try:
        config = RoPEConfig(
            args.head_dim, args.rotary_dim, args.theta, args.scaling_type, args.scaling_factor
        )
        cos, sin = _buffers(config, [args.position], args.dtype)
    except (ValueError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps({
        "position": args.position,
        "rotary_dim": config.rotary_dim,
        "dtype": args.dtype,
        "inv_freq": config.inv_freq,
        "cos": list(cos),
        "sin": list(sin),
    }))


if __name__ == "__main__":
    _main()
