"""Inspect structural metadata in SPIR-V output from sycl-post-link/llvm-spirv.

Run the inspector from the repository root.

    python -B tools/spv_inspector.py module.spv

The CLI writes a JSON report to stdout. A read or format error goes to stderr
and returns exit status 1. Files must be little-endian and at most 64 MiB.
The file report includes size_bytes and sha256 of the original bytes.
Python callers can use inspect_spv_file(path) for the same report, or
parse_spirv_words(words_from_bytes(data)) for in-memory inspection.

Run the CPU-only test suite from the repository root with Python 3.13.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_spv_inspector.py" -v

The tests use synthetic modules. Append -k test_parse_100000 to run only the
100,000-instruction stress test. Its 1.5-second limit covers parsing after
fixture construction. The test checks each opcode count and their sum.

words_from_bytes splits little-endian uint32 words and rejects byte-swapped
magic. iter_instructions checks the five-word header and yields word offsets,
opcodes, word counts and operand slices. The cursor starts at word 5 and each
instruction advances it by its positive count, including the instruction word,
without crossing the end. A truncated instruction raises SpvFormatError before
the iterator yields it. Each literal string uses UTF-8 and zero padding.
It consumes the whole word containing its first NUL, even when that NUL is
the first byte of a new word. Its width is (encoded_byte_count + 1 + 3) // 4.
In OpEntryPoint the interface IDs occupy the remaining words after the name.
The instruction's word count fixes the next offset regardless of the ID count.

parse_spirv_words reports header fields at the top level. For version_raw v,
version_str is major.minor with major = (v >> 16) & 0xFF and
minor = (v >> 8) & 0xFF. opcode_counts uses decimal string keys. Capabilities
are unique in first-seen order, with cap_<number> for unknown codes. Extensions
and entry points retain declaration order. memory_model is [addressing_model,
memory_model] or None when absent. Duplicate memory models, malformed operands
of these four declarations and invalid word boundaries raise SpvFormatError.

This is a structural inspection. It accepts partial modules, reports version
and schema as supplied, and counts unhandled opcodes without interpreting them.
It does not resolve IDs or enforce execution-environment or layout rules.
For n words the scan takes O(n) time and O(k + r) additional space for the
largest instruction (k words) and report (r), plus O(n) for file conversion.
"""

import argparse
import hashlib
import json
import struct
import sys
from collections import Counter
from collections.abc import Iterator, Sequence
from pathlib import Path


SPIRV_MAGIC = 0x07230203
MAX_FILE_BYTES = 64 * 1024 * 1024
_HEADER_WORDS = 5

# KhronosGroup/SPIRV-Headers, include/spirv/unified1/spirv.h, SpvOp.
OP_EXTENSION = 10
OP_MEMORY_MODEL = 14
OP_ENTRY_POINT = 15
OP_CAPABILITY = 17

# SpvCapability in the same header. These numbers are operands of OpCapability.
CAPABILITY_NAMES = {
    0: "Matrix",
    1: "Shader",
    2: "Geometry",
    3: "Tessellation",
    4: "Addresses",
    5: "Linkage",
    6: "Kernel",
    7: "Vector16",
    8: "Float16Buffer",
    9: "Float16",
    10: "Float64",
    11: "Int64",
    12: "Int64Atomics",
    13: "ImageBasic",
    14: "ImageReadWrite",
    15: "ImageMipmap",
    17: "Pipes",
    18: "Groups",
    22: "Int16",
    38: "GenericPointer",
    39: "Int8",
}


class SpvFormatError(ValueError):
    """The input violates a SPIR-V binary structure constraint."""


def words_from_bytes(data: bytes) -> list[int]:
    """Split a nonempty little-endian stream. Header checks happen at iteration."""
    if not data:
        raise SpvFormatError("empty SPIR-V data")
    if len(data) % 4:
        raise SpvFormatError("byte length must be a multiple of 4")
    if data[:4] == SPIRV_MAGIC.to_bytes(4, "big"):
        raise SpvFormatError("big-endian SPIR-V is unsupported")
    return [word for (word,) in struct.iter_unpack("<I", data)]


def _check_word(word: int, offset: int) -> None:
    if not isinstance(word, int) or not 0 <= word <= 0xFFFFFFFF:
        raise SpvFormatError(f"expected uint32 at word {offset}")


def iter_instructions(
    words: Sequence[int],
) -> Iterator[tuple[int, int, int, Sequence[int]]]:
    """Yield (word offset, opcode, word count, operands) after the header."""
    if len(words) < _HEADER_WORDS:
        raise SpvFormatError("truncated SPIR-V header")
    for offset in range(_HEADER_WORDS):
        _check_word(words[offset], offset)
    if words[0] != SPIRV_MAGIC:
        raise SpvFormatError("invalid SPIR-V magic")
    if words[3] < 1:
        raise SpvFormatError("ID bound must be at least 1")

    i = _HEADER_WORDS
    while i < len(words):
        word = words[i]
        _check_word(word, i)
        wc, opcode = word >> 16, word & 0xFFFF
        if wc == 0:
            raise SpvFormatError("zero word count")
        end = i + wc
        if end > len(words):
            raise SpvFormatError("truncated instruction")
        operands = words[i + 1 : end]
        for offset, operand in enumerate(operands, i + 1):
            _check_word(operand, offset)
        yield i, opcode, wc, operands
        i = end


def _decode_spv_string(
    operand_words: Sequence[int], start_word_index: int
) -> tuple[str, int]:
    """Read one NUL-terminated UTF-8 string and return its padded word count."""
    if not 0 <= start_word_index < len(operand_words):
        raise SpvFormatError("missing literal string")
    raw = bytearray()
    for i in range(start_word_index, len(operand_words)):
        chunk = operand_words[i].to_bytes(4, "little")
        nul = chunk.find(b"\0")
        if nul < 0:
            raw.extend(chunk)
            continue
        if any(chunk[nul + 1 :]):
            raise SpvFormatError("nonzero literal string padding")
        raw.extend(chunk[:nul])
        try:
            return raw.decode("utf-8"), i - start_word_index + 1
        except UnicodeDecodeError as exc:
            raise SpvFormatError("invalid UTF-8 in literal string") from exc
    raise SpvFormatError("unterminated literal string")


def parse_spirv_words(words: Sequence[int]) -> dict:
    """Collect a JSON-compatible report in one pass over the instructions."""
    counts: Counter[int] = Counter()
    capabilities = {}
    extensions = []
    memory_model = None
    entry_points = []
    for offset, opcode, wc, operands in iter_instructions(words):
        counts[opcode] += 1
        if opcode == OP_CAPABILITY:
            if wc != 2:
                raise SpvFormatError(f"OpCapability needs one operand at word {offset}")
            code = operands[0]
            capabilities[code] = CAPABILITY_NAMES.get(code, f"cap_{code}")
        elif opcode == OP_EXTENSION:
            name, consumed = _decode_spv_string(operands, 0)
            if consumed != len(operands):
                raise SpvFormatError(f"extra OpExtension operands at word {offset}")
            extensions.append(name)
        elif opcode == OP_MEMORY_MODEL:
            if wc != 3:
                raise SpvFormatError(f"OpMemoryModel needs two operands at word {offset}")
            if memory_model is not None:
                raise SpvFormatError(f"duplicate OpMemoryModel at word {offset}")
            memory_model = list(operands)
        elif opcode == OP_ENTRY_POINT:
            if wc < 4:
                raise SpvFormatError(f"incomplete OpEntryPoint at word {offset}")
            name, consumed = _decode_spv_string(operands, 2)
            entry_points.append(
                {
                    "execution_model": operands[0],
                    "function_id": operands[1],
                    "name": name,
                    "interface_ids": list(operands[2 + consumed :]),
                }
            )

    magic, version, generator, bound, schema = words[:_HEADER_WORDS]
    return {
        "magic": magic,
        "version_raw": version,
        "version_str": f"{(version >> 16) & 0xFF}.{(version >> 8) & 0xFF}",
        "generator": generator,
        "bound": bound,
        "schema": schema,
        "instruction_count": sum(counts.values()),
        "opcode_counts": {str(op): count for op, count in counts.items()},
        "capabilities": list(capabilities.values()),
        "extensions": extensions,
        "memory_model": memory_model,
        "entry_points": entry_points,
    }


def inspect_spv_file(path: str | Path) -> dict:
    """Bound the read itself so an oversized input cannot cause an unbounded read."""
    with Path(path).open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise SpvFormatError("SPIR-V file exceeds 64 MiB")
    report = parse_spirv_words(words_from_bytes(data))
    report["size_bytes"] = len(data)
    report["sha256"] = hashlib.sha256(data).hexdigest()
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a little-endian SPIR-V module.")
    parser.add_argument("path", type=Path, help="SPIR-V binary (up to 64 MiB)")
    args = parser.parse_args(argv)
    try:
        report = inspect_spv_file(args.path)
    except (OSError, SpvFormatError) as exc:
        print(f"{args.path}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
