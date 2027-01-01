"""Inspect named exports of on-disk Windows PE32 (x86) and PE32+ (x64) images.

These commands print JSON without loading or executing the DLL.

    python tools/pe_export_parser.py build/example.dll
    python tools/pe_export_parser.py build/example.dll --summary
    python tools/pe_export_parser.py build/example.dll --expect Open --expect Close
    python tools/pe_export_parser.py bin/nvcuda.dll --expect cuInit --expect cuDeviceGetAttribute

The default output is parse_exports(). Either option selects summarize_dll().
Exit status is 0 for success, 1 for missing names, 2 for input/format errors.
File-based entry points accept at most 128 MiB. Expectations are case-sensitive,
deduplicated and sorted. An empty expectation set is always satisfied.

Run the CPU-only tests from the repository root. The suite builds PE32 and
PE32+ images in memory and also reads the installed Layer B and nvcuda DLLs
when present.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_pe_export_parser.py" -v

All fields are little-endian. Below SizeOfHeaders, RVA equals file offset.
Otherwise a section covers [VirtualAddress, VirtualAddress + max(VirtualSize,
SizeOfRawData)). Its offset is PointerToRawData + (RVA - VirtualAddress).
Each structure, array and NUL-terminated UTF-8 string must fit its mapped
region and the file. Only metadata is dereferenced. Function RVAs may refer
to code or data. RVAs in [export_rva, export_rva + export_size) identify
forwarder strings whose terminators must also fall within that range.

ordinal_count is the number of address table slots, including unnamed slots
and zero-RVA holes. A name indexes a slot via a zero-based WORD. Its public
ordinal is Base + index. Holes are skipped, aliases retained. A zero directory
RVA is legal and returns empty collections, a null DLL name and [0, 0] without
directory counts.

After skipping holes, equal names must be contiguous as in a sorted PE name
table. Repeated names with distinct ordinals are retained in exports, sorted
by (ordinal, name).
Disjoint groups of the same name and repeated (ordinal, name) pairs are
rejected. named_count counts all emitted records. The last sorted record
for each name (highest ordinal) wins in by_name. Only forwarded records have
a forwarder field. The forwarders map and summary counts use the winning
records, so each distinct name contributes at most once.

For S sections (at most 96), N name entries and B string bytes examined,
parsing takes O((N + 1) * S + B + N log N) time plus string comparison costs,
and O(S + N + B) extra space. Arrays are checked before traversal and read
in place. Work does not scale with the virtual image size.
"""

import argparse
import json
from pathlib import Path
import struct
from typing import Iterable


IMAGE_DIRECTORY_ENTRY_EXPORT = 0
_MAX_FILE_SIZE = 128 * 1024 * 1024
_RVA_LIMIT = 1 << 32
_COFF = struct.Struct("<HHIIIHH")
_SECTION = struct.Struct("<8sIIII16x")
_EXPORT = struct.Struct("<IIHHIIIIIII")


class PeFormatError(ValueError):
    """The input cannot be read as a supported PE image."""


def _require(data: bytes, offset: int, size: int, what: str) -> None:
    if offset + size > len(data):
        raise PeFormatError(f"truncated {what} at file offset {offset:#x}")


def parse_pe_headers(data: bytes) -> dict:
    """Validate the header layout and extract section and export metadata."""
    _require(data, 0, 64, "DOS header")
    if data[:2] != b"MZ":
        raise PeFormatError("invalid DOS signature")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if pe < 64:
        raise PeFormatError("PE header overlaps DOS header")
    _require(data, pe, 4 + _COFF.size, "PE signature and COFF header")
    if data[pe:pe + 4] != b"PE\x00\x00":
        raise PeFormatError("invalid PE signature")
    machine, count, _, _, _, opt_size, _ = _COFF.unpack_from(data, pe + 4)
    if machine not in (0x014C, 0x8664):
        raise PeFormatError(f"unsupported machine {machine:#x}")
    if not 1 <= count <= 96:
        raise PeFormatError(f"invalid section count {count}")

    opt = pe + 24
    _require(data, opt, opt_size, "optional header")
    if opt_size < 2:
        raise PeFormatError("missing optional header magic")
    magic = struct.unpack_from("<H", data, opt)[0]
    if magic not in (0x10B, 0x20B):
        raise PeFormatError(f"unsupported optional header magic {magic:#x}")
    plus = magic == 0x20B
    if plus != (machine == 0x8664):
        raise PeFormatError("machine and optional header disagree")
    directory_offset = 112 if plus else 96
    if opt_size < directory_offset:
        raise PeFormatError("optional header too short for fixed fields")
    if plus:
        image_base = struct.unpack_from("<Q", data, opt + 24)[0]
    else:
        image_base = struct.unpack_from("<I", data, opt + 28)[0]
    size_of_headers = struct.unpack_from("<I", data, opt + 60)[0]
    directory_count = struct.unpack_from("<I", data, opt + directory_offset - 4)[0]
    if directory_count * 8 > opt_size - directory_offset:
        raise PeFormatError("data directories exceed optional header")
    if directory_count > IMAGE_DIRECTORY_ENTRY_EXPORT:
        entry = opt + directory_offset + 8 * IMAGE_DIRECTORY_ENTRY_EXPORT
        export_rva, export_size = struct.unpack_from("<II", data, entry)
    else:
        export_rva = export_size = 0

    table = opt + opt_size
    _require(data, table, count * _SECTION.size, "section table")
    if not table + count * _SECTION.size <= size_of_headers <= len(data):
        raise PeFormatError("inconsistent SizeOfHeaders")
    sections = []
    for i in range(count):
        name, vsize, va, raw_size, raw = _SECTION.unpack_from(
            data, table + i * _SECTION.size
        )
        if va + max(vsize, raw_size) > _RVA_LIMIT:
            raise PeFormatError("section exceeds RVA address space")
        sections.append({
            "name": name.split(b"\0", 1)[0].decode("latin-1"),
            "virtual_size": vsize,
            "virtual_address": va,
            "size_of_raw_data": raw_size,
            "pointer_to_raw_data": raw,
        })
    return {
        "machine": machine,
        "is_pe32plus": plus,
        "sections": sections,
        "export_rva": export_rva,
        "export_size": export_size,
        "size_of_headers": size_of_headers,
        "image_base": image_base,
    }


class _Reader:
    """Translate metadata RVAs and bound each read within a single mapping."""

    def __init__(self, data: bytes, headers: dict):
        self.data = data
        self.regions = [(0, headers["size_of_headers"], 0)]
        for section in headers["sections"]:
            start = section["virtual_address"]
            size = max(section["virtual_size"], section["size_of_raw_data"])
            self.regions.append((start, start + size, section["pointer_to_raw_data"]))

    def _span(self, rva: int) -> tuple[int, int]:
        """Return the file offset and the positive number of readable bytes."""
        if not rva:
            raise PeFormatError("null RVA for required export metadata")
        for start, end, raw in self.regions:
            if start <= rva < end:
                offset = raw + (rva - start)
                if offset >= len(self.data):
                    raise PeFormatError(f"RVA {rva:#x} maps outside the file")
                return offset, min(end - rva, len(self.data) - offset)
        raise PeFormatError(f"unmapped RVA {rva:#x}")

    def offset(self, rva: int, size: int) -> int:
        offset, available = self._span(rva)
        if size > available:
            raise PeFormatError(f"cannot read {size} bytes at RVA {rva:#x}")
        return offset

    def string(self, rva: int, limit: int = _RVA_LIMIT) -> str:
        offset, available = self._span(rva)
        end = self.data.find(b"\0", offset, offset + min(available, limit - rva))
        if end <= offset:
            raise PeFormatError(f"empty or unterminated string at RVA {rva:#x}")
        try:
            return self.data[offset:end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PeFormatError(f"invalid UTF-8 at RVA {rva:#x}") from exc


def parse_exports(data: bytes) -> dict:
    """Return named exports with public ordinals and original, unrebased RVAs."""
    headers = parse_pe_headers(data)
    start = headers["export_rva"]
    if not start:
        return {
            "dll_name": None, "exports": [], "by_name": {},
            "forwarders": {}, "export_dir_range": [0, 0],
        }
    end = start + headers["export_size"]
    if headers["export_size"] < _EXPORT.size or end > _RVA_LIMIT:
        raise PeFormatError("invalid export directory extent")
    reader = _Reader(data, headers)
    directory = reader.offset(start, _EXPORT.size)
    (
        _, _, _, _, dll_rva, base, n_functions, n_names,
        functions_rva, names_rva, ordinals_rva,
    ) = _EXPORT.unpack_from(data, directory)
    dll_name = reader.string(dll_rva)
    functions = reader.offset(functions_rva, 4 * n_functions) if n_functions else 0
    names = reader.offset(names_rva, 4 * n_names) if n_names else 0
    ordinals = reader.offset(ordinals_rva, 2 * n_names) if n_names else 0

    exports = []
    seen_names = set()
    current_name = None
    current_indices = set()
    for i in range(n_names):
        index = struct.unpack_from("<H", data, ordinals + 2 * i)[0]
        if index >= n_functions:
            raise PeFormatError(f"ordinal index {index} outside function table")
        rva = struct.unpack_from("<I", data, functions + 4 * index)[0]
        if not rva:
            continue
        name_rva = struct.unpack_from("<I", data, names + 4 * i)[0]
        name = reader.string(name_rva)
        if name != current_name:
            if name in seen_names:
                raise PeFormatError(f"noncontiguous export name at RVA {name_rva:#x}")
            seen_names.add(name)
            current_name = name
            current_indices.clear()
        if index in current_indices:
            raise PeFormatError(f"duplicate export name and ordinal {base + index}")
        current_indices.add(index)

        record = {"name": name, "ordinal": base + index, "rva": rva}
        if start <= rva < end:
            record["forwarder"] = reader.string(rva, end)
        exports.append(record)

    exports.sort(key=lambda item: (item["ordinal"], item["name"]))
    by_name = {record["name"]: record for record in exports}
    forwarders = {
        name: record["forwarder"] for name, record in by_name.items()
        if "forwarder" in record
    }

    return {
        "dll_name": dll_name,
        "exports": exports,
        "by_name": by_name,
        "forwarders": forwarders,
        "export_dir_range": [start, end],
        "named_count": len(exports),
        "ordinal_count": n_functions,
    }


def _read_dll(path: Path) -> bytes:
    size = path.stat().st_size
    if size > _MAX_FILE_SIZE:
        raise PeFormatError("file exceeds 128 MiB")
    with path.open("rb") as handle:
        data = handle.read(size + 1)
    if len(data) != size:
        raise PeFormatError("file size changed during read")
    return data


def summarize_dll(path: str | Path, expected_names: Iterable[str] | None = None) -> dict:
    """Compare distinct expected names against all named exports, including forwarders."""
    parsed = parse_exports(_read_dll(Path(path)))
    expected = set(expected_names) if expected_names is not None else set()
    names = parsed["by_name"].keys()
    missing = sorted(expected - names)
    return {
        "path": str(path),
        "dll_name": parsed["dll_name"],
        "total_named_exports": len(names),
        "forwarder_count": len(parsed["forwarders"]),
        "missing_expected": missing,
        "present_expected": sorted(expected & names),
        "all_present": not missing,
    }


def _main() -> int:
    parser = argparse.ArgumentParser(description="Inspect PE32 and PE32+ DLL exports.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--summary", action="store_true", help="show only summary counts")
    parser.add_argument(
        "--expect", action="append", metavar="NAME",
        help="require a named export (repeatable, implies --summary)",
    )
    args = parser.parse_args()
    try:
        if args.summary or args.expect:
            result = summarize_dll(args.path, args.expect)
        else:
            result = parse_exports(_read_dll(args.path))
    except (OSError, PeFormatError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result.get("all_present", True) else 1


if __name__ == "__main__":
    raise SystemExit(_main())
