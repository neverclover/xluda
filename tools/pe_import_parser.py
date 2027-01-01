"""Inspect static DLL dependencies in an x86 or x64 Windows PE file.

Run from the repository root to list all imports or check requirements.
Use a bare DLL name to check presence and DLL!SYMBOL for a named import.

    python -B tools/pe_import_parser.py app.exe
    python -B tools/pe_import_parser.py app.exe --require KERNEL32.dll!CloseHandle
    python -B tools/pe_import_parser.py app.exe --require foo.dll --require bar.dll!Init

The CLI prints JSON. Exit codes are 0 for success, 1 for missing requirements
and 2 for invalid input. No image is loaded or executed. Delay imports and
dependencies loaded at run time are outside the ordinary import directory.

Run the CPU-only test suite from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_pe_import_parser.py" -v

The tests build PE32 and PE32+ images in memory and read four installed
runtime DLLs from the local cuda-a770/bin directory. They check the symbol
counts for every descriptor without loading the DLLs or invoking GPU code.

parse_pe_layout returns the machine, optional-header magic, is_64 flag,
size_of_headers, sections in file order, import_rva, import_size and a callable
rva_to_offset(rva, size=1). Every read must fit in one file-backed range.
Headers map identically below SizeOfHeaders. A section occupies the larger of
VirtualSize and SizeOfRawData, but only its raw bytes can be read. In particular,
a read that even partially enters a zero-filled virtual tail is invalid.

Directory 1 bounds the descriptors, including their all-zero terminator.
Each DLL uses its import lookup table (OriginalFirstThunk) unless that RVA
is zero, in which case the address table (FirstThunk) supplies the lookups.
TimeDateStamp and ForwarderChain do not change this choice. In a bound image
the IAT can contain absolute addresses, so the ILT preserves the original names
and ordinals. Each nonzero thunk counts once, including repeated names.
Limits count nonzero descriptors, thunks and string bytes before termination.
The parser preserves descriptor order and duplicates. check_required_imports
merges named imports across descriptors for the same case-insensitive DLL.
Resolved DLLs are requested DLLs present, even if some symbols are missing.
Only exact, case-sensitive names satisfy symbol requirements. Ordinals never do.

For S sections, D descriptors, T visited thunks and B bytes of names, parsing
takes O((S+D+T) log(S+1) + D log(D+1) + B) time with bounded DLL names.
Space including the result is O(S+D+T+B), excluding the input bytes.
"""

import argparse
from bisect import bisect_right
from collections.abc import Iterable
import json
from pathlib import Path
import struct


class PeImportError(ValueError):
    """Invalid or unsupported PE layout or import data."""


IMAGE_DIRECTORY_ENTRY_IMPORT = 1
_AMD64 = 0x8664
_I386 = 0x014C
_DESCRIPTOR = struct.Struct("<IIIII")
_MAX_DESCRIPTORS = 1024
_MAX_THUNKS = 65536
_RVA_LIMIT = 1 << 32


class _RvaMap:
    """Index non-overlapping ranges independently of section table order."""

    def __init__(self, headers: int, sections: list[dict], file_size: int):
        self._starts = [0]
        self._ranges = [(0, headers)]
        previous_end = headers
        for section in sorted(sections, key=lambda s: s["virtual_address"]):
            start = section["virtual_address"]
            raw = section["pointer_to_raw_data"]
            size = section["size_of_raw_data"]
            span = max(size, section["virtual_size"])
            if not span:
                continue
            if start < previous_end or start + span > _RVA_LIMIT:
                raise PeImportError("overlapping or overflowing section RVA range")
            if size and (raw < headers or raw + size > file_size):
                raise PeImportError("section raw data outside file body")
            previous_end = start + span
            self._starts.append(start)
            self._ranges.append((raw, size))

    def span(self, rva: int, size: int) -> tuple[int, int]:
        """Return file offset and exclusive raw end for bounded scans."""
        if not isinstance(rva, int) or not isinstance(size, int):
            raise PeImportError("RVA and size must be integers")
        if rva < 0 or size <= 0 or rva + size > _RVA_LIMIT:
            raise PeImportError(f"invalid RVA {rva:#x} or size {size}")
        index = bisect_right(self._starts, rva) - 1
        raw, raw_size = self._ranges[index]
        delta = rva - self._starts[index]
        if delta + size > raw_size:
            raise PeImportError(f"RVA {rva:#x} + {size} exceeds file-backed range")
        return raw + delta, raw + raw_size

    def __call__(self, rva: int, size: int = 1) -> int:
        return self.span(rva, size)[0]


def parse_pe_layout(data: bytes) -> dict:
    """Validate DOS, COFF, optional and section headers and locate imports."""
    if len(data) < 64 or data[:2] != b"MZ":
        raise PeImportError("missing or truncated DOS header")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    opt = pe + 24
    if pe < 64 or opt > len(data) or data[pe:pe + 4] != b"PE\0\0":
        raise PeImportError("invalid PE signature or truncated COFF header")
    machine, section_count, opt_size = struct.unpack_from("<HH12xH", data, pe + 4)
    section_table = opt + opt_size
    if opt_size < 2 or section_table > len(data):
        raise PeImportError("truncated optional header")
    magic = struct.unpack_from("<H", data, opt)[0]
    if (machine, magic) not in ((_AMD64, 0x20B), (_I386, 0x10B)):
        raise PeImportError(f"unsupported machine/magic pair {machine:#x}/{magic:#x}")
    is_64 = machine == _AMD64
    directories = 112 if is_64 else 96
    if opt_size < directories:
        raise PeImportError("optional header lacks NumberOfRvaAndSizes")
    count = struct.unpack_from("<I", data, opt + directories - 4)[0]
    if count <= IMAGE_DIRECTORY_ENTRY_IMPORT or directories + count * 8 > opt_size:
        raise PeImportError("import entry missing or data directories exceed optional header")
    import_rva, import_size = struct.unpack_from(
        "<II", data, opt + directories + 8 * IMAGE_DIRECTORY_ENTRY_IMPORT
    )

    headers = struct.unpack_from("<I", data, opt + 60)[0]
    if not section_table + section_count * 40 <= headers <= len(data):
        raise PeImportError("invalid SizeOfHeaders or truncated section table")
    sections = []
    for i in range(section_count):
        vsize, va, raw_size, raw = struct.unpack_from(
            "<IIII", data, section_table + 40 * i + 8
        )
        sections.append({
            "virtual_address": va,
            "virtual_size": vsize,
            "size_of_raw_data": raw_size,
            "pointer_to_raw_data": raw,
        })
    rva_to_offset = _RvaMap(headers, sections, len(data))
    if import_rva:
        if import_size < _DESCRIPTOR.size:
            raise PeImportError("import directory too small for a descriptor")
        rva_to_offset(import_rva, import_size)
    return {
        "machine": machine,
        "magic": magic,
        "is_64": is_64,
        "size_of_headers": headers,
        "sections": sections,
        "import_rva": import_rva,
        "import_size": import_size,
        "rva_to_offset": rva_to_offset,
    }


def _read_name(data: bytes, mapper: _RvaMap, rva: int, limit: int, encoding: str) -> str:
    offset, end = mapper.span(rva, 1)
    nul = data.find(b"\0", offset, min(end, offset + limit + 1))
    if nul == -1:
        raise PeImportError(f"unterminated or oversized name at RVA {rva:#x}")
    if nul == offset:
        raise PeImportError(f"empty name at RVA {rva:#x}")
    try:
        return data[offset:nul].decode(encoding, errors="strict")
    except UnicodeDecodeError as exc:
        raise PeImportError(f"invalid {encoding} name at RVA {rva:#x}") from exc


def _read_thunks(data: bytes, mapper: _RvaMap, rva: int, is_64: bool) -> list[dict]:
    entry = struct.Struct("<Q" if is_64 else "<I")
    ordinal_flag = 1 << (63 if is_64 else 31)
    start, end = mapper.span(rva, entry.size)
    symbols = []
    for index in range(min((end - start) // entry.size, _MAX_THUNKS + 1)):
        val = entry.unpack_from(data, start + index * entry.size)[0]
        if val == 0:
            return symbols
        if index == _MAX_THUNKS:
            raise PeImportError("more than 65536 import thunks")
        if val & ordinal_flag:
            symbols.append({"name": None, "ordinal": int(val & 0xFFFF)})
        else:
            # The hint and at least the first name byte must be contiguous.
            hint = struct.unpack_from("<H", data, mapper(val, 3))[0]
            name = _read_name(data, mapper, val + 2, 1024, "utf-8")
            symbols.append({"name": name, "ordinal": None, "hint": hint})
    raise PeImportError(f"unterminated thunk table at RVA {rva:#x}")


def parse_imports(data: bytes) -> dict:
    """Read the ordinary imports, preserving both descriptor and thunk order."""
    layout = parse_pe_layout(data)
    if not layout["import_rva"]:
        return {"modules": [], "module_count": 0}

    mapper = layout["rva_to_offset"]
    start = mapper(layout["import_rva"])
    slots = layout["import_size"] // _DESCRIPTOR.size
    modules = []
    for index in range(min(slots, _MAX_DESCRIPTORS + 1)):
        descriptor = _DESCRIPTOR.unpack_from(data, start + index * _DESCRIPTOR.size)
        if not any(descriptor):
            return {
                "modules": modules,
                "module_count": len(modules),
                "all_modules_lower": sorted(m["dll"].lower() for m in modules),
            }
        if index == _MAX_DESCRIPTORS:
            raise PeImportError("more than 1024 import descriptors")
        original, _, _, name_rva, first = descriptor
        if not name_rva or not (original or first):
            raise PeImportError(f"descriptor {index} lacks a DLL name or thunk table")
        dll = _read_name(data, mapper, name_rva, 512, "ascii")
        symbols = _read_thunks(data, mapper, original or first, layout["is_64"])
        ordinals = sum(symbol["ordinal"] is not None for symbol in symbols)
        modules.append({
            "dll": dll,
            "symbols": symbols,
            "symbol_count": len(symbols),
            "by_ordinal_count": ordinals,
            "by_name_count": len(symbols) - ordinals,
        })
    raise PeImportError("unterminated import descriptor array")


def check_required_imports(path, required: dict[str, Iterable[str]]) -> dict:
    """Report absent DLLs separately from missing named imports of present DLLs."""
    imports = parse_imports(Path(path).read_bytes())
    available = {}
    for module in imports["modules"]:
        names = available.setdefault(module["dll"].lower(), set())
        names.update(s["name"] for s in module["symbols"] if s["name"] is not None)

    wanted = {}
    for dll, names in required.items():
        wanted.setdefault(dll.lower(), set()).update(names)
    missing_dlls = sorted(wanted.keys() - available.keys())
    resolved = sorted(wanted.keys() & available.keys())
    missing_symbols = {}
    for dll in resolved:
        missing = wanted[dll] - available[dll]
        if missing:
            missing_symbols[dll] = sorted(missing)
    return {
        "all_satisfied": not missing_dlls and not missing_symbols,
        "missing_dlls": missing_dlls,
        "missing_symbols": missing_symbols,
        "resolved_dlls": resolved,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect static imports of an x86/x64 PE.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--require", action="append", metavar="DLL[!SYMBOL]",
                        help="check this DLL or named import (repeatable)")
    args = parser.parse_args()
    required = {}
    for item in args.require or ():
        dll, separator, symbol = item.partition("!")
        if not dll or (separator and not symbol):
            parser.error("expected DLL or DLL!SYMBOL")
        names = required.setdefault(dll, set())
        if separator:
            names.add(symbol)
    try:
        if required:
            result = check_required_imports(args.path, required)
        else:
            result = parse_imports(args.path.read_bytes())
    except (OSError, PeImportError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result.get("all_satisfied", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
