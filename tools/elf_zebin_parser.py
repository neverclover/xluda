"""Inspect the sections, symbols and raw .ze_info of little-endian ELF64 files.

Run from the repository root to print one JSON report to stdout.

    python -B -X utf8 tools/elf_zebin_parser.py python/cuda_a770/kernels_dg2/gelu_and_mul_f16.zebin

For a file report, call inspect_zebin(path). A missing file raises
FileNotFoundError. Invalid or unsupported ELF input raises ElfFormatError.
For in-memory input, parse_sections(data) keeps unnamed sections and
extract_section(data, ".ze_info") returns the original metadata bytes.
An absent section returns None. Empty sections and SHT_NOBITS return b"".
Use list_symbols(data, func_only=True) for defined functions across both
static and dynamic symbol tables. No machine code is loaded or YAML decoded.

Run the CPU-only suite from the repository root.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p test_elf_zebin_parser.py

Append -k test_boundary_ to run the five boundary tests alone. The batch
test parses every *.zebin in python/cuda_a770/kernels_dg2 in memory, checks
each section count against e_shnum and reports file, byte and section totals.
It creates no fixture files.

Observed ocloc output in python/cuda_a770/kernels_dg2
    fused_add_rmsnorm_bf16.zebin has 10 sections at file offset 20936.
    gelu_and_mul_f16.zebin has 9 at 11064. Both are ELF64 LSB, e_type 1,
    e_machine 205, with 64-byte section headers. They share a final .strtab
    between e_shstrndx and the .symtab link (indices 9 and 8 respectively).
    Neither has a separate .shstrtab. Both have .text.<mangled kernel name>,
    .spv, .misc.buildOptions, .note.intelgt.metrics, .ze_info (type 0xff000011)
    and .note.intelgt.compat. The first also has .rel.text.<kernel name>.

Invariants
    Read the standard prefix at each declared stride. Check complete table
    and file-backed section ranges before use. SHT_NOBITS occupies no file
    bytes even when its logical size or offset exceeds the file length.
    Resolve names only within the indexed SHT_STRTAB, including the final
    NUL, and decode strictly as UTF-8. Extended section counts are unsupported.

For S sections, M symbol entries and L bytes scanned for names (including
repeated references), parsing takes O(S + M + L) time. Space is O(S) for
section records plus decoded names and retained symbols. Inspection also
reads and hashes N file bytes in O(N) time and space, capped at 256 MiB.
"""

import argparse
from collections.abc import Iterator
import hashlib
import json
import os
from pathlib import Path
import struct


# e_entry, e_phoff and e_shoff are three consecutive 64-bit fields.
_EHDR = struct.Struct("<16sHHIQQQIHHHHHH")
_SHDR = struct.Struct("<IIQQQQIIQQ")
_SYM = struct.Struct("<IBBHQQ")

_SHT_SYMTAB = 2
_SHT_STRTAB = 3
_SHT_NOBITS = 8
_SHT_DYNSYM = 11
_STT_FUNC = 2
_SHN_UNDEF = 0
_SHN_LORESERVE = 0xFF00
_MAX_FILE_SIZE = 256 * 1024 * 1024


class ElfFormatError(ValueError):
    """The ELF image is malformed, truncated or uses an unsupported layout."""


def _unpack(layout: struct.Struct, data: bytes, offset: int) -> tuple:
    try:
        return layout.unpack_from(data, offset)
    except (struct.error, IndexError, OverflowError) as exc:
        raise ElfFormatError(f"invalid {layout.size}-byte record at offset {offset}") from exc


def parse_elf_header(data: bytes) -> dict:
    """Validate the 64-byte ELF header and the extent of the section table."""
    if len(data) < _EHDR.size:
        raise ElfFormatError("truncated ELF64 header")
    (ident, e_type, machine, _, _, _, shoff, _, _, _, _,
     shentsize, shnum, shstrndx) = _unpack(_EHDR, data, 0)
    if ident[:4] != b"\x7fELF":
        raise ElfFormatError("invalid ELF magic")
    if ident[4] != 2:
        raise ElfFormatError("expected ELFCLASS64")
    if ident[5] != 1:
        raise ElfFormatError("expected ELFDATA2LSB")
    if shnum == 0:
        raise ElfFormatError("unsupported e_shnum==0")
    if shentsize < _SHDR.size:
        raise ElfFormatError("e_shentsize is smaller than Elf64_Shdr")
    if shoff < _EHDR.size or shoff + shnum * shentsize > len(data):
        raise ElfFormatError("section header table outside file or overlapping ELF header")
    if shstrndx >= shnum:
        raise ElfFormatError("e_shstrndx outside section table")
    return {
        "e_type": e_type,
        "e_machine": machine,
        "e_shoff": shoff,
        "e_shnum": shnum,
        "e_shstrndx": shstrndx,
        "e_shentsize": shentsize,
    }


def _string_table(sections: list[dict], index: int, field: str) -> dict:
    if not 0 <= index < len(sections) or sections[index]["type"] != _SHT_STRTAB:
        raise ElfFormatError(f"{field} {index} does not reference a string table")
    return sections[index]


def _read_name(data: bytes, strings: dict, offset: int, field: str) -> str:
    if not 0 <= offset < strings["size"]:
        raise ElfFormatError(f"{field} {offset} outside string table {strings['index']}")
    base = strings["offset"]
    start = base + offset
    end = data.find(b"\0", start, base + strings["size"])
    if end < 0:
        raise ElfFormatError(f"unterminated string at {field} {offset}")
    try:
        return data[start:end].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ElfFormatError(f"invalid UTF-8 at {field} {offset}") from exc


def parse_sections(data: bytes) -> list[dict]:
    """Return every section in index order, including the null section."""
    header = parse_elf_header(data)
    sections = []
    for index in range(header["e_shnum"]):
        pos = header["e_shoff"] + index * header["e_shentsize"]
        name, kind, flags, _, offset, size, link, _, _, entsize = _unpack(_SHDR, data, pos)
        if kind != _SHT_NOBITS and offset + size > len(data):
            raise ElfFormatError(f"section {index} extends beyond the file")
        sections.append({
            "index": index,
            "name_offset": name,
            "type": kind,
            "flags": flags,
            "offset": offset,
            "size": size,
            "link": link,
            "entsize": entsize,
        })

    strings = _string_table(sections, header["e_shstrndx"], "e_shstrndx")
    for section in sections:
        section["name"] = _read_name(data, strings, section.pop("name_offset"), "sh_name")
    return sections


def _section_view(data: bytes, sections: list[dict], name: str) -> memoryview | None:
    for section in sections:
        if section["name"] == name:
            if section["type"] == _SHT_NOBITS:
                return memoryview(b"")
            start = section["offset"]
            return memoryview(data)[start:start + section["size"]]
    return None


def extract_section(data: bytes, name: str) -> bytes | None:
    """Return the first exact match, b"" for NOBITS, or None if absent."""
    view = _section_view(data, parse_sections(data), name)
    return None if view is None else bytes(view)


def _iter_symbols(data: bytes, sections: list[dict]) -> Iterator[dict]:
    for table in sections:
        if table["type"] not in (_SHT_SYMTAB, _SHT_DYNSYM):
            continue
        strings = _string_table(sections, table["link"], "sh_link")
        stride = table["entsize"] or _SYM.size
        if stride < _SYM.size or table["size"] % stride:
            raise ElfFormatError(f"invalid symbol table stride or size in section {table['index']}")
        start = table["offset"]
        for pos in range(start, start + table["size"], stride):
            name_offset, info, _, shndx, value, size = _unpack(_SYM, data, pos)
            # Reserved indices such as SHN_ABS do not index the section list.
            if len(sections) <= shndx < _SHN_LORESERVE:
                raise ElfFormatError(f"st_shndx {shndx} outside section table")
            name = _read_name(data, strings, name_offset, "st_name")
            if name:
                yield {"name": name, "value": value, "size": size, "info": info, "shndx": shndx}


def _defined_function(symbol: dict) -> bool:
    return (symbol["info"] & 0xF) == _STT_FUNC and symbol["shndx"] != _SHN_UNDEF


def list_symbols(data: bytes, *, func_only: bool = False) -> list[dict]:
    """List named SYMTAB and DYNSYM entries in file table order.

    Skip empty names, including the null symbol. Return [] if both tables are
    absent. With func_only, keep only defined STT_FUNC entries of any binding.
    """
    symbols = _iter_symbols(data, parse_sections(data))
    return [symbol for symbol in symbols if not func_only or _defined_function(symbol)]


def inspect_zebin(path: str | Path) -> dict:
    """Read one file and summarize the first .ze_info and all named symbols."""
    with Path(path).open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        if size > _MAX_FILE_SIZE:
            raise ValueError(f"file exceeds {_MAX_FILE_SIZE} bytes")
        # Bound the read even if the file grows between fstat and read.
        data = stream.read(size + 1)
        if len(data) != size:
            raise ElfFormatError("file size changed during inspection")

    sections = parse_sections(data)
    metadata = _section_view(data, sections, ".ze_info")
    functions = []
    count = 0
    for symbol in _iter_symbols(data, sections):
        count += 1
        if _defined_function(symbol):
            functions.append(symbol)
    return {
        "path": str(path),
        "size": size,
        "sha256": hashlib.sha256(data).hexdigest(),
        "sections": sections,
        "func_symbols": functions,
        "all_symbol_count": count,
        "has_ze_info": metadata is not None,
        "ze_info_size": len(metadata) if metadata is not None else 0,
    }


def main(argv: list[str] | None = None) -> int:
    """Print a JSON report, returning a CLI error on unreadable or invalid input."""
    parser = argparse.ArgumentParser(description="Inspect an ELF64 little-endian zebin file.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args(argv)
    try:
        report = inspect_zebin(args.path)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
