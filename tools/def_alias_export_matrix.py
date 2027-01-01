"""Audit MSVC export compatibility before packaging versioned DLL aliases.

Supply the baseline and candidate .def files as strings and the packaged
images as a mapping of DLL filenames to bytes. No DLL is loaded.

    from tools.def_alias_export_matrix import (
        parse_module_def, check_def_append_only,
        extract_pe_export_names_from_bytes, audit_versioned_alias_exports,
    )

    baseline = parse_module_def(old_text)
    errors = check_def_append_only(old_text, candidate_text)
    names = {dll: extract_pe_export_names_from_bytes(image)
             for dll, image in images_by_dll.items()}
    report = audit_versioned_alias_exports(names, reference_name="cudart64_12.dll")

For release checks, require an empty errors list and a true report["ok"].
The library name and the entire original declaration prefix must match.
Moving an export to the end breaks this rule even if the names are unchanged.
MSVC's ExportName=InternalName syntax puts the public name on the left.
The prefix check also compares the internal name, ordinal, NONAME and DATA.

The PE reader checks the declared directory count and bounds the name array
before iteration. It returns sorted named exports including duplicates.
The audit reports repeated names separately from case-sensitive set changes.
Omit reference_name to compare against the lexicographically first DLL.

Run the CPU-only tests from the repository root using Python 3.13.
The suite reads the two source .def files and builds PE fixtures in memory.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_def_alias_export_matrix.py" -v
"""

from collections import Counter
import re
import shlex
import struct


_OTHER_DIRECTIVES = {
    "CODE", "DATA", "DESCRIPTION", "HEAPSIZE", "IMPORTS", "SECTIONS",
    "SEGMENTS", "STACKSIZE", "STUB", "VERSION",
}


def _parse_export(fields: list[str]) -> dict:
    name, *options = fields
    internal = None
    if options and options[0] == "=":
        if len(options) < 2:
            raise ValueError(f"missing internal name for {name}")
        internal = options[1]
        options = options[2:]

    for symbol in (name, internal):
        if symbol is not None and (
            not symbol or symbol.startswith("=") or re.fullmatch(r"@[^@]*", symbol)
        ):
            raise ValueError(f"expected a symbol before an ordinal, got {symbol!r}")

    ordinal = None
    noname = data = False
    modifiers = iter(options)
    for option in modifiers:
        if option.upper() == "NONAME":
            noname = True
        elif option.upper() == "DATA":
            data = True
        elif option.startswith("@"):
            if option == "@":
                option += next(modifiers, "")
            if ordinal is not None or not re.fullmatch(r"@[0-9]+", option):
                raise ValueError(f"invalid ordinal {option!r} for {name}")
            ordinal = int(option[1:])
            if ordinal <= 0:
                raise ValueError(f"ordinal must be positive for {name}")
        else:
            raise ValueError(f"unsupported export option {option!r} for {name}")
    return {
        "name": name, "internal": internal, "ordinal": ordinal,
        "noname": noname, "data": data,
    }


def parse_module_def(def_text: str) -> dict:
    """Read LIBRARY and one declaration per line in EXPORTS, preserving case."""
    library = None
    exports = []
    in_exports = False
    for number, line in enumerate(def_text.removeprefix("\ufeff").splitlines(), 1):
        try:
            # Split '=' even without spaces. Keep decorated names and quoted ';'.
            lexer = shlex.shlex(line, posix=True, punctuation_chars="=")
            lexer.whitespace_split = True
            lexer.commenters = ";"
            lexer.quotes = '"'
            lexer.escape = ""
            fields = list(lexer)
            if not fields:
                continue
            # shlex strips quotes, but a quoted "DATA" is a literal export.
            keyword = None if line.lstrip().startswith('"') else fields[0].upper()
            if keyword == "LIBRARY":
                library = fields[1] if len(fields) > 1 else None
                in_exports = False
                continue
            if keyword == "EXPORTS":
                in_exports = True
                fields = fields[1:]
            elif keyword in _OTHER_DIRECTIVES and (
                len(fields) == 1 or (
                    not fields[1].startswith(("=", "@"))
                    and fields[1].upper() not in ("DATA", "NONAME")
                )
            ):
                in_exports = False
            if in_exports and fields:
                exports.append(_parse_export(fields))
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from error
    return {"library": library, "exports": exports}


def check_def_append_only(old_def_text: str, new_def_text: str) -> list[str]:
    """Report changes to LIBRARY and the original zero-based export prefix."""
    old = parse_module_def(old_def_text)
    new = parse_module_def(new_def_text)
    errors = []
    if old["library"] != new["library"]:
        errors.append(f"LIBRARY changed from {old['library']!r} to {new['library']!r}")
    for index, expected in enumerate(old["exports"]):
        location = f"export index {index} ({expected['name']})"
        if index >= len(new["exports"]):
            errors.append(f"{location} removed")
            continue
        actual = new["exports"][index]
        if actual != expected:
            changes = [
                f"{key} {value!r} -> {actual[key]!r}"
                for key, value in expected.items() if value != actual[key]
            ]
            errors.append(f"{location}: {', '.join(changes)}")
    return errors


_SECTION = struct.Struct("<12xIII16x")  # VirtualAddress, SizeOfRawData, PointerToRawData
_EXPORT_DIRECTORY = struct.Struct("<IIHHIIIIIII")


def _require(data: bytes, offset: int, size: int, label: str) -> None:
    if offset + size > len(data):
        raise ValueError(f"truncated {label} at file offset {offset:#x} (need {size} bytes)")


def _pe_export_layout(data: bytes) -> tuple[int, list[tuple[int, int, int]]]:
    """Locate the export directory RVA and file-backed section ranges."""
    _require(data, 0, 64, "DOS header")
    if data[:2] != b"MZ":
        raise ValueError("invalid DOS signature")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    _require(data, pe, 24, "PE signature and COFF header")
    if pe < 64 or data[pe:pe + 4] != b"PE\0\0":
        raise ValueError(f"invalid PE signature at {pe:#x}")
    _, section_count, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", data, pe + 4)
    opt = pe + 24
    _require(data, opt, opt_size, "optional header")
    if opt_size < 2:
        raise ValueError("missing optional header magic")
    magic = struct.unpack_from("<H", data, opt)[0]
    directory_offset = {0x10B: 96, 0x20B: 112}.get(magic)
    if directory_offset is None:
        raise ValueError(f"unsupported optional header magic {magic:#x}")
    table = opt + opt_size
    _require(data, table, section_count * _SECTION.size, "section table")
    if opt_size < directory_offset:
        raise ValueError("truncated optional header before data directories")
    directory = opt + directory_offset
    # Padding after the declared entries cannot supply an export directory.
    directory_count = struct.unpack_from("<I", data, directory - 4)[0]
    if directory_count == 0:
        return 0, []
    if directory_count * 8 > opt_size - directory_offset:
        raise ValueError("NumberOfRvaAndSizes exceeds optional header capacity")
    export_rva, export_size = struct.unpack_from("<II", data, directory)
    if not export_rva or not export_size:
        return 0, []
    if export_size < _EXPORT_DIRECTORY.size or export_rva + export_size > 1 << 32:
        raise ValueError("invalid export directory size")

    sections = []
    for index in range(section_count):
        start, raw_size, raw = _SECTION.unpack_from(data, table + index * _SECTION.size)
        if raw_size:
            if not raw or start + raw_size > 1 << 32:
                raise ValueError(f"invalid raw mapping for section {index}")
            _require(data, raw, raw_size, f"section {index} raw data")
            sections.append((start, raw_size, raw))
    return export_rva, sections


def extract_pe_export_names_from_bytes(data: bytes) -> list[str]:
    """Return sorted(names) for PE32 or PE32+, preserving duplicate names.

    Map the directory, pointer array and individual UTF-8 strings separately.
    A virtual section's zero-filled tail cannot supply bytes or a terminator.
    Invalid headers, truncated data and unmapped RVAs raise ValueError.
    """
    export_rva, sections = _pe_export_layout(data)
    if not export_rva:
        return []

    def map_rva(rva: int, size: int, label: str) -> tuple[int, int]:
        """Return the file offset and the exclusive end of its raw section."""
        if not rva:
            raise ValueError(f"null {label} RVA")
        for start, raw_size, raw in sections:
            delta = rva - start
            if 0 <= delta < raw_size:
                if delta + size > raw_size:
                    raise ValueError(f"{label} at RVA {rva:#x} exceeds section raw data")
                return raw + delta, raw + raw_size
        raise ValueError(f"unmapped {label} RVA {rva:#x}")

    offset, _ = map_rva(export_rva, _EXPORT_DIRECTORY.size, "export directory")
    fields = _EXPORT_DIRECTORY.unpack_from(data, offset)
    count, names_rva = fields[7], fields[9]
    if count == 0:
        return []
    if count > len(data):
        raise ValueError(f"NumberOfNames {count} exceeds file size")
    pointers, _ = map_rva(names_rva, count * 4, "AddressOfNames")

    names = []
    decoded = {}
    remaining = len(data)
    for index in range(count):
        rva = struct.unpack_from("<I", data, pointers + index * 4)[0]
        if rva not in decoded:
            start, limit = map_rva(rva, 1, "export name")
            end = data.find(b"\0", start, limit)
            if end <= start:
                raise ValueError(f"empty or unterminated export name at RVA {rva:#x}")
            # Reuse repeated pointers and bound expansion from overlapping strings.
            remaining -= end - start
            if remaining < 0:
                raise ValueError("combined export name lengths exceed file size")
            try:
                decoded[rva] = data[start:end].decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(f"invalid UTF-8 export name at RVA {rva:#x}") from error
        names.append(decoded[rva])
    return sorted(names)


def audit_versioned_alias_exports(
    exports_by_dll: dict[str, list[str]], *, reference_name: str | None = None
) -> dict:
    """Compare exact name sets, reporting each repeated name once per DLL.

    Default to the lexicographically first DLL. A missing explicit reference
    raises ValueError for a nonempty matrix. An empty matrix has no reference.
    """
    if not exports_by_dll:
        reference_name = None
    elif reference_name is None:
        reference_name = min(exports_by_dll)
    elif reference_name not in exports_by_dll:
        raise ValueError(f"unknown reference DLL {reference_name!r}")

    reference = set(exports_by_dll[reference_name]) if reference_name is not None else set()
    mismatches = {}
    duplicate_names = {}
    for dll in sorted(exports_by_dll):
        counts = Counter(exports_by_dll[dll])
        duplicates = sorted(name for name, count in counts.items() if count > 1)
        if duplicates:
            duplicate_names[dll] = duplicates
        if counts.keys() != reference:
            mismatches[dll] = {
                "missing_from_dll": sorted(reference - counts.keys()),
                "extra_in_dll": sorted(counts.keys() - reference),
            }
    return {
        "ok": not mismatches and not duplicate_names,
        "reference_name": reference_name,
        "mismatches": mismatches,
        "duplicate_names": duplicate_names,
        "dll_count": len(exports_by_dll),
    }
