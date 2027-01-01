"""Compare MSVC .def declarations with the named exports of PE32/PE32+ images.

The inputs are text and file bytes supplied by the caller. No DLL is loaded.
For example, given one source string and two versioned images, use

    from tools.def_source_vs_pe_audit import audit_def_vs_binary, audit_pairs

    result = audit_def_vs_binary(source, image12)
    report = audit_pairs(
        {"cublas": source},
        {"cublas64_11.dll": image11, "cublas64_12.dll": image12},
        [("cublas", "cublas64_11.dll"), ("cublas", "cublas64_12.dll")],
    )

For diagnostics, parse_def_file_text(source) reports 1-based malformed_lines.
Each EXPORTS line names the public symbol on the left of any alias. An
ordinal option needs ASCII digits after @, with optional whitespace. A
malformed ordinal discards that declaration and parsing continues on the
next line. Embedded @ characters in decorated names are preserved except
for a trailing @N on the public name, which supplies an ordinal.

The ordinal_only_exports field records all explicit @N values, including
those on named entries. NONAME excludes a declaration from name comparison
even with DATA. A NONAME entry without an ordinal contributes no ordinal.
Each flag is counted once per declaration.

Only the PE name table is needed. Each read is bounded by its file-backed
region. Comparisons use unique, case-sensitive names and report both
directions of the difference. A malformed declaration prevents an exact
match. Invalid PE metadata raises ValueError. Missing pair inputs are
reported once per distinct key, and other pairs are still checked.

Run the full CPU-only suite from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_def_source_vs_pe_audit.py" -v

Append -k BoundaryTests to run only the boundary and stress checks. Tests
read source declarations and build PE images in memory, including a table
with 200,000 name pointers. No installed DLLs or GPU runtime are needed.
"""

import re
import struct


_END_EXPORTS = {
    "CODE", "DATA", "DESCRIPTION", "HEAPSIZE", "IMPORT", "IMPORTS", "NAME",
    "SECTIONS", "SEGMENTS", "STACKSIZE", "STUB", "STUBS", "VERSION",
}
# An attempted ordinal still denotes an export, even when its digits are missing.
_EXPORT_TAIL = re.compile(r"[@=]|(?:DATA|NONAME|PRIVATE)(?:\s|$)", re.ASCII | re.I)
_ORDINAL = re.compile(r"@([0-9]+)$")
_EXPORT_DIRECTORY = struct.Struct("<IIHH7I")
_SECTION = struct.Struct("<8sIIII16x")


def _parse_entry(line: str) -> tuple[str, set[str], list[int]] | None:
    public, alias, target = line.partition("=")
    if alias:
        name = public.strip()
        fields = target.split()
        if not fields or fields[0] == "@" or _ORDINAL.fullmatch(fields[0]):
            return None
    else:
        fields = public.split()
        name = fields[0]

    suffix = _ORDINAL.search(name)
    if suffix:
        name = name[:suffix.start()]
        fields.append(suffix.group())
    # The caller stripped comments, and partition removed the alias separator.
    if name == "@" or not re.fullmatch(r"[!-~]{1,512}", name):
        return None

    # Skip the public name or alias target. A decorated target like _impl@8
    # supplies no ordinal. Validate every ordinal before counting any flags.
    options = set()
    ordinals = []
    tail = iter(fields[1:])
    for option in tail:
        if not option.startswith("@"):
            options.add(option.upper())
            continue
        if option == "@":
            option += next(tail, "")
        match = _ORDINAL.fullmatch(option)
        if not match:
            return None
        try:
            ordinals.append(int(match[1]))
        except ValueError:
            # An excessively long decimal can exceed Python's conversion limit.
            return None
    return name, options, ordinals


def parse_def_file_text(text: str) -> dict:
    """Read one declaration per line and report malformed 1-based line numbers."""
    library = None
    names = set()
    ordinals = set()
    malformed = []
    noname_count = data_count = 0
    exporting = False

    for number, raw in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        line = raw.partition(";")[0].strip()
        if not line:
            continue
        parts = line.split(None, 1)
        keyword = parts[0].upper()
        rest = parts[1] if len(parts) == 2 else ""
        if keyword == "LIBRARY":
            exporting = False
            if rest.startswith(('"', "'")):
                library = rest[1:].partition(rest[0])[0]
            else:
                library = rest.split()[0] if rest else None
            continue
        if keyword == "EXPORTS":
            exporting = True
            if not rest:
                continue
            line = rest
        # An explicit alias, ordinal or flag disambiguates names like "Data @1 DATA".
        elif keyword in _END_EXPORTS and not _EXPORT_TAIL.match(rest):
            exporting = False
            continue
        if not exporting:
            continue

        entry = _parse_entry(line)
        if entry is None:
            malformed.append(number)
            continue
        name, options, explicit = entry
        ordinals.update(explicit)
        if "DATA" in options:
            data_count += 1
        if "NONAME" in options:
            noname_count += 1
        else:
            names.add(name)

    return {
        "library": library,
        "named_exports": sorted(names),
        "ordinal_only_exports": sorted(ordinals),
        "noname_count": noname_count,
        "data_exports_count": data_count,
        "malformed_lines": malformed,
    }


def parse_pe_exports_from_bytes(data: bytes) -> list[str]:
    """Return ASCII names in PE name-pointer order, without resolving targets."""
    if len(data) < 64 or data[:2] != b"MZ":
        raise ValueError("invalid DOS header")
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    if pe < 64 or pe + 24 > len(data) or data[pe:pe + 4] != b"PE\0\0":
        raise ValueError("invalid PE header")
    section_count, optional_size = struct.unpack_from("<H12xH", data, pe + 6)
    optional = pe + 24
    table = optional + optional_size
    if optional_size < 2 or table > len(data):
        raise ValueError("truncated optional header")
    magic = struct.unpack_from("<H", data, optional)[0]
    if magic not in (0x10B, 0x20B):
        raise ValueError("invalid optional header magic")
    directories = optional + (96 if magic == 0x10B else 112)
    if directories > table:
        raise ValueError("short optional header")
    directory_count = struct.unpack_from("<I", data, directories - 4)[0]
    if directories + 8 * directory_count > table:
        raise ValueError("truncated data directories")
    table_end = table + section_count * _SECTION.size
    if not 1 <= section_count <= 96 or table_end > len(data):
        raise ValueError("invalid section table")
    if not directory_count:
        return []
    export_rva, export_size = struct.unpack_from("<II", data, directories)
    if not export_rva:
        return []
    if export_size < _EXPORT_DIRECTORY.size:
        raise ValueError("short export directory")

    # A section's virtual zero-fill cannot supply bytes or a NUL terminator.
    header_size = struct.unpack_from("<I", data, optional + 60)[0]
    if header_size and not table_end <= header_size <= len(data):
        raise ValueError("invalid header size")
    regions = [(0, header_size, 0)]
    for i in range(section_count):
        _, _, start, size, raw = _SECTION.unpack_from(data, table + i * _SECTION.size)
        regions.append((start, size, raw))

    def locate(rva: int, length: int) -> tuple[int, int]:
        """Return the file offset and exclusive end of its readable region."""
        if rva:
            for start, size, raw in regions:
                delta = rva - start
                if 0 <= delta < size:
                    offset = raw + delta
                    end = min(raw + size, len(data))
                    if offset + length <= end:
                        return offset, end
                    break
        raise ValueError("invalid or truncated export RVA")

    directory, _ = locate(export_rva, _EXPORT_DIRECTORY.size)
    fields = _EXPORT_DIRECTORY.unpack_from(data, directory)
    count, names_rva = fields[7], fields[9]
    if count > 200_000:
        raise ValueError("too many export names")
    if not count:
        return []
    pointers, _ = locate(names_rva, 4 * count)
    names = []
    for i in range(count):
        rva = struct.unpack_from("<I", data, pointers + i * 4)[0]
        offset, limit = locate(rva, 1)
        end = data.find(b"\0", offset, limit)
        if end <= offset:
            raise ValueError("empty or unterminated export name")
        try:
            names.append(data[offset:end].decode("ascii"))
        except UnicodeDecodeError:
            raise ValueError("non-ASCII export name") from None
    return names


def audit_def_vs_binary(def_text: str, pe_bytes: bytes) -> dict:
    """Compare one source with one PE image using case-sensitive name sets."""
    source = parse_def_file_text(def_text)
    declared = set(source["named_exports"])
    actual = set(parse_pe_exports_from_bytes(pe_bytes))
    return {
        "library": source["library"],
        "def_named_count": len(declared),
        "pe_named_count": len(actual),
        "in_def_missing_from_pe": sorted(declared - actual),
        "in_pe_not_declared_in_def": sorted(actual - declared),
        "ok_exact_match": declared == actual and not source["malformed_lines"],
        "malformed_lines": source["malformed_lines"],
        "noname_count": source["noname_count"],
    }


def audit_pairs(
    def_texts: dict[str, str],
    pe_bytes_map: dict[str, bytes],
    pairs: list[tuple[str, str]],
) -> dict:
    """Audit explicit pairings so one source can cover multiple DLL versions."""
    per_pair = {}
    missing = set()
    for key, label in pairs:
        if key not in def_texts:
            missing.add(key)
        if label not in pe_bytes_map:
            missing.add(label)
        if key in def_texts and label in pe_bytes_map:
            per_pair[f"{key}->{label}"] = audit_def_vs_binary(def_texts[key], pe_bytes_map[label])
    return {
        "ok": not missing and all(item["ok_exact_match"] for item in per_pair.values()),
        "per_pair": per_pair,
        "missing_keys": sorted(missing),
    }
