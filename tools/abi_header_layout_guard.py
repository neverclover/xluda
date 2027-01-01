"""Compute and compare simple C struct layouts for MSVC x64 (LLP64).

Run from the repository root. Omit --out to print the manifest to stdout.

    python tools/abi_header_layout_guard.py --emit api.h more.h --out base.json
    python tools/abi_header_layout_guard.py --baseline base.json --candidate next.h
    python tools/abi_header_layout_guard.py --baseline base.json --candidate next.json

Run the full CPU-only unittest suite for this tool with Python 3.13.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_abi_header_layout_guard.py" -v

Append -k BoundaryTests to run only the boundary and stress cases.
These include hand-calculated field orders and a 1,024-field struct.

Headers are processed in command-line order. A typedef uses its alias as
the manifest key. A different tag is recorded in tag_aliases. A previously
defined struct can be used by value as "struct:Name" with its padded size.
Identical repeated definitions coalesce. No compiler or preprocessor runs.
UTF-8 headers may start with a BOM. Backslash-newline pairs join physical
lines before comment removal, so a continued // comment stays a comment.

Canonical keys and (size, alignment) in bytes under default packing

    (1, 1)  char, schar, uchar, bool
    (2, 2)  short, ushort
    (4, 4)  int32, uint32, long, ulong, float
    (8, 8)  int64, uint64, double, ptr

Plain char is distinct from signed char (schar). size_t maps to uint64.
Both uint32_t and unsigned int map to uint32. int maps to int32 and long
retains its own key even though both occupy four bytes on Windows.
Pointer types wrap the canonical target, e.g. ptr<int32>, ptr<const,char>
and ptr<void>. Both placements of pointee const are equivalent. Const on
a by-value field does not affect its layout.

The supported forms are named structs and typedef structs with one field
per declaration and at most one positive decimal array bound. Empty bodies,
nested definitions, unions, bit fields, function pointers, unknown types,
packing pragmas, explicit struct alignment and directives inside bodies
are rejected. The scanner skips unrelated declarations outside structs.
It does not evaluate conditions, expand macros or follow includes. Supply
simple definitions in dependency order with balanced braces in each header.

Comparison preserves each old field's name, type, offset and size. Only a
4- or 8-byte first field named stype, size, struct_size or _version permits
appends. An append may reuse old tail padding and leave the total size
unchanged. Shrinking or increasing alignment always fails, even if a new
field alone requires the stronger alignment. Exit codes are 0 for success,
2 for an incompatible change and 3 for an input or output error.
"""

import argparse
import json
import os
from pathlib import Path
import re
import sys
import tempfile


TYPE_CANON = {
    "char": "char",
    "signed char": "schar",
    "int8_t": "schar",
    "unsigned char": "uchar",
    "uint8_t": "uchar",
    "bool": "bool",
    "short": "short",
    "short int": "short",
    "int16_t": "short",
    "unsigned short": "ushort",
    "uint16_t": "ushort",
    "int": "int32",
    "int32_t": "int32",
    "unsigned int": "uint32",
    "uint32_t": "uint32",
    "long": "long",
    "long int": "long",
    "unsigned long": "ulong",
    "float": "float",
    "int64_t": "int64",
    "long long": "int64",
    "uint64_t": "uint64",
    "unsigned long long": "uint64",
    "size_t": "uint64",
    "double": "double",
}

PRIMITIVE_LAYOUT = {
    "char": (1, 1), "schar": (1, 1), "uchar": (1, 1), "bool": (1, 1),
    "short": (2, 2), "ushort": (2, 2),
    "int32": (4, 4), "uint32": (4, 4), "long": (4, 4), "ulong": (4, 4),
    "float": (4, 4),
    "int64": (8, 8), "uint64": (8, 8), "double": (8, 8), "ptr": (8, 8),
}

_PREFIX_NAMES = {"stype", "size", "struct_size", "_version"}
_C_KEYWORDS = frozenset("""
    auto break case char const continue default do double else enum extern float
    for goto if inline int long register restrict return short signed sizeof
    static struct switch typedef union unsigned void volatile while
    _Alignas _Alignof _Atomic _Bool _Complex _Generic _Imaginary _Noreturn
    _Static_assert _Thread_local
""".split())
_IDENT = r"[A-Za-z_][A-Za-z_0-9]*"
_ALIGN_SPEC = (
    r"(?:__declspec\s*\(\s*align\s*\([^;{}]*?\)\s*\)"
    r"|(?:alignas|_Alignas)\s*\([^;{}]*?\))"
)
_ALIGNED_STRUCT = re.compile(
    rf"\b(?:struct\s+{_ALIGN_SPEC}|{_ALIGN_SPEC}\s*(?:typedef\s+)?struct\b)"
)
_COMMENTS_AND_LITERALS = re.compile(
    r"""//[^\n]*|/\*.*?(?:\*/|\Z)|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.S
)
_BRACE = re.compile(
    rf"\b(?:(typedef)\s+)?(struct|union)\b\s*({_IDENT})?\s*\{{|[{{}}]"
)
_END = re.compile(rf"\s*({_IDENT})?\s*;")
_FIELD = re.compile(
    rf"(?P<base>{_IDENT}(?:\s+{_IDENT})*?)"
    rf"(?:(?P<stars>(?:\s*\*)+)\s*|\s+)(?P<name>{_IDENT})"
    r"(?:\s*\[\s*(?P<count>[0-9]+)\s*\])?"
)


def _mask(match):
    # Keep original character positions for diagnostics and separate adjacent words.
    part = match.group()
    if part.startswith("/*") and not part[2:].endswith("*/"):
        raise ValueError("unterminated block comment")
    return re.sub(r"[^\n]", " " if part.startswith("/") else "@", part)


def _source_line(text, pos):
    # Translate a logical offset back to the physical source only on errors.
    for splice in re.finditer(r"\\\n", text):
        if splice.start() > pos:
            break
        pos += 2
    return text.count("\n", 0, pos) + 1


def _definitions(text):
    text = _COMMENTS_AND_LITERALS.sub(_mask, text.replace("\\\n", ""))
    if re.search(r"^[ \t\v\f]*#\s*pragma\s+pack\b", text, re.M):
        raise ValueError("unsupported packing directive")
    if _ALIGNED_STRUCT.search(text):
        raise ValueError("unsupported explicit struct alignment")

    # Track surrounding braces too, e.g. an extern "C" block.
    depth = 0
    start = None
    for brace in _BRACE.finditer(text):
        if brace.group() != "}":
            if start is not None or brace[2] == "union":
                raise ValueError("nested definition or union")
            if brace[2] == "struct":
                start = brace
            depth += 1
            continue
        depth -= 1
        if depth < 0:
            raise ValueError("unmatched closing brace")
        if start is None:
            continue

        typedef, _, tag = start.groups()
        end = _END.match(text, brace.end())
        if not end or bool(typedef) != bool(end[1]) or not (end[1] or tag):
            raise ValueError("invalid struct name or terminator")
        if tag in _C_KEYWORDS or end[1] in _C_KEYWORDS:
            raise ValueError("reserved struct name")
        yield tag, end[1] or tag, text[start.end():brace.start()], start.start()
        start = None
    if depth:
        raise ValueError("unmatched opening brace")


def _element_layout(base, stars, structs, tags):
    base = " ".join(base.split())
    is_const = base.startswith("const ") or base.endswith(" const")
    if is_const:
        base = base.removeprefix("const ").removesuffix(" const")
    if base == "void" and stars:
        key = "void"
    elif base in TYPE_CANON:
        key = TYPE_CANON[base]
    else:
        # In C, an explicit struct tag and a typedef can share a spelling.
        if base.startswith("struct "):
            name = tags.get(base.removeprefix("struct "))
        else:
            name = base if base in structs else tags.get(base)
        if name not in structs:
            raise ValueError("unknown or incomplete field type")
        key = "struct:" + name
        if not stars:
            return key, structs[name]["size"], structs[name]["align"]

    if stars:
        levels = stars.count("*")
        target = "const," + key if is_const else key
        key = "ptr<" * levels + target + ">" * levels
        return key, *PRIMITIVE_LAYOUT["ptr"]
    return key, *PRIMITIVE_LAYOUT[key]


def _round_up(value, align):
    return (value + align - 1) // align * align


def _layout(body, structs, tags):
    if "#" in body or ":" in body or re.search(r"\bunion\b", body):
        raise ValueError("unsupported directive, bit field or union")
    if body.strip() and not body.rstrip().endswith(";"):
        raise ValueError("missing field terminator")
    fields = []
    names = set()
    cur, max_align = 0, 1
    for declaration in body.split(";"):
        declaration = declaration.strip()
        if not declaration:
            continue
        field = _FIELD.fullmatch(declaration)
        if not field or field["name"] in _C_KEYWORDS:
            raise ValueError(f"unsupported declaration at field {len(fields) + 1}")
        name = field["name"]
        if name in names:
            raise ValueError("duplicate field name")
        names.add(name)
        count = int(field["count"] or "1")
        if count < 1:
            raise ValueError("array bound must be positive")
        key, elem_size, align = _element_layout(field["base"], field["stars"], structs, tags)
        size = elem_size * count
        cur = _round_up(cur, align)
        fields.append({
            "name": name, "type": key, "offset": cur, "size": size,
            "count": count, "align": align,
        })
        cur += size
        max_align = max(max_align, align)
    if not fields:
        raise ValueError("empty struct")
    first = fields[0]
    return {
        "size": _round_up(cur, max_align),
        "align": max_align,
        "fields": fields,
        "has_extensible_prefix": first["name"] in _PREFIX_NAMES and first["size"] in (4, 8),
    }


def _compute(headers):
    structs, tags = {}, {}
    for source, text in headers:
        text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        try:
            for tag, name, body, pos in _definitions(text):
                try:
                    layout = _layout(body, structs, tags)
                    if name in structs and structs[name] != layout:
                        raise ValueError("conflicting struct definitions")
                    if tag and tag in tags and tags[tag] != name:
                        raise ValueError("conflicting struct tags")
                except ValueError as exc:
                    line = _source_line(text, pos)
                    raise ValueError(f"line {line}: {exc}") from exc
                structs[name] = layout
                if tag:
                    tags[tag] = name
        except ValueError as exc:
            raise ValueError(f"{source}: {exc}") from exc
    return {
        "structs": dict(sorted(structs.items())),
        "tag_aliases": {tag: tags[tag] for tag in sorted(tags) if tag != tags[tag]},
    }


def compute_struct_layouts(header_text: str) -> dict:
    """Return a deterministic manifest for the simple definitions in one header."""
    return _compute([("header", header_text)])


def _checked_structs(manifest, source):
    if not isinstance(manifest, dict) or not isinstance(manifest.get("structs"), dict):
        raise ValueError(f"{source}: expected a structs object")
    structs = manifest["structs"]
    for name, layout in structs.items():
        if not (isinstance(name, str) and isinstance(layout, dict)
                and type(layout.get("size")) is int and type(layout.get("align")) is int
                and type(layout.get("has_extensible_prefix")) is bool
                and isinstance(layout.get("fields"), list)):
            raise ValueError(f"{source}: invalid struct entry")
        for field in layout["fields"]:
            if not (isinstance(field, dict) and isinstance(field.get("name"), str)
                    and isinstance(field.get("type"), str)
                    and type(field.get("offset")) is int and type(field.get("size")) is int):
                raise ValueError(f"{source}: invalid field entry")
    return structs


def _struct_errors(base, cand):
    errors = []
    old_size, new_size = base["size"], cand["size"]
    old_fields, new_fields = base["fields"], cand["fields"]
    if new_size < old_size:
        errors.append(f"size_shrunk:{old_size}->{new_size}")
    for i, old in enumerate(old_fields):
        if i >= len(new_fields):
            errors.append(f"field_removed:{old['name']}")
        elif any(old[k] != new_fields[i][k] for k in ("name", "type", "offset", "size")):
            errors.append(f"field_layout_changed:{old['name']}")

    if len(new_fields) > len(old_fields) and not base["has_extensible_prefix"]:
        errors.append("tail_growth_on_non_extensible_struct")
    if len(new_fields) == len(old_fields) and new_size != old_size:
        errors.append(f"size_changed_without_new_fields:{old_size}->{new_size}")
    if cand["align"] > base["align"]:
        errors.append(f"alignment_increased:{base['align']}->{cand['align']}")
    return sorted(errors)


def diff_abi_layouts(baseline: dict, candidate: dict) -> dict:
    """Report all incompatible old fields, size changes and alignment increases."""
    old = _checked_structs(baseline, "baseline")
    new = _checked_structs(candidate, "candidate")
    removed = sorted(old.keys() - new.keys())
    errors = {}
    for name in sorted(old.keys() & new.keys()):
        problems = _struct_errors(old[name], new[name])
        if problems:
            errors[name] = problems
    return {
        "ok": not removed and not errors,
        "added_structs": sorted(new.keys() - old.keys()),
        "removed_structs": removed,
        "struct_errors": errors,
    }


def _read_headers(paths):
    return _compute((path, path.read_text(encoding="utf-8")) for path in paths)


def _read_manifest(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON at line {exc.lineno}, column {exc.colno}") from exc


def _write_atomic(path, data):
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False
    )
    try:
        with stream:
            stream.write(data)
        os.replace(stream.name, path)
    except BaseException:
        Path(stream.name).unlink(missing_ok=True)
        raise


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid command line, see --help")


def main(argv=None) -> int:
    parser = _Parser(description="Check MSVC x64 struct layouts", allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--emit", nargs="+", type=Path, metavar="HEADER")
    mode.add_argument("--baseline", type=Path, metavar="JSON")
    parser.add_argument("--candidate", nargs="+", type=Path, metavar="PATH")
    parser.add_argument("--out", type=Path, metavar="JSON")
    try:
        args = parser.parse_args(argv)
        if args.emit:
            if args.candidate:
                raise ValueError("--candidate requires --baseline")
            result = _read_headers(args.emit)
            status = 0
        else:
            if not args.candidate or args.out:
                raise ValueError("--baseline requires --candidate and excludes --out")
            base = _read_manifest(args.baseline)
            paths = args.candidate
            if len(paths) == 1 and paths[0].suffix.lower() == ".json":
                candidate = _read_manifest(paths[0])
            else:
                candidate = _read_headers(paths)
            result = diff_abi_layouts(base, candidate)
            status = 0 if result["ok"] else 2
        output = json.dumps(result, indent=2, sort_keys=True)
        if args.out:
            _write_atomic(args.out, output)
        else:
            print(output)
        return status
    except (OSError, ValueError) as exc:
        summary = " ".join(str(exc).splitlines())[:240]
        print(f"{type(exc).__name__}: {summary}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
