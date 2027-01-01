"""Read Intel zebin kernel metadata without loading a driver or a YAML library.

All 35 files in python/cuda_a770/kernels_dg2 are little-endian ELF64 with
one ASCII .ze_info section each. The opening of gelu_and_mul_f16.zebin is

---
version:         '1.70'
kernels:
  - name:            _ZTS19GeluAndMulF16Kernel
    execution_env:
      grf_count:       128
      has_no_stateless_write: true
      offset_to_skip_per_thread_data_load: 128
      simd_size:       1
      subgroup_independent_forward_progress: true
      work_group_walk_order_dimensions: [ 0, 0, 0 ]
    payload_arguments:
      - arg_type:        arg_bypointer
        offset:          8
        size:            8
        arg_index:       0

Extraction bounds the section table, names and payloads by the file size.
Only an exact .ze_info name qualifies. Decode named sections as UTF-8 with
an optional BOM and replace invalid bytes with U+FFFD. Each line containing
U+FFFD produces a warning so the caller can review damaged fields. If no
usable named document survives, search printable runs for the observed
kernels sequence with a named record. A symbol, a version or a section name
alone cannot identify metadata.

parse_ze_info returns {"kernels": [dict, ...], "globals": dict, "warnings":
[str, ...]}. This is the compiler's YAML subset. Indentation scopes mappings
and sequences of mappings. Only direct items of kernels describe kernels.
In particular kernels_misc_info stays in globals, even for a matching name.
Split fields at the first colon only. Unquoted decimal and hex integers and
finite decimal floats become numbers, including in inline numeric vectors.
Quoted values, names and other scalars (including true) stay strings.
Repeated keys in a mapping warn and concatenate their values into a list.
Separate kernel records with the same name remain independent and retain
their input order, including across documents in kernels_found.
Unsupported lines and invalid nesting produce warnings. Nesting is capped at
64 levels. Callers should inspect warnings before using fields for launch.

summarize_zebin lists all kernel names in document order, including compiler
helpers. compare_with_manifest counts each manifest kernels filename once
when its entry_name occurs in that file. Missing files, absent metadata and
wrong names are missing_metadata_stems. Unlisted files are extra_stems.

For B file bytes and T bytes of candidate text, extraction and parsing take
O(B + T) time and space (bounded-size numeric fields). Each ELF section is
visited once. Directory comparison streams files and sorts reported stems,
adding O(F log F) time and O(F) storage for F filenames.

Both CLI commands write JSON to standard output.

    python -B tools/ze_info_metadata.py python/cuda_a770/kernels_dg2/gelu_and_mul_f16.zebin
    python -B tools/ze_info_metadata.py python/cuda_a770/kernels_dg2

Run the CPU tests from the repository root. The suite prints direct extraction
coverage against the measured DG2 baseline of 35/35 matching entry names.
Append -k test_extension_ to run only the five boundary and coverage tests.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p test_ze_info_metadata.py -v
"""

import argparse
import json
import math
from pathlib import Path
import re
import struct
from typing import NamedTuple


_ELF64 = struct.Struct("<16sHHIQQQIHHHHHH")
_SECTION = struct.Struct("<IIQQQQIIQQ")


def _ze_info_sections(data: bytes):
    """Yield file-backed ranges in section index order, including extended indices."""
    if len(data) < _ELF64.size or not data.startswith(b"\x7fELF\x02\x01"):
        return
    header = _ELF64.unpack_from(data)
    table = header[6]
    stride, count, names_index = header[11:]
    if table < _ELF64.size or stride < _SECTION.size or table + stride > len(data):
        return
    # ELF reserves section zero's sh_size and sh_link for extended numbering.
    zero = _SECTION.unpack_from(data, table)
    if count == 0:
        count = zero[5]
    if names_index == 0xFFFF:
        names_index = zero[6]
    if count > (len(data) - table) // stride or not 0 < names_index < count:
        return

    names = _SECTION.unpack_from(data, table + names_index * stride)
    start, names_size = names[4:6]
    end = start + names_size
    if names[1] != 3 or end > len(data):  # SHT_STRTAB
        return
    # ELF file-backed sections cannot overlap. Bound total decoding work even
    # if corrupt headers repeatedly point to the same large payload.
    remaining = len(data)
    for i in range(1, count):
        section = _SECTION.unpack_from(data, table + i * stride)
        name, kind = section[:2]
        offset, size = section[4:6]
        if kind in (0, 8) or offset + size > len(data):  # SHT_NULL, SHT_NOBITS
            continue
        if name < names_size and data.startswith(b".ze_info\0", start + name, end):
            if size > remaining:
                continue
            remaining -= size
            yield offset, offset + size


def _documents(text: str, *, scanned: bool):
    """Keep original line endings and delimiters, excluding adjacent binary strings."""
    for block in re.split(r"(?m)(?=^---[ \t]*\r?$)", text):
        if scanned:
            # A printable byte may immediately precede the document marker.
            first = re.search(r"(?m)---[ \t]*\r?$|^(?:version:|kernels:)", block)
            if first is None:
                continue
            block = block[first.start():]
        end = re.search(r"(?m)^\.\.\.[ \t]*(?:\r?\n|$)", block)
        if end:
            block = block[:end.end()]
        if not re.search(r"(?m)^ *kernels:", block):
            continue
        parsed = parse_ze_info(block)
        if any(_kernel_name(k) for k in parsed["kernels"]):
            yield block
        elif (
            not scanned and "version" in parsed["globals"] and not parsed["warnings"]
            and re.search(r"(?m)^kernels:[ \t]*\[[ \t]*\][ \t]*\r?$", block)
        ):
            yield block


def extract_ze_info_texts(data: bytes) -> list[str]:
    """Prefer named sections over scanning to avoid counting embedded copies."""
    blocks = []
    for start, end in _ze_info_sections(data):
        text = data[start:end].rstrip(b"\0").decode("utf-8-sig", errors="replace")
        if not re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", text):
            blocks.extend(_documents(text, scanned=False))
    if blocks:
        return blocks

    for run in re.finditer(rb"[\t\r\n\x20-\x7e]{8,}", data):
        if data.find(b"kernels:", run.start(), run.end()) >= 0:
            blocks.extend(_documents(run.group().decode("ascii"), scanned=True))
    return blocks


_INTEGER = re.compile(r"[+-]?(?:0[xX][0-9a-fA-F]+|[0-9]+)")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")


def _number(value: str):
    if _INTEGER.fullmatch(value):
        return int(value, 0 if "x" in value.lower() else 10)
    if _FLOAT.fullmatch(value):
        number = float(value)
        if math.isfinite(number):
            return number
        raise ValueError("non-finite number")
    return value


def _scalar(key: str, value: str):
    if value.startswith("'"):
        if len(value) < 2 or not value.endswith("'"):
            raise ValueError("unterminated string")
        return value[1:-1].replace("''", "'")
    if value.startswith('"'):
        return json.loads(value)
    if key == "name":
        return value
    if value.startswith("["):
        if not value.endswith("]"):
            raise ValueError("unterminated vector")
        items = value[1:-1].strip()
        vector = [_number(item.strip()) for item in items.split(",")] if items else []
        if any(isinstance(item, str) for item in vector):
            raise ValueError("expected numeric vector")
        return vector
    return _number(value)


class _Row(NamedTuple):
    line: int
    indent: int
    key: str
    value: str


def _rows(text: str, warnings: list[str]):
    """Normalize '- key: value' into a list marker and an indented mapping."""
    for line, raw in enumerate(text.splitlines(), 1):
        if "\ufffd" in raw:
            warnings.append(f"line {line}: Unicode replacement character")
        body = raw.strip()
        if not body or body in ("---", "...") or body.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip())
        if "\t" in raw[:indent]:
            warnings.append(f"line {line}: tab indentation: {body}")
            continue
        item = body == "-" or body.startswith("- ")
        if item:
            # Even a malformed first field must close the preceding list item.
            yield _Row(line, indent, "-", "")
            if body == "-":
                continue
        field = body[1:].lstrip() if item else body
        key, colon, value = field.partition(":")
        key = key.rstrip()
        if not colon or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9.-]*", key):
            warnings.append(f"line {line}: unrecognized: {body}")
            continue
        indent += len(body) - len(field)
        yield _Row(line, indent, key, value.strip())


def _kernel_name(kernel: dict) -> str:
    name = kernel.get("name")
    return name if isinstance(name, str) and name.strip() and name.isprintable() else ""


def parse_ze_info(text: str) -> dict:
    """Parse one compiler document, retaining fields that are new to the reader."""
    warnings = []
    rows = list(_rows(text, warnings))
    pos = 0

    def read_block(depth: int):
        nonlocal pos
        indent = rows[pos].indent
        sequence = rows[pos].key == "-"
        result = [] if sequence else {}
        while pos < len(rows):
            row = rows[pos]
            if row.indent < indent or (sequence and row.indent == indent and row.key != "-"):
                break
            pos += 1
            if row.indent != indent or (row.key == "-") != sequence:
                warnings.append(
                    f"line {row.line}: unexpected indentation or list marker: {row.key}"
                )
                continue

            if row.value:
                try:
                    value = _scalar(row.key, row.value)
                except ValueError as exc:
                    warnings.append(f"line {row.line}: {row.key}: {exc}")
                    value = "" if row.key == "name" else row.value
            elif pos < len(rows) and (
                rows[pos].indent > indent
                or (not sequence and rows[pos].indent == indent and rows[pos].key == "-")
            ):
                if depth >= 64:
                    warnings.append(f"line {row.line}: nesting limit exceeded")
                    value = ""
                else:
                    value = read_block(depth + 1)
            else:
                value = ""

            if sequence:
                result.append(value)
            elif row.key in result:
                warnings.append(f"line {row.line}: repeated key {row.key}")
                previous = result[row.key]
                if not isinstance(previous, list):
                    result[row.key] = [previous]
                result[row.key].extend(value if isinstance(value, list) else [value])
            else:
                result[row.key] = value
        return result

    fields = read_block(0) if rows else {}
    if not isinstance(fields, dict):
        warnings.append("expected a top-level mapping")
        fields = {}
    for index in range(pos, len(rows)):
        warnings.append(f"line {rows[index].line}: outside top-level mapping")
    entries = fields.pop("kernels", [])
    kernels = []
    if not isinstance(entries, list):
        warnings.append("kernels: expected a sequence")
    else:
        for index, kernel in enumerate(entries):
            if not isinstance(kernel, dict):
                warnings.append(f"kernels[{index}]: expected a mapping")
                continue
            if not _kernel_name(kernel):
                warnings.append(f"kernels[{index}]: missing or ambiguous name")
            kernels.append(kernel)
    return {"kernels": kernels, "globals": fields, "warnings": warnings}


def summarize_zebin(path) -> dict:
    """Read a file once. Warning locations use one-based block and line numbers."""
    data = Path(path).read_bytes()
    blocks = extract_ze_info_texts(data)
    parsed = [parse_ze_info(text) for text in blocks]
    names = [name for doc in parsed for k in doc["kernels"] if (name := _kernel_name(k))]
    warnings = [
        f"block {index}: {message}"
        for index, doc in enumerate(parsed, 1)
        for message in doc["warnings"]
    ]
    return {
        "path": str(path),
        "file_bytes": len(data),
        "text_blocks": len(blocks),
        "kernels_found": names,
        "parsed": parsed,
        "parse_warnings": warnings,
    }


def compare_with_manifest(kernel_dir) -> dict:
    """Check exact entry points in their own files, independent of helper kernels."""
    root = Path(kernel_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    expected = manifest["kernels"]
    files = {p.name: p for p in root.glob("*.zebin") if p.is_file()}
    missing = []
    for filename, record in expected.items():
        path = files.get(filename)
        if path is None or record["entry_name"] not in summarize_zebin(path)["kernels_found"]:
            missing.append(Path(filename).stem)
    return {
        "manifest_count": len(expected),
        "with_metadata": len(expected) - len(missing),
        "missing_metadata_stems": sorted(missing),
        "extra_stems": sorted(files[name].stem for name in files.keys() - expected.keys()),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Inspect a zebin or compare a kernel directory with manifest.json"
    )
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        if args.path.is_dir():
            report = compare_with_manifest(args.path)
        else:
            report = summarize_zebin(args.path)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
