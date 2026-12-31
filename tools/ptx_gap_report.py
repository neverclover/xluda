"""Static PTX instruction census for XLUDA. Run from the repository root.

    python -B tools/ptx_gap_report.py kernel.ptx
    python -B tools/ptx_gap_report.py corpus --json ptx_gap_report.json --fail-on-dangerous

Omit --json to write UTF-8 JSON to stdout. To run this tool's full CPU-only
suite, including the 10,000-instruction timing check, use the following command.

    python -B -m unittest discover -s tests/runtime_reliability -v --durations 0

Counts are static instruction occurrences, including predicated instructions.
This scanner does not validate operands, types, target compatibility or reachability.
It tracks nested scopes, quoted strings and vector operands. Named .entry and
.func bodies (including a simple parenthesized return list) appear in source
order under kernels, even when names repeat. Prototypes are skipped.
Line numbers are one-based and refer to the .entry or .func directive.
If present, __global__ comes first and uses the line of the first instruction
outside a body. Targets retain architecture names in source order and exclude
flags such as texmode_independent.

After comment removal, ignore lines whose first nonblank character is # outside
a quoted string, including backslash continuations. Preserve source line numbers.
No macros are expanded and no conditions are evaluated. Instructions in every
branch of #if, #elif and #else are counted, including those under #if 0.

DEFAULT_POLICY lists the four buckets. Match the longest case-sensitive prefix
of a complete opcode at a dot boundary, retaining all suffixes in the counts.
Thus bar.sync and bar.warp.sync are basic, bar.arrive needs review, and
cp.async.bulk and st.async are dangerous even though cp.async needs review
and st is basic. fma and shfl are on the basic whitelist. mma.sync uses software
emulation and dp4a is conservatively partial because its helper paths depend
on operand types. Unlisted instructions go to review_needed. A whitelist hit
alone does not prove that a particular instruction form can run.

Static review_needed deliberately retains forms whose support depends on op/type
or shape details even though ptx_to_ocl.cpp has partial handlers: atom/red outside
global add f32/u32 (per op+type matrix, e.g. f16 non-add rejected at compile time),
bfe 64-bit variants (ptx_to_ocl bfe lowers via 32-bit helpers, so only bfe.u32 and
bfe.s32 are whitelisted), non-m8n8 ldmatrix lookalikes (m8n8 is real subgroup-
shuffle + SLM lowering via a770_ldmatrix_m8n8, lines 774-798), and call/call.uni
(call handler emits direct C call but only binds first return operand and does
not reject indirect target symbols). Also note an audited semantic gap: ptx_to_ocl
currently lowers trap to early return (line 2910); trap stays in review_needed so
audits surface it until trap-to-error propagation is implemented. Non-cluster
cvta/cvta.to prefixes are basic while shared::cluster has no matching dot-boundary
key and falls into review_needed.

Pass e.g. policy={"supported_basic": ["mov", "custom"]} to replace a bucket's
prefixes. Omitted buckets keep their defaults. Explicit prefixes win identical
default prefixes, then the last bucket in DEFAULT_POLICY wins ties.
Rankings include all matching opcodes by descending count, then opcode.
Per-file top_unsupported contains only unsupported_dangerous, the only bucket
that triggers exit 3 with --fail-on-dangerous. Reports use relative POSIX paths
sorted from the input directory (common parent for a bare list of files).
"""

import argparse
import json
import os
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path


DEFAULT_SUPPORTED_PREFIXES = (
    "mov", "add", "sub", "mul", "mad", "fma", "div", "rem", "neg", "abs",
    "min", "max", "setp", "selp", "and", "or", "xor", "shl", "shr", "not",
    "cnot", "cvt", "ld", "st", "ldu", "prefetch", "prefetchu", "bar.sync",
    "bar.warp.sync", "barrier.sync", "bra", "ret", "exit", "nop", "membar",
    "fence", "shfl", "shfl.sync",
    # Verified against src/ptx/ptx_to_ocl.cpp handlers (2027-01-01 audit):
    # math builtins f32/f64 (lines 3762-3800), shf b32 (3876), bit ops with 32/64 support (3887-3924),
    # non-cluster cvta.to prefixes, and exact cp.async non-bulk forms (2975-3003).
    "ex2", "lg2", "sin", "cos", "tanh", "rcp", "rsqrt", "sqrt",
    "shf", "brev", "bfi", "popc", "clz", "bfe.u32", "bfe.s32", "prmt",
    "cvta.to.global", "cvta.to.local", "cvta.to.shared",
    "cvta.global", "cvta.local", "cvta.shared",
    "cp.async.cg.shared.global", "cp.async.ca.shared.global",
    "cp.async.commit_group", "cp.async.wait_group", "cp.async.wait_all",
    "atom.global.add.f32", "atom.global.add.u32",
    "red.global.add.f32", "red.global.add.u32",
    "ldmatrix.sync.aligned.m8n8",
)
DEFAULT_PARTIAL_PREFIXES = ("mma.sync", "dp4a")
DEFAULT_REVIEW_PREFIXES = ("mma", "atom", "red", "cp.async", "vote", "redux")
DEFAULT_DANGEROUS_PREFIXES = (
    "wgmma", "cp.async.bulk", "mbarrier", "tensormap", "griddepcontrol",
    "setmaxnreg", "cluster", "mapa", "st.async", "discard",
)
DEFAULT_POLICY = {
    "supported_basic": DEFAULT_SUPPORTED_PREFIXES,
    "emulated_or_partial": DEFAULT_PARTIAL_PREFIXES,
    "review_needed": DEFAULT_REVIEW_PREFIXES,
    "unsupported_dangerous": DEFAULT_DANGEROUS_PREFIXES,
}


def _prefix_table(policy: dict | None) -> dict[str, str]:
    overrides = policy or {}
    unknown = overrides.keys() - DEFAULT_POLICY.keys()
    if unknown:
        raise ValueError(f"Unknown policy buckets: {sorted(unknown)}")
    table = {}
    for bucket, defaults in DEFAULT_POLICY.items():
        if bucket not in overrides:
            table.update(dict.fromkeys(defaults, bucket))
    for bucket in DEFAULT_POLICY:
        if bucket in overrides:
            table.update(dict.fromkeys(overrides[bucket], bucket))
    return table


def _bucket(opcode: str, prefixes: dict[str, str]) -> str:
    while opcode:
        if opcode in prefixes:
            return prefixes[opcode]
        opcode = opcode.rpartition(".")[0]
    return "review_needed"


_QUOTE = re.compile(r'"(?:[^"\\]|\\.)*(?:"|\\?\Z)', re.DOTALL)
_COMMENT_OR_QUOTE = re.compile(r'//|/\*|"')


def strip_ptx_comments(text: str) -> str:
    """Skip quoted spans and replace comments with whitespace, preserving lines."""
    parts = []
    pos = 0
    while marker := _COMMENT_OR_QUOTE.search(text, pos):
        parts.append(text[pos:marker.start()])
        if marker[0] == '"':
            end = _QUOTE.match(text, marker.start()).end()
            parts.append(text[marker.start():end])
        else:
            if marker[0] == "//":
                end = text.find("\n", marker.end())
            else:
                end = text.find("*/", marker.end())
                if end != -1:
                    end += 2
            if end == -1:
                end = len(text)
            parts.append(re.sub(r"[^\r\n]+", " ", text[marker.start():end]))
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


_QUOTE_OR_DIRECTIVE = re.compile(
    _QUOTE.pattern + r"|^[ \t]*#(?:[^\r\n]*\\\r?\n)*[^\r\n]*",
    re.DOTALL | re.MULTILINE,
)


def _clean_source(text: str) -> str:
    """Give the metadata and statement scanners the same line-preserving input."""
    clean = strip_ptx_comments(text.removeprefix("\ufeff"))
    if "#" not in clean:
        return clean

    def skip_directive(match: re.Match) -> str:
        if match[0].startswith('"'):
            return match[0]
        return re.sub(r"[^\r\n]+", "", match[0])

    return _QUOTE_OR_DIRECTIVE.sub(skip_directive, clean)


_MODULE_DIRECTIVE = re.compile(
    r"(?<![\w.])\.(?:version\s+(?P<version>\d+\.\d+)"
    r"|target\s+(?P<targets>\w+(?:[ \t]*,[ \t]*\w+)*)"
    r"|address_size\s+(?P<address_size>\d+))"
)


def _metadata(clean: str) -> dict:
    result = {"version": None, "targets": [], "address_size": None}
    for field in _MODULE_DIRECTIVE.finditer(_QUOTE.sub('""', clean)):
        if field["targets"]:
            first, *options = re.split(r"\s*,\s*", field["targets"])
            result["targets"].append(first)
            result["targets"].extend(opt for opt in options if opt.startswith(("sm_", "compute_")))
        elif field["version"]:
            result["version"] = field["version"]
        else:
            result["address_size"] = int(field["address_size"])
    return result


def extract_ptx_metadata(text: str) -> dict:
    """Return version text, targets in source order (excluding flags) and address bits."""
    return _metadata(_clean_source(text))


# Module directives can share a line with each other and with .entry.
# Consume strings and :: cache/scope modifiers before looking for delimiters.
_PART = re.compile(
    _QUOTE.pattern + "|" + _MODULE_DIRECTIVE.pattern + r'|::|[{};:\n]|[^\s{};:"][^{};:"\n]*',
    re.DOTALL,
)
_LINKAGE = r"(?:(?:\.visible|\.weak|\.extern|\.common)\s+)*"
_DATA_DECL = re.compile(
    _LINKAGE + r"\.(?:reg|sreg|const|global|local|param|shared|texref|surfref|samplerref)\b"
)
_HEADER = re.compile(
    _LINKAGE + r"(?P<kind>\.entry|\.func)\b\s*(?:\([^()]*\)\s*)?(?P<name>[\w$%]+)"
)


def _scan_statements(clean: str) -> Iterator[tuple[str, int]]:
    """Yield statements and structural braces, keeping operand braces inline."""
    line = 1
    start = None
    operand_depth = 0
    header = line_directive = False
    for part in _PART.finditer(clean):
        token = part[0]
        if part.lastgroup and start is None:  # Only module directives have named groups.
            yield token, line
            line += token.count("\n")
            continue
        if token == "\n":
            # .loc and .file end at a newline. Data declarations can span lines.
            if start is not None and line_directive and not operand_depth:
                yield clean[start:part.start()].rstrip(), first_line
                start = None
            line += 1
            continue

        if (token == "{" and (start is None or header)) or (token == "}" and not operand_depth):
            if start is not None:
                yield clean[start:part.start()].rstrip(), first_line
                start = None
            yield token, line
            continue

        if start is None:
            if token == ";":
                continue
            start = part.start()
            first_line = line
            directive = clean[start] == "."
            header = directive and bool(_HEADER.match(clean, start))
            line_directive = directive and not header and not _DATA_DECL.match(clean, start)
        if token == "{":
            operand_depth += 1
        elif token == "}":
            operand_depth -= 1
        elif token in (";", ":"):
            yield clean[start:part.end()], first_line
            start = None
        line += token.count("\n")
    if start is not None:
        yield clean[start:].rstrip(), first_line


def split_ptx_statements(text: str) -> list[tuple[str, int]]:
    """Keep statement and label terminators, directives and headers. Omit scope braces."""
    return [
        (stmt, line) for stmt, line in _scan_statements(_clean_source(text))
        if stmt not in ("{", "}")
    ]


_OPCODE = re.compile(r"\s*(?:@!?%?[\w$]+\s+)*([a-zA-Z][\w.]*(?:::[\w.]+)*)")


def classify_opcode(stmt: str) -> str | None:
    """Return the full instruction mnemonic, skipping predicates, labels and directives."""
    match = _OPCODE.match(stmt)
    if not match or re.match(r"\s*[\w$%]+\s*:(?!:)", stmt):
        return None
    return match[1].rstrip(".")


def _ranked(counts: dict) -> list[dict]:
    return [{"opcode": op, "count": count}
            for op, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]


def _summarize(counts: Counter, prefixes: dict) -> tuple[dict, dict]:
    groups = {bucket: {} for bucket in DEFAULT_POLICY}
    for op, count in counts.items():
        groups[_bucket(op, prefixes)][op] = count
    return {key: sum(group.values()) for key, group in groups.items()}, groups


def analyze_ptx(text: str, policy: dict | None = None) -> dict:
    """Count each instruction in exactly one named body or the global scope."""
    clean = _clean_source(text)
    prefixes = _prefix_table(policy)
    global_counts = Counter()
    current = global_counts
    bodies = []
    depth = 0
    pending = None
    for stmt, line in _scan_statements(clean):
        if stmt == "{":
            if pending:
                current = Counter()
                bodies.append((*pending, current))
                pending = None
            depth += 1
        elif stmt == "}":
            depth -= 1
            if depth == 0:
                current = global_counts
        elif stmt.startswith("."):
            header = _HEADER.match(stmt)
            if header and not stmt.endswith(";") and depth == 0:
                declaration_line = line + stmt.count("\n", 0, header.start("kind"))
                pending = (header["name"], declaration_line)
        elif op := classify_opcode(stmt):
            if current is global_counts and not global_counts:
                bodies.insert(0, ("__global__", line, global_counts))
            current[op] += 1

    counts = Counter()
    kernels = []
    for name, line, ops in bodies:
        counts.update(ops)
        kernels.append({
            "name": name,
            "line": line,
            "stmt_count": ops.total(),
            "opcodes": dict(sorted(ops.items())),
        })
    summary, groups = _summarize(counts, prefixes)
    dangerous = groups["unsupported_dangerous"]
    return {
        **_metadata(clean),
        "kernels": kernels,
        "opcode_counts": dict(sorted(counts.items())),
        "bucket_summary": summary,
        "top_unsupported": _ranked(dangerous),
        "dangerous_hits": [
            {"opcode": op, "count": n, "kernel": kernel["name"]}
            for kernel in kernels for op, n in kernel["opcodes"].items() if op in dangerous
        ],
    }


def diff_corpus(paths: list[Path], policy: dict | None = None, *, root: Path | None = None) -> dict:
    """Aggregate a list of PTX files relative to root or their common parent."""
    paths = [path.absolute() for path in paths]
    if root is None:
        root = Path(os.path.commonpath([path.parent for path in paths])) if paths else Path()
    root = root.absolute()
    files = []
    counts = Counter()
    for path in sorted(paths, key=lambda p: p.as_posix()):
        result = analyze_ptx(path.read_text(encoding="utf-8", errors="replace"), policy)
        files.append({"path": path.relative_to(root).as_posix(), **result})
        counts.update(result["opcode_counts"])
    summary, groups = _summarize(counts, _prefix_table(policy))
    return {
        "format_version": 1,
        "file_count": len(files),
        "total_statements": counts.total(),
        "bucket_summary": summary,
        "opcode_counts": dict(sorted(counts.items())),
        "top_review_needed": _ranked(groups["review_needed"]),
        "top_unsupported_dangerous": _ranked(groups["unsupported_dangerous"]),
        "files": files,
    }


def write_gap_report(ptx_dir: Path, out_json: Path | None, policy: dict | None = None) -> dict:
    """Scan a directory recursively or read one file. Write UTF-8 JSON to a file or stdout."""
    if ptx_dir.is_dir():
        report = diff_corpus(list(ptx_dir.rglob("*.ptx")), policy, root=ptx_dir)
    else:
        report = diff_corpus([ptx_dir], policy)
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if out_json is None:
        sys.stdout.write(payload)
    else:
        out_json.write_text(payload, encoding="utf-8", newline="\n")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report static PTX opcode coverage and gaps.")
    parser.add_argument("input", type=Path, help="PTX file or directory to scan recursively")
    parser.add_argument("--json", type=Path, help="write UTF-8 JSON here (default: stdout)")
    parser.add_argument("--fail-on-dangerous", action="store_true", help="exit 3 on dangerous hits")
    args = parser.parse_args(argv)
    if not (args.input.is_file() or args.input.is_dir()):
        parser.error(f"Expected a PTX file or directory: {args.input}")
    report = write_gap_report(args.input, args.json)
    if args.fail_on_dangerous and report["bucket_summary"]["unsupported_dangerous"]:
        return 3
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", newline="\n")
    raise SystemExit(main())
