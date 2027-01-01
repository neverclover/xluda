r"""Discover literal CUDA/C++ includes and fingerprint their contents for NVRTC.

Run from the repository root, for example

    python -B tools/nvrtc_header_closure.py src/main.cu -I include -I sdk/include
    python -B tools/nvrtc_header_closure.py src/main.cu -I include --closure-only --strict
    python -B tools/nvrtc_header_closure.py include/cuda_a770/compute_cap.h --closure-only

The last example reports the system includes as missing because it supplies
no search directories. Run the CPU-only tests from the same location with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_nvrtc_header_closure.py" -v

Append -k ClosureBoundaryTests to select the nested paths, cycles, file limit,
macro diagnostics and real repository header tests.

The CLI prints JSON. Missing headers and cycles are reported in the result.
Invalid input files, traversal limits and strict parsing errors exit with code 2.
Only explicit search roots are used. Quotes try the including file's directory
first, angles use only the -I list. Absolute names and ../ are allowed.

This is a lexical scan. It follows both sides of conditionals, ignores include
guards and does no macro expansion. A directive must start a logical line with
optional whitespace, #, optional whitespace and the word include. Its operand
must be a nonempty quoted or angle name with no trailing tokens. Unsupported
operands (including macros) are ignored unless strict=True. Backslash-newline
pairs are removed before scanning. A block comment acts as whitespace even if
it spans lines. Diagnostics use the physical line of the directive's # after
accounting for continuations. The standalone comment stripper retains every
original newline for callers that need a position-preserving view.
Files are decoded as UTF-8 with surrogateescape. A leading BOM is ignored for
parsing. CRLF, LF and CR are accepted.

Every resolved path enters the iterative DFS once. The active set is exactly
the current stack. Edges to active paths are recorded once per ordered pair.
The sorted files list includes the entry. The order list is DFS postorder,
entry last, with dependencies first except for cycle back edges. Missing sites
are sorted by including path and line. Each occurrence counts, even when the
same name is missing twice. Search results are cached for one traversal only.

The machine-local fingerprint uses resolved absolute path strings. Canonical
JSON covers the entry, SHA-256 of each file's original bytes (including BOM,
comments and line endings), ordered direct targets per file, missing sites,
their count and has_missing. Targets distinguish changes in search precedence
even when the file set stays fixed. Parsing and hashing share one read per file.
Callers should keep the filesystem stable during a traversal and include NVRTC
options and any macro or virtual-header inputs separately in their cache key.

For B bytes, V files, E directives and D search directories, scanning/traversal
takes O(B + V + D + E*(D+1)) plus O((V+E) log(V+E)) for sorting and canonical
JSON, assuming bounded path lengths and constant-cost filesystem lookups.
Space is O(V + E + D + largest file), including pending directives and the stack.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterator, Sequence
from pathlib import Path


_DIRECTIVE = re.compile(r'^\s*#\s*include(?=\s|["<]|$)')
_OPERAND = re.compile(r'\s*(?:"([^"\0]+)"|<([^>\0]+)>)\s*')
# Consume numeric tokens whole so C++ digit separators don't open char literals.
_TOKEN = re.compile(
    r"""//|/\*|["']"""
    r'|(?<!\w)(?:u8|[LuU])?R"(?P<delimiter>[^\s()\\]{0,16})\('
    r"|(?<!\w)[0-9][\w.]*(?:'[\w.]+)*"
)
_UNSPLICED_END = re.compile(r'(?<!\\)\r|(?<![\\\r])\n')
_DEFAULT_MAX_FILES = 5000


def _mask_comments(text: str, *, logical: bool) -> str:
    """Scan physical text for the public helper or spliced LF lines for directives."""
    result = list(text)
    i = 0
    while token := _TOKEN.search(text, i):
        i = token.end()
        if token[0] in ('"', "'"):
            quote = token[0]
            while i < len(text):
                ch = text[i]
                i += 1
                if ch == quote or ch in "\r\n":
                    break
                if ch == "\\":
                    if logical and text.startswith("\n", i):
                        break
                    i += 2 if text.startswith("\r\n", i) else 1
            continue

        fill = " "
        if token[0] == "//":
            if logical:
                # Do not splice a second time if a join exposed another backslash.
                end = text.find("\n", i)
                if end < 0:
                    end = len(text)
            else:
                newline = _UNSPLICED_END.search(text, i)
                end = newline.start() if newline else len(text)
        elif token[0] == "/*":
            close = text.find("*/", i)
            end = close + 2 if close >= 0 else len(text)
        elif token["delimiter"] is not None:
            terminator = ")" + token["delimiter"] + '"'
            close = text.find(terminator, i)
            end = close + len(terminator) if close >= 0 else len(text)
            if not logical:
                i = end
                continue
            # Keep raw strings non-whitespace so a following # stays mid-line.
            fill = "@"
        else:
            continue
        for pos in range(token.start(), end):
            if text[pos] not in "\r\n" or (logical and token[0] == "/*"):
                result[pos] = fill
        i = end
    return "".join(result)


def strip_comments_preserve_lines(text: str) -> str:
    """Blank comment characters, preserving literal contents, length and newlines."""
    return _mask_comments(text, logical=False)


def _directive_lines(text: str) -> Iterator[tuple[int, str]]:
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    spliced = text.replace("\\\n", "")
    masked = _mask_comments(spliced, logical=True)
    if spliced == text and masked.count("\n") == text.count("\n"):
        yield from enumerate(masked.split("\n"), 1)
        return

    # Map each spliced line back to its first physical line. Masking replaces
    # block-comment newlines with spaces, keeping offsets into spliced valid.
    physical = text.split("\n")
    starts = [
        i + 1 for i in range(len(physical))
        if i == 0 or not physical[i - 1].endswith("\\")
    ]
    offset = row = 0
    for line in masked.split("\n"):
        end = offset + len(line)
        # A leading multiline comment may end on the same line as the #.
        first_token = end - len(line.lstrip())
        row += spliced.count("\n", offset, first_token)
        yield starts[row], line
        row += spliced.count("\n", first_token, end) + 1
        offset = end + 1


def extract_includes(text: str, strict: bool = False) -> list[dict]:
    """Return literal includes in source order, with 1-based physical positions.

    Ignore malformed or macro operands by default. Strict mode raises ValueError
    with the line number. Identifiers like include_next and includefoo are other
    directives and are ignored in either mode.
    """
    includes = []
    for number, line in _directive_lines(text):
        directive = _DIRECTIVE.match(line)
        if not directive:
            continue
        operand = _OPERAND.fullmatch(line, directive.end())
        if not operand:
            if strict:
                raise ValueError(f"invalid #include at line {number}")
            continue
        kind = "quote" if operand[1] is not None else "angle"
        includes.append({"path": operand[1] or operand[2], "kind": kind, "line": number})
    return includes


def resolve_include(
    name: str, kind: str, including_file: Path, include_dirs: Sequence[Path]
) -> Path | None:
    """Find the first regular file in compiler search order, or return None."""
    if kind not in ("quote", "angle"):
        raise ValueError(f"unknown include kind: {kind!r}")
    path = Path(name)
    if path.is_absolute():
        return path.resolve() if path.is_file() else None
    if kind == "quote":
        local = Path(including_file).parent / path
        if local.is_file():
            return local.resolve()
    for directory in include_dirs:
        candidate = Path(directory) / path
        if candidate.is_file():
            return candidate.resolve()
    return None


def _walk(
    entry_file: str | Path,
    include_dirs: Sequence[Path],
    *,
    strict: bool,
    max_files: int,
    fingerprint: bool,
) -> tuple[dict, dict[str, str], dict[str, list[str]]]:
    entry = Path(entry_file)
    if not entry.is_file():
        raise FileNotFoundError(f"entry is not a file: {entry}")
    entry = entry.resolve()
    roots = tuple(Path(directory) for directory in include_dirs)
    seen: set[Path] = set()
    active: set[Path] = set()
    stack: list[tuple[Path, Iterator[dict]]] = []
    lookups: dict[tuple[Path | None, str], Path | None] = {}
    order: list[str] = []
    missing: list[dict] = []
    back_edges: set[tuple[str, str]] = set()
    hashes: dict[str, str] = {}
    targets: dict[str, list[str]] = {}

    def enter(path: Path) -> None:
        if len(seen) >= max_files:
            raise RuntimeError(f"header closure exceeds max_files={max_files} at {path}")
        data = path.read_bytes()
        try:
            directives = extract_includes(data.decode("utf-8", "surrogateescape"), strict)
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if fingerprint:
            hashes[str(path)] = hashlib.sha256(data).hexdigest()
            targets[str(path)] = []
        seen.add(path)
        active.add(path)
        stack.append((path, iter(directives)))

    enter(entry)
    while stack:
        parent, directives = stack[-1]
        directive = next(directives, None)
        if directive is None:
            stack.pop()
            active.remove(parent)
            order.append(str(parent))
            continue

        name, kind = directive["path"], directive["kind"]
        # Only quoted lookups depend on the including directory. Cache misses
        # within this traversal only, so newly generated headers are seen next time.
        search = (parent.parent if kind == "quote" else None, name)
        if search not in lookups:
            lookups[search] = resolve_include(name, kind, parent, roots)
        child = lookups[search]
        if child is None:
            missing.append({
                "included_by": str(parent),
                "line": directive["line"],
                "name": name,
                "kind": kind,
            })
            continue
        if fingerprint:
            targets[str(parent)].append(str(child))
        if child in active:
            back_edges.add((str(parent), str(child)))
        elif child not in seen:
            enter(child)

    closure = {
        "entry": str(entry),
        "files": sorted(order),
        "order": order,
        "missing": sorted(missing, key=lambda site: (site["included_by"], site["line"])),
        "cycle_edges": [list(edge) for edge in sorted(back_edges)],
        "file_count": len(order),
    }
    return closure, hashes, targets


def compute_header_closure(
    entry_file: str | Path,
    include_dirs: Sequence[Path] = (),
    *,
    strict: bool = False,
    max_files: int = _DEFAULT_MAX_FILES,
) -> dict:
    """Return the deterministic include graph summary, counting the entry once."""
    closure, _, _ = _walk(
        entry_file, include_dirs, strict=strict, max_files=max_files, fingerprint=False
    )
    return closure


def compute_header_fingerprint(
    entry_file: str | Path, include_dirs: Sequence[Path] = (), *, strict: bool = False
) -> dict:
    """Hash the resolved graph and raw file contents, and return its diagnostics."""
    closure, hashes, targets = _walk(
        entry_file, include_dirs, strict=strict, max_files=_DEFAULT_MAX_FILES, fingerprint=True
    )
    missing = closure["missing"]
    payload = {
        "entry": closure["entry"],
        "files": {path: hashes[path] for path in closure["order"]},
        "targets": targets,
        "missing": missing,
        "missing_count": len(missing),
        "has_missing": bool(missing),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "sha256": hashlib.sha256(canonical).hexdigest(),
        "file_count": closure["file_count"],
        "has_missing": bool(missing),
        "missing_count": len(missing),
        "has_cycles": bool(closure["cycle_edges"]),
        "closure": closure,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report CUDA include dependencies as JSON.")
    parser.add_argument("entry", type=Path)
    parser.add_argument("-I", "--include-dir", action="append", default=[], type=Path)
    parser.add_argument("--strict", action="store_true", help="reject nonliteral includes")
    parser.add_argument("--closure-only", action="store_true", help="omit fingerprinting")
    args = parser.parse_args(argv)
    compute = compute_header_closure if args.closure_only else compute_header_fingerprint
    try:
        result = compute(args.entry, args.include_dir, strict=args.strict)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
