#!/usr/bin/env python3
"""Audit C/C++ API definitions against the Never-Silent-Wrong tier registry.

Run the audit or its CPU-only unittest suite from the repository root.

    python scripts/audit_semantic_tiers.py --src src --registry tiers.json --json report.json
    python -B -m unittest discover -s tests/runtime_reliability -p "test_audit_semantic_tiers.py" -v

Pass one or more files or directories to --src. Directories are searched
recursively for .c, .cc and .cpp files. The report goes to stdout and optionally
to the file given by --json.

The JSON registry maps tier1_exact, tier2_emulated and tier3_not_supported to
arrays of unqualified names. Counts and locations are per definition. Missing
Tier 1 names and unclassified stubs are always reported. Use --check-missing
and --fail-on-unclassified to make the respective findings fatal. A Tier 1
success stub always fails the audit.
The exit code is 0 for a passing audit and 2 for failure or an input error.

This lexical scan supports free functions in namespace and extern "C" blocks,
including noexcept, noexcept(expr) and trailing returns such as auto f() -> int.
Before extracting definitions it masks #define and other directives, following
backslash continuations across LF and CRLF lines in the original source. It
does not expand macros, select #if branches or resolve overloads. Locations
start at the first signature token. Bodies retain the original source.

Only direct semicolon-separated statements are considered. Empty statements,
labels and simple (void)name casts may precede one literal success return.
Balanced parentheses may wrap that literal, as in return (0) or return ((0)).
Expressions such as (work(), 0) and (0 + 0) are never evaluated.
Nested blocks, calls and control flow disqualify a stub. Simple *out = nullptr,
NULL or 0 assignments before success are reported separately for review.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import json
from pathlib import Path
import re


SUCCESS_LITERALS = (
    "0", "CUDA_SUCCESS", "CUBLAS_STATUS_SUCCESS", "CUSPARSE_STATUS_SUCCESS",
    "CUSOLVER_STATUS_SUCCESS", "CURAND_STATUS_SUCCESS", "cudaSuccess",
    "zeSuccess", "ZE_RESULT_SUCCESS",
)
TIERS = ("tier1_exact", "tier2_emulated", "tier3_not_supported")

_SPECIAL = re.compile(r"""\b[0-9]\w*(?:'\w+)+|//|/\*|R"([^\s()\\]{0,16})\(|["']""")


def _blank(text: str) -> str:
    return re.sub(r"[^\r\n]", " ", text)


def _logical_line_end(text: str, start: int) -> int:
    """Find the first newline that isn't continued by a backslash."""
    end = start
    while True:
        end = text.find("\n", end)
        if end < 0:
            return len(text)
        if not text.endswith(("\\", "\\\r"), start, end):
            return end
        end += 1


def strip_cpp_comments_and_strings(text: str) -> str:
    """Mask comments and literal interiors without moving quotes or newlines."""
    parts = []
    pos = 0
    while match := _SPECIAL.search(text, pos):
        start, end = match.span()
        marker = match[0]
        if marker[0].isdigit():
            # Consume the whole number so 0xFF'FF and u8'x' are unambiguous.
            parts.append(text[pos:end])
            pos = end
            continue
        if marker == "//":
            end = _logical_line_end(text, end)
        elif marker == "/*":
            close = text.find("*/", end)
            end = len(text) if close < 0 else close + 2
        elif match[1] is not None:  # Raw string with a user-defined delimiter.
            terminator = ")" + match[1] + '"'
            close = text.find(terminator, end)
            start += 2
            end = len(text) if close < 0 else close + len(terminator) - 1
        else:
            start += 1
            while end < len(text) and text[end] not in (marker, "\r", "\n"):
                if text[end] == "\\":
                    end += 1
                    if text.startswith("\r\n", end):
                        end += 1
                end = min(end + 1, len(text))
        parts.append(text[pos:start])
        parts.append(_blank(text[start:end]))
        if not marker.startswith("/") and end < len(text) and text[end] in "\"'":
            parts.append(text[end])
            end += 1
        pos = end
    parts.append(text[pos:])
    return "".join(parts)


def _mask_directives(text: str, clean: str) -> str:
    """Locate directives outside comments and strings, then follow original line splices."""
    parts = []
    pos = 0
    for match in re.finditer(r"^[ \t]*#", clean, re.MULTILINE):
        if match.start() < pos:
            continue
        # Literal masking can hide a continuation inside a quoted macro argument.
        end = _logical_line_end(text, match.end())
        parts.append(clean[pos:match.start()])
        parts.append(_blank(clean[match.start():end]))
        pos = end
    parts.append(clean[pos:])
    return "".join(parts)


_IDENT = r"[A-Za-z_]\w*"
_TOKEN = re.compile(rf"{_IDENT}|::|->|\S")
_CONTROL = {"if", "for", "while", "switch", "catch", "return", "sizeof", "alignof"}
_MODIFIERS = {
    "extern", "inline", "static", "constexpr", "const", "__declspec", "__attribute__",
    "A770_CORE_API", "__stdcall", "__cdecl",
}


def _function_name(header: list[str]) -> str | None:
    """Each balanced parenthesized group in the header is represented by '('."""
    if "->" in header:
        arrow = header.index("->")
        if "auto" not in header[:arrow] or arrow == len(header) - 1:
            return None
        header = header[:arrow]
    if header[-2:] == ["noexcept", "("]:
        del header[-2:]
    elif header[-1:] == ["noexcept"]:
        header.pop()
    if header[-1:] == ["const"]:
        header.pop()
    if len(header) < 3 or header[-1] != "(":
        return None
    name = header[-2]
    if not re.fullmatch(_IDENT, name) or name in _CONTROL:
        return None
    prefix = header[:-2]
    if prefix[-1] == "::" or any(t in _CONTROL or t in {"=", "[", "]"} for t in prefix):
        return None
    if not any(re.fullmatch(_IDENT, t) and t not in _MODIFIERS for t in prefix):
        return None
    return name


def extract_c_functions(text: str) -> list[dict]:
    """Return definitions in source order with one-based signature line numbers."""
    clean = _mask_directives(text, strip_cpp_comments_and_strings(text))
    newlines = [m.start() for m in re.finditer("\n", text)]
    functions = []
    header = []
    parens = 0
    tokens = _TOKEN.finditer(clean)
    for token in tokens:
        value = token[0]
        if parens:
            parens += (value == "(") - (value == ")")
            continue
        if value in (";", "}"):
            header.clear()
            continue
        if value == "{":
            name = _function_name(header)
            container = "namespace" in header or header == ["extern", '"', '"']
            header.clear()
            if container:
                continue
            # Consume the entire body, including nested controls and lambdas.
            depth = 1
            for inner in tokens:
                depth += (inner[0] == "{") - (inner[0] == "}")
                if not depth:
                    if name:
                        functions.append({
                            "name": name,
                            "start_line": bisect_right(newlines, start) + 1,
                            "body": text[token.end():inner.start()],
                        })
                    break
            continue
        if not header:
            start = token.start()
        if value == "(":
            parens = 1
            # A standalone macro invocation has no return type.
            if len(header) == 1 and header[0] not in {"__declspec", "__attribute__", "decltype"}:
                header.clear()
                continue
        header.append(value)
    return functions


def is_noop_success_body(
    body: str, success_literals: tuple[str, ...] = SUCCESS_LITERALS,
) -> tuple[bool, str]:
    """Classify a body without its outer braces. Reject any unrecognized work."""
    statements = []
    for part in strip_cpp_comments_and_strings(body).split(";"):
        statement = re.sub(rf"^(?:\s*{_IDENT}\s*:(?!:))+", "", part).strip()
        if statement:
            statements.append(statement)
    if not statements:
        return False, "no_success_return"
    # Only enclosing parentheses are allowed. Keep the literal itself intact.
    result = re.fullmatch(r"return\b([(\s]*)([^()\s]+)([)\s]*)", statements.pop())
    if (not result or result[2] not in success_literals
            or result[1].count("(") != result[3].count(")")):
        return False, "no_success_return"
    clears = False
    for statement in statements:
        if re.fullmatch(rf"\(\s*void\s*\)\s*{_IDENT}", statement):
            continue
        if re.fullmatch(rf"\*\s*{_IDENT}\s*=\s*(?:nullptr|NULL|0)", statement):
            clears = True
        else:
            return False, "other_statements"
    if clears:
        return False, "clears_outputs_only"
    return True, "only_void_casts_and_return_success"


def audit_sources(
    files: list[Path], registry: dict, *, check_missing: bool = False,
    fail_on_unclassified: bool = False,
) -> dict:
    """Audit every definition, including repeated definitions of the same name."""
    if not isinstance(registry, dict):
        raise ValueError("registry must be a JSON object")
    by_name = {}
    for tier in TIERS:
        names = registry.get(tier, [])
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError(f"{tier} must be an array of names")
        for name in names:
            if by_name.setdefault(name, tier) != tier:
                raise ValueError(f"{name} is listed in multiple tiers")

    locations = {tier: [] for tier in TIERS}
    violations = []
    candidates = []
    clears = []
    total = 0
    for path in files:
        for function in extract_c_functions(path.read_text(encoding="utf-8-sig")):
            total += 1
            name = function["name"]
            entry = {"function": name, "file": str(path), "line": function["start_line"]}
            tier = by_name.get(name)
            if tier:
                locations[tier].append(entry)
            noop, reason = is_noop_success_body(function["body"])
            if reason == "clears_outputs_only":
                clears.append(entry)
            if noop and tier == "tier1_exact":
                violations.append(entry)
            elif noop and tier is None:
                candidates.append(entry)

    found = {item["function"] for item in locations["tier1_exact"]}
    missing = sorted(set(registry.get("tier1_exact", [])) - found)
    return {
        "ok": not (violations or (check_missing and missing)
                   or (fail_on_unclassified and candidates)),
        "scanned_files": len(files),
        "functions_found": total,
        "tier1_stub_violations": violations,
        "tier1_missing_symbols": missing,
        "tier_counts": {tier: len(entries) for tier, entries in locations.items()},
        "tier_locations": locations,
        "unclassified_noop_candidates": candidates,
        "clears_outputs_only": clears,
    }


def _source_files(paths: list[Path]) -> list[Path]:
    files = set()
    for path in paths:
        if path.is_file():
            files.add(path)
        elif path.is_dir():
            files.update(p for p in path.rglob("*")
                         if p.suffix.lower() in {".c", ".cc", ".cpp"} and p.is_file())
        else:
            raise ValueError(f"source path does not exist: {path}")
    return sorted(files)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit C/C++ API success stubs by tier.")
    parser.add_argument("--src", type=Path, nargs="+", action="extend", required=True,
                        help="source files or directories to search recursively")
    parser.add_argument("--registry", type=Path, required=True, help="tier registry JSON")
    parser.add_argument("--json", type=Path, help="also write the JSON report to this path")
    parser.add_argument("--fail-on-unclassified", action="store_true",
                        help="fail for unregistered success stubs")
    parser.add_argument("--check-missing", action="store_true",
                        help="fail for missing Tier 1 definitions")
    args = parser.parse_args(argv)
    try:
        registry = json.loads(args.registry.read_text(encoding="utf-8-sig"))
        report = audit_sources(_source_files(args.src), registry,
                               check_missing=args.check_missing,
                               fail_on_unclassified=args.fail_on_unclassified)
        output = json.dumps(report, indent=2)
        if args.json:
            args.json.write_text(output + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(output)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
