"""Check PTX modules before concatenation for nvJitLink (CPU only).

Run the checker from the repository root.

    python -B tools/jitlink_ptx_verify.py a.ptx b.ptx --target-sm 86 --out linked.ptx --json report.json

The CLI prints a JSON report, writes PTX only on success and exits with
status 2 on failure. Each occurrence of a path counts as a separate module.
In Python, pass source strings or (name, source) pairs to analyze_link_inputs,
then pass the same inputs, successful report and target to emit_linked_ptx_plan.
Both functions reject an empty input list with ValueError because there is
no source version for the linked header.

Run the full test suite for this checker with the following command.
Append -k test_edge_ to run just the boundary and stress cases.

    python -B -m unittest discover -s tests/runtime_reliability -p test_jitlink_ptx_verify.py -v

The scanner skips comments and keeps quoted text opaque. It collapses
balanced groups so that only a top-level body defines a function or entry.
A semicolon-terminated prototype is an external declaration. Named global
data can also satisfy externs. Analysis checks conflicts across modules.
Emission also refuses repeated bodies within a single input and unfinished
groups, comments or strings that could swallow a following module. It does
not validate instructions, signatures, relocations or the ABI of the inputs.

Versions compare as integer pairs. The highest version wins, and each
module's highest SM determines whether promotion is needed. Emission
replaces only module headers and always selects a 64-bit address space,
even for 32-bit inputs. It does not convert pointer widths in the bodies.
The CLI reads UTF-8 with an optional BOM and preserves line endings inside
function bodies. The generated header and module separators use LF, even
when a source ends with a line comment without a final newline.
"""

import argparse
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path


_Inputs = list[str] | list[tuple[str, str]]
_IDENTIFIER = re.compile(r"[a-zA-Z_$%][a-zA-Z0-9_$%]*")
_LEXEME = re.compile(
    r'//[^\r\n]*|/\*.*?\*/|"(?:[^"\\]|\\.)*"|/\*'
    r'|[a-zA-Z0-9_.$%]+|\S',
    re.DOTALL,
)
_TRAILING_COMMENT = re.compile(r"[ \t]*//[^\r\n]*")
_CLOSE = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = frozenset(_CLOSE.values())
_HEADERS = {".version", ".target", ".address_size"}
_CALLABLES = {".entry", ".func"}
_DATA_SPACES = {".global", ".const", ".shared"}
_END_SIGNATURE = _CALLABLES | _HEADERS | {";", "{"}
_END_DATA = _CALLABLES | _HEADERS | {";"}


def _top_level(text: str) -> tuple[list[re.Match], bool]:
    """Keep group openers with their source offsets and check lexical boundaries."""
    tokens = []
    stack = []
    for match in _LEXEME.finditer(text):
        word = match[0]
        # A lone opener matched because the full literal or comment could not.
        if word in ('"', "/*"):
            return tokens, False
        if word.startswith(("//", "/*")):
            continue
        if not stack:
            tokens.append(match)
        if word in _CLOSE:
            stack.append(_CLOSE[word])
        elif word in _CLOSERS:
            if not stack or word != stack.pop():
                return tokens, False
    return tokens, not stack


@dataclass
class _Module:
    name: str
    balanced: bool
    version: tuple[int, int] | None = None
    version_raw: str | None = None
    targets: list[str] = field(default_factory=list)
    defined_entries: list[str] = field(default_factory=list)
    defined_funcs: list[str] = field(default_factory=list)
    extern_syms: list[str] = field(default_factory=list)
    data: list[str] = field(default_factory=list)
    headers: list[tuple[int, int]] = field(default_factory=list)

    def sm_targets(self) -> dict[str, int]:
        return {
            target: int(match[1])
            for target in self.targets
            if (match := re.match(r"sm_([0-9]+)", target))
        }


def _scan(text: str, name: str) -> _Module:
    tokens, balanced = _top_level(text)
    module = _Module(name, balanced)

    def peek() -> str:
        return tokens[i][0] if i < len(tokens) else ""

    i = 0
    while i < len(tokens):
        directive = tokens[i]
        word = directive[0]
        i += 1
        if word in _HEADERS:
            value = peek()
            if word == ".target":
                while _IDENTIFIER.fullmatch(peek()):
                    module.targets.append(peek())
                    i += 1
                    if peek() != ",":
                        break
                    i += 1
            elif value and not value.startswith(".") and value != ";":
                i += 1
                if word == ".version":
                    module.version_raw = value
                    if re.fullmatch(r"[0-9]+\.[0-9]+", value):
                        major, minor = value.split(".")
                        module.version = (int(major), int(minor))
            if peek() == ";":
                i += 1
            module.headers.append((directive.start(), tokens[i - 1].end()))
        elif word in _CALLABLES:
            if word == ".func" and peek() == "(":  # Optional return parameters.
                i += 1
            symbol = peek()
            if not _IDENTIFIER.fullmatch(symbol):
                continue
            i += 1
            # Parameters and launch attributes can intervene before the body.
            while peek() and peek() not in _END_SIGNATURE:
                i += 1
            if peek() == "{":
                definitions = module.defined_entries if word == ".entry" else module.defined_funcs
                definitions.append(symbol)
            elif peek() == ";":
                module.extern_syms.append(symbol)
        elif word in _DATA_SPACES:
            external = i >= 2 and tokens[i - 2][0] == ".extern"
            names = module.extern_syms if external else module.data
            need_name = True
            while peek() and peek() not in _END_DATA:
                if peek() == ",":
                    need_name = True
                elif need_name and _IDENTIFIER.fullmatch(peek()):
                    names.append(peek())
                    need_name = False
                i += 1
    return module


def parse_ptx_module(text: str, name: str = "<input>") -> dict:
    """Return module metadata and symbol lists in source order."""
    module = _scan(text, name)
    return {
        "name": module.name,
        "version": module.version,
        "targets": module.targets,
        "defined_entries": module.defined_entries,
        "defined_funcs": module.defined_funcs,
        "extern_syms": module.extern_syms,
        "version_raw": module.version_raw,
    }


def _named_inputs(inputs: _Inputs) -> Iterator[tuple[str, str]]:
    if not inputs:
        raise ValueError("at least one PTX input is required")
    for index, item in enumerate(inputs):
        if isinstance(item, str):
            yield f"input_{index}", item
        else:
            name, text = item
            yield name, text


def _validate_sm(sm: int) -> None:
    if isinstance(sm, bool) or not isinstance(sm, int) or sm <= 0:
        raise ValueError("link_target_sm must be a positive integer")


def analyze_link_inputs(
    inputs: _Inputs,
    *,
    link_target_sm: int = 86,
    max_ptx_version: tuple[int, int] = (9, 0),
    known_external_symbols: Iterable[str] = (),
) -> dict:
    """Collect all errors and warnings. The returned report is JSON compatible."""
    _validate_sm(link_target_sm)
    owners = defaultdict(list)
    references = defaultdict(list)
    data = set()
    versions = []
    missing = []
    too_new = []
    violations = []
    promotions = []
    for name, text in _named_inputs(inputs):
        module = _scan(text, name)
        for symbol in set(module.defined_entries + module.defined_funcs):
            owners[symbol].append(name)
        data.update(module.data)
        for symbol in set(module.extern_syms):
            references[symbol].append(name)

        if module.version is None:
            missing.append(name)
        else:
            versions.append((name, module.version))
            if module.version > max_ptx_version:
                too_new.append({"module": name, "version": list(module.version)})

        targets = module.sm_targets()
        for target, sm in targets.items():
            if sm > link_target_sm:
                violations.append({"module": name, "target": target})
        if targets and max(targets.values()) < link_target_sm:
            promotions.append({"module": name, "target": max(targets, key=targets.get)})

    duplicates = [
        {"symbol": symbol, "modules": names}
        for symbol, names in sorted(owners.items()) if len(names) > 1
    ]
    defined = owners.keys() | data
    unresolved = sorted(references.keys() - defined - set(known_external_symbols))
    problems = {
        "duplicate_symbols": duplicates,
        "unresolved_externs": unresolved,
        "missing_version_modules": missing,
        "version_above_limit": too_new,
        "target_above_link_target": violations,
    }
    errors = sorted(code for code, details in problems.items() if details)
    distinct_versions = {version for _, version in versions}
    warnings = []
    if promotions:
        warnings.append("lower_target_promoted")
    if len(distinct_versions) > 1:
        warnings.append("version_mismatch")

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": sorted(warnings),
        "duplicate_symbols": duplicates,
        "unresolved_externs": unresolved,
        "unresolved_extern_modules": {sym: references[sym] for sym in unresolved},
        "missing_version_modules": missing,
        "version_above_limit": too_new,
        "module_versions": [{"module": n, "version": list(v)} for n, v in versions],
        "target_violations": violations,
        "target_promotions": promotions,
        "link_version": list(max(distinct_versions)) if distinct_versions else None,
        "link_target": f"sm_{link_target_sm}",
        "module_count": len(versions) + len(missing),
        "total_defined_symbols": len(defined),
    }


def _without_headers(text: str, headers: list[tuple[int, int]]) -> str:
    parts = []
    pos = 0
    for start, end in headers:
        parts.append(text[pos:start])
        # Drop a trailing line comment with its header. Keep block comments
        # intact, since they can extend onto lines containing other code.
        comment = _TRAILING_COMMENT.match(text, end)
        pos = comment.end() if comment else end
    parts.append(text[pos:])
    return "".join(parts).strip()


def emit_linked_ptx_plan(inputs: _Inputs, link_plan: dict, *, link_target_sm: int = 86) -> str:
    """Emit one header and the original bodies in input order for a valid plan."""
    refusal = "refuse to emit invalid linked PTX"
    if not link_plan["ok"] or not link_plan.get("link_version"):
        raise ValueError(refusal)
    _validate_sm(link_target_sm)
    major, minor = link_plan["link_version"]
    parts = [f".version {major}.{minor}", f".target sm_{link_target_sm}", ".address_size 64"]
    defined = set()
    for name, text in _named_inputs(inputs):
        module = _scan(text, name)
        # A stale report must not allow conflicting bodies or a target downgrade.
        if (
            not module.balanced
            or module.version is None
            or module.version > (major, minor)
            or any(sm > link_target_sm for sm in module.sm_targets().values())
        ):
            raise ValueError(refusal)
        for symbol in module.defined_entries + module.defined_funcs:
            if symbol in defined:
                raise ValueError(refusal)
            defined.add(symbol)
        body = _without_headers(text, module.headers)
        if body:
            parts.append(body)
    return "\n".join(parts) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Statically check PTX link inputs.")
    parser.add_argument("files", nargs="+", type=Path, help="input PTX paths in link order")
    parser.add_argument("--target-sm", default="86", help="numeric link SM (default 86)")
    parser.add_argument("--out", type=Path, help="write linked PTX on success")
    parser.add_argument("--json", type=Path, help="save the analysis report")
    args = parser.parse_args(argv)
    try:
        if args.out and args.json and args.out.resolve() == args.json.resolve():
            print(json.dumps({"ok": False, "errors": ["conflicting_output_paths"]}))
            return 2
        target_sm = int(args.target_sm)
        # Avoid platform newline translation on either side of the PTX emitter.
        inputs = [(str(path), path.read_bytes().decode("utf-8-sig")) for path in args.files]
        report = analyze_link_inputs(inputs, link_target_sm=target_sm)
        if report["ok"] and args.out:
            linked = emit_linked_ptx_plan(inputs, report, link_target_sm=target_sm)
            args.out.write_bytes(linked.encode("utf-8"))
    except (OSError, ValueError) as exc:
        code = "io_error" if isinstance(exc, OSError) else "invalid_input"
        report = {"ok": False, "errors": [code], "message": str(exc)}

    rendered = json.dumps(report, indent=2)
    if args.json:
        try:
            args.json.write_text(rendered + "\n", encoding="utf-8")
        except OSError as exc:
            print(json.dumps({"ok": False, "errors": ["io_error"], "message": str(exc)}))
            return 2
    print(rendered)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
