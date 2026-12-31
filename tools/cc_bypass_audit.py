"""Inventory compute capability overrides before retiring the process profiles.

Run from the repository root, for example

    python -B tools/cc_bypass_audit.py include src python --root .
    python -B tools/cc_bypass_audit.py . --json reports/debt.json --fail-if-process-overrides

Run the full CPU-only suite from the same directory. Append -k test_boundary_
to run just the five input and output boundary tests.

    python -B -m unittest discover -s tests/runtime_reliability -p test_cc_bypass_audit.py -v

The scanner reads source text without importing or running it. A process check
needs CC evidence within five physical lines on either side, including the check
itself. CRLF, LF and CR each count as one line break. Form feeds stay within
the line. Bare integer returns count only near such a check. This is a line-based
heuristic, so inline comments and strings remain part of their containing line.
Lines starting with // or # and single-line /* ... */ comments are retained as
comment findings. They cannot supply evidence for a code override.

Each (file, line, category) counts once. summary and by_file count only code
findings. comment_hits_count counts the remaining findings. In summarize_debt
the two inventories of profile names and sites also include comment text, so
documentation can be updated during migration. Text excerpts stop at 200
characters, after matching the full stripped line.

audit_paths keeps input path spelling unless root_dir is supplied. The CLI
defaults to the first input directory. Pass extra_excludes (or exclude_paths)
as path fragments to omit files such as this script. Tests are off by default.
An empty directory yields zero counts. A missing explicit input raises
FileNotFoundError even in a mixed list. The CLI then exits with status 2
without publishing a partial report. By default it prints JSON to stdout.
With --json it creates missing parent directories and atomically replaces
the output file. The optional CI check returns 3 for process overrides in code.
"""

import argparse
import json
import os
import re
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path


_SUFFIXES = {".cpp", ".h", ".hpp", ".py", ".ps1", ".bat", ".cmake", ".txt"}
_SKIP_DIRS = {".git", "build", "__pycache__", ".venv"}
_ENV_PATTERNS = {
    "cc_profile_env": re.compile(r"\bCUDA_A770_(?:DISABLE_PROCESS_)?CC_PROFILE\b"),
    "compute_cap_override_env": re.compile(r"\bCUDA_A770_(?:COMPUTE_CAP|PTX_TARGET_SM)\b"),
}
_PROCESS = "process_name_cc_override"
_LITERAL = "hardcoded_cc_literal"
_CATEGORIES = sorted([*_ENV_PATTERNS, _PROCESS, _LITERAL])
_PROCESS_NAME = re.compile(r"(?<![a-z0-9])(?:blender|llama|ggml)", re.I)
_CHECK = re.compile(
    r"\b(?:if|elif|elseif|startswith|starts_with|r?find|strn?cmp|match|like|eq|in)\b"
    r"|==|!=|\bis_(?:blender|llama|ggml)",
    re.I,
)
_CC_ASSIGNMENT = re.compile(r"\b(?:_default_compute_cap|compute_capability)\s*=(?!=)", re.I)
_WINDOW = 5


def _profile_pattern(sm: str) -> re.Pattern:
    """Keep decimal, pair and SM spellings in sync for scanning and reporting."""
    major, minor = sm[:-1], sm[-1]
    pair = rf"{major}\s*,\s*{minor}"
    # Require pair boundaries so adjacent entries in a longer list don't count.
    return re.compile(
        rf"""
          (?<![\w.]){major}\.{minor}f?(?!\w|\.\d)
        | \(\s*{pair}\s*\) | \[\s*{pair}\s*\] | \{{\s*{pair}\s*\}}
        | (?:^|\breturn\s+|=\s*){pair}(?!\w|\.\d|\s*,)
        | \bsm_{sm}\b
        | \b(?:cc|sm|compute_capability|_default_compute_cap)\s*=\s*['"]?{sm}(?![\w.])
        """,
        re.I | re.VERBOSE,
    )


_PROFILES = {sm: _profile_pattern(sm) for sm in ("61", "87")}
_RETURN_SM = re.compile(r"\breturn\s+(" + "|".join(_PROFILES) + r")\b(?!\.)")


def _source_files(
    paths: Iterable[Path | str], include_tests: bool, excludes: Iterable[str]
) -> Iterator[Path]:
    skipped = _SKIP_DIRS if include_tests else _SKIP_DIRS | {"tests"}
    fragments = tuple(str(s).replace("\\", "/").casefold() for s in excludes if s)
    seen = set()
    for source in paths:
        source = Path(source)
        if not source.exists():
            raise FileNotFoundError(source)
        candidates = source.rglob("*") if source.is_dir() else (source,)
        for path in candidates:
            if path.suffix.lower() not in _SUFFIXES:
                continue
            absolute = path.absolute()
            if any(part.casefold() in skipped for part in absolute.parent.parts):
                continue
            name = absolute.as_posix().casefold()
            if any(fragment in name for fragment in fragments):
                continue
            if not path.is_file():
                continue
            identity = path.resolve()
            if identity in seen:
                continue
            seen.add(identity)
            yield path


def _scan_file(path: Path, name: str) -> Iterator[dict]:
    # Text iteration handles CRLF without counting form feeds as line breaks.
    with path.open(encoding="utf-8", errors="replace") as source:
        lines = [line.strip() for line in source]
    comments = [
        line.startswith(("//", "#")) or (line.startswith("/*") and line.endswith("*/"))
        for line in lines
    ]
    categories = defaultdict(set)
    checks = []
    for i, line in enumerate(lines):
        for category, pattern in _ENV_PATTERNS.items():
            if pattern.search(line):
                categories[i].add(category)
        if any(pattern.search(line) for pattern in _PROFILES.values()):
            categories[i].add(_LITERAL)
        if _PROCESS_NAME.search(line) and _CHECK.search(line):
            checks.append(i)

    # Use physical line numbers, even for blank lines and skipped comments.
    for i in checks:
        for j in range(max(0, i - _WINDOW), min(len(lines), i + _WINDOW + 1)):
            if comments[i] != comments[j]:
                continue
            if _RETURN_SM.search(lines[j]):
                categories[j].add(_LITERAL)
            if _LITERAL in categories.get(j, ()) or _CC_ASSIGNMENT.search(lines[j]):
                categories[i].add(_PROCESS)

    for i, matches in categories.items():
        for category in matches:
            yield {
                "file": name,
                "line": i + 1,
                "category": category,
                "in_comment": comments[i],
                "text": lines[i][:200],
            }


def audit_paths(
    paths: Iterable[Path | str],
    *,
    include_tests: bool = False,
    extra_excludes: Iterable[str] = (),
    root_dir: Path | str | None = None,
    exclude_paths: Iterable[str] = (),
) -> dict:
    """Scan distinct source files. Missing explicit inputs raise FileNotFoundError."""
    summary = dict.fromkeys(_CATEGORIES, 0)
    by_file = Counter()
    findings = []
    files_scanned = 0
    comment_hits = 0
    for path in _source_files(paths, include_tests, (*extra_excludes, *exclude_paths)):
        relative = Path(os.path.relpath(path, root_dir)) if root_dir is not None else path
        name = relative.as_posix()
        for hit in _scan_file(path, name):
            findings.append(hit)
            if hit["in_comment"]:
                comment_hits += 1
            else:
                summary[hit["category"]] += 1
                by_file[name] += 1
        files_scanned += 1
    findings.sort(key=lambda hit: (hit["file"], hit["line"], hit["category"]))
    return {
        "schema_version": 1,
        "files_scanned": files_scanned,
        "summary": summary,
        "comment_hits_count": comment_hits,
        "findings": findings,
        "by_file": dict(sorted(by_file.items())),
    }


def summarize_debt(audit_result: dict) -> dict:
    """Rank code debt, then collect distinct profile references from the excerpts."""
    counts = audit_result["summary"]
    ranked = sorted(audit_result["by_file"].items(), key=lambda item: (-item[1], item[0]))
    sites = set()
    profiles = set()
    for hit in audit_result["findings"]:
        text = hit["text"]
        if re.search(r"\bCUDA_A770_CC_PROFILE\b", text):
            sites.add(hit["file"])
        profiles.update(sm for sm, pattern in _PROFILES.items() if pattern.search(text))
        if hit["category"] == _LITERAL:
            profiles.update(_RETURN_SM.findall(text))
    return {
        "total_code_findings": sum(counts.values()),
        "by_category": dict(counts),
        "top_files": [{"file": name, "code_findings": n} for name, n in ranked[:10]],
        "cc_profile_sites": sorted(sites),
        "hardcoded_sm_profiles": sorted(f"{sm[:-1]}.{sm[-1]}" for sm in profiles),
    }


def write_report(report: dict, out_json: Path) -> None:
    """Publish a complete UTF-8 report with an atomic same-directory replacement."""
    data = json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(
        dir=out_json.parent, suffix=".tmp", mode="w", encoding="utf-8", newline="\n", delete=False
    )
    try:
        with tmp:
            tmp.write(data)
        os.replace(tmp.name, out_json)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit compute capability overrides in source text.")
    parser.add_argument("paths", nargs="+", type=Path, help="source files or directories")
    parser.add_argument("--root", type=Path, help="report paths relative to this directory")
    parser.add_argument("--include-tests", action="store_true", help="also scan tests directories")
    parser.add_argument("--json", type=Path, help="write the report here instead of stdout")
    parser.add_argument(
        "--fail-if-process-overrides", action="store_true",
        help="exit 3 if code selects a CC profile by process name",
    )
    args = parser.parse_args()
    root = args.root or next((p for p in args.paths if p.is_dir()), None)
    try:
        report = audit_paths(args.paths, include_tests=args.include_tests, root_dir=root)
        if args.json:
            write_report(report, args.json)
        else:
            print(json.dumps(report, indent=2, sort_keys=True))
    except OSError as exc:
        parser.error(str(exc))
    return 3 if args.fail_if_process_overrides and report["summary"][_PROCESS] else 0


if __name__ == "__main__":
    raise SystemExit(main())
