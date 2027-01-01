"""Check append-only MSVC .def exports within a major version (ROADMAP P5.1).

From the repository root, save a baseline before editing .def files and
compare it with either the current directory of sources or another manifest.

    python -B -X utf8 tools/def_export_stability.py --emit-defs src/nvrtc --out baseline.json
    python -B -X utf8 tools/def_export_stability.py --baseline baseline.json --candidate src/nvrtc
    python -B -X utf8 tools/def_export_stability.py --baseline baseline.json --candidate next.json --allow-private-removal

Run the complete offline CPU suite from the same directory. Append
-k ExportBoundaryTests to run just the boundary, real-source and load tests.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_def_export_stability.py" -v

The CLI reads UTF-8 text and scans directories nonrecursively. It uses each
filename including .def as the module key so snapshots can live in different
directories. Duplicate filenames are rejected. The Python API preserves the
caller-supplied path keys. Omit --out to emit the manifest on stdout.
Exit codes are 0 for success, 2 for a breaking change and 3 for input errors.

Only declarations in the EXPORTS section are compared. Each line can contain
one export declaration, including the line with the EXPORTS keyword. A list
of names separated by spaces or commas is invalid. Quote a literal name
containing spaces or commas with double quotes, without escapes. A semicolon
starts a comment. Keywords and flags are case insensitive. Names retain case.
Both LF and CRLF are accepted.

IMPORTS, STUBS, STUB, SECTIONS, SEGMENTS, CODE, DATA, HEAPSIZE, STACKSIZE
and VERSION end the section. An explicit alias, ordinal or flag disambiguates
a name like 'data @1 DATA' from a section header.
In 'entry = internal @12' the external name is the left side, 'entry'.
Spaces and tabs are optional around '=' and between '@' and its digits,
so 'entry=internal @ 12' is equivalent. An ordinal cannot replace a name
on either side of '='. Quote ordinal-shaped names to use them literally.
Internal targets and implicit linker-assigned ordinals are outside this check.
Both export names and positive explicit ordinals must be unique per module.

New modules also contribute all their symbols to added. Removing a module
always fails, even if all its exports qualify for --allow-private-removal.
That option applies only to deletions of baseline PRIVATE symbols. Every
change to NONAME, DATA or PRIVATE fails, as does adding, dropping or changing
an ordinal on a retained name. Reuse of an explicit ordinal by another name
is reported independently in renamed_at_ordinal as f"{mod}:ordinal={ord}:{A}->{B}".
"""

import argparse
import json
from pathlib import Path
import re
import sys


_FLAGS = ("noname", "data", "private")
_ENTRY_FIELDS = {"ordinal", *_FLAGS}
_END_SECTIONS = {
    "IMPORTS", "STUBS", "STUB", "SECTIONS", "SEGMENTS",
    "CODE", "DATA", "HEAPSIZE", "STACKSIZE", "VERSION",
}
_NAME = r'(?:"[^"]+"|[^\s"=]+)'
_ENTRY = re.compile(
    rf'(?P<name>{_NAME})(?:\s*=\s*(?P<target>{_NAME}))?(?:\s+(?P<options>.*))?'
)


def _record_ordinal(ordinal: int | None, seen: set[int]) -> None:
    if ordinal is None:
        return
    if type(ordinal) is not int or ordinal < 1:
        raise ValueError("ordinal must be a positive integer")
    if ordinal in seen:
        raise ValueError("duplicate explicit ordinal")
    seen.add(ordinal)


def _parse_entry(line: str) -> tuple[str, dict]:
    match = _ENTRY.fullmatch(line)
    if not match:
        raise ValueError("invalid export declaration")
    for symbol in (match["name"], match["target"]):
        if symbol is None:
            continue
        if symbol.startswith('"'):
            if not symbol[1:-1].strip():
                raise ValueError("empty symbol name")
        elif "," in symbol or re.fullmatch(r"@(?:[+-]?[0-9]+)?", symbol):
            raise ValueError("invalid unquoted symbol name")

    # Consume a separated ordinal only in the options, leaving decorated names intact.
    entry = {"ordinal": None, **dict.fromkeys(_FLAGS, False)}
    options = iter((match["options"] or "").lower().split())
    for option in options:
        if option == "@":
            option += next(options, "")
        if option in _FLAGS:
            entry[option] = True
        elif re.fullmatch(r"@[0-9]+", option) and entry["ordinal"] is None:
            entry["ordinal"] = int(option[1:])
        else:
            raise ValueError("invalid export option or ordinal")
    return match["name"].strip('"'), entry


def parse_def_text(text: str, *, module_name: str | None = None) -> dict:
    """Parse .def source, preserving case and sorting by external symbol name."""
    if not isinstance(text, str):
        raise TypeError("expected .def text")
    exports = {}
    ordinals = set()
    in_exports = False
    for number, raw in enumerate(text.removeprefix("\ufeff").splitlines(), 1):
        line = raw.partition(";")[0].strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        keyword = parts[0].upper()
        if keyword == "LIBRARY":
            if not module_name and len(parts) == 2:
                library = re.match(_NAME, parts[1])
                if library:
                    module_name = library[0].strip('"')
            continue
        if keyword == "DESCRIPTION":
            continue
        if keyword == "EXPORTS":
            in_exports = True
            if len(parts) == 1:
                continue
            line = parts[1]
        elif not in_exports:
            continue
        elif keyword in _END_SECTIONS:
            # A bare directive ends EXPORTS. An explicit export can share its name.
            if len(parts) == 1:
                break
            suffix = parts[1]
            if not suffix.startswith(("=", "@")) and suffix.split()[0].lower() not in _FLAGS:
                break

        try:
            name, entry = _parse_entry(line)
            if name in exports:
                raise ValueError("duplicate export name")
            _record_ordinal(entry["ordinal"], ordinals)
        except ValueError as error:
            raise ValueError(f"line {number}: {error}") from error
        exports[name] = entry

    return {"module": module_name, "exports": dict(sorted(exports.items()))}


def build_manifest(files: dict) -> dict:
    """Build schema version 1, using each path key in place of LIBRARY."""
    if not isinstance(files, dict) or any(
        not isinstance(key, str) or not key.strip() for key in files
    ):
        raise ValueError("expected a mapping of nonempty paths to .def text")
    modules = {key: parse_def_text(files[key], module_name=key) for key in sorted(files)}
    return {"schema_version": 1, "modules": modules}


def manifest_to_json(m: dict) -> str:
    """Serialize deterministically, including a single trailing newline."""
    return json.dumps(m, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def _unique_object(pairs: list) -> dict:
    # Reject duplicates before json.loads can silently discard an earlier export.
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON member")
        result[key] = value
    return result


def manifest_from_json(s: str) -> dict:
    """Validate the complete v1 shape, module identities, flags and ordinals."""
    if not isinstance(s, str):
        raise ValueError("expected JSON text")
    try:
        manifest = json.loads(s, object_pairs_hook=_unique_object)
    except RecursionError as error:
        raise ValueError("manifest nesting too deep") from error
    if not isinstance(manifest, dict) or manifest.keys() != {"schema_version", "modules"}:
        raise ValueError("invalid manifest fields")
    version = manifest["schema_version"]
    if type(version) is not int or version != 1 or not isinstance(manifest["modules"], dict):
        raise ValueError("expected schema version 1 and a modules object")
    for key, module in manifest["modules"].items():
        if (
            not key.strip()
            or not isinstance(module, dict)
            or module.keys() != {"module", "exports"}
            or module["module"] != key
            or not isinstance(module["exports"], dict)
        ):
            raise ValueError("invalid module or mismatched module key")
        ordinals = set()
        for name, entry in module["exports"].items():
            if not name.strip() or not isinstance(entry, dict) or entry.keys() != _ENTRY_FIELDS:
                raise ValueError("invalid export fields")
            if any(type(entry[flag]) is not bool for flag in _FLAGS):
                raise ValueError("export flags must be booleans")
            _record_ordinal(entry["ordinal"], ordinals)
    return manifest


def _validated_modules(manifest: dict) -> dict:
    try:
        return manifest_from_json(manifest_to_json(manifest))["modules"]
    except (TypeError, RecursionError) as error:
        raise ValueError("invalid manifest") from error


def _ordinal_names(exports: dict) -> dict:
    return {
        entry["ordinal"]: name
        for name, entry in exports.items()
        if entry["ordinal"] is not None
    }


def compare_manifests(
    baseline: dict, candidate: dict, *, allow_private_removal: bool = False
) -> dict:
    """Validate both snapshots and return sorted change lists and the gate result."""
    before = _validated_modules(baseline)
    after = _validated_modules(candidate)
    changes = {
        "added": [],
        "module_added": list(after.keys() - before.keys()),
        "removed": [],
        "removed_private_allowed": [],
        "module_removed": list(before.keys() - after.keys()),
        "ordinal_changed": [],
        "flags_changed": [],
        "renamed_at_ordinal": [],
    }
    for mod in before.keys() | after.keys():
        old = before[mod]["exports"] if mod in before else {}
        new = after[mod]["exports"] if mod in after else {}
        changes["added"].extend(f"{mod}:{sym}" for sym in new.keys() - old.keys())
        for sym in old.keys() - new.keys():
            allowed = allow_private_removal and old[sym]["private"]
            changes["removed_private_allowed" if allowed else "removed"].append(f"{mod}:{sym}")
        for sym in old.keys() & new.keys():
            if old[sym]["ordinal"] != new[sym]["ordinal"]:
                changes["ordinal_changed"].append(f"{mod}:{sym}")
            if any(old[sym][flag] != new[sym][flag] for flag in _FLAGS):
                changes["flags_changed"].append(f"{mod}:{sym}")

        old_names = _ordinal_names(old)
        new_names = _ordinal_names(new)
        for ordinal in old_names.keys() & new_names.keys():
            if old_names[ordinal] != new_names[ordinal]:
                changes["renamed_at_ordinal"].append(
                    f"{mod}:ordinal={ordinal}:{old_names[ordinal]}->{new_names[ordinal]}"
                )

    failures = (
        "removed", "module_removed", "ordinal_changed", "flags_changed", "renamed_at_ordinal",
    )
    return {
        "ok": not any(changes[key] for key in failures),
        **{key: sorted(values) for key, values in changes.items()},
    }


def _read_defs(paths: list[Path]) -> dict:
    files = {}
    for path in paths:
        if path.is_dir():
            sources = sorted(item for item in path.glob("*.def") if item.is_file())
        else:
            sources = [path]
        for source in sources:
            if source.suffix.lower() != ".def":
                raise ValueError("expected a .def file or directory")
            if source.name in files:
                raise ValueError("duplicate .def filename")
            files[source.name] = source.read_text(encoding="utf-8-sig")
    return build_manifest(files)


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        # Keep usage errors on the same return-code path as input errors.
        raise ValueError("invalid arguments (see --help)")


def main(argv=None) -> int:
    """Emit a manifest or compare a baseline with a manifest or directory."""
    parser = _ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--emit-defs", nargs="+", type=Path, metavar="PATH", help=".def files or directories"
    )
    mode.add_argument("--baseline", type=Path, help="baseline manifest JSON")
    parser.add_argument("--out", type=Path, help="write the emitted manifest here")
    parser.add_argument("--candidate", type=Path, help="manifest JSON or directory of .def files")
    parser.add_argument("--allow-private-removal", action="store_true")
    try:
        args = parser.parse_args(argv)
        if args.emit_defs:
            if args.candidate or args.allow_private_removal:
                parser.error("comparison options require --baseline")
            data = manifest_to_json(_read_defs(args.emit_defs))
            if args.out:
                args.out.write_text(data, encoding="utf-8", newline="\n")
            else:
                sys.stdout.write(data)
            return 0

        if not args.candidate or args.out:
            parser.error("comparison requires --candidate and does not accept --out")
        baseline = manifest_from_json(args.baseline.read_text(encoding="utf-8-sig"))
        if args.candidate.is_dir():
            candidate = _read_defs([args.candidate])
        else:
            candidate = manifest_from_json(args.candidate.read_text(encoding="utf-8-sig"))
        result = compare_manifests(
            baseline, candidate, allow_private_removal=args.allow_private_removal
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["ok"] else 2
    except (OSError, UnicodeError):
        print("cannot read or write UTF-8 file", file=sys.stderr)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
    return 3


if __name__ == "__main__":
    sys.exit(main())
