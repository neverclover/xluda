"""Read-only integrity and redistribution audit for a release staging directory.

Run from the repository root, for example

    python -B -X utf8 tools/redist_release_audit.py stage --require bin/core.dll --redist-dll rt.dll

Repeat --require and --redist-dll for each required path and DLL. For example,
--redist-dll rt.dll --redist-dll helper.dll requires both DLLs and at least
one nonempty license file. Use --manifest for a separate manifest. The report
goes to stdout by default. Use --json audit.json to write it atomically outside
the stage. The output must be distinct from the input manifest. Exit codes
are 0 for success, 1 for audit findings and 2 for invalid arguments or paths.

Run the CPU-only test suite from the repository root with

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_redist_release_audit.py" -v

Append -k test_boundary to run the boundary and stress tests alone.

The packager writes a files object mapping POSIX paths to records with sha256
and bytes. This audit checks SHA-256 independently of the size metadata. It
also accepts paths mapped directly to digests, or a files list of records with
path and sha256. Backslashes become forward slashes and leading ./ segments
are removed before matching. Only names discovered on disk are used to open
payloads. Forbidden names are matched case-insensitively. Every file below a
directory named __pycache__ is forbidden at any depth, regardless of extension.
Credential filenames are reported without reading their contents. The count
of present files includes the manifest and checksum sidecars when in the stage.
Required files and .pth exceptions use exact relative paths. A requested DLL
must occur by case-insensitive basename anywhere in the stage. Omitting the
DLL list produces a warning and skips the license requirement.

Audit a stationary tree. No payload is imported or executed. A digest match
assumes a trusted manifest, and the license check establishes only the presence
of nonempty files under a configured directory, without interpreting the terms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
import tempfile


MANIFEST_NAME = "release_manifest.json"


class _ReparsePoint(ValueError):
    """A link or other Windows reparse point in a path being audited."""


def _plain_stat(path: Path) -> os.stat_result:
    if path.is_symlink() or path.is_junction():
        raise _ReparsePoint("Links are not allowed")
    info = path.lstat()
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise _ReparsePoint("Reparse points are not allowed")
    return info


def _check_parents(path: Path) -> None:
    # Check from the root down so a supplied path cannot bypass walk pruning.
    for parent in reversed(path.absolute().parents):
        _plain_stat(parent)


def sha256_file(path: os.PathLike | str, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    """Stream a regular file in bounded chunks, rejecting links and junctions."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    path = Path(path)
    if not stat.S_ISREG(_plain_stat(path).st_mode):
        raise ValueError("Expected a regular file")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _relative(name: str) -> str:
    if not isinstance(name, str):
        raise ValueError("Expected a relative path")
    name = name.replace("\\", "/")
    # Avoid copying the remaining string once per leading dot segment.
    start = 0
    while name.startswith("./", start):
        start += 2
    name = name[start:]
    if ":" in name or "\0" in name or any(p in ("", ".", "..") for p in name.split("/")):
        raise ValueError("Unsafe relative path")
    return name


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return obj


def _extract_manifest_entries(manifest: dict) -> dict[str, str]:
    """Normalize files mappings or lists to unique relative names and SHA-256 hex."""
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if isinstance(files, dict):
        records = files.items()
    elif isinstance(files, list) and all(isinstance(item, dict) for item in files):
        records = ((item.get("path"), item) for item in files)
    else:
        raise ValueError("Expected manifest files")

    entries = {}
    for name, record in records:
        rel = _relative(name)
        digest = record.get("sha256") if isinstance(record, dict) else record
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            raise ValueError("Invalid SHA-256")
        if rel in entries:
            raise ValueError("Duplicate manifest path")
        entries[rel] = digest.lower()
    return entries


def _sensitive(name: str) -> bool:
    name = name.lower()
    return name in (".env", "keys.json", "auth.json") or name.startswith(".env.")


def _forbidden(rel: str, allowed_pth: set[str]) -> bool:
    *directories, name = rel.lower().split("/")
    return (
        _sensitive(name)
        or "__pycache__" in directories
        or name.endswith(".pyc")
        or (name.startswith("test_") and name.endswith(".exe"))
        or (name.endswith(".pth") and rel not in allowed_pth)
    )


def _inventory(stage: Path, reparse: list[str], errors: list[str]) -> dict[str, tuple[Path, int]]:
    """Keep the actual path and size of each accessible regular file."""
    present = {}

    def walk_error(exc: OSError) -> None:
        directory = Path(exc.filename) if exc.filename else stage
        rel = directory.relative_to(stage).as_posix() if directory.is_relative_to(stage) else "."
        errors.append(f"DIRECTORY_READ_ERROR:{rel}")

    for root, folders, files in os.walk(stage, topdown=True, onerror=walk_error, followlinks=False):
        base = Path(root)
        safe_folders = []
        for name in sorted(folders + files):
            path = base / name
            rel = path.relative_to(stage).as_posix()
            try:
                info = _plain_stat(path)
            except _ReparsePoint:
                reparse.append(rel)
                continue
            except OSError:
                errors.append(f"STAT_ERROR:{rel}")
                continue
            if stat.S_ISDIR(info.st_mode):
                safe_folders.append(name)
            elif stat.S_ISREG(info.st_mode):
                present[rel] = (path, info.st_size)
            else:
                errors.append(f"NON_REGULAR_FILE:{rel}")
        folders[:] = safe_folders
    return present


def _load_manifest(path: Path, errors: list[str]) -> dict[str, str] | None:
    try:
        _check_parents(path)
        if _sensitive(path.name) or not stat.S_ISREG(_plain_stat(path).st_mode):
            raise ValueError("Expected a regular manifest")
        data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)
        return _extract_manifest_entries(data)
    except FileNotFoundError:
        errors.append("MISSING_MANIFEST")
    except _ReparsePoint:
        errors.append("UNSAFE_MANIFEST")
    except OSError:
        errors.append("MANIFEST_READ_ERROR")
    except (ValueError, RecursionError):
        errors.append("INVALID_MANIFEST")
    return None


def _same_entry(left: Path, right: Path) -> bool:
    """Match parent aliases without exempting another hard link to the manifest."""
    if left == right:
        return True
    if os.path.normcase(left.name) != os.path.normcase(right.name):
        return False
    return left.parent.samefile(right.parent)


def audit_staging_directory(
    stage_dir: str | os.PathLike,
    *,
    manifest_path: str | os.PathLike | None = None,
    required_files: list[str] | tuple[str, ...] = (),
    redist_dll_names: list[str] | tuple[str, ...] = (),
    license_dir_names: tuple[str, ...] = ("licenses", "licenses/redist", "LICENSES"),
    allowed_pth_files: tuple[str, ...] = (),
) -> dict:
    """Inspect the stage without writing to it. Allowlists use full relative paths."""
    stage = Path(stage_dir).absolute()
    try:
        _check_parents(stage)
        info = _plain_stat(stage)
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise ValueError("Expected an existing staging directory") from exc
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError("Expected an existing staging directory")
    manifest = (
        Path(manifest_path).absolute() if manifest_path is not None else stage / MANIFEST_NAME
    )
    required = {_relative(name) for name in required_files}
    allowed_pth = {_relative(name) for name in allowed_pth_files}
    redist = {_relative(name).lower() for name in redist_dll_names}
    if any("/" in name for name in redist):
        raise ValueError("Expected DLL basenames")
    license_prefixes = tuple(_relative(name).lower() + "/" for name in license_dir_names)

    errors = []
    warnings = []
    reparse = []
    present = _inventory(stage, reparse, errors)
    forbidden = sorted(rel for rel in present if _forbidden(rel, allowed_pth))
    missing_required = sorted(required - present.keys())
    checked = 0
    missing = []
    mismatches = []
    unlisted = []
    entries = _load_manifest(manifest, errors)
    if entries is not None:
        missing = sorted(entries.keys() - present.keys())
        unlisted = sorted(
            rel for rel in present.keys() - entries.keys()
            if rel != MANIFEST_NAME
            and not rel.lower().endswith(".sha256")
            and not _same_entry(present[rel][0], manifest)
        )
        for rel in sorted(entries.keys() & present.keys()):
            path, _ = present[rel]
            if _sensitive(path.name):
                continue
            try:
                actual = sha256_file(path)
            except (OSError, ValueError):
                errors.append(f"HASH_READ_ERROR:{rel}")
                continue
            checked += 1
            if actual != entries[rel]:
                mismatches.append(rel)

    basenames = {path.name.lower() for path, _ in present.values()}
    redist_present = sorted(redist & basenames)
    redist_missing = sorted(redist - basenames)
    licenses = sorted(
        rel for rel, (_, size) in present.items()
        if size > 0 and rel.lower().startswith(license_prefixes)
    )
    if not redist:
        warnings.append("no_redist_dll_list_supplied")
    elif not licenses:
        errors.append("missing_redist_license_text")

    reparse.sort()
    for code, names in (
        ("REPARSE_POINT", reparse),
        ("FORBIDDEN_FILE", forbidden),
        ("MISSING_FROM_DISK", missing),
        ("HASH_MISMATCH", mismatches),
        ("UNLISTED_FILE", unlisted),
        ("MISSING_REQUIRED_FILE", missing_required),
        ("MISSING_REDIST_DLL", redist_missing),
    ):
        errors.extend(f"{code}:{name}" for name in names)

    return {
        "ok": not errors,
        "errors": errors,
        "warnings": warnings,
        "checked_files": checked,
        "present_files_count": len(present),
        "forbidden_files": forbidden,
        "reparse_point_paths": reparse,
        "hash_mismatches": mismatches,
        "missing_from_disk": missing,
        "unlisted_files": unlisted,
        "missing_required_files": missing_required,
        "redist_dlls_present": redist_present,
        "redist_dlls_missing": redist_missing,
        "license_files_found": licenses,
    }


def _write_report(output: Path, stage: Path, report: str) -> None:
    """Validate both the destination and the directory used for the atomic write."""
    output = Path(os.path.abspath(output))
    stage = stage.resolve(strict=True)
    parent = output.parent.resolve(strict=True)
    # Windows extended paths can denote the same directory even after resolve()
    # returns different spellings. Check identity before creating the temp file.
    if (
        output.is_relative_to(stage)
        or output.resolve().is_relative_to(stage)
        or any(p.samefile(stage) for p in (parent, *parent.parents))
    ):
        raise ValueError("Report must be outside the staging directory")
    stream = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=parent, suffix=".tmp", delete=False
    )
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(report)
        os.replace(temp, parent / output.name)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Audit a staged release without executing it.")
    parser.add_argument("stage_dir", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--require", action="append", default=[], metavar="REL")
    parser.add_argument("--redist-dll", action="append", default=[], metavar="NAME")
    parser.add_argument("--json", type=Path, metavar="OUT")
    try:
        args = parser.parse_args(argv)
        if args.json is not None and args.manifest is not None:
            if _same_entry(args.json, args.manifest) or (
                args.json.exists() and args.manifest.exists() and args.json.samefile(args.manifest)
            ):
                parser.error("--json must not overwrite the input manifest")
        result = audit_staging_directory(
            args.stage_dir,
            manifest_path=args.manifest,
            required_files=args.require,
            redist_dll_names=args.redist_dll,
        )
        report = json.dumps(result, indent=2, sort_keys=True) + "\n"
        if args.json is None:
            sys.stdout.write(report)
        else:
            _write_report(args.json, args.stage_dir, report)
        return 0 if result["ok"] else 1
    except SystemExit as exc:
        return exc.code
    except (OSError, ValueError):
        print(
            "Invalid audit arguments or inaccessible path. Write reports outside the stage.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
