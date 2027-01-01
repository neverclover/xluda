#!/usr/bin/env python3
r"""Stage prebuilt XLUDA binaries and verify a directory or ZIP using SHA-256.

Run in PowerShell from the repository root, with outputs outside the repository.

    python scripts/package_release.py build --repo-root . --source-bin build/bin `
        --out-dir ../release --commit abc123 --compiler-info "MSVC 2022" `
        --extra-file runtime.dat --zip ../release.zip
    python scripts/package_release.py verify --bundle-dir ../release
    python scripts/package_release.py verify --zip ../release.zip
    python scripts/package_release.py verify-zip --zip ../release.zip --work-dir ../unpacked

Repeat --extra-file for additional runtime files. Test DLLs and executables
are always excluded from bin/. Pass --include-doctor for official release
bundles to stage tools/xluda_doctor.py, its wrapper and a version-matched
doctor_exports.json, and --include-redist to bundle the measured 25-DLL oneAPI
redist set plus component license texts (both off by default for library/API
compatibility). Pass --include-doctor for official release
bundles to stage tools/xluda_doctor.py, its wrapper and a version-matched
doctor_exports.json, and --include-redist to bundle the measured 25-DLL oneAPI
redist set plus component license texts (both off by default for library/API
compatibility). Use --force only for a disposable staging
directory. It replaces its contents after the new tree has been assembled.
The manifest covers all payload files, including the Python DG2 kernels.
Test kernel caches are excluded. The ZIP preserves UTF-8 names and zero-byte
files and omits empty directories. Repacking the same stage produces the
same ZIP. The verifier requires integer format_version and byte counts.
Keep the .zip.sha256 sidecar alongside the archive. It detects corruption,
but authenticating a download requires a trusted copy of the digest.
The verify command uses temporary storage for ZIPs. verify-zip keeps the
extracted files in a new or empty directory. All destination paths are
checked for conflicts before extraction. Results are JSON on stdout, with
exit status 0 for success and 2 for verification failure.

Run the CPU-only fixture tests from the repository root on Windows (Python 3.13).

    $env:TEMP = $env:TMP = 'G:\xluda-esimd\tmp'
    $env:PYTHONDONTWRITEBYTECODE = '1'
    python -B -m unittest tests.runtime_reliability.test_package_release -v
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Iterator
import zipfile


MANIFEST_NAME = "release_manifest.json"
FORMAT_VERSION = 1
REQUIRED_DLLS = (
    "cuda_a770_core.dll",
    "nvcuda.dll",
    "cudart64_12.dll",
    "cuda_a770_ptx.dll",
)
HELPERS = (
    "deploy-terminal.ps1",
    "uninstall-terminal.ps1",
    "prewarm_blender_cycles_cache.py",
    "build_esimd_kernels.py",
    "release_manifest_guard.ps1",
    "build_doctor_exports.py",
)
CHUNK_SIZE = 1024 * 1024


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def _file_info(path: Path) -> dict:
    return {"sha256": sha256_file(path), "bytes": path.stat().st_size}


def _reject_link(path: Path) -> None:
    if path.is_symlink() or (os.name == "nt" and path.is_junction()):
        raise ValueError(f"Links are not supported in a release: {path}")


def _walk_files(root: Path, ignore: tuple[str, ...] = ()) -> Iterator[Path]:
    """Prune excluded directories before descent and propagate read errors."""
    _reject_link(root)
    for path in root.iterdir():
        if any(fnmatchcase(path.name.lower(), pattern) for pattern in ignore):
            continue
        if path.is_dir():
            yield from _walk_files(path, ignore)
        else:
            _reject_link(path)
            yield path


def _bundle_files(root: Path) -> dict[str, Path]:
    return {path.relative_to(root).as_posix(): path for path in _walk_files(root)}


def _runtime_files(source_bin: Path, extras: list[str]) -> list[Path]:
    missing = [name for name in REQUIRED_DLLS if not (source_bin / name).is_file()]
    if missing:
        raise ValueError(f"Missing required DLLs in {source_bin}: {', '.join(missing)}")
    extra_paths = set()
    for name in extras:
        if not name or name in (".", "..") or any(c in name for c in "/\\:"):
            raise ValueError(f"Expected a runtime file name: {name!r}")
        extra_paths.add(source_bin / name)

    files = []
    for path in source_bin.iterdir():
        name = path.name.lower()
        if name.startswith("test_") and name.endswith((".exe", ".dll")):
            continue
        if name.endswith((".dll", ".exe")) or path in extra_paths:
            _reject_link(path)
            if path.is_file():
                files.append(path)
    return files


def _load_sibling_script(name: str):
    import importlib.util
    path = Path(__file__).resolve().parent / name
    if not path.is_file():
        raise ValueError(f"Missing sibling packaging helper: {path}")
    spec = importlib.util.spec_from_file_location(f"_xluda_{path.stem}_helper", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load packaging helper: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stage_files(repo_root: Path, binaries: list[Path], stage: Path, *,
                 include_doctor: bool = False) -> None:
    (stage / "bin").mkdir()
    for path in binaries:
        shutil.copy2(path, stage / "bin")

    for tree in ("python", "tests"):
        source = repo_root / tree
        target = stage / tree
        target.mkdir()
        ignore = ("__pycache__", ".git", "*.pyc", "*.pyo")
        if tree == "tests":
            ignore += ("*.a770bin", "*.zebin")
        for path in _walk_files(source, ignore):
            dest = target / path.relative_to(source)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest)

    _reject_link(repo_root / "scripts")
    (stage / "scripts").mkdir()
    for name in HELPERS:
        path = repo_root / "scripts" / name
        if path.is_file():
            _reject_link(path)
            shutil.copy2(path, stage / "scripts")

    if include_doctor:
        tool_src = repo_root / "tools" / "xluda_doctor.py"
        cmd_src = repo_root / "scripts" / "xluda-doctor.cmd"
        notice_src = repo_root / "scripts" / "release_boundary_notice.md"
        for p in (tool_src, cmd_src, notice_src):
            _reject_link(p)
            if not p.is_file():
                raise ValueError(f"include_doctor requested but required file missing: {p}")
        tdir = stage / "tools"
        tdir.mkdir(exist_ok=True)
        shutil.copy2(tool_src, tdir / "xluda_doctor.py")
        shutil.copy2(cmd_src, tdir / "xluda-doctor.cmd")
        shutil.copy2(notice_src, stage / "COMPATIBILITY_BOUNDARIES.md")
        helper = _load_sibling_script("build_doctor_exports.py")
        helper.write_export_manifest(stage / "bin", tdir / "doctor_exports.json",
                                     repo_root=repo_root)


def build_release_staging(
    *,
    repo_root: Path,
    source_bin: Path,
    out_dir: Path,
    commit: str,
    compiler_info: str = "",
    extra_runtime_files: list[str] | None = None,
    force: bool = False,
    include_doctor: bool = False,
    include_redist: bool = False,
    oneapi_root: Path | str | None = None,
) -> dict:
    """Assemble a fresh tree beside the destination before replacing an old stage."""
    _reject_link(out_dir)
    repo_root, source_bin, out_dir = repo_root.resolve(), source_bin.resolve(), out_dir.resolve()
    for label, source in (("source_bin", source_bin), ("repo_root", repo_root)):
        if out_dir.is_relative_to(source) or source.is_relative_to(out_dir):
            raise ValueError(f"out_dir must not overlap {label}: {out_dir}")
    if out_dir.exists() and (not out_dir.is_dir() or (not force and any(out_dir.iterdir()))):
        raise FileExistsError(f"Expected a new or empty staging directory: {out_dir}")

    binaries = _runtime_files(source_bin, extra_runtime_files or [])
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir.parent) as temp:
        stage = Path(temp) / "stage"
        stage.mkdir()
        _stage_files(repo_root, binaries, stage, include_doctor=include_doctor)
        redist_note = "oneAPI runtime DLLs required unless installed separately"
        if include_redist:
            cr = _load_sibling_script("collect_redist_runtime.py")
            cr.stage_driver_only_redist_into_bin(
                oneapi_root=oneapi_root or r"C:\Program Files (x86)\Intel\oneAPI",
                stage_bin_dir=stage / "bin",
                bundle_root=stage,
            )
            redist_note = (
                "Bundled Intel oneAPI runtime redist DLLs and license texts included "
                "(see licenses/ and redist_manifest.json)"
            )
        manifest = {
            "format_version": FORMAT_VERSION,
            "commit": commit,
            "compiler_info": compiler_info,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "oneapi_runtime_note": redist_note,
            "files": {name: _file_info(path) for name, path in _bundle_files(stage).items()},
        }
        (stage / MANIFEST_NAME).write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        previous = Path(temp) / "previous"
        if out_dir.exists():
            if force:
                out_dir.rename(previous)
            else:
                out_dir.rmdir()  # Still empty at publication time.
        try:
            stage.rename(out_dir)
            check = verify_manifest(out_dir)
            if not check["ok"]:
                raise ValueError(f"Release self-check failed: {check}")
        except Exception:
            if not stage.exists() and out_dir.exists():
                out_dir.rename(stage)
            if previous.exists():
                previous.rename(out_dir)
            raise
    return manifest


def verify_manifest(bundle_dir: Path, *, allow_extra_patterns: tuple[str, ...] = ()) -> dict:
    """Check payload files by their real relative names, never opening paths from JSON."""
    result = {
        "ok": False,
        "checked_files": 0,
        "missing": [],
        "mismatched": [],
        "extra": [],
        "error": None,
    }
    try:
        actual = _bundle_files(bundle_dir)
        if MANIFEST_NAME not in actual:
            raise ValueError(f"Missing {MANIFEST_NAME}")
        manifest = json.loads(actual.pop(MANIFEST_NAME).read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or not isinstance(manifest.get("files"), dict):
            raise ValueError("Manifest requires a files object")
        # JSON true, 1.0 and 1 compare equal in Python. Only the integer is valid.
        version = manifest.get("format_version")
        if type(version) is not int or version != FORMAT_VERSION:
            raise ValueError("Unsupported manifest format_version")
        expected = manifest["files"]
        result["missing"] = sorted(expected.keys() - actual.keys())
        result["extra"] = [
            name for name in sorted(actual.keys() - expected.keys())
            if not any(fnmatchcase(name, pattern) for pattern in allow_extra_patterns)
        ]
        for name in sorted(expected.keys() & actual.keys()):
            record = expected[name]
            if (
                not isinstance(record, dict)
                or not isinstance(record.get("sha256"), str)
                or type(record.get("bytes")) is not int
                or record["bytes"] < 0
            ):
                raise ValueError(f"Invalid file record: {name}")
            info = _file_info(actual[name])
            result["checked_files"] += 1
            if info["bytes"] != record["bytes"] or info["sha256"] != record["sha256"]:
                result["mismatched"].append(name)
        result["ok"] = not (result["missing"] or result["mismatched"] or result["extra"])
    except Exception as exc:
        result["error"] = str(exc)
    return result


def _sidecar(zip_path: Path) -> Path:
    return zip_path.with_name(zip_path.name + ".sha256")


def pack_zip(bundle_dir: Path, zip_path: Path) -> dict:
    """Stream the payload and manifest in stable order, ignoring host timestamps."""
    sidecar = _sidecar(zip_path)
    for output in (zip_path, sidecar):
        _reject_link(output)
        if output.resolve().is_relative_to(bundle_dir.resolve()):
            raise ValueError(f"Archive outputs must be outside the bundle: {output}")
    files = _bundle_files(bundle_dir)
    if MANIFEST_NAME not in files:
        raise ValueError(f"Missing {MANIFEST_NAME}")
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as archive:
        for name, path in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(2024, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.file_size = path.stat().st_size
            info.create_system = 3  # Use consistent Unix file attributes on every host.
            info.external_attr = 0o100644 << 16
            with path.open("rb") as source, archive.open(info, "w") as dest:
                shutil.copyfileobj(source, dest, CHUNK_SIZE)

    digest = sha256_file(zip_path)
    sidecar.write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8", newline="\n")
    return {"ok": True, "zip_path": str(zip_path), "sha256": digest, "sha256_path": str(sidecar)}


def _extract_checked(archive: zipfile.ZipFile, work_dir: Path) -> None:
    """Validate every destination before extracting even the first member."""
    root = work_dir.resolve()
    entries = {}
    for info in archive.infolist():
        name = info.filename.removesuffix("/")
        if (
            info.orig_filename != info.filename
            or "\\" in name or ":" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
            or (os.name == "nt" and os.path.isreserved(name))
        ):
            raise ValueError(f"Unsafe ZIP path: {info.orig_filename!r}")
        target = (root / name).resolve()
        if not target.is_relative_to(root) or target == root or target in entries:
            raise ValueError(f"Unsafe or duplicate ZIP path: {name!r}")
        entries[target] = info

    # A file may appear before or after a member that needs it as a directory.
    for target in entries:
        for parent in target.parents:
            if parent == root:
                break
            if parent in entries and not entries[parent].is_dir():
                raise ValueError(f"ZIP file used as a directory: {entries[parent].filename!r}")
    archive.extractall(root)


def verify_zip(zip_path: Path, work_dir: Path) -> dict:
    """Check the external digest before opening the archive, then verify its contents."""
    if work_dir.exists() and (not work_dir.is_dir() or any(work_dir.iterdir())):
        raise FileExistsError(f"Expected a new or empty extraction directory: {work_dir}")
    try:
        _reject_link(work_dir)
        expected = _sidecar(zip_path).read_text(encoding="utf-8").rstrip("\n")
        digest = sha256_file(zip_path)
        if expected != f"{digest}  {zip_path.name}":
            raise ValueError(f"SHA-256 sidecar mismatch for {zip_path.name}")
        with zipfile.ZipFile(zip_path) as archive:
            _extract_checked(archive, work_dir)
        return {"zip_sha256": digest, **verify_manifest(work_dir)}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build or verify a precompiled XLUDA release.")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", help="Stage runtime files and optionally write a ZIP")
    build.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    build.add_argument("--source-bin", required=True, type=Path)
    build.add_argument("--out-dir", required=True, type=Path)
    build.add_argument("--commit", required=True)
    build.add_argument("--compiler-info", default="")
    build.add_argument("--extra-file", action="append", help="Extra file name in source-bin (repeatable)")
    build.add_argument("--force", action="store_true", help="Replace the entire existing stage")
    build.add_argument("--include-doctor", action=argparse.BooleanOptionalAction, default=False,
                       help="Bundle xluda-doctor, generated export manifest and boundary notice "
                            "(pass --include-doctor for official release bundles; default off)")
    build.add_argument("--include-redist", action="store_true",
                       help="Stage the 25-DLL verified driver-only redist set and license texts "
                            "into bin/ and licenses/ (off by default)")
    build.add_argument("--oneapi-root", type=Path, default=None,
                       help="Intel oneAPI root for --include-redist source discovery")
    build.add_argument("--zip", type=Path)

    verify = commands.add_parser("verify", help="Verify a directory or temporarily unpack a ZIP")
    source = verify.add_mutually_exclusive_group(required=True)
    source.add_argument("--bundle-dir", type=Path)
    source.add_argument("--zip", type=Path)
    unpack = commands.add_parser("verify-zip", help="Verify a ZIP and keep the unpacked files")
    unpack.add_argument("--zip", type=Path, required=True)
    unpack.add_argument("--work-dir", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        if args.command == "build":
            manifest = build_release_staging(
                repo_root=args.repo_root,
                source_bin=args.source_bin,
                out_dir=args.out_dir,
                commit=args.commit,
                compiler_info=args.compiler_info,
                extra_runtime_files=args.extra_file,
                force=args.force,
                include_doctor=args.include_doctor,
                include_redist=args.include_redist,
                oneapi_root=args.oneapi_root,
            )
            result = {"ok": True, "out_dir": str(args.out_dir), "files": len(manifest["files"])}
            if args.zip:
                result["zip"] = pack_zip(args.out_dir, args.zip)
        elif args.command == "verify-zip":
            result = verify_zip(args.zip, args.work_dir)
        elif args.bundle_dir:
            result = verify_manifest(args.bundle_dir)
        else:
            with tempfile.TemporaryDirectory() as temp:
                result = verify_zip(args.zip, Path(temp))
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        result = {"ok": False, "error": str(exc)}
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
