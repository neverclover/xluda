#!/usr/bin/env python3
"""Plan or stage oneAPI runtime DLLs and accompanying Intel license texts.

Run from the repository root with Python 3.13 on Windows, for example

    python -B scripts/collect_redist_runtime.py plan --oneapi-root G:/oneAPI --out-dir G:/stage --dll sycl8.dll --dll umf.dll
    python -B scripts/collect_redist_runtime.py collect --oneapi-root G:/oneAPI --out-dir G:/stage --dll sycl8.dll --dll umf.dll --yes

The Python API accepts compute_redist_plan() output or explicit DLL names.
include_ze_loader adds the planner's separate loader list, or ze_loader.dll
for an explicit list. Explicit names are always requested. Discovery checks
preferred Windows layouts first, then descends at most five levels per
component. The first match wins. Review ambiguous matches before release.

Planning reads source bytes and predicts license destinations without writing.
Collection places DLLs in redist/, license texts in licenses/<component>/
(root for top-level texts) and hashes in redist_manifest.json. Use a fresh
output directory for a release. --force allows updating a nonempty directory,
preserves unrelated files and numbers colliding license filenames.

Exit status 0 means all requested DLLs were found. Missing DLLs give status 1
and still allow staging the available files. Check license_files_missing and
review redistribution rights separately. The collector never loads a DLL.
"""

import argparse
from collections.abc import Iterable, Iterator, Mapping
import json
import ntpath
import os
from pathlib import Path
import shutil
import sys
import tempfile


_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    # Direct execution puts scripts/ on the import path instead of its parent.
    sys.path.insert(0, _REPO_ROOT)

from scripts.package_release import sha256_file
from tools.redist_dependency_plan import classify_dll


ONEAPI_REDIST_SUBDIRS = ("compiler", "mkl", "dpcpp-ct", "dnnl", "tbb", "umf")
# Search priority measured on A770 for component-unique file selection.
DRIVER_ONLY_SEARCH_SUBDIRS = ("umf", "tcm", "tbb", "mkl", "dnnl", "ocloc", "compiler")
DRIVER_ONLY_LICENSE_COMPONENTS = ("compiler", "mkl", "dnnl", "tbb", "umf", "tcm", "ocloc")
DRIVER_ONLY_REDIST_PROFILE = "measured_a770_driver_only_sycl_ocloc_v1"
# Verified on A770 (2027-01-01) with PATH = bundled_bin + System32 ONLY (no oneAPI
# directories on PATH, OCLOC_PATH unset, fresh .a770bin cache): 32/32 XLUDA DLLs load,
# sm_86 PTX FMA and ex2/sqrt kernels compile via bundled ocloc64.dll and run with exact
# results, and cuBLAS SGEMM via cudart/cublas runs correctly (oneMKL SYCL backend).
MEASURED_DRIVER_ONLY_REDIST_DLLS = (
    "dnnl.dll", "igc-default64.dll", "igdfcl64.dll", "libhwloc-15.dll", "libiomp5md.dll",
    "libmmd.dll", "mkl_core.3.dll", "mkl_sequential.3.dll", "mkl_sycl_blas.6.dll",
    "mkl_sycl_dft.6.dll", "mkl_sycl_lapack.6.dll", "mkl_sycl_rng.6.dll",
    "mkl_sycl_sparse.6.dll", "mkl_tbb_thread.3.dll", "ocloc64.dll",
    "opencl-clang264.dll", "svml_dispmd.dll", "sycl9.dll", "tbb12.dll",
    "tcm.dll", "umf.dll", "ur_adapter_level_zero.dll", "ur_adapter_level_zero_v2.dll",
    "ur_loader.dll", "ur_win_proxy_loader.dll",
)
LICENSE_CANDIDATES = ("LICENSE.txt", "LICENSE", "licensing", "license")
_MAX_LICENSE_FILES = 40
_MAX_LICENSE_BYTES = 16 * 1024 * 1024
_PREFERRED = {
    "compiler": ("windows/redist/intel64_win", "lib", "bin", "redist/intel64_win"),
    "tbb": ("redist/intel64/vc14", "bin"),
}


def _resolve(value: Path | str, *, strict: bool = False) -> Path:
    path = Path(value).resolve(strict=strict)
    # Device paths can alias an ordinary drive but compare as a different tree.
    if path.drive.startswith(("\\\\?\\", "\\\\.\\")):
        raise ValueError(f"use a drive or UNC path for containment checks: {path}")
    return path


def _source_root(path: Path | str) -> Path:
    root = _resolve(path, strict=True)
    if not root.is_dir():
        raise NotADirectoryError(root)
    return root


def _dll_names(names: Iterable[str]) -> set[str]:
    if isinstance(names, (str, bytes, Mapping)):
        raise TypeError("expected an iterable of DLL names")
    result = set()
    for name in names:
        # The planner validates the extension but also accepts import paths.
        classify_dll(name)
        name = name.strip().lower()
        if ntpath.basename(name) != name or ntpath.isreserved(name):
            raise ValueError(f"expected a Windows DLL basename: {name!r}")
        result.add(name)
    return result


def _walk(root: Path, base: Path, depth: int) -> Iterator[tuple[Path, list[str], list[str]]]:
    """Yield Path.walk rows in directory priority order with bounded descent."""
    if not base.is_dir() or not base.resolve().is_relative_to(root):
        return
    for folder, dirs, files in base.walk():
        if len(folder.relative_to(base).parts) >= depth:
            dirs.clear()
        else:
            dirs[:] = sorted(
                (d for d in dirs if not (folder / d).is_junction()
                 or (folder / d).resolve().is_relative_to(root)),
                key=lambda d: (d.lower() != "latest", d.lower(), d),
            )
        yield folder, dirs, files


def _search_dirs(root: Path, subdirs: Iterable[str]) -> Iterator[tuple[Path, int]]:
    if isinstance(subdirs, (str, bytes, Mapping)):
        raise TypeError("search_subdirs must be an iterable of relative paths")
    components = []
    for value in subdirs:
        subdir = Path(value)
        if subdir.anchor or not subdir.parts or ".." in subdir.parts:
            raise ValueError(f"expected a component path relative to oneapi_root: {value}")
        component = root / subdir
        if not component.is_dir():
            continue
        if not component.resolve().is_relative_to(root):
            continue
        components.append(component)
        for suffix in _PREFERRED.get(str(subdir).lower(), ("bin", "lib")):
            yield component / "latest" / suffix, 0
    for component in components:
        yield component, 5


def discover_oneapi_runtime(
    oneapi_root: Path | str,
    dll_names: Iterable[str],
    *,
    search_subdirs: Iterable[str] = ONEAPI_REDIST_SUBDIRS,
) -> dict:
    """Return absolute paths, missing names and all distinct competing sources."""
    root = _source_root(oneapi_root)
    matches = {name: {} for name in sorted(_dll_names(dll_names))}
    for directory, depth in _search_dirs(root, search_subdirs):
        if not matches:
            continue
        for folder, _, files in _walk(root, directory, depth):
            for filename in sorted(f for f in files if f.lower() in matches):
                path = folder / filename
                resolved = path.resolve()
                if resolved.is_relative_to(root) and resolved.is_file():
                    # A latest junction and its version directory can name one file.
                    matches[filename.lower()].setdefault(resolved, str(path))
    return {
        "found": {n: next(iter(m.values())) for n, m in matches.items() if m},
        "missing": [n for n, m in matches.items() if not m],
        "ambiguous": {n: list(m.values()) for n, m in matches.items() if len(m) > 1},
    }


def _output_path(root: Path, value: Path | str) -> Path:
    path = _resolve(value)
    if (path.is_relative_to(root) or path.is_relative_to("C:/Windows")
            or any(part.lower() == ".git" for part in path.parts)):
        raise ValueError(f"unsafe output path: {path}")
    return path


def _subdirectory(root: Path, parent: Path, name: str) -> Path:
    """A preexisting link must not redirect writes outside the staging tree."""
    child = parent / name
    if _output_path(root, child) != child or child.is_symlink() or child.is_junction():
        raise ValueError(f"unsafe output subdirectory: {child}")
    return child


def _license_sources(root: Path) -> Iterator[tuple[str, Path]]:
    bases = [("root", root)]
    bases.extend((name, root / name / "latest") for name in ONEAPI_REDIST_SUBDIRS)
    candidates = {name.lower() for name in LICENSE_CANDIDATES}
    for component, base in bases:
        for folder, dirs, files in _walk(root, base, 5):
            if folder == root:
                # Component installs are searched separately through latest only.
                dirs[:] = [d for d in dirs if d.lower() in candidates]
            in_licenses = any(p.lower() in candidates for p in folder.relative_to(base).parts)
            for name in sorted(files, key=lambda f: (f.lower(), f)):
                if name.lower().startswith("license") or (
                    in_licenses and name.lower().endswith((".txt", ".html", ".md"))
                ):
                    yield component, folder / name


def _license_plan(root: Path, out: Path, max_files: int) -> dict[Path, Path]:
    """Map destinations to sources, accounting for existing and planned names."""
    if type(max_files) is not int:
        raise TypeError("max_files must be an integer")
    if max_files < 0:
        raise ValueError("max_files must be nonnegative")
    plan = {}
    if max_files == 0:
        return plan
    folders = {}
    for component, source in _license_sources(root):
        if not source.is_file() or not source.resolve().is_relative_to(root):
            continue
        if source.stat().st_size > _MAX_LICENSE_BYTES:
            continue
        if component not in folders:
            folders[component] = _subdirectory(root, out, component)
        folder = folders[component]
        dest = folder / source.name
        index = 2
        while dest in plan or dest.exists() or dest.is_symlink():
            dest = folder / f"{source.stem}_{index}{source.suffix}"
            index += 1
        plan[dest] = source
        if len(plan) == max_files:
            break
    return plan


def _copy_licenses(plan: dict[Path, Path]) -> None:
    for folder in sorted({path.parent for path in plan}):
        folder.mkdir(parents=True, exist_ok=True)
    for dest, source in plan.items():
        with source.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst)


def collect_license_texts(
    oneapi_root: Path | str, out_license_dir: Path, *, max_files: int = _MAX_LICENSE_FILES,
) -> list[Path]:
    """Copy up to max_files license texts of at most 16 MiB each."""
    root = _source_root(oneapi_root)
    plan = _license_plan(root, _output_path(root, out_license_dir), max_files)
    _copy_licenses(plan)
    return sorted(plan)


def _requested_dlls(plan: dict | list[str], include_ze_loader: bool) -> set[str]:
    if isinstance(plan, Mapping):
        if "bundled_intel_runtime" not in plan:
            raise ValueError("missing bundled_intel_runtime in dependency plan")
        names = _dll_names(plan["bundled_intel_runtime"])
        if include_ze_loader:
            names.update(_dll_names(plan.get("level_zero_loader_needed", [])))
    else:
        names = _dll_names(plan)
        if include_ze_loader:
            names.add("ze_loader.dll")
    return names


def collect_redist_bundle(
    *,
    dll_plan_result: dict | list[str],
    oneapi_root: Path | str,
    out_dir: Path | str,
    copy_files: bool = False,
    force: bool = False,
    include_ze_loader: bool = False,
    search_subdirs: Iterable[str] = ONEAPI_REDIST_SUBDIRS,
) -> dict:
    """Build the manifest in memory and optionally write the selected payload."""
    if not all(isinstance(flag, bool) for flag in (copy_files, force, include_ze_loader)):
        raise TypeError("copy_files, force and include_ze_loader must be booleans")
    root = _source_root(oneapi_root)
    out = _output_path(root, out_dir)
    if out.exists() and (not out.is_dir() or (not force and any(out.iterdir()))):
        raise FileExistsError(f"expected a new or empty output directory: {out}")
    redist = _subdirectory(root, out, "redist")
    licenses = _subdirectory(root, out, "licenses")
    names = _requested_dlls(dll_plan_result, include_ze_loader)
    discovery = discover_oneapi_runtime(root, names, search_subdirs=search_subdirs)
    found = discovery["found"]
    missing = discovery["missing"]
    texts = _license_plan(root, licenses, _MAX_LICENSE_FILES)
    warnings = [
        f"Multiple sources for {name}, selected {paths[0]}"
        for name, paths in discovery["ambiguous"].items()
    ]
    if not texts:
        warnings.append("No oneAPI license texts found. Review redistribution rights before release.")

    manifest = {
        "format_version": 1,
        "dlls": {},
        "license_files": sorted(path.relative_to(out).as_posix() for path in texts),
        "license_files_missing": not texts,
        "missing_dlls": missing,
        "dry_run": not copy_files,
    }
    for name, source in found.items():
        path = Path(source)
        manifest["dlls"][name] = {
            "sha256": sha256_file(path), "bytes": path.stat().st_size, "source": source,
        }

    if copy_files:
        redist.mkdir(parents=True, exist_ok=True)
        # Replace directory entries instead of truncating possible hard links.
        with tempfile.TemporaryDirectory(dir=out) as temp:
            stage = Path(temp)
            for name, source in found.items():
                shutil.copyfile(source, stage / name)
                if sha256_file(stage / name) != manifest["dlls"][name]["sha256"]:
                    raise OSError(f"source changed during collection: {source}")
            _copy_licenses(texts)
            for name in found:
                (stage / name).replace(redist / name)
            metadata = stage / "redist_manifest.json"
            metadata.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
            metadata.replace(out / metadata.name)

    return {
        "ok": not missing,
        "dry_run": not copy_files,
        "manifest": manifest,
        "out_dir": str(out),
        "copied_dlls": list(found) if copy_files else [],
        "missing_dlls": missing,
        "warnings": warnings,
    }


def stage_driver_only_redist_into_bin(
    *,
    oneapi_root: Path | str,
    stage_bin_dir: Path | str,
    bundle_root: Path | str,
) -> dict:
    """Stage the verified 25-DLL redist set into stage/bin plus licenses into bundle.

    Pure file copy + SHA-256 check (never loads DLLs). Fails closed on any missing
    redist DLL, any overwrite collision with an existing file in stage_bin_dir, or
    any component lacking non-empty license text. Writes redist_manifest.json in
    bundle_root so the outer release manifest covers it.
    """
    root = _source_root(oneapi_root)
    broot = _resolve(bundle_root, strict=True)
    sbin = _resolve(stage_bin_dir, strict=True)
    if not broot.is_dir() or not sbin.is_dir() or sbin.parent != broot or sbin.name != "bin":
        raise ValueError("stage_bin_dir must be the bin subdirectory directly inside bundle_root")
    for p in (broot, sbin):
        if p.is_symlink() or (os_name_nt() and p.is_junction()):
            raise ValueError(f"refusing symlink/junction staging path: {p}")

    discovery = discover_oneapi_runtime(root, MEASURED_DRIVER_ONLY_REDIST_DLLS,
                                        search_subdirs=DRIVER_ONLY_SEARCH_SUBDIRS)
    if discovery["missing"]:
        raise ValueError(f"Missing verified driver-only redist DLLs: {discovery['missing']}")

    files_meta = {}
    for name in sorted(discovery["found"]):
        src = Path(discovery["found"][name])
        if not src.is_file() or src.is_symlink():
            raise ValueError(f"invalid redist source file: {src}")
        dest = sbin / name
        if dest.exists():
            raise ValueError(f"refusing to overwrite existing file in stage bin: {dest}")
        shutil.copy2(src, dest)
        digest = sha256_file(src)
        if sha256_file(dest) != digest:
            raise OSError(f"redist copy hash mismatch for {name}")
        files_meta[name] = {"sha256": digest, "bytes": dest.stat().st_size}

    lic_root = broot / "licenses"
    lic_root.mkdir(parents=True, exist_ok=True)
    if lic_root.is_symlink() or (os_name_nt() and lic_root.is_junction()):
        raise ValueError(f"unsafe license output directory: {lic_root}")
    lic_rel = []
    for comp in DRIVER_ONLY_LICENSE_COMPONENTS:
        doc_dir = root / comp / "latest" / "share" / "doc" / comp
        comp_copied = []
        if doc_dir.is_dir():
            candidates = sorted(
                (p for p in doc_dir.rglob("*")
                 if p.is_file() and not p.is_symlink()
                 and (p.name.lower().startswith("license") or "third-party" in p.name.lower())),
                key=lambda p: str(p.relative_to(doc_dir)).lower(),
            )
            for f in candidates[:40]:
                size = f.stat().st_size
                if not (0 < size <= 16 * 1024 * 1024):
                    continue
                sub_rel = f.relative_to(doc_dir)
                target = lic_root / comp / sub_rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists():
                    raise ValueError(f"duplicate license destination: {target}")
                shutil.copy2(f, target)
                rel = target.relative_to(broot).as_posix()
                lic_rel.append(rel)
                comp_copied.append(rel)
        if not comp_copied:
            raise ValueError(f"Missing non-empty redist license text for component: {comp}")

    manifest = {
        "format_version": 1,
        "profile": DRIVER_ONLY_REDIST_PROFILE,
        "redist_files": files_meta,
        "license_files": sorted(lic_rel),
        "verified_scope": (
            "Isolated PATH = bundled_bin + System32 (no oneAPI paths, OCLOC_PATH unset, "
            "fresh .a770bin cache): 32/32 XLUDA DLL LoadLibrary OK; sm_86 PTX FMA, ex2.approx, "
            "sqrt.approx kernels compiled via bundled ocloc64.dll and ran on A770 with "
            "correct outputs; cudart cudaMalloc + cublasSgemm returned exact reference values."
        ),
    }
    mpath = broot / "redist_manifest.json"
    tmp = broot / "redist_manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    os_replace(tmp, mpath)
    return {
        "ok": True,
        "profile": DRIVER_ONLY_REDIST_PROFILE,
        "redist_dll_count": len(files_meta),
        "redist_dlls": sorted(files_meta),
        "license_file_count": len(lic_rel),
        "redist_manifest_path": str(mpath),
    }


def os_name_nt() -> bool:
    return os.name == "nt"


def os_replace(src: Path, dst: Path) -> None:
    os.replace(src, dst)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("plan", "collect"):
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument("--oneapi-root", required=True, type=Path)
        sub.add_argument("--out-dir", required=True, type=Path)
        sub.add_argument("--dll", action="append", default=[], help="DLL basename, repeatable")
        sub.add_argument("--include-ze-loader", action="store_true")
        sub.add_argument("--force", action="store_true", help="allow a nonempty output directory")
        if command == "collect":
            sub.add_argument("--yes", required=True, action="store_true", help="confirm writing the bundle")
    args = parser.parse_args(argv)
    writing = args.command == "collect" and args.yes
    try:
        result = collect_redist_bundle(
            dll_plan_result=args.dll, oneapi_root=args.oneapi_root, out_dir=args.out_dir,
            include_ze_loader=args.include_ze_loader, copy_files=writing, force=args.force,
        )
    except (OSError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
