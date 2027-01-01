#!/usr/bin/env python3
r"""Build a version-matched doctor_exports.json from compiled DLL PE exports.

Usage (from repository root):
    python -B -X utf8 scripts/build_doctor_exports.py --bin-dir build/bin/Release --out out/doctor_exports.json

Reads only PE export directories of *.dll files in --bin-dir using tools/xluda_doctor.py.
Never loads the target DLLs. Output is written atomically (temp file + os.replace).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import tempfile


def load_doctor_module(repo_root: Path | None = None):
    root = repo_root.resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
    tool = root / "tools" / "xluda_doctor.py"
    if not tool.is_file():
        raise ValueError(f"tools/xluda_doctor.py not found under repo root: {root}")
    spec = importlib.util.spec_from_file_location("xluda_doctor_for_exports", tool)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot load tool module: {tool}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_export_manifest(bin_dir: Path | str, *, repo_root: Path | None = None) -> dict:
    bdir = Path(bin_dir)
    if not bdir.is_dir():
        raise ValueError(f"bin-dir is not a directory: {bdir}")
    mod = load_doctor_module(repo_root)
    dlls = sorted((p for p in bdir.iterdir() if p.is_file() and p.suffix.lower() == ".dll"),
                  key=lambda p: p.name.lower())
    out = {}
    for p in dlls:
        try:
            names = mod.parse_pe_export_names(p.read_bytes())
        except ValueError as exc:
            raise ValueError(f"Cannot parse PE exports for {p.name}: {exc}") from None
        out[p.name.lower()] = sorted(set(names))
    return {"format_version": 1, "dll_count": len(out), "dll_exports": out}


def write_export_manifest(bin_dir: Path | str, out_path: Path | str,
                          *, repo_root: Path | None = None) -> dict:
    out = Path(out_path)
    if out.suffix.lower() not in (".json",):
        raise ValueError("Export manifest output path must end with .json")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_export_manifest(bin_dir, repo_root=repo_root)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=out.parent, suffix=".tmp", delete=False) as fh:
            tmp = Path(fh.name)
            json.dump(manifest, fh, sort_keys=True, indent=2)
            fh.write("\n")
        os.replace(tmp, out)
        tmp = None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build doctor_exports.json from compiled DLL exports.")
    parser.add_argument("--bin-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=None)
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        m = write_export_manifest(args.bin_dir, args.out, repo_root=args.repo_root)
        print(json.dumps({"ok": True, "out": str(args.out), "dll_count": m["dll_count"]}, sort_keys=True))
        return 0
    except (ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
