#!/usr/bin/env python3
"""Audit DG2 zebins against manifest.json and the native ESIMD launch whitelist.

Run from the repository root with Python 3.10 or newer

    python -B scripts/audit_esimd_manifest.py --list-unregistered
    python -B scripts/audit_esimd_manifest.py --kernel-dir DIR --spec-file FILE --json REPORT

Run the CPU-only suite from the same directory

    python -B -m unittest discover -s tests/runtime_reliability -p "test_audit_esimd_manifest.py" -v

Defaults are relative to this script. Explicit relative paths use the caller's
working directory. The JSON report and stdout summary share one audit result.
An existing report can be replaced. The output must be distinct from the
manifest, the launcher source and every audited binary.
Only the launcher AST is read, so the audit never imports the shim or PyTorch.
Each whitelist key must match the binary stem. Signatures support p (pointer),
i (int32) and f (float32), including literal concatenation and repetition.

Only .zebin entries in the manifest's kernels dictionary are counted. Each must
be a dictionary, even if its file is missing. SHA-256 hex is case-insensitive.
Optional bytes and num_args counts must be integers. File issues list filenames
and invalid_bx lists stems. Coverage gaps are informational since other bridges
can launch kernels outside the whitelist. Empty inputs with no issues pass.
Exit status is 0 for a clean audit and 2 for issues or invalid inputs. The CLI
reports input errors on stderr. Invalid dictionary entries raise ValueError.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys


PACKAGE = Path(__file__).resolve().parents[1] / "python" / "cuda_a770"


def _integer(node: ast.expr) -> int:
    # Keep negative bx values for the range check. Python parses the sign separately.
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        sign = -1 if isinstance(node.op, ast.USub) else 1
        node = node.operand
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return sign * node.value
    raise ValueError("expected an integer literal")


def _signature(node: ast.expr) -> str:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            return _signature(node.left) + _signature(node.right)
        if isinstance(node.op, ast.Mult):
            if isinstance(node.left, ast.Constant) and type(node.left.value) is int:
                return node.left.value * _signature(node.right)
            return _signature(node.left) * _integer(node.right)
    raise ValueError("expected a string literal, concatenation or repetition")


def load_kernel_specs(spec_file: Path) -> dict:
    """Read the module-level _KERNEL_SPECS literal without executing any source."""
    tree = ast.parse(spec_file.read_text(encoding="utf-8-sig"), filename=str(spec_file))
    table = None
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [statement.target]
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "_KERNEL_SPECS" for t in targets):
            if table is not None:
                raise ValueError(f"{spec_file}:{statement.lineno}: multiple _KERNEL_SPECS assignments")
            table = statement.value
    if not isinstance(table, ast.Dict):
        raise ValueError(f"{spec_file}: expected a module-level _KERNEL_SPECS dictionary literal")

    specs = {}
    for key, call in zip(table.keys, table.values):
        location = f"{spec_file}:{call.lineno}"
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == "_KernelSpec"
            and len(call.args) == 3
            and not call.keywords
        ):
            raise ValueError(f"{location}: expected _KernelSpec(stem, bx, sig)")
        stem_node, bx_node, sig_node = call.args
        if not isinstance(stem_node, ast.Constant) or not isinstance(stem_node.value, str):
            raise ValueError(f"{location}: expected a literal string for stem")
        stem = stem_node.value
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            raise ValueError(f"{location}: expected a literal string for _KERNEL_SPECS key")
        if key.value != stem:
            raise ValueError(f"{location}: lookup key {key.value!r} does not match stem {stem!r}")
        if stem in specs:
            raise ValueError(f"{location}: duplicate _KernelSpec stem {stem!r}")
        try:
            bx = _integer(bx_node)
            sig = _signature(sig_node)
            unknown = sorted(set(sig).difference("pif"))
            if unknown:
                raise ValueError(f"unknown signature characters {unknown!r}, expected p, i or f")
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{location}: invalid _KernelSpec for {stem!r}: {exc}") from exc
        specs[stem] = {"bx": bx, "sig": sig}
    return specs


def _manifest_kernels(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("kernels"), dict):
        raise ValueError(f"{manifest_path}: expected a 'kernels' dictionary")
    kernels = {}
    for name, entry in manifest["kernels"].items():
        if not name.endswith(".zebin"):
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"{manifest_path}: expected a dictionary for {name}")
        kernels[name] = entry
    return kernels


def _count_mismatch(entry: dict, field: str, actual: int) -> bool:
    if field not in entry:
        return False
    # JSON true and 1.0 compare equal to the integer 1 in Python.
    value = entry[field]
    return type(value) is not int or value != actual


def audit_kernel_dir(kernel_dir: Path, spec_file: Path) -> dict:
    """Check binary integrity and report native launch coverage in stable order."""
    specs = load_kernel_specs(spec_file)
    kernels = _manifest_kernels(kernel_dir / "manifest.json")
    files = {p.name: p for p in kernel_dir.glob("*.zebin") if p.is_file()}
    stems = {path.stem for path in files.values()}
    unregistered = sorted(stems - specs.keys())
    issues = {
        "missing_zebin": sorted(kernels.keys() - files.keys()),
        "orphan_zebin": sorted(files.keys() - kernels.keys()),
        "sha256_mismatches": [],
        "byte_size_mismatches": [],
        "non_elf_files": [],
        "arg_count_mismatches": [],
        "invalid_bx": sorted(stem for stem, spec in specs.items() if not 1 <= spec["bx"] <= 1024),
    }
    for name, path in sorted(files.items()):
        data = path.read_bytes()
        if not data.startswith(b"\x7fELF"):
            issues["non_elf_files"].append(name)
        if name not in kernels:
            continue
        entry = kernels[name]
        expected_hash = entry.get("sha256")
        actual_hash = hashlib.sha256(data).hexdigest()
        if not isinstance(expected_hash, str) or actual_hash != expected_hash.lower():
            issues["sha256_mismatches"].append(name)
        if _count_mismatch(entry, "bytes", len(data)):
            issues["byte_size_mismatches"].append(name)
        spec = specs.get(path.stem)
        if spec is not None and _count_mismatch(entry, "num_args", len(spec["sig"])):
            issues["arg_count_mismatches"].append(name)

    return {
        "ok": not any(issues.values()),
        "zebin_count": len(files),
        "manifest_count": len(kernels),
        "registered_count": len(specs),
        "unregistered_count": len(unregistered),
        "registered_stems": sorted(specs),
        "unregistered_stems": unregistered,
        "registered_without_zebin": sorted(specs.keys() - stems),
        "issues": issues,
    }


def _write_report(output: Path, report: dict, kernel_dir: Path, spec_file: Path) -> None:
    if output.exists():
        # Compare file identities so relative paths and links cannot alias an input.
        inputs = [spec_file, kernel_dir / "manifest.json"]
        inputs.extend(p for p in kernel_dir.glob("*.zebin") if p.is_file())
        if any(output.samefile(source) for source in inputs):
            raise ValueError(f"JSON 报告不能覆盖审计输入文件 {output}")
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="审计 ESIMD 内核清单与原生发射白名单覆盖情况")
    parser.add_argument("--kernel-dir", type=Path, default=PACKAGE / "kernels_dg2",
                        help="包含 manifest.json 和 .zebin 的目录")
    parser.add_argument("--spec-file", type=Path, default=PACKAGE / "shims" / "esimd_l0.py",
                        help="定义 _KERNEL_SPECS 的 Python 文件")
    parser.add_argument("--json", type=Path, metavar="PATH", help="写入 JSON 报告")
    parser.add_argument("--list-unregistered", action="store_true", help="列出未注册内核名")
    args = parser.parse_args(argv)
    try:
        report = audit_kernel_dir(args.kernel_dir, args.spec_file)
        if args.json:
            _write_report(args.json, report, args.kernel_dir, args.spec_file)
    except (OSError, SyntaxError, ValueError) as exc:
        print(f"审计出错  {exc}", file=sys.stderr)
        return 2

    status = "通过" if report["ok"] else "失败"
    print(f"审计{status} | .zebin {report['zebin_count']} | 清单 {report['manifest_count']} | "
          f"已注册 {report['registered_count']} | 未注册 {report['unregistered_count']} | "
          f"已注册但缺少文件 {len(report['registered_without_zebin'])}")
    for category, names in report["issues"].items():
        if names:
            print(f"{category} ({len(names)})  {', '.join(names)}")
    if args.list_unregistered:
        for stem in report["unregistered_stems"]:
            print(stem)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
