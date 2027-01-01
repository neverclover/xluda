#!/usr/bin/env python3
"""Build and check a deterministic Layer B shim compatibility matrix.

The scanner reads Python source as text and uses :mod:`ast` only.  It never
imports or executes a shim, so this audit is CPU-only and has no GPU side
effects.  Public functions are direct module children, sorted by name, and
their signatures include positional-only markers, varargs, keyword-only
arguments, and simple literal defaults.  Non-literal defaults are shown as
``<expr>``.  A duplicate public function name is represented by its last
definition.  ``torch_free_top_level`` examines only direct module children,
so an import inside a top-level control-flow block is not counted.

The command prints Markdown by default.  ``--json`` prints the manifest,
``--write PATH`` atomically writes Markdown, and ``--check PATH`` compares a
file without printing its contents.  These output modes are mutually
exclusive.  ``--expect-modules`` is a comma-separated list; duplicate names
are ignored when comparing it with the scanned module names.

Run the CPU-only tests from the repository root with
``python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p
"test_audit_layer_b_matrix.py" -v``.  Test fixtures use a temporary
directory under ``G:\\xluda-esimd\\tmp\\NX1C07_LAYERB_MATRIX`` and the scanner
reads source text without importing shim modules.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import sys


_ENV_NAME = re.compile(r"^CUDA_A770_[A-Z0-9_]+$")


def _literal_default(node: ast.expr) -> str:
    """Render the deliberately small set of safe literal defaults."""
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None:
            return "None"
        if type(value) in (int, float, str, bool):
            rendered = repr(value)
            if isinstance(value, str):
                rendered = rendered[:20]
            return rendered.replace("|", "/")
    return "<expr>"


def _function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args
    positional = list(args.posonlyargs) + list(args.args)
    defaults = [None] * (len(positional) - len(args.defaults)) + list(args.defaults)
    parts = []
    for argument, default in zip(positional, defaults):
        item = argument.arg
        if default is not None:
            item += "=" + _literal_default(default)
        parts.append(item)
    if args.posonlyargs:
        parts.insert(len(args.posonlyargs), "/")
    if args.vararg is not None:
        parts.append("*" + args.vararg.arg)
    elif args.kwonlyargs:
        parts.append("*")
    for argument, default in zip(args.kwonlyargs, args.kw_defaults):
        item = argument.arg
        if default is not None:
            item += "=" + _literal_default(default)
        parts.append(item)
    if args.kwarg is not None:
        parts.append("**" + args.kwarg.arg)
    return f"{node.name}({', '.join(parts)})"


def _env_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return None
    name = node.value
    return name if _ENV_NAME.fullmatch(name) else None


def _collect_env_switches(tree: ast.AST) -> list[str]:
    found: set[str] = set()
    for node in ast.walk(tree):
        name = None
        if isinstance(node, ast.Call) and node.args:
            func = node.func
            if (
                isinstance(func, ast.Attribute)
                and func.attr == "get"
                and isinstance(func.value, ast.Attribute)
                and func.value.attr == "environ"
                and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "os"
            ):
                name = _env_name(node.args[0])
            elif (
                isinstance(func, ast.Attribute)
                and func.attr == "getenv"
                and isinstance(func.value, ast.Name)
                and func.value.id == "os"
            ):
                name = _env_name(node.args[0])
        elif isinstance(node, ast.Subscript):
            value = node.value
            if (
                isinstance(value, ast.Attribute)
                and value.attr == "environ"
                and isinstance(value.value, ast.Name)
                and value.value.id == "os"
            ):
                name = _env_name(node.slice)
        if name is not None:
            found.add(name)
    return sorted(found)


def extract_shim_info(source_text: str, *, module_name: str) -> dict:
    """Extract one normalized shim record from Python source text."""
    if not isinstance(source_text, str):
        raise TypeError("source_text must be str")
    if not isinstance(module_name, str):
        raise TypeError("module_name must be str")
    try:
        tree = ast.parse(source_text)
    except SyntaxError as exc:
        line = exc.lineno if exc.lineno is not None else "?"
        raise ValueError(f"syntax error at line {line}: {type(exc).__name__}") from exc

    summary = ""
    if tree.body and isinstance(tree.body[0], ast.Expr):
        value = tree.body[0].value
        if isinstance(value, ast.Constant) and isinstance(value.value, str):
            for line in value.value.splitlines():
                if line.strip():
                    summary = line.strip()[:200].replace("|", "/")
                    break

    functions: dict[str, dict[str, str]] = {}
    classes = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if not node.name.startswith("_"):
                functions[node.name] = {
                    "name": node.name,
                    "signature": _function_signature(node),
                }
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            classes.append(node.name)

    torch_free = True
    for node in tree.body:
        if isinstance(node, ast.Import):
            if any(alias.name == "torch" or alias.name.startswith("torch.") for alias in node.names):
                torch_free = False
                break
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module == "torch" or node.module.startswith("torch."):
                torch_free = False
                break

    return {
        "module": module_name,
        "docstring_summary": summary,
        "public_functions": [functions[name] for name in sorted(functions)],
        "public_classes": sorted(classes),
        "env_switches": _collect_env_switches(tree),
        "torch_free_top_level": torch_free,
    }


def scan_shims_dir(shims_dir: str | Path) -> dict:
    """Scan non-recursive Python files in *shims_dir* without importing them."""
    path = Path(shims_dir)
    if not path.exists() or not path.is_dir():
        raise ValueError(f"invalid shims directory: {path}")
    modules = {}
    for source_path in sorted((item for item in path.glob("*.py") if item.is_file()), key=lambda item: item.name):
        modules[source_path.stem] = extract_shim_info(
            source_path.read_text(encoding="utf-8-sig"), module_name=source_path.stem
        )
    return {"schema_version": 1, "modules": modules}


def validate_expected_modules(manifest: dict, expected_modules: list) -> list[str]:
    """Return sorted missing and unexpected module errors."""
    actual = manifest.get("modules", {}) if isinstance(manifest, dict) else {}
    if not isinstance(actual, dict):
        actual = {}
    expected = {item for item in expected_modules if isinstance(item, str)}
    errors = [f"missing_module:{name}" for name in sorted(expected - set(actual))]
    errors.extend(f"unexpected_module:{name}" for name in sorted(set(actual) - expected))
    return sorted(set(errors))


def _cell(value: str) -> str:
    return value.replace("|", "/")


def render_markdown(manifest: dict) -> str:
    """Render a stable Markdown table from a manifest."""
    if not isinstance(manifest, dict) or not isinstance(manifest.get("modules"), dict):
        raise ValueError("manifest must contain a modules dict")
    modules = manifest["modules"]
    lines = [
        "# Layer B Shim Compatibility Matrix (Generated)",
        f"Module count: {len(modules)}",
        "",
        "| Module | Public functions (signature) | Env switches | Public classes | Torch-free top-level |",
        "|---|---|---|---|---|",
    ]
    for name in sorted(modules):
        info = modules[name]
        functions = "<br>".join(
            f"`{_cell(item.get('signature', ''))}`" for item in info.get("public_functions", [])
        ) or "-"
        env_switches = "<br>".join(f"`{_cell(item)}`" for item in info.get("env_switches", [])) or "-"
        classes = "<br>".join(f"`{_cell(item)}`" for item in info.get("public_classes", [])) or "-"
        torch_free = "yes" if info.get("torch_free_top_level") else "no"
        cells = [f"`{name}`", functions, env_switches, classes, torch_free]
        lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    return "\n".join(lines) + "\n"


def manifest_sha256(manifest: dict) -> str:
    payload = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def check_markdown_text(actual_text: str, expected_text: str) -> dict:
    actual_bytes = actual_text.encode("utf-8")
    expected_bytes = expected_text.encode("utf-8")
    return {
        "ok": actual_text == expected_text,
        "expected_bytes": len(expected_bytes),
        "actual_bytes": len(actual_bytes),
        "actual_sha256": hashlib.sha256(actual_bytes).hexdigest(),
        "expected_sha256": hashlib.sha256(expected_bytes).hexdigest(),
    }


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shims-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "python" / "cuda_a770" / "shims",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--write", type=Path, metavar="MD_PATH")
    modes.add_argument("--check", type=Path, metavar="MD_PATH")
    modes.add_argument("--json", action="store_true")
    parser.add_argument("--expect-modules", metavar="M1,M2,...")
    args = parser.parse_args(argv)
    try:
        manifest = scan_shims_dir(args.shims_dir)
        if args.expect_modules is not None:
            expected = [item for item in args.expect_modules.split(",") if item]
            errors = validate_expected_modules(manifest, expected)
            if errors:
                print(f"layer_b_matrix_expected_modules_error count={len(errors)}", file=sys.stderr)
                return 3
        if args.json:
            print(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False))
            return 0
        rendered = render_markdown(manifest)
        if args.write is not None:
            _atomic_write(args.write, rendered)
            return 0
        if args.check is not None:
            if not args.check.exists() or not args.check.is_file():
                print(f"layer_b_matrix_missing:{args.check}", file=sys.stderr)
                return 2
            actual = args.check.read_text(encoding="utf-8")
            result = check_markdown_text(actual, rendered)
            if result["ok"]:
                print("layer_b_matrix_check_ok")
                return 0
            print(
                "layer_b_matrix_stale "
                f"expected_bytes={result['expected_bytes']} actual_bytes={result['actual_bytes']} "
                f"expected_sha256={result['expected_sha256'][:12]} actual_sha256={result['actual_sha256'][:12]}",
                file=sys.stderr,
            )
            return 2
        sys.stdout.write(rendered)
        return 0
    except (OSError, TypeError, ValueError) as exc:
        print(f"layer_b_matrix_input_error:{type(exc).__name__}:{exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
