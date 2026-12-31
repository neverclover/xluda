"""Audit CUDA shim source for writes and calls that cross Dynamo boundaries.

ROADMAP Phase 1 P1.5 (torch.compile) and Principle 3 (auditable switches)
keep the shim eager-first. Native torch.xpu and torch.ops.xluda.* handle
compiled work. This check parses source without importing or executing it.

Rules and severities
    DYN001_TENSOR_IS_CUDA_PATCH                 error    Write to any is_cuda attribute.
    DYN002_GLOBAL_DYNAMO_CONFIG_MUTATION        error    Replace or mutate torch._dynamo.config.
    DYN003_MONKEYPATCH_DYNAMO                   error    Overwrite a torch._dynamo member.
    DYN004_BROAD_DYNAMO_DISABLE_DECORATOR       warning  Decorate a function with disable.
    DYN005_SYS_PATH_OR_IMPORT_HOOK_TAMPER       error    Change module-level sys import hooks.
    DYN006_UNSAFE_COMPILE_GLOBAL_DISABLE_CALL   warning  Call torch._dynamo.disable as a module statement.

Public API
    attribute_chain(node: ast.AST) -> list[str] returns a dotted name in root
    order, or [] if any part depends on a call, subscript or other expression.
    is_inside_function(ancestors: list[ast.AST]) -> bool checks for an enclosing
    function, async function or lambda.
    audit_source(source: str, filename: str = "<string>") -> dict returns the
    filename, parse_error, findings, error_count, warning_count and ok. Findings
    are sorted by line, column and rule ID. The line field is one-based for
    both LF and CRLF files. The col field counts UTF-8 bytes from zero and
    distinguishes statements on the same line. Warnings alone leave ok true.
    A syntax error returns ok false, filename, the parse_error text and an
    empty findings list, omitting the two finding counts.
    audit_files(paths: Iterable[Path]) -> dict reads UTF-8 with replacement,
    returns results in path order and counts files, errors and warnings. Each
    parse error counts as one error. Invalid argument types raise TypeError
    and file access errors propagate as OSError subclasses.

The audit matches literal names, including _dynamo.disable for decorators.
DYN001 ignores reads and requires a constant "is_cuda" as the second argument
to setattr. There is no alias resolution, data flow or condition evaluation.
Module-level checks follow control flow through if, with and try blocks.
Function, class and comprehension bodies have separate scopes. Defaults,
decorators, base classes and the first iterable of a comprehension are
checked in the enclosing scope.

Examples from the repository root
    >>> from pathlib import Path
    >>> from tools.dynamo_ast_audit import audit_files, audit_source
    >>> audit_source("def f(t): return t.is_cuda")["ok"]
    True
    >>> audit_source("torch.Tensor.is_cuda = True")["findings"][0]["rule_id"]
    'DYN001_TENSOR_IS_CUDA_PATCH'
    >>> report = audit_files([Path("python/cuda_a770/__init__.py")])
    >>> report["files_scanned"]
    1

Run the complete CPU-only audit suite and the examples from the repository root
    python -B -m unittest discover -s tests/runtime_reliability -p "test_dynamo_ast_audit.py" -v
    python -B -m doctest tools/dynamo_ast_audit.py
"""

import ast
from collections.abc import Iterable, Iterator
from pathlib import Path


_IS_CUDA = "DYN001_TENSOR_IS_CUDA_PATCH"
_CONFIG = "DYN002_GLOBAL_DYNAMO_CONFIG_MUTATION"
_MONKEYPATCH = "DYN003_MONKEYPATCH_DYNAMO"
_DECORATOR = "DYN004_BROAD_DYNAMO_DISABLE_DECORATOR"
_IMPORT_HOOK = "DYN005_SYS_PATH_OR_IMPORT_HOOK_TAMPER"
_DISABLE_CALL = "DYN006_UNSAFE_COMPILE_GLOBAL_DISABLE_CALL"

RULES = {
    _IS_CUDA: "Writing an is_cuda attribute can misrepresent the tensor device.",
    _CONFIG: "Replacing or mutating torch._dynamo.config affects all compilations.",
    _MONKEYPATCH: "Overwriting a torch._dynamo member changes compiler behavior globally.",
    _DECORATOR: "Review the scope of this Dynamo disable decorator.",
    _IMPORT_HOOK: "Changing sys.meta_path or sys.path_hooks at module scope affects imports.",
    _DISABLE_CALL: "Review this standalone torch._dynamo.disable call at module scope.",
}
WARN_RULES = {_DECORATOR, _DISABLE_CALL}

_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
_DYNAMO = ["torch", "_dynamo"]
_DYNAMO_CONFIG = [*_DYNAMO, "config"]
_DYNAMO_DISABLE = [*_DYNAMO, "disable"]
_CONFIG_MUTATORS = {
    "update", "clear", "pop", "popitem", "setdefault",
    "__setitem__", "__delitem__", "__setattr__", "__delattr__",
}
_HOOKS = (["sys", "meta_path"], ["sys", "path_hooks"])


def attribute_chain(node: ast.AST) -> list[str]:
    """Return the complete Name-rooted chain or [] for a computed base."""
    if not isinstance(node, ast.AST):
        raise TypeError("node must be an ast.AST instance")
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return []
    parts.append(node.id)
    parts.reverse()
    return parts


def is_inside_function(ancestors: list[ast.AST]) -> bool:
    """Check an enclosing node stack, excluding the current node."""
    if not isinstance(ancestors, (list, tuple)) or not all(
        isinstance(parent, ast.AST) for parent in ancestors
    ):
        raise TypeError("ancestors must be a list or tuple of AST nodes")
    return any(isinstance(parent, _FUNCTIONS) for parent in ancestors)


def _enters_scope(parent: ast.AST, child: ast.AST, ancestors: tuple[ast.AST, ...]) -> bool:
    """Identify child expressions and statements evaluated in a new scope."""
    if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        # Only body statements enter the new scope. Defaults, decorators and
        # base classes are evaluated where the definition appears.
        return isinstance(child, ast.stmt)
    if isinstance(parent, ast.Lambda):
        return child is parent.body
    if isinstance(parent, _COMPREHENSIONS):
        # Decide scope for each generator clause at its children below.
        return not isinstance(child, ast.comprehension)
    if isinstance(parent, ast.comprehension):
        # Only the first iterable is evaluated in the enclosing scope.
        return parent is not ancestors[-1].generators[0] or child is not parent.iter
    return False


def _walk(tree: ast.AST) -> Iterator[tuple[ast.AST, tuple[ast.AST, ...], int]]:
    """Track nesting in function, class and comprehension bodies during DFS."""
    stack = [(tree, (), 0)]
    while stack:
        node, ancestors, depth = stack.pop()
        yield node, ancestors, depth
        parents = (*ancestors, node)
        for child in ast.iter_child_nodes(node):
            child_depth = depth + _enters_scope(node, child, ancestors)
            stack.append((child, parents, child_depth))


def _is_assignment(ancestors: tuple[ast.AST, ...]) -> bool:
    # Unpacking may put several containers between a Store and its assignment.
    for parent in reversed(ancestors):
        if not isinstance(parent, (ast.Tuple, ast.List, ast.Starred)):
            return isinstance(parent, (ast.Assign, ast.AnnAssign, ast.AugAssign))
    return False


def _write_rules(target: ast.Attribute, module_level: bool) -> Iterator[str]:
    if target.attr == "is_cuda":
        yield _IS_CUDA
    chain = attribute_chain(target)
    if chain[:3] == _DYNAMO_CONFIG:
        yield _CONFIG
    elif len(chain) == 3 and chain[:2] == _DYNAMO:
        yield _MONKEYPATCH
    elif module_level and chain in _HOOKS:
        yield _IMPORT_HOOK


def _call_rules(call: ast.Call, module_level: bool, standalone: bool) -> Iterator[str]:
    func = attribute_chain(call.func)
    if not func:
        return
    if func in (["setattr"], ["builtins", "setattr"]) and len(call.args) >= 2:
        receiver, name = call.args[:2]
        if isinstance(name, ast.Constant) and name.value == "is_cuda":
            yield _IS_CUDA
        chain = attribute_chain(receiver)
        if chain == _DYNAMO_CONFIG:
            yield _CONFIG
        elif chain == _DYNAMO:
            yield _MONKEYPATCH
        return

    owner, method = func[:-1], func[-1]
    if owner == _DYNAMO_CONFIG and method in _CONFIG_MUTATORS:
        yield _CONFIG
    elif module_level and owner in _HOOKS and method in ("append", "insert"):
        yield _IMPORT_HOOK
    elif module_level and standalone and func == _DYNAMO_DISABLE:
        yield _DISABLE_CALL


def _matches(tree: ast.Module) -> Iterator[tuple[ast.AST, str]]:
    for node, ancestors, depth in _walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                func = decorator.func if isinstance(decorator, ast.Call) else decorator
                if attribute_chain(func) in (_DYNAMO_DISABLE, ["_dynamo", "disable"]):
                    yield decorator, _DECORATOR

        if isinstance(node, ast.Attribute):
            if not isinstance(node.ctx, ast.Store) or not _is_assignment(ancestors):
                continue
        elif not isinstance(node, ast.Call):
            continue

        module_level = depth == 0
        if isinstance(node, ast.Call):
            standalone = isinstance(ancestors[-1], ast.Expr)
            rules = _call_rules(node, module_level, standalone)
        else:
            rules = _write_rules(node, module_level)
        for rule in rules:
            yield node, rule


def audit_source(source: str, filename: str = "<string>") -> dict:
    """Report matching AST nodes, preserving syntax errors as file diagnostics."""
    if not isinstance(source, str):
        raise TypeError("source must be a string")
    if not isinstance(filename, str):
        raise TypeError("filename must be a string")
    try:
        tree = ast.parse(source, filename=filename)
    except SyntaxError as exc:
        return {"ok": False, "parse_error": str(exc), "filename": filename, "findings": []}

    findings = [
        {
            "rule_id": rule,
            "severity": "warning" if rule in WARN_RULES else "error",
            "line": node.lineno,
            "col": node.col_offset,
            "message": RULES[rule],
        }
        for node, rule in _matches(tree)
    ]
    findings.sort(key=lambda item: (item["line"], item["col"], item["rule_id"]))
    errors = sum(item["severity"] == "error" for item in findings)
    return {
        "ok": errors == 0,
        "filename": filename,
        "parse_error": None,
        "findings": findings,
        "error_count": errors,
        "warning_count": len(findings) - errors,
    }


def audit_files(paths: Iterable[Path]) -> dict:
    """Audit each input path and count a parse failure once for that file."""
    if isinstance(paths, (str, bytes)) or not isinstance(paths, Iterable):
        raise TypeError("paths must be an iterable of pathlib.Path objects")
    results = []
    for path in paths:
        if not isinstance(path, Path):
            raise TypeError("each path must be a pathlib.Path object")
        source = path.read_text(encoding="utf-8", errors="replace")
        results.append(audit_source(source, filename=str(path)))

    results.sort(key=lambda result: result["filename"])
    files_ok = sum(result["ok"] for result in results)
    return {
        "files_scanned": len(results),
        "files_ok": files_ok,
        "files_with_errors": len(results) - files_ok,
        "total_errors": sum(
            1 if result["parse_error"] is not None else result["error_count"]
            for result in results
        ),
        "total_warnings": sum(result.get("warning_count", 0) for result in results),
        "results": results,
    }
