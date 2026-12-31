"""合并前检查分支的文件范围、删除操作和 unified diff 中的高风险改动。

默认基线为本分支起点 14d5315。允许清单按仓库相对路径精确匹配，默认要求
全部交付并禁止删除。Git 模式只读，分别审查基线到 HEAD、暂存区和工作区，
包括未跟踪的普通文本文件。重命名按删除和新增处理。补丁模式完全离线，
只审查补丁中可见的路径与文本。二进制文件只检查路径和删除状态。

规则表
    SEC001_TOKEN_PATTERN         错误  新增疑似令牌、私钥头或带引号的长凭据
    SEC002_SENSITIVE_FILENAME    错误  敏感文件名，每个文件只报一次
    TST001_ASSERT_REMOVED        警告  测试中删除含 assert 的行
    TST002_TRIVIAL_OR_SKIP_ADDED 错误  测试中新增恒真断言或跳过装饰器
    SHL001_DANGEROUS_CMD         错误  新增强制推送或按映像名终止 Codex 的命令

用法
    python -B scripts/worktree_diff_guard.py --repo . --base main --allowed src/a.py,tests/test_a.py
    python -B scripts/worktree_diff_guard.py --patch-file change.diff --allowed src/a.py --allowed tests/test_a.py

在 Python 中可直接采集改动并审查
    changed_files, deleted_files, patch_text = collect_git_patch(".", "main")
    report = audit_diff(changed_files, ["src/a.py"], patch_text, deleted_files=deleted_files)

采集结果包含排序去重的变更路径、删除路径及合并后的补丁文本。各阶段的
补丁分别保留，同一行在暂存后又被撤销时也能审查。原始补丁未脱敏，请勿打印。

在仓库根目录运行纯 CPU 测试
    python -B -m unittest discover -s tests/runtime_reliability -p "test_worktree_diff_guard.py" -v
    追加 -k BoundaryTests 可单独运行边界测试。安装了 Git 时，集成测试会在
    TEMP 下的 RC40_DIFF_SECURITY_GUARD 目录内创建独立临时仓库，结束后清理。

标准输出为 JSON。所有范围检查通过且没有错误时退出码为 0，否则为 2。
发现项在截断前遮盖匹配的凭据。规则按行匹配，无法识别所有跨行或编码后的内容。
"""

import argparse
import codecs
from difflib import unified_diff
import json
from pathlib import Path
import re
import subprocess


DEFAULT_BASE = "14d531578798e639256851ee18f4d74b9ca02a35"


def normalize_rel(path: str) -> str:
    """Keep parent components visible so traversal cannot match a permitted path."""
    path = path.replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return path


def classify_changed_files(
    changed_files, allowed_files, *, deleted_files=(), allow_deletions: bool = False,
    require_all_allowed: bool = True,
) -> dict:
    changed = {normalize_rel(path) for path in changed_files}
    allowed = {normalize_rel(path) for path in allowed_files}
    forbidden = set() if allow_deletions else {normalize_rel(path) for path in deleted_files}
    outside = changed - allowed
    missing = allowed - changed if require_all_allowed else set()
    return {
        "ok": not (outside or forbidden or missing),
        "normalized_changed": sorted(changed),
        "out_of_scope": sorted(outside),
        "forbidden_deletions": sorted(forbidden),
        "missing_allowed_files": sorted(missing),
    }


def _git_path(raw: str) -> str:
    # Git quotes special characters and may encode UTF-8 bytes as octal escapes.
    if raw.startswith('"') and raw.endswith('"'):
        raw = codecs.escape_decode(raw[1:-1].encode())[0].decode("utf-8", "replace")
    return normalize_rel(raw)


def _diff_destination(line: str) -> str:
    # Git leaves ordinary spaces unquoted. A directory name can itself end
    # in " b", so try the repeated path before splitting on the first " b/".
    same = re.fullmatch(r"diff --git a/(.+) b/\1", line)
    if same:
        return normalize_rel(same[1])
    pair = re.fullmatch(r'diff --git (?:a/.*?|"a/.*?") (b/.*|"b/.*")', line)
    return _git_path(pair[1]).removeprefix("b/") if pair else ""


def _parse_patch(patch_text: str) -> tuple[list[dict], set[str], set[str]]:
    """Keep file metadata even when a change has no textual hunks."""
    records = []
    changed, deleted = set(), set()
    current = old = ""
    remaining = 0
    for number, raw in enumerate(patch_text.split("\n"), 1):
        line = raw.removesuffix("\r")
        if line.startswith("diff --git "):
            remaining = 0
            old = ""
            current = _diff_destination(line)
            if current:
                changed.add(current)
        elif line.startswith("@@"):
            # Inside a hunk, even a complete header lookalike is source text.
            # Count both sides. Context consumes one line on each side.
            span = re.match(r"@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@", line)
            remaining = sum(int(n or 1) for n in span.groups()) if span else 0
        elif line.startswith(" "):
            remaining = max(remaining - 2, 0)
        elif line.startswith("rename from "):
            source = _git_path(line.removeprefix("rename from "))
            changed.add(source)
            deleted.add(source)
        elif line.startswith(("rename to ", "copy to ")):
            current = _git_path(line.split(" to ", 1)[1])
            changed.add(current)
        elif line.startswith("deleted file mode ") and current:
            deleted.add(current)
        elif not remaining and (
            line.startswith(("--- a/", '--- "a/')) or line.partition("\t")[0] == "--- /dev/null"
        ):
            path = _git_path(line[4:].partition("\t")[0])
            old = "" if path == "/dev/null" else path.removeprefix("a/")
            current = old
        elif not remaining and (
            line.startswith(("+++ b/", '+++ "b/')) or line.partition("\t")[0] == "+++ /dev/null"
        ):
            path = _git_path(line[4:].partition("\t")[0])
            if path == "/dev/null":
                current = old or current
                deleted.add(current)
            else:
                current = path.removeprefix("b/")
            changed.add(current)
        elif line.startswith(("+", "-")):
            remaining = max(remaining - 1, 0)
            records.append({
                "file": current,
                "kind": "add" if line[0] == "+" else "del",
                "text": line[1:],
                "lineno_hint": number,
            })
            changed.add(current)
    return records, changed, deleted


def parse_unified_diff(patch_text: str) -> list[dict]:
    """Return changed lines with one-based patch line numbers as hints."""
    return _parse_patch(patch_text)[0]


_PREFIX = "s" + "k" + chr(45)
_PRIVATE_HEADER = "-" * 5 + r"BEGIN [A-Z0-9 ]*" + "PRIVATE" + " KEY" + "-" * 5
_SECRET = re.compile(re.escape(_PREFIX) + r"[0-9a-fA-F]{32,}|" + _PRIVATE_HEADER)
_ASSIGNMENT = re.compile(
    r"""(?i:\b(?:api_key|access_token)\b)['"]?\s*[:=]\s*"""
    r"""(?:"([^"]{20,})"|'([^']{20,})')"""
)
_PLACEHOLDERS = ("fake", "dummy", "placeholder")
_TRIVIAL_TEST = re.compile(
    r"\bassertTrue\s*\(\s*True\s*\)|\bassert\s+True\b|@(?:unittest|pytest\.mark)\.skip\b"
)
_DANGEROUS = re.compile(
    r"\bgit\s+push\s+(?:--force|-f)\b|"
    r"\btaskkill(?:\.exe)?\b(?=.*?/IM\b)(?=.*codex)", re.IGNORECASE
)
_REMOVED = "TST001_ASSERT_REMOVED"


def _redact(text: str) -> tuple[str, bool]:
    """Apply exemptions to individual values, never to the rest of the line."""
    found = False

    def mask_value(match):
        nonlocal found
        value = match[1] or match[2]
        if not any(word in value.lower() for word in _PLACEHOLDERS):
            found = True
        return match[0].replace(value, "<REDACTED>")

    text = _ASSIGNMENT.sub(mask_value, text)
    text, count = _SECRET.subn("<REDACTED>", text)
    return text, found or count > 0


def _sensitive(path: str) -> bool:
    name = path.rsplit("/", 1)[-1].lower()
    return name in {".env", "keys.json", "auth.json", "id_rsa"} or name.startswith(".env.")


def scan_lines(lines: list[dict]) -> dict:
    hits = set()
    for line in lines:
        path = normalize_rel(line["file"])
        if _sensitive(path):
            # A filename finding needs no sample of the file's content.
            hits.add((path, "SEC002_SENSITIVE_FILENAME", ""))
        is_test = path.startswith("tests/") or path.rsplit("/", 1)[-1].startswith("test_")
        text = line["text"]
        if line["kind"] == "del":
            if is_test and "assert" in text:
                hits.add((path, _REMOVED, _redact(text)[0][:120]))
        elif line["kind"] == "add":
            safe_text, has_secret = _redact(text)
            excerpt = safe_text[:120]
            if has_secret:
                hits.add((path, "SEC001_TOKEN_PATTERN", excerpt))
            if is_test and _TRIVIAL_TEST.search(text):
                hits.add((path, "TST002_TRIVIAL_OR_SKIP_ADDED", excerpt))
            if _DANGEROUS.search(text):
                hits.add((path, "SHL001_DANGEROUS_CMD", excerpt))

    findings = [
        {"rule_id": rule, "severity": "warning" if rule == _REMOVED else "error",
         "file": path, "text": excerpt}
        for path, rule, excerpt in sorted(hits)
    ]
    warnings = sum(item["severity"] == "warning" for item in findings)
    errors = len(findings) - warnings
    return {"findings": findings, "error_count": errors, "warning_count": warnings, "ok": errors == 0}


def _audit(changed, allowed, deleted, records, require_all_allowed):
    scope = classify_changed_files(
        changed, allowed, deleted_files=deleted, require_all_allowed=require_all_allowed
    )
    # Mode-only changes, binary files and empty files also require filename checks.
    for path in scope["normalized_changed"]:
        if _sensitive(path):
            records.append({"file": path, "kind": "del", "text": ""})
    scan = scan_lines(records)
    ok = scope["ok"] and scan["ok"]
    summary = (
        f"审查{'通过' if ok else '未通过'}，越界 {len(scope['out_of_scope'])}，"
        f"禁止删除 {len(scope['forbidden_deletions'])}，缺交 {len(scope['missing_allowed_files'])}，"
        f"错误 {scan['error_count']}，警告 {scan['warning_count']}。"
    )
    return {"ok": ok, "scope": scope, "scan": scan, "summary": summary}


def audit_diff(
    changed_files, allowed_files, patch_text: str, *, deleted_files=(),
    require_all_allowed: bool = True,
) -> dict:
    records, changed, deleted = _parse_patch(patch_text)
    changed.update(changed_files)
    deleted.update(deleted_files)
    return _audit(changed, allowed_files, deleted, records, require_all_allowed)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-c", "core.quotePath=false", *args],
        cwd=repo, capture_output=True, check=True,
    )
    return result.stdout.decode("utf-8", "replace")


def _untracked_patch(repo: Path, name: str) -> str:
    """Represent untracked text as a new file without adding it to the index."""
    path = repo / name
    if _sensitive(name) or path.is_symlink() or path.is_dir():
        return ""
    with path.open("rb") as stream:
        if b"\0" in stream.read(8000):
            return ""
        stream.seek(0)
        lines = [raw.decode("utf-8", "replace") for raw in stream]
    destination = "b/" + name
    if any(char in name for char in '\t\r\n"\\'):
        destination = json.dumps(destination, ensure_ascii=False)
    patch = "".join(unified_diff([], lines, fromfile="/dev/null", tofile=destination))
    if patch and not patch.endswith("\n"):
        patch += "\n\\ No newline at end of file\n"
    return patch


def collect_git_patch(
    repo: str | Path, base: str = DEFAULT_BASE,
) -> tuple[list[str], list[str], str]:
    """Return sorted changed files, sorted deleted files and the raw unified diff."""
    repo = Path(repo)
    if not base or base.startswith("-") or ".." in base:
        raise ValueError("Expected one base revision")
    revisions = base + "..HEAD"
    diff = ("diff", "--no-renames", "--no-ext-diff", "--no-textconv", "--no-color",
            "--src-prefix=a/", "--dst-prefix=b/")
    # NUL separators preserve spaces, tabs and non-ASCII names. Disabling rename
    # detection makes removal of the source path visible to the deletion policy.
    names = _git(repo, *diff, "--name-status", "-z", revisions, "--")
    fields = iter(names.removesuffix("\0").split("\0") if names else [])
    changed, deleted = set(), set()
    for status, name in zip(fields, fields, strict=True):
        changed.add(name)
        if status == "D":
            deleted.add(name)

    patches = [_git(repo, *diff, revisions, "--")]
    status_text = _git(repo, "status", "--porcelain", "-z", "--no-renames", "--untracked-files=all")
    staged = unstaged = False
    for entry in status_text.split("\0"):
        if not entry:
            continue
        flags, name = entry[:2], entry[3:]
        changed.add(name)
        if "D" in flags:
            deleted.add(name)
        if flags == "??":
            patches.append(_untracked_patch(repo, name))
        else:
            staged |= flags[0] != " "
            unstaged |= flags[1] != " "

    # Separate diffs preserve additions even if a later edit reverses them.
    if staged:
        patches.append(_git(repo, *diff, "--cached", "HEAD", "--"))
    if unstaged:
        patches.append(_git(repo, *diff, "--"))
    return sorted(changed), sorted(deleted), "".join(patches)


def _audit_repo(repo: Path, base: str, allowed: list[str]) -> dict:
    changed, deleted, patch_text = collect_git_patch(repo, base)
    return audit_diff(changed, allowed, patch_text, deleted_files=deleted)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="检查合并前的文件范围、删除操作和补丁内容")
    parser.add_argument("--repo", type=Path, default=Path("."), help="仓库根目录")
    parser.add_argument("--base", default=DEFAULT_BASE, help="基线提交，默认为 %(default)s")
    parser.add_argument("--allowed", action="append", default=[], help="允许的路径，可重复或用逗号分隔")
    parser.add_argument("--patch-file", type=Path, help="读取本地补丁并跳过 Git")
    args = parser.parse_args(argv)
    allowed = [name.strip() for group in args.allowed for name in group.split(",") if name.strip()]
    try:
        if args.patch_file is not None:
            patch = args.patch_file.read_text(encoding="utf-8-sig", errors="replace")
            report = audit_diff([], allowed, patch)
        else:
            report = _audit_repo(args.repo, args.base, allowed)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        # Never forward Git output or patch text on failure.
        report = {"ok": False, "summary": f"无法读取审查输入（{type(exc).__name__}）。"}
    print(json.dumps(report, indent=2))
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
