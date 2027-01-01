r"""Read-only XLUDA deployment audit for installation checks and CI.

On the reference Windows installation all six cli\*.cmd files were ASCII
without BOM and used CRLF exclusively (cuda-a770-run.cmd had three CRLFs).
deploy-terminal.ps1 also writes CRLF explicitly. A bare LF is an error.
Offsets are zero-based byte positions and lines start at one. Each file
contributes at most one encoding error and one newline error, located at
the first offending byte of each kind. The CLI report gives the total
number of bare LFs in bare_lf_count and every affected line number by
file in bare_lf_lines. The System32 check in wrappers is a same-line
string heuristic. No wrapper, profile, or DLL is executed or loaded.

The literal markers below match both the installed Windows PowerShell
profile and deploy-terminal.ps1. Every literal occurrence counts, even
inside comments. Only the block body is searched for cuda-a770 or
cuda_a770, ignoring case. A missing hint is a warning.
block_lines excludes markers and leading and trailing line breaks.

PATH comparison is lexical, using Windows separators, case folding and
%LOCALAPPDATA% / %USERPROFILE% expansion. Empty entries are ignored.
Double-quote a whole entry to preserve a semicolon in its directory name.
Only the CLI belongs on the user PATH. A bare install root is suspicious
even without a filesystem lookup.
The bin subtree is always forbidden. Other forbidden path components are
scoped to the installation so unrelated SDKs do not produce findings.
System32 probes only the specified names. must_absent_names accepts one
filename or an iterable of filenames. Even an empty file is a conflict.
A missing directory is allowed by default for offline checks. Use
allow_missing_dir=False to require it.

Run with Python 3.13 from the repository root

    python -B scripts/check_system32_isolation.py --cli-dir D:\stage\cli --json
    python -B scripts/check_system32_isolation.py --install-root D:\stage ^
        --user-path "D:\stage\cli" --profile-path D:\profile.ps1 --require-installed
    python -B scripts/check_system32_isolation.py --install-root D:\stage ^
        --system32-dir D:\fixture\System32 --json

The default root is %LOCALAPPDATA%\cuda-a770. Omitted PATH and profile
inputs are skipped. --cli-dir selects a standalone directory and skips
System32 unless --system32-dir is given. --require-installed requires a
wrapper and, for a supplied profile, a marker block. Override delimiters
with --begin-marker and --end-marker. Profiles may be UTF-8 or BOM-tagged
UTF-16, up to 1 MiB. --json emits one object with ok, checks and summary.
Exit status is 0 on success or 2 on errors. Warnings do not fail the audit.

Run the CPU-only tests from the repository root with this command.
Append -k test_boundary_ to select the five boundary tests. The full
suite also prints a read-only installation report with user PATH skipped.

    python -B -X utf8 -m unittest discover -s tests\runtime_reliability ^
        -p "test_check_system32_isolation.py" -v

For fixed markers and patterns, work is linear in input bytes plus
O(F log F) for sorting F wrapper names and O(D) named DLL probes.
Each wrapper read is bounded to 256 KiB plus one lookahead byte. Line
scanning uses linear space per wrapper and the report retains one line
number per bare LF. Profile and PATH processing use linear space.
"""

import argparse
import codecs
import json
import ntpath
import os
from pathlib import Path
import re


BEGIN_MARKER = "# >>> cuda-a770 >>>"
END_MARKER = "# <<< cuda-a770 <<<"
SYSTEM32 = r"C:\Windows\System32"
MAX_CMD_BYTES = 256 * 1024
_MAX_PROFILE_BYTES = 1024 * 1024
_WRITE_COMMAND = re.compile(rb"\b(?:copy|del|move)[ \t]")
_PATH_VARIABLE = re.compile(r"%(LOCALAPPDATA|USERPROFILE)%", re.IGNORECASE)
# Only a complete quoted field can contain a semicolon. An unmatched quote
# falls back to the next separator so it cannot hide later entries.
_PATH_ENTRY = re.compile(r'\s*("[^"]*"|[^;]*)\s*(?:;|\Z)')


def _inspect_wrapper(name, data):
    issues = []
    bare_lf_lines = []
    first_lf_offset = None
    writes = []
    non_ascii = re.search(rb"[\x80-\xff]", data)
    end = 0
    for number, line in enumerate(data.lower().splitlines(keepends=True), 1):
        end += len(line)
        if non_ascii and non_ascii.start() < end:
            issues.append({"code": "NON_ASCII_CMD", "file": name,
                           "offset": non_ascii.start(), "line": number})
            non_ascii = None
        if line.endswith(b"\n") and not line.endswith(b"\r\n"):
            if first_lf_offset is None:
                first_lf_offset = end - 1
            bare_lf_lines.append(number)
        if b"system32" not in line:
            continue
        if _WRITE_COMMAND.search(line) or (b">" in line and re.search(rb"\becho\b", line)):
            writes.append({"code": "SYSTEM32_WRITE_COMMAND", "file": name, "line": number})

    if first_lf_offset is not None:
        issues.append({"code": "BARE_LF_LINE_ENDING", "file": name,
                       "offset": first_lf_offset, "line": bare_lf_lines[0]})
    issues.extend(writes)
    return issues, bare_lf_lines


def check_cli_wrappers(cli_dir) -> dict:
    """Inspect direct .cmd children, counting oversized or unreadable candidates too."""
    cli_dir = os.fsdecode(cli_dir)
    issues = []
    files = []
    bare_lf_lines = {}
    try:
        with os.scandir(cli_dir) as entries:
            for entry in entries:
                if not entry.name.lower().endswith(".cmd"):
                    continue
                try:
                    if entry.is_file():
                        files.append(entry.name)
                except OSError:
                    issues.append({"code": "CMD_READ_ERROR", "file": entry.name})
    except (FileNotFoundError, NotADirectoryError):
        issues.append({"code": "CLI_DIR_MISSING"})
    except (OSError, ValueError):
        issues.append({"code": "CLI_DIR_READ_ERROR"})

    files.sort(key=lambda name: (name.casefold(), name))
    for name in files:
        try:
            with open(os.path.join(cli_dir, name), "rb") as stream:
                data = stream.read(MAX_CMD_BYTES + 1)
        except (OSError, ValueError):
            issues.append({"code": "CMD_READ_ERROR", "file": name})
            continue
        if len(data) > MAX_CMD_BYTES:
            issues.append({"code": "CMD_TOO_LARGE", "file": name})
            continue
        findings, lines = _inspect_wrapper(name, data)
        issues.extend(findings)
        if lines:
            bare_lf_lines[name] = lines

    return {"ok": not issues, "checked_files": len(files), "files": files,
            "bare_lf_count": sum(map(len, bare_lf_lines.values())), "bare_lf_lines": bare_lf_lines,
            "issues": issues, "warnings": []}


def check_profile_block(profile_text: str, begin_marker: str = BEGIN_MARKER,
                        end_marker: str = END_MARKER, require_present: bool = False) -> dict:
    """Count exact marker strings before inspecting a unique, ordered pair."""
    begin_count = profile_text.count(begin_marker) if begin_marker else 0
    end_count = profile_text.count(end_marker) if end_marker else 0
    issues = []
    warnings = []
    state = "broken"
    block_lines = 0
    if not begin_marker or not end_marker or begin_marker == end_marker:
        issues.append({"code": "PROFILE_INVALID_MARKERS"})
    elif begin_count == end_count == 0:
        if require_present:
            issues.append({"code": "PROFILE_BLOCK_MISSING"})
        else:
            state = "not_installed"
    elif begin_count > 1 or end_count > 1:
        issues.append({"code": "PROFILE_DUPLICATE_MARKERS"})
    else:
        start = profile_text.find(begin_marker) + len(begin_marker)
        stop = profile_text.find(end_marker)
        if not begin_count or not end_count or start > stop:
            issues.append({"code": "PROFILE_UNBALANCED_MARKERS"})
        else:
            state = "active"
            body = profile_text[start:stop].strip("\r\n")
            block_lines = len(body.splitlines())
            if not re.search(r"cuda[-_]a770", body, re.IGNORECASE):
                warnings.append({"code": "PROFILE_EMPTY_BLOCK"})

    return {"ok": not issues, "state": state, "begin_count": begin_count,
            "end_count": end_count, "block_lines": block_lines,
            "issues": issues, "warnings": warnings}


def _unquote(entry):
    return entry.strip().strip("\"'").strip()


def check_path_entries(user_path: str, expected_cli_dir,
                       forbidden_patterns=(r"\bin", "oneapi"), *, env=None) -> dict:
    """Compare normalized entries and retain their unexpanded spelling for diagnostics."""
    if env is None:
        env = {name: os.environ.get(name, "%" + name + "%")
               for name in ("LOCALAPPDATA", "USERPROFILE")}
    variables = {name.upper(): value for name, value in env.items()}

    def expand(match):
        return variables.get(match[1].upper(), match[0])

    def normalize(entry):
        return ntpath.normpath(_PATH_VARIABLE.sub(expand, entry)).casefold()

    expected = normalize(_unquote(os.fsdecode(expected_cli_dir)))
    root = ntpath.dirname(expected) if ntpath.basename(expected) == "cli" else ""
    root_prefix = "\\" + root + "\\" if root else ""
    patterns = [p.replace("/", "\\").strip("\\").casefold() for p in forbidden_patterns]
    occurrences = 0
    bin_on_path = []
    cuda_entries = []
    issues = []
    for match in _PATH_ENTRY.finditer(user_path):
        entry = _unquote(match[1])
        if not entry:
            continue
        path = normalize(entry)
        if path == expected:
            occurrences += 1
        # Delimit both ends so the same comparison works for bin and bin\child.
        padded = "\\" + path + "\\"
        if root_prefix and padded.startswith(root_prefix):
            tail = padded.removeprefix(root_prefix)
        else:
            _, marker, tail = padded.partition("\\cuda-a770\\")
            if not marker and path != expected:
                continue

        cuda_entries.append(entry)
        if tail.startswith("bin\\") or "\\cuda-a770\\bin\\" in padded:
            bin_on_path.append(entry)
            issues.append({"code": "INSTALL_BIN_ON_USER_PATH", "entry": entry})
        elif path != expected:
            if not tail or ntpath.basename(path) == "cuda-a770":
                issues.append({"code": "INSTALL_ROOT_ON_USER_PATH", "entry": entry})
            elif any(p and f"\\{p}\\" in "\\" + tail for p in patterns):
                issues.append({"code": "FORBIDDEN_PATH_ENTRY", "entry": entry})

    if occurrences == 0:
        issues.append({"code": "CLI_MISSING_IN_PATH"})
    elif occurrences > 1:
        issues.append({"code": "DUPLICATE_CLI_IN_PATH"})
    return {"ok": not issues, "cli_occurrences": occurrences, "bin_on_path": bin_on_path,
            "cuda_entries": cuda_entries, "issues": issues, "warnings": []}


def check_system32_isolation(system32_dir, *, must_absent_names=("nvcuda.dll", "cudart64_12.dll"),
                             allow_missing_dir=True) -> dict:
    """Probe individual file names without enumerating or modifying the directory."""
    system32_dir = os.fsdecode(system32_dir)
    if isinstance(must_absent_names, (str, bytes, os.PathLike)):
        must_absent_names = (must_absent_names,)
    names = [os.fsdecode(name) for name in must_absent_names]
    exists = os.path.isdir(system32_dir)
    conflicts = []
    issues = []
    if not exists:
        if os.path.exists(system32_dir):
            issues.append({"code": "SYSTEM32_NOT_DIRECTORY"})
        elif not allow_missing_dir:
            issues.append({"code": "SYSTEM32_DIR_MISSING"})
    for name in names:
        if (not name or name in (".", "..") or ntpath.basename(name) != name
                or "\0" in name or ":" in name):
            issues.append({"code": "INVALID_DLL_NAME", "file": name})
        elif exists and os.path.exists(os.path.join(system32_dir, name)):
            conflicts.append(name)
            issues.append({"code": "SYSTEM32_DLL_CONFLICT", "file": name})
    return {"ok": not issues, "present_conflicts": conflicts, "checked_names": names,
            "system32_exists": exists, "issues": issues, "warnings": []}


def _report(checks):
    ran = [check for check in checks.values() if not check.get("skipped")]
    return {
        "ok": all(check["ok"] for check in ran),
        "checks": checks,
        "summary": {
            "total_issues": sum(len(check["issues"]) for check in ran),
            "total_warnings": sum(len(check["warnings"]) for check in ran),
        },
    }


def audit_install(*, install_root=None, user_path=None, profile_text=None, system32_dir=SYSTEM32,
                  begin_marker=BEGIN_MARKER, end_marker=END_MARKER, require_installed=False,
                  cli_dir=None) -> dict:
    """Run the supplied checks without reading the process PATH or sourcing a profile."""
    if cli_dir is None:
        if install_root is None:
            local = os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local"
            install_root = Path(local) / "cuda-a770"
        cli_dir = Path(os.fsdecode(install_root)) / "cli"
    cli = check_cli_wrappers(cli_dir)
    if require_installed and cli["ok"] and not cli["checked_files"]:
        cli["issues"].append({"code": "CLI_WRAPPERS_MISSING"})
        cli["ok"] = False
    checks = {
        "cli": cli,
        "profile": ({"skipped": True} if profile_text is None else
                    check_profile_block(profile_text, begin_marker, end_marker, require_installed)),
        "path": ({"skipped": True} if user_path is None else check_path_entries(user_path, cli_dir)),
        "system32": ({"skipped": True} if system32_dir is None else
                     check_system32_isolation(system32_dir)),
    }
    return _report(checks)


def _read_profile(path):
    with open(path, "rb") as stream:
        data = stream.read(_MAX_PROFILE_BYTES + 1)
    if len(data) > _MAX_PROFILE_BYTES:
        raise ValueError("Profile exceeds 1 MiB")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def _print_summary(report):
    summary = report["summary"]
    status = "通过" if report["ok"] else "未通过"
    print(f"XLUDA 隔离审计{status}，错误 {summary['total_issues']}，警告 {summary['total_warnings']}")
    for name, check in report["checks"].items():
        if check.get("skipped"):
            print(f"  {name}  已跳过")
            continue
        details = []
        for item in check["issues"] + check["warnings"]:
            detail = item["code"]
            if "file" in item:
                detail += f" {item['file']}"
            if "line" in item:
                detail += f" 第 {item['line']} 行"
            if "offset" in item:
                detail += f" 字节偏移 {item['offset']}"
            details.append(detail)
        print(f"  {name}  " + ("，".join(details) or "通过"))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="只读检查 XLUDA 部署隔离性")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--install-root", help="安装根目录")
    target.add_argument("--cli-dir", help="直接检查包装器目录，默认跳过 System32")
    parser.add_argument("--system32-dir", help="指定要检查的 System32 目录")
    parser.add_argument("--user-path", help="分号分隔的用户 PATH")
    parser.add_argument("--profile-path", help="PowerShell 配置文件，UTF-8 或带 BOM 的 UTF-16，最多 1 MiB")
    parser.add_argument("--begin-marker", default=BEGIN_MARKER)
    parser.add_argument("--end-marker", default=END_MARKER)
    parser.add_argument("--require-installed", action="store_true", help="要求存在包装器及所提供配置中的标记块")
    parser.add_argument("--json", action="store_true", help="输出 JSON 报告")
    args = parser.parse_args(argv)

    system32_dir = args.system32_dir
    if system32_dir is None and args.cli_dir is None:
        system32_dir = SYSTEM32
    profile_text = None
    if args.profile_path is not None:
        try:
            profile_text = _read_profile(args.profile_path)
        except (OSError, ValueError):
            pass  # Preserve the other checks and report the read failure below.
    report = audit_install(install_root=args.install_root, cli_dir=args.cli_dir,
                           system32_dir=system32_dir, user_path=args.user_path,
                           profile_text=profile_text, begin_marker=args.begin_marker,
                           end_marker=args.end_marker, require_installed=args.require_installed)
    if args.profile_path is not None and profile_text is None:
        report["checks"]["profile"] = {
            "ok": False, "state": "broken", "issues": [{"code": "PROFILE_READ_ERROR"}],
            "warnings": [], "begin_count": 0, "end_count": 0, "block_lines": 0,
        }
        report = _report(report["checks"])

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_summary(report)
    return 0 if report["ok"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
