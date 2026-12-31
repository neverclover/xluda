r"""ROADMAP.md Phase 0 P0.6: offline preflight for a driver-only Windows PATH.

Build a child-process environment without uninstalling oneAPI. No function
starts a process, changes the parent environment or searches the host. Only
build_env_isolation_audit calls user-supplied filesystem functions.

Public API (all paths and filenames are strings)
    looks_like_compiler_dir(path) -> bool
        Recognize toolchain directories by Windows path components.
    is_compiler_path_entry(entry, compiler_names=DEFAULT_COMPILER_NAMES,
                           dir_entries=()) -> bool
        Also match executable basenames in an explicit directory listing.
    is_oneapi_lib_include_dir(path) -> bool
        Identify oneAPI compiler, MKL, DPC++ and ocloc components.
    build_isolated_env(base_env, *, bin_dir, compiler_names=DEFAULT_COMPILER_NAMES,
                       dir_snapshot=None, nonexistent_clangxx=DEFAULT_CLANGXX,
                       preserve_temp=False, path_sep=";") -> dict
        Prepend the deployed DLL directory once, subject to the same PATH
        filtering. Keep SystemRoot (default C:\Windows), its descendants and
        all paths containing "system32". Filter LIB and INCLUDE, override the
        NVRTC Clang path and default TEMP/TMP to G:\xluda-esimd\tmp. Set
        preserve_temp to keep existing temporary directories. A missing or
        empty PATH starts with only bin_dir, which can itself be filtered out.
        Other variables are copied unchanged.
    audit_isolated_env(env, dir_snapshot, *, path_sep=";") -> dict
        Report PATH entries, reachable executables and NVRTC configuration.
        A snapshot maps directory names to iterables of filenames. Missing
        entries supply no filenames. Use a complete snapshot for verification.
        ok requires no listed compilers and a nonempty NVRTC override.
        fallback_forced only checks that override's basename. NVRTC can also
        try fixed installation paths or other overrides at runtime.
    build_env_isolation_audit(env, probe_fs, listdir=None, *, path_sep=";") -> dict
        Supply listdir(directory) or probe_fs(full_windows_executable_path).
    build_verification_commands(base_cmd, extra_steps=None) -> list[dict]
        Return quick_140_gate with "--quick" appended to base_cmd, followed
        by extra steps with name and argv fields. No command is executed.

Use the same nonempty path_sep to build and audit PATH. It defaults to the
Windows semicolon. For offline snapshots, ":" also supports absolute drive
paths such as C:\Tools:D:\SDK. LIB and INCLUDE always use semicolons. Empty
entries are skipped. Comparisons ignore case, slash direction and trailing
separators. Equivalent snapshot keys contribute their combined filenames.
For repeatable builds and audits, supply reusable lists instead of iterators.

Invalid types raise TypeError, invalid values or incomplete steps raise
ValueError. Auditing an empty PATH checks zero directories. Auditing an
environment without PATH raises KeyError. Callback errors propagate.

Example with a custom separator and a caller-provided snapshot:
    base = {"PATH": "C:/Tools|D:/CUDA/bin"}
    files = {"C:/app/bin": [], "C:/Tools": [], "d:/cuda/bin/": ["nvcc.exe"]}
    child = build_isolated_env(base, bin_dir="C:/app/bin", dir_snapshot=files, path_sep="|")
    report = audit_isolated_env(child, files, path_sep="|")
    assert report["ok"] and report["path_entries"] == ["C:/app/bin", "C:/Tools"]

CPU-only tests from the repository root:
    python -B -m unittest discover -s tests/runtime_reliability -p "test_driver_only_env_check.py" -v
    Append -k test_boundary_ to run only the five boundary tests.
"""

import ntpath
import re
from collections.abc import Callable, Iterable


DEFAULT_COMPILER_NAMES = (
    "clang++.exe", "clang.exe", "icpx.exe", "icx.exe", "icpx-cl.exe",
    "dpcpp.exe", "cl.exe", "link.exe", "ocloc.exe", "nvcc.exe",
)
DEFAULT_TEMP = r"G:\xluda-esimd\tmp"
DEFAULT_CLANGXX = DEFAULT_TEMP + r"\__nonexistent_clangxx_for_fallback_test.exe"
_NVRTC = "CUDA_A770_NVRTC_CLANGXX"

_COMPILER_DIR = re.compile(
    r"(?:^|/)(?:"
    r"oneapi/compiler(?:/|$)"
    r"|(?:intel/oneapi|oneapi/(?:one)?mkl)/(?:[^/]+/)*bin(?:64)?(?:/|$)"
    r"|compiler/(?:[^/]+/)*(?:bin(?:64)?|lib/clang)$"
    r")"
)
_ONEAPI_COMPONENT = re.compile(r"(?:^|/)oneapi/.*(?:compiler|mkl|dpcpp|ocloc)")


def _string(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{label} must be a string")
    if "\0" in value:
        raise ValueError(f"{label} cannot contain NUL")
    return value


def _path(value: str, label: str = "path") -> str:
    path = _string(value, label).strip().strip('"').strip()
    if not path or ";" in path:
        raise ValueError(f"{label} must be a single nonempty path")
    return path


def _normalize(path: str) -> str:
    return ntpath.normpath(_path(path)).replace("\\", "/").lower()


def _filenames(values: Iterable[str], label: str) -> set[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError(f"{label} must be an iterable of filenames")
    names = set()
    for value in values:
        name = _string(value, label)
        if not name.strip() or ntpath.basename(name) != name:
            raise ValueError(f"{label} must contain nonempty basenames")
        names.add(name.lower())
    return names


def looks_like_compiler_dir(path: str) -> bool:
    """Match oneapi/compiler trees, bin or bin64 trees under Intel/oneAPI
    or oneAPI/(one)MKL, and paths under a compiler component ending in
    bin, bin64 or lib/clang. Match whole path components case-insensitively.
    """
    return bool(_COMPILER_DIR.search(_normalize(path)))


def is_compiler_path_entry(
    entry: str,
    compiler_names: Iterable[str] = DEFAULT_COMPILER_NAMES,
    dir_entries: Iterable[str] = (),
) -> bool:
    """Check path patterns and the supplied filenames without disk access."""
    names = _filenames(compiler_names, "compiler_names")
    files = _filenames(dir_entries, "dir_entries")
    return looks_like_compiler_dir(entry) or not names.isdisjoint(files)


def is_oneapi_lib_include_dir(path: str) -> bool:
    """Match a toolchain component anywhere below a oneAPI directory."""
    return bool(_ONEAPI_COMPONENT.search(_normalize(path)))


def _snapshot(dir_snapshot: dict[str, Iterable[str]]) -> dict[str, set[str]]:
    if not isinstance(dir_snapshot, dict):
        raise TypeError("dir_snapshot must map directories to filename iterables")
    files = {}
    for directory, entries in dir_snapshot.items():
        files.setdefault(_normalize(directory), set()).update(
            _filenames(entries, "dir_snapshot entries")
        )
    return files


def _env_copy(env: dict) -> dict:
    """Canonicalize edited Windows names while retaining business variables."""
    if not isinstance(env, dict):
        raise TypeError("env must be a dictionary")
    result = {}
    for key, value in env.items():
        upper = _string(key, "environment name").upper()
        if upper in ("PATH", "LIB", "INCLUDE", "TEMP", "TMP", _NVRTC):
            key = upper
        if key in result:
            raise ValueError(f"duplicate environment variable {key}")
        result[key] = _string(value, key)
    return result


def _split_paths(value: str, path_sep: str) -> list[str]:
    if not _string(path_sep, "path_sep"):
        raise ValueError("path_sep cannot be empty")
    if path_sep != ":":
        return value.split(path_sep)

    # In a colon-separated list, the colon in an absolute drive prefix
    # belongs to the path, including when the entry starts with a quote.
    parts = []
    start = 0
    for colon in re.finditer(":", value):
        part = value[start:colon.start()]
        if re.fullmatch(r'\s*"?\s*[A-Za-z]', part) and value.startswith(
            ("/", "\\"), colon.end()
        ):
            continue
        parts.append(part)
        start = colon.end()
    parts.append(value[start:])
    return parts


def _paths(value: str, path_sep: str) -> list[str]:
    return [_path(p) for p in _split_paths(value, path_sep) if p.strip()]


def build_isolated_env(
    base_env: dict,
    *,
    bin_dir: str,
    compiler_names: Iterable[str] = DEFAULT_COMPILER_NAMES,
    dir_snapshot: dict[str, Iterable[str]] | None = None,
    nonexistent_clangxx: str = DEFAULT_CLANGXX,
    preserve_temp: bool = False,
    path_sep: str = ";",
) -> dict:
    """Return a new environment, filtering only by path and supplied evidence."""
    env = _env_copy(base_env)
    bin_dir = _path(bin_dir, "bin_dir")
    if len(_split_paths(bin_dir, path_sep)) != 1:
        raise ValueError("bin_dir must be a single PATH entry")
    bin_key = _normalize(bin_dir)
    names = _filenames(compiler_names, "compiler_names")
    files = {} if dir_snapshot is None else _snapshot(dir_snapshot)
    if not isinstance(preserve_temp, bool):
        raise TypeError("preserve_temp must be a bool")
    root = next(
        (v for k, v in env.items() if k.upper() == "SYSTEMROOT"), r"C:\Windows"
    )
    roots = (_normalize(root).rstrip("/"), "%systemroot%")

    def keep(directory: str, variable: str) -> bool:
        key = _normalize(directory)
        # Check the literal entry too, before ".." can hide a System32 segment.
        if "system32" in directory.lower() or any(
            key == base or key.startswith(base + "/") for base in roots
        ):
            return True
        if variable != "PATH" and is_oneapi_lib_include_dir(directory):
            return False
        return not is_compiler_path_entry(directory, names, files.get(key, ()))

    for variable in ("PATH", "LIB", "INCLUDE"):
        if variable != "PATH" and variable not in env:
            continue
        separator = path_sep if variable == "PATH" else ";"
        entries = _paths(env.get(variable, ""), separator)
        if variable == "PATH":
            entries = [bin_dir] + [p for p in entries if _normalize(p) != bin_key]
        env[variable] = separator.join(p for p in entries if keep(p, variable))

    env[_NVRTC] = _path(nonexistent_clangxx, "nonexistent_clangxx")
    for variable in ("TEMP", "TMP"):
        if not preserve_temp or variable not in env:
            env[variable] = DEFAULT_TEMP
    return env


def audit_isolated_env(
    env: dict, dir_snapshot: dict[str, Iterable[str]], *, path_sep: str = ";"
) -> dict:
    """Count suspect PATH entries once each and report every compiler found.

    Pattern matches alone contribute to the count but do not imply reachability.
    Executables are reported in DEFAULT_COMPILER_NAMES order and spelling.
    """
    child = _env_copy(env)
    entries = _paths(child["PATH"], path_sep)
    files = _snapshot(dir_snapshot)
    reachable = []
    remaining = 0
    for directory in entries:
        listing = files.get(_normalize(directory), ())
        matches = [exe for exe in DEFAULT_COMPILER_NAMES if exe in listing]
        if matches or looks_like_compiler_dir(directory):
            remaining += 1
        reachable.extend({"dir": directory, "exe": exe} for exe in matches)

    clangxx = child.get(_NVRTC, "").strip().strip('"').strip()
    basename = ntpath.basename(clangxx).lower()
    return {
        "ok": not reachable and bool(clangxx),
        "reachable_compilers": reachable,
        "compiler_dir_count_remaining": remaining,
        "path_entries": entries,
        "nvrtc_clangxx": clangxx,
        "fallback_forced": bool(clangxx) and basename not in ("clang++.exe", "clang.exe"),
    }


def build_env_isolation_audit(
    env: dict,
    probe_fs: Callable[[str], bool],
    listdir: Callable[[str], list[str]] | None = None,
    *,
    path_sep: str = ";",
) -> dict:
    """Audit PATH via one listing per directory or targeted executable probes.

    With listdir, its filenames are authoritative. Otherwise probe_fs must
    return a boolean for each candidate executable in each PATH directory.
    """
    if not callable(probe_fs):
        raise TypeError("probe_fs must be callable")
    if listdir is not None and not callable(listdir):
        raise TypeError("listdir must be callable")
    child = _env_copy(env)
    snapshot = {}
    for directory in _paths(child["PATH"], path_sep):
        key = _normalize(directory)
        if key in snapshot:
            continue
        if listdir is not None:
            snapshot[key] = listdir(directory)
            continue
        found = []
        for name in DEFAULT_COMPILER_NAMES:
            candidate = ntpath.normpath(ntpath.join(directory, name))
            exists = probe_fs(candidate)
            if not isinstance(exists, bool):
                raise TypeError("probe_fs must return a bool")
            if exists:
                found.append(name)
        snapshot[key] = found
    return audit_isolated_env(child, snapshot, path_sep=path_sep)


def _argv(values: list[str], label: str) -> list[str]:
    if not isinstance(values, list):
        raise TypeError(f"{label} must be a list of strings")
    argv = [_string(arg, label) for arg in values]
    if not argv or not argv[0].strip():
        raise ValueError(f"{label} must start with a nonempty executable")
    return argv


def build_verification_commands(
    base_cmd: list[str], extra_steps: list[dict] | None = None
) -> list[dict]:
    """Describe quick_140_gate followed by validated, caller-supplied steps."""
    steps = [{"name": "quick_140_gate", "argv": _argv(base_cmd, "base_cmd") + ["--quick"]}]
    if extra_steps is None:
        return steps
    if not isinstance(extra_steps, list):
        raise TypeError("extra_steps must be a list of step dictionaries")
    for index, step in enumerate(extra_steps):
        label = f"extra_steps[{index}]"
        if not isinstance(step, dict) or "name" not in step or "argv" not in step:
            raise ValueError(f"{label} must contain name and argv")
        if not _string(step["name"], f"{label} name").strip():
            raise ValueError(f"{label} name cannot be empty")
        steps.append({**step, "argv": _argv(step["argv"], f"{label} argv")})
    return steps
