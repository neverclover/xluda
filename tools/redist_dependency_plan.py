"""Plan the oneAPI DLLs needed by a prebuilt Windows release.

ROADMAP.md Phase 0 P0.6, deliverables 1/2 and the runtime deployment risk
register. A missing indirect import can cause LoadLibrary to fail with
WinError 126 on a machine without the oneAPI development environment. This
module works entirely on supplied text and names. It never runs dumpbin,
searches PATH, loads DLLs or copies files.

Public API
    parse_dumpbin_dependents(text) -> dict
        Read one or more dumpbin /DEPENDENTS reports. The result has the form
        {"Image.dll": {"direct": ["A.dll"], "delay": ["B.dll"]}}.
        Keep first spelling and order within each section, matching names
        case-insensitively. No direct dependency section gives {}.
    is_known_intel_runtime(dll_name) -> bool
        Recognize Intel runtime families, including the Level Zero loader.
        Non-DLL files such as umf.pdb return False.
    classify_dll(dll_name, *, self_prefixes=DEFAULT_SELF_PREFIXES,
                 extra_excluded=()) -> str
        Return system_api_set, level_zero_loader, intel_runtime, self_project
        or unknown_third_party. Additional exclusions are exact DLL names.
    compute_redist_plan(dependency_map, available_files, *, self_dlls,
                        extra_excluded=(), include_delay=False,
                        self_provided=(), self_prefixes=DEFAULT_SELF_PREFIXES)
        -> dict
        A map can mix direct dependency lists with parsed direct/delay records.
        Each distinct DLL is visited once, even in cycles. extra_excluded
        stops traversal at matching DLLs on both direct and delay edges.
        Project outputs are roots. self_provided adds files already supplied
        elsewhere (e.g. nvcuda.dll or a driver-provided ze_loader.dll) without
        adding roots. Lists in the plan use sorted lowercase basenames.

The plan only covers reported imports. Supply a record for at least one
project root, using [] for a DLL known to have no imports. The walk treats
other unreported nodes as leaves, so include reports for indirect imports
too. File availability says nothing about ABI compatibility or redistribution
rights. Missing required files and unknown external imports block ok.
Delay-loaded calls can fail at first use even when ok is True. Inspect
delay_load_warnings or enable include_delay. Wrong types raise TypeError.
Invalid names, malformed dependency records and missing roots raise ValueError.
Source directories may contain non-DLL files.

Example with a shared runtime and a missing delay-loaded library
    >>> reports = {"core.dll": ["SYCL8.dll"], "sycl8.dll": {"delay": ["umf.dll"]}}
    >>> plan = compute_redist_plan(reports, ["sycl8.dll"], self_dlls=["core.dll"])
    >>> plan["ok"], plan["delay_load_warnings"]
    (True, [{'from': 'sycl8.dll', 'dll': 'umf.dll'}])
    >>> strict = compute_redist_plan(reports, ["sycl8.dll"], self_dlls=["core.dll"],
    ...                              include_delay=True)
    >>> strict["ok"], strict["missing_from_source"]
    (False, ['umf.dll'])

Run the full CPU suite from the repository root with
    python -B -m unittest discover -s tests/runtime_reliability -p "test_redist_dependency_plan.py" -v
Append -k RedistBoundaryTests to run only the boundary and stress tests.
"""

from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
import ntpath
import re


SYSTEM_DLL_EXACT = {
    "kernel32.dll", "kernelbase.dll", "ntdll.dll", "user32.dll", "advapi32.dll",
    "shell32.dll", "ole32.dll", "oleaut32.dll", "ws2_32.dll", "bcrypt.dll",
    "crypt32.dll", "secur32.dll", "version.dll", "winmm.dll", "imm32.dll",
    "gdi32.dll", "shlwapi.dll", "comdlg32.dll", "psapi.dll", "dbghelp.dll",
    "msvcrt.dll", "ucrtbase.dll", "vcruntime140.dll", "vcruntime140_1.dll",
    "msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll", "concrt140.dll",
    "d3d12.dll", "dxgi.dll", "dxcore.dll", "cfgmgr32.dll", "setupapi.dll",
    "powrprof.dll", "iphlpapi.dll", "normaliz.dll", "wldap32.dll",
    "userenv.dll", "profapi.dll",
}
DRIVER_LOADER_DLLS = {"nvcuda.dll", "nvidia-ml.dll"}
KNOWN_INTEL_RUNTIME_PREFIXES = (
    "sycl", "mkl_", "umf", "svml", "libmmd", "libirc", "libifcore",
    "libifport", "ifcore", "libomp", "tbb", "onedal", "dnnl", "mklml",
    "ze_loader",
)
KNOWN_INTEL_RUNTIME_EXACT = {
    "sycl8.dll", "sycl8d.dll", "svml_dispmd.dll", "libmmd.dll", "libircl.dll",
    "libomp.dll", "libomp140.x86_64.dll", "tbb12.dll", "tbbmalloc.dll",
    "dnnl.dll", "umf.dll",
}
DEFAULT_SELF_PREFIXES = (
    "cuda_a770", "cudart64_", "cublas", "cusparse", "cusolver", "nvrtc", "curand",
)


def _basename(value: str, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string, got {type(value).__name__}")
    name = ntpath.basename(value.strip())
    if not name or any(c in name for c in "\0\r\n"):
        raise ValueError(f"{field} must contain a valid filename, got {value!r}")
    return name


def _dll_name(value: str, field: str) -> str:
    name = _basename(value, field).lower()
    if not name.endswith(".dll") or name == ".dll":
        raise ValueError(f"{field} must name a .dll file, got {value!r}")
    return name


def _strings(values: Iterable[str], field: str) -> Iterable[str]:
    if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Iterable):
        raise TypeError(f"{field} must be an iterable of strings, got {type(values).__name__}")
    for value in values:
        if not isinstance(value, str):
            raise TypeError(f"{field} entries must be strings, got {type(value).__name__}")
        if not value.strip():
            raise ValueError(f"{field} entries cannot be empty")
        yield value


def _dll_names(values: Iterable[str], field: str) -> set[str]:
    return {_dll_name(value, field) for value in _strings(values, field)}


def _project_prefixes(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(p.strip().lower() for p in _strings(values, "self_prefixes"))


def is_known_intel_runtime(dll_name: str) -> bool:
    """Match case-insensitive DLL basenames, including the wider libif* family."""
    name = _basename(dll_name, "dll_name").lower()
    return name.endswith(".dll") and (
        name in KNOWN_INTEL_RUNTIME_EXACT
        or name.startswith(KNOWN_INTEL_RUNTIME_PREFIXES)
        or name.startswith("libif")
    )


def _is_system(name: str, excluded: set[str]) -> bool:
    return (
        name in SYSTEM_DLL_EXACT
        or name in excluded
        or name.startswith(("api-ms-win-", "ext-ms-win-"))
    )


def _classify(name: str, prefixes: tuple[str, ...], excluded: set[str]) -> str:
    if _is_system(name, excluded):
        return "system_api_set"
    if name == "ze_loader.dll":
        return "level_zero_loader"
    if is_known_intel_runtime(name):
        return "intel_runtime"
    if name == "nvcuda.dll" or name.startswith(prefixes):
        return "self_project"
    return "unknown_third_party"


def classify_dll(
    dll_name: str,
    *,
    self_prefixes: Iterable[str] = DEFAULT_SELF_PREFIXES,
    extra_excluded: Iterable[str] = (),
) -> str:
    """Classify an import by name without assuming that the file is available."""
    prefixes = _project_prefixes(self_prefixes)
    excluded = _dll_names(extra_excluded, "extra_excluded")
    return _classify(_dll_name(dll_name, "dll_name"), prefixes, excluded)


_DUMP_HEADER = re.compile(r"Dump of file\s+(.+)", re.IGNORECASE)
_DIRECT_HEADER = re.compile(r"Image has the following dependencies\s*:", re.IGNORECASE)
_DELAY_HEADER = re.compile(
    r"(?:Image has the following )?delay[- ]load dependencies\s*:", re.IGNORECASE
)
_LINK_WARNING = re.compile(r"LINK\s*:\s*warning\b", re.IGNORECASE)


def parse_dumpbin_dependents(text: str) -> dict[str, dict[str, list[str]]]:
    """Return {image: {"direct": [...], "delay": [...]}} in report order.

    Each dependency section belongs to the most recent 'Dump of file' image.
    Summary closes the image. Repeated reports merge case-insensitively,
    preserving the first spelling of each image and each import per list.
    Images without a direct dependency header are ignored.
    """
    if not isinstance(text, str):
        raise TypeError("dumpbin text must be a string")

    reports: dict[str, dict[str, list[str]]] = {}
    spellings: dict[str, str] = {}
    seen: set[tuple[str, str, str]] = set()
    image = section = ""
    for number, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        # Banners lack a .dll suffix. "Microsoft " can also start a valid import.
        if not line or _LINK_WARNING.match(line):
            continue
        if header := _DUMP_HEADER.fullmatch(line):
            image = _basename(header[1].strip('"'), f"image at line {number}")
            section = ""
        elif line.lower() == "summary":
            image = section = ""
        elif _DIRECT_HEADER.fullmatch(line):
            if not image:
                raise ValueError(f"dependency header at line {number} lacks 'Dump of file'")
            image = spellings.setdefault(image.lower(), image)
            reports.setdefault(image, {"direct": [], "delay": []})
            section = "direct"
        elif _DELAY_HEADER.fullmatch(line):
            if section:
                section = "delay"
        elif section and line.lower().endswith(".dll"):
            dll = _basename(line, f"import at line {number}")
            key = (image, section, dll.lower())
            if key not in seen:
                reports[image][section].append(dll)
                seen.add(key)
    return reports


def _normalize_map(dependency_map: dict) -> dict[str, tuple[set[str], set[str]]]:
    """Merge aliases of the same image without losing edges from either report."""
    if not isinstance(dependency_map, Mapping):
        raise TypeError("dependency_map must map DLL names to dependency records or lists")
    graph = {}
    for image, record in dependency_map.items():
        name = _dll_name(image, "dependency_map image")
        direct, delay = graph.setdefault(name, (set(), set()))
        if isinstance(record, Mapping):
            if not record or record.keys() - {"direct", "delay"}:
                raise ValueError(f"{image} must specify 'direct' and/or 'delay' dependencies")
            delay.update(_dll_names(record.get("delay", ()), f"{image}.delay"))
            record = record.get("direct", ())
        direct.update(_dll_names(record, f"{image}.direct"))
    return graph


def compute_redist_plan(
    dependency_map: dict,
    available_files: Iterable[str],
    *,
    self_dlls: Iterable[str],
    extra_excluded: Iterable[str] = (),
    include_delay: bool = False,
    self_provided: Iterable[str] = (),
    self_prefixes: Iterable[str] = DEFAULT_SELF_PREFIXES,
) -> dict:
    """Walk reported imports breadth first from all self_dlls.

    bundled_intel_runtime lists the planned copies, including files still
    missing from the source. A reachable ze_loader.dll is tracked separately.
    runtime_details records the source and packaging category of each.
    Both kinds are traversed even when missing or already provided. System
    imports (including extra_excluded) and unknown imports stop traversal.
    Unknown imports require review even if present in available_files.

    delay_load_warnings records non-system delay edges from visited images.
    delay_load_missing_warnings is the subset absent from all supplied names.
    A delay-loaded DLL can still fail at call time. By default these edges
    alone do not affect the closure or ok. include_delay=True follows them
    like direct imports, retaining the warnings for inspection.
    """
    if not isinstance(include_delay, bool):
        raise TypeError("include_delay must be a bool")
    roots = _dll_names(self_dlls, "self_dlls")
    if not roots:
        raise ValueError("self_dlls must contain at least one root DLL")
    supplied = _dll_names(self_provided, "self_provided")
    available_names = {
        _basename(file, "available_files").lower()
        for file in _strings(available_files, "available_files")
    } | roots | supplied
    excluded = _dll_names(extra_excluded, "extra_excluded")
    prefixes = _project_prefixes(self_prefixes)
    graph = _normalize_map(dependency_map)
    if roots.isdisjoint(graph):
        raise ValueError("dependency_map has no report for any DLL in self_dlls")

    pending = deque(roots)
    visited = set()
    groups = defaultdict(set)
    delay_edges = set()
    while pending:
        name = pending.popleft()
        if name in visited:
            continue
        visited.add(name)
        kind = _classify(name, prefixes, excluded)
        # A project can ship arbitrarily named roots and its own driver shims.
        if kind != "system_api_set" and (
            name in roots or (name in DRIVER_LOADER_DLLS and name in supplied)
        ):
            kind = "self_project"
        groups[kind].add(name)
        if kind in ("system_api_set", "unknown_third_party"):
            continue

        direct, delay = graph.get(name, ((), ()))
        pending.extend(direct)
        for dll in delay:
            if not _is_system(dll, excluded):
                delay_edges.add((name, dll))
            if include_delay:
                pending.append(dll)

    intel = groups["intel_runtime"]
    loaders = groups["level_zero_loader"]
    project = groups["self_project"]
    unknown = groups["unknown_third_party"]
    system = groups["system_api_set"]
    missing = (intel | loaders | project) - available_names
    warnings = [{"from": parent, "dll": dll} for parent, dll in sorted(delay_edges)]
    return {
        "bundled_intel_runtime": sorted(intel - supplied),
        "level_zero_loader_needed": sorted(loaders),
        "runtime_details": {
            name: {
                "source": "level_zero_loader" if name in loaders else "intel_runtime",
                "category": "intel_level_zero" if name in loaders else "intel_runtime",
            }
            for name in sorted(intel | loaders)
        },
        "self_dlls_resolved": sorted(project & available_names),
        "missing_from_source": sorted(missing),
        "system_dlls_skipped": sorted(system),
        "unknown_external": sorted(unknown),
        "delay_load_warnings": warnings,
        "delay_load_missing_warnings": [
            edge for edge in warnings if edge["dll"] not in available_names
        ],
        "closure_dlls": sorted(visited - system),
        "ok": not missing and not unknown,
    }
