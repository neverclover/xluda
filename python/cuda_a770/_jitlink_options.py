"""Pure CPU helpers for ROADMAP.md Phase 1 P1.4 (NVRTC and nvJitLink).

These functions prepare options and an nvJitLinkAddData plan without invoking a
compiler, inspecting the filesystem, or loading a GPU runtime.

* normalize_arch(val: str | int) -> str converts decimal numbers, sm_N,
  compute_N and their -arch= or --gpu-architecture= forms to sm_N. The
  accepted range is 70 <= N <= 120 inclusive. Validation covers syntax and
  range only. Booleans are invalid.
* normalize_jit_options(options: Iterable[str], *, default_arch: str = "sm_86")
  -> dict returns arch, includes, lib_dirs, libs, flags and canonical_argv.
  Both architecture options and -I, -L and -l accept separate values. The
  default applies only when the input omits an architecture. Repeated
  architectures and -std=/--std= values must agree after normalization.
  Use canonical_argv to compare option lists. It contains -arch,
  -I paths, sorted flags (including a single --std= value if present), -L
  paths and -l names, in that order. Sorting the order-independent flags
  gives a deterministic result. The single tokens -lineinfo and -lto are
  switches. Explicit library arguments ["-l", "ineinfo"] and ["-l", "to"]
  stay split to avoid those switches. Other names use -l<name>. Search paths
  and libraries keep first occurrence order and case. Paths use forward
  slashes and omit trailing slashes except at roots. A path that becomes
  blank after removing trailing separators raises ValueError.
* classify_jit_input(data: bytes, filename: str = "") -> str accepts bytes
  or bytearray. In order, empty data gives empty, ELF gives cubin_elf for
  .cubin filenames or elf_object otherwise, MZ gives host_pe and the full
  ar signature at offset zero gives ar_archive. A leading .version after
  an optional UTF-8 BOM, whitespace and // or /* ... */ comments gives
  ptx_text. Everything else is unknown_binary.
* build_jitlink_add_plan(items: list[tuple[bytes, str]], link_options:
  Iterable[str]) -> dict stores the normalized options in options before
  classifying each (data, filename) pair. Its entries put PTX first,
  objects (CUBIN, ELF and host PE) next and static libraries last so that
  libraries follow their users. Each group retains input order and indices.
  Empty and unknown inputs go to skipped_invalid. The ok field is true
  exactly when all headers are recognized. Link compatibility is unchecked.

Invalid architectures, conflicting options, missing values and positional
arguments raise ValueError. Wrong token, data and filename types raise
TypeError.

Replay canonical_argv to recover every normalized field, including order.

>>> opts = normalize_jit_options(["-arch", "compute_90", "-IB", "-IA", "-IB", "-l", "to"])
>>> opts["canonical_argv"]
['-arch=sm_90', '-IB', '-IA', '-l', 'to']
>>> normalize_jit_options(opts["canonical_argv"]) == opts
True

Run the CPU-only suite from the repository root. Append -k BoundaryTests
to run just the boundary and round-trip cases.

python -B -m unittest discover -s tests/runtime_reliability -p "test_jitlink_options.py" -v
"""

import re
from collections.abc import Iterable, Iterator


ARCH_PATTERN = re.compile(r"^(?:sm_|compute_)(\d{2,3})$")
_ARCH_NAMES = ("-arch", "--gpu-architecture")
_ARCH_PREFIXES = tuple(name + "=" for name in _ARCH_NAMES)
_SWITCHES_STARTING_WITH_L = ("-lineinfo", "-lto")


def normalize_arch(val: str | int) -> str:
    """Return sm_N for a decimal architecture in the inclusive range 70..120."""
    if isinstance(val, int) and not isinstance(val, bool):
        number = val
    elif isinstance(val, str):
        value = val.partition("=")[2] if val.startswith(_ARCH_PREFIXES) else val
        if value.isdigit():
            value = "sm_" + value
        match = ARCH_PATTERN.fullmatch(value)
        if not match or not value.isascii():
            raise ValueError(f"Invalid architecture {val!r}, expected N, sm_N or compute_N")
        number = int(match[1])
    else:
        raise ValueError(f"Expected a string or integer architecture, got {val!r}")
    if not 70 <= number <= 120:
        raise ValueError(f"Architecture {val!r} outside the supported range 70..120")
    return f"sm_{number}"


def _tokens(options: Iterable[str]) -> Iterator[str]:
    if isinstance(options, (str, bytes, bytearray)):
        raise TypeError("Pass options as an iterable of separate argument strings")
    for index, token in enumerate(options):
        if not isinstance(token, str):
            raise TypeError(f"Option {index} must be str, got {type(token).__name__}")
        yield token


def _directory(path: str) -> str:
    path = path.replace("\\", "/")
    stripped = path.rstrip("/")
    if not stripped:
        return "/"
    if not stripped.strip():
        raise ValueError(f"Directory is blank after removing trailing separators: {path!r}")
    # C:/ is a drive root, whereas C: is relative to the drive's current directory.
    if path != stripped and re.fullmatch(r"[A-Za-z]:", stripped):
        return stripped + "/"
    return stripped


def normalize_jit_options(options: Iterable[str], *, default_arch: str = "sm_86") -> dict:
    """Canonicalize one pass over NVRTC/link options, preserving search order."""
    arch = standard = None
    includes = {}
    lib_dirs = {}
    libs = {}
    flags = set()

    tokens = _tokens(options)
    for option in tokens:
        if not option.startswith("-"):
            raise ValueError(f"Unexpected positional argument {option!r}")

        # Only an original single token can be a switch. "-l", "to" names a library.
        if option in _SWITCHES_STARTING_WITH_L:
            flags.add(option)
            continue

        if option in _ARCH_NAMES or option in ("-I", "-L", "-l"):
            value = next(tokens, "")
            if not value.strip() or value.startswith("-"):
                raise ValueError(f"Missing value for {option}")
            option += ("=" if option in _ARCH_NAMES else "") + value

        if option.startswith(_ARCH_PREFIXES):
            candidate = normalize_arch(option)
            if arch is not None and candidate != arch:
                raise ValueError(f"Conflicting architectures: {arch} and {candidate}")
            arch = candidate
        elif option.startswith(("-std=", "--std=")):
            value = option.partition("=")[2]
            if not value.strip():
                raise ValueError("Missing value for --std")
            if standard is not None and value != standard:
                raise ValueError(f"Conflicting C++ standards: {standard} and {value}")
            standard = value
            flags.add("--std=" + value)
        elif option.startswith(("-I", "-L", "-l")):
            value = option[2:]
            if not value.strip():
                raise ValueError(f"Missing value for {option[:2]}")
            if option.startswith("-I"):
                includes[_directory(value)] = None
            elif option.startswith("-L"):
                lib_dirs[_directory(value)] = None
            else:
                libs[value] = None
        else:
            flags.add(option)

    if arch is None:
        arch = normalize_arch(default_arch)
    sorted_flags = sorted(flags)
    argv = (
        ["-arch=" + arch]
        + ["-I" + path for path in includes]
        + sorted_flags
        + ["-L" + path for path in lib_dirs]
    )
    for name in libs:
        joined = "-l" + name
        if joined in _SWITCHES_STARTING_WITH_L:
            argv.extend(("-l", name))
        else:
            argv.append(joined)
    return {
        "arch": arch,
        "includes": list(includes),
        "lib_dirs": list(lib_dirs),
        "libs": list(libs),
        "flags": sorted_flags,
        "canonical_argv": argv,
    }


_PTX_TRIVIA = re.compile(rb"\s+|//[^\r\n]*|/\*.*?\*/", re.DOTALL)
_PTX_VERSION = re.compile(rb"\.version(?=\s|$)")


def classify_jit_input(data: bytes, filename: str = "") -> str:
    """Identify a binary signature or the first non-comment PTX directive."""
    if not isinstance(data, (bytes, bytearray)):
        raise TypeError(f"data must be bytes or bytearray, got {type(data).__name__}")
    if not isinstance(filename, str):
        raise TypeError(f"filename must be str, got {type(filename).__name__}")
    if not data:
        return "empty"
    if data.startswith(b"\x7fELF"):
        return "cubin_elf" if filename.lower().endswith(".cubin") else "elf_object"
    if data.startswith(b"MZ"):
        return "host_pe"
    if data.startswith(b"!<arch>\n"):
        return "ar_archive"

    # Scan in place so a long comment does not require decoding or copying data.
    pos = 3 if data.startswith(b"\xef\xbb\xbf") else 0
    while match := _PTX_TRIVIA.match(data, pos):
        pos = match.end()
    if _PTX_VERSION.match(data, pos):
        return "ptx_text"
    return "unknown_binary"


_ADD_PRIORITY = {
    "ptx_text": 0,
    "cubin_elf": 1,
    "elf_object": 1,
    "host_pe": 1,
    "ar_archive": 2,
}


def build_jitlink_add_plan(
    items: list[tuple[bytes, str]], link_options: Iterable[str]
) -> dict:
    """Group PTX, objects and archives stably, reporting skipped inputs by index."""
    options = normalize_jit_options(link_options)
    if not isinstance(items, list):
        raise TypeError("items must be a list of (data, filename) pairs")
    entries = []
    skipped = []
    for index, item in enumerate(items):
        if not isinstance(item, tuple):
            raise TypeError(f"Item {index} must be a (data, filename) tuple")
        if len(item) != 2:
            raise ValueError(f"Item {index} must contain exactly data and filename")
        data, filename = item
        kind = classify_jit_input(data, filename)
        entry = {"index": index, "filename": filename, "kind": kind}
        if kind in ("empty", "unknown_binary"):
            skipped.append(entry)
        else:
            entries.append(entry)
    entries.sort(key=lambda entry: _ADD_PRIORITY[entry["kind"]])
    return {
        "ok": not skipped,
        "options": options,
        "entries": entries,
        "skipped_invalid": skipped,
    }
