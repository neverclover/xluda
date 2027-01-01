"""CPU-only reference for NVRTC compilation cache keys.

Each option is one C API string. Never split on whitespace. Extract the target
before cache lookup and include it alongside the compiler and driver identities.
An unspecified target stays None. Hash the exact UTF-8 source and header bodies,
keeping header names and their include order. Only JSON object keys are sorted.

Macro redefinitions are order-sensitive. The key builder preserves all residual
options by default. To opt into sorting independent -Dname=value options, first
call canonicalize_nvrtc_options(options, sort_define_macros=True) and pass its
result as options. A repeated macro name or a split definition such as
["-D", "FOO=1"] disables sorting for the whole list. A "-D" consumed as the
argument of another flag (for example an include directory) is not a definition.

    >>> inputs = dict(source="__global__ void f() {}", options=["-arch", "sm_80"],
    ...               header_names=None, header_sources=None, num_headers=0,
    ...               compiler_fp="clang-18")
    >>> build_nvrtc_cache_key_dict(**inputs)["target_sm"]
    80
    >>> digest = compute_nvrtc_cache_key_sha256(**inputs)
    >>> inputs["options"] = ["--gpu-architecture=compute_80"]
    >>> compute_nvrtc_cache_key_sha256(**inputs) == digest
    True

Run the CPU-only tests from the repository root, including 500 seeded cases
for architecture equivalence, single-byte header edits and compiler changes.

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_nvrtc_option_key_canonicalizer.py" -v
"""

import hashlib
import json


_ARCH_FLAGS = ("-arch", "--gpu-architecture")
_MACRO_FLAGS = ("-D", "--define-macro", "-U", "--undefine-macro")
_PAIRED_FLAGS = _ARCH_FLAGS + _MACRO_FLAGS + (
    "-I", "--include-path", "-include", "--pre-include", "-std", "--std",
)


def _check_text(value: str, field: str) -> None:
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError(f"{field} must be a string without NUL")


def _check_strings(values: list[str], field: str) -> None:
    if not isinstance(values, list):
        raise ValueError(f"{field} must be a list")
    for value in values:
        _check_text(value, f"{field} element")


def _option_groups(options: list[str]):
    """Keep separate arguments with their flags even if they look like options."""
    index = 0
    while index < len(options):
        option = options[index]
        paired = option in _PAIRED_FLAGS and index + 1 < len(options)
        yield index, option, options[index + 1] if paired else None
        index += 2 if paired else 1


def extract_target_sm(options: list[str]) -> tuple[int | None, list[str]]:
    """Remove matching architecture selections and reject conflicts or bad values.

    Both flags accept attached or separate sm_NN, compute_NN or numeric values.
    Standalone sm_NN and compute_NN also identify targets. Require two or three
    ASCII digits in the inclusive range 30 through 120.
    """
    target = None
    residual = []
    for _, option, argument in _option_groups(canonicalize_nvrtc_options(options)):
        flag, equals, value = option.partition("=")
        if flag in _ARCH_FLAGS:
            if not equals:
                if argument is None:
                    raise ValueError(f"missing architecture for {flag}")
                value = argument
        elif option.startswith(("sm_", "compute_")) and option.partition("_")[2].isdigit():
            value = option
        else:
            residual.append(option)
            if argument is not None:
                residual.append(argument)
            continue

        digits = value.partition("_")[2] if value.startswith(("sm_", "compute_")) else value
        if len(digits) not in (2, 3) or not digits.isascii() or not digits.isdigit():
            raise ValueError("invalid GPU architecture")
        sm = int(digits)
        if not 30 <= sm <= 120:
            raise ValueError("GPU architecture must be in the range 30..120")
        if target is not None and target != sm:
            raise ValueError("conflicting GPU architectures")
        target = sm
    return target, residual


def canonicalize_nvrtc_options(
    options: list[str], *, sort_define_macros: bool = False
) -> list[str]:
    """Return a new list, rejecting non-string or NUL-containing options first.

    Preserve order by default. With sorting enabled, sort only independent
    -Dname=value entries by (name, value) in their original slots. Count
    --define-macro, valueless macros and -U when checking names. A split -D,
    a repeated name or an ambiguous definition leaves the entire list unchanged.
    """
    _check_strings(options, "options")
    result = options.copy()
    if not sort_define_macros:
        return result

    seen = set()
    slots = []
    definitions = []
    for index, option, argument in _option_groups(options):
        if option == "-D":
            return result
        if option in _MACRO_FLAGS:
            definition = argument or ""
        elif option.startswith(("-D", "-U")):
            definition = option[2:]
        elif option.startswith(("--define-macro=", "--undefine-macro=")):
            definition = option.partition("=")[2]
        else:
            continue

        name, equals, value = definition.partition("=")
        identifier = name.partition("(")[0].strip()
        if not identifier.isidentifier() or identifier in seen:
            return result
        seen.add(identifier)
        if option.startswith("-D") and equals and name == identifier:
            slots.append(index)
            definitions.append((name, value))

    for index, (name, value) in zip(slots, sorted(definitions)):
        result[index] = f"-D{name}={value}"
    return result


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_nvrtc_cache_key_dict(
    *,
    source: str,
    options: list[str],
    header_names: list[str] | None,
    header_sources: list[str] | None,
    num_headers: int,
    compiler_fp: str,
    driver_fp: str = "unknown",
) -> dict:
    """Build the six key fields, preserving header order and exact option text."""
    _check_text(source, "source")
    if not isinstance(compiler_fp, str) or not compiler_fp:
        raise ValueError("compiler_fp must be a nonempty string")
    if not isinstance(driver_fp, str):
        raise ValueError("driver_fp must be a string")
    if isinstance(num_headers, bool) or not isinstance(num_headers, int) or num_headers < 0:
        raise ValueError("num_headers must be a nonnegative integer")
    if num_headers == 0 and header_names is None and header_sources is None:
        header_names, header_sources = [], []
    _check_strings(header_names, "header_names")
    _check_strings(header_sources, "header_sources")
    if len(header_names) != num_headers or len(header_sources) != num_headers:
        raise ValueError("both header lists must have length num_headers")

    target, residual = extract_target_sm(options)
    return {
        "source_sha256": _sha256(source),
        "target_sm": target,
        "options": residual,
        "headers": [
            [name, _sha256(body)] for name, body in zip(header_names, header_sources)
        ],
        "compiler_fp": compiler_fp,
        "driver_fp": driver_fp,
    }


def compute_nvrtc_cache_key_sha256(**kwargs) -> str:
    """Hash the compact, ASCII-escaped JSON representation of the key fields."""
    fields = build_nvrtc_cache_key_dict(**kwargs)
    return _sha256(json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
