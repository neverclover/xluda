"""CPU-only diagnostics for cuda_a770.

For an in-tree run, put the worktree's python directory on PYTHONPATH.
Set CUDA_A770_DISABLE=1 before starting Python if package auto-enable is on.
Run python -m cuda_a770.diag for text or add --json for schema version 1.
Run the CPU-only tests from the worktree root with Python 3.13 using

    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_diag.py" -v

This module never loads a GPU runtime. The default Intel driver probe assumes
Windows display class entry 0000 belongs to Intel. CUDA versions are emulated
compatibility labels. Unavailable measurements are null in JSON and N/A in text.

Call collect_report(env=..., providers=...) to supply an isolated environment
and zero-argument probes. intel_driver and l0_driver return version strings.
pcie_link (negotiated speed and width), wddm (local budget and usage) and
oneapi (compiler and runtime versions) return JSON-compatible dictionaries.
Each probe may return None. Only exception class names appear in provider_errors.

The report includes effective CC_PROFILE and target_sm and sorted, redacted
CUDA_A770_ overrides. Unknown settings count as overrides. Default comparisons
use exact strings, including case and whitespace. None means unset. An unset
target_sm defaults to 86. If int() fails, the original string (even an empty
one) is preserved after redaction. The process environment is never changed.
"""

import argparse
import json
import os
import platform
import re


REDACTED = "<REDACTED>"
SENSITIVE_ENV_NAME_RE = re.compile(
    r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL)", re.IGNORECASE
)
_TOKEN_RE = re.compile(r"sk-[A-Za-z0-9_\-]{6,}")
_ARMOR_BEGIN = "-" * 5 + "BEGIN "
_ARMOR_END = "-" * 5 + "END "
_ARMOR_RE = re.compile(
    _ARMOR_BEGIN + r"(?:(?P<label>[^\r\n]+?)" + "-" * 5
    + r".*?" + _ARMOR_END + r"(?P=label)" + "-" * 5
    + r"|[^\r\n]*)",
    re.DOTALL,
)

# CUDA compatibility labels only. The hardware driver is probed separately.
CUDA_COMPAT_DRIVER_VERSION = "551.61"
CUDA_COMPAT_RUNTIME_VERSION = "12.4"
DOCUMENTED_DEFAULTS = {
    "CUDA_A770_CC_PROFILE": "auto",
    "CUDA_A770_PTX_TARGET_SM": "86",
    "CUDA_A770_ESIMD_L0": "1",
    "CUDA_A770_ESIMD_NATIVE_LAUNCH": "1",
    "CUDA_A770_OPS_FAST_DISPATCH": "1",
    "CUDA_A770_DECODE_FAST_PATH": "auto",
    "CUDA_A770_ESIMD_GEMV_OPT": "1",
    "CUDA_A770_ESIMD_LN_OPT": "1",
    "CUDA_A770_ESIMD_SWIGLU_OPT": "1",
    "CUDA_A770_ESIMD_ROW_ABSMAX": "1",
    "CUDA_A770_ESIMD_INT8_GEMV": "1",
}

_PROVIDER_FIELDS = {
    "intel_driver": "intel_driver_version",
    "pcie_link": "pcie_link",
    "wddm": "wddm_memory",
    "l0_driver": "l0_driver_version",
    "oneapi": "oneapi_versions",
}


def redact_text(text: str) -> str:
    """Mask tokens and armored blocks. An unmatched opener masks its line only.

    Raise TypeError for non-string input.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    return _TOKEN_RE.sub(REDACTED, _ARMOR_RE.sub(REDACTED, text))


def redact_env(env: dict) -> dict:
    """Return a sorted copy, converting keys to str before matching names.

    Sensitive values are discarded without even converting them to strings.
    """
    cleaned = {}
    for key, value in env.items():
        name = str(key)
        cleaned[redact_text(name)] = (
            REDACTED if SENSITIVE_ENV_NAME_RE.search(name) else redact_text(str(value))
        )
    return dict(sorted(cleaned.items()))


def _sanitize_value(value):
    """Copy a probe's JSON data and redact strings at every depth."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {_sanitize_value(k): _sanitize_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(item) for item in value]
    return value


def _default_providers() -> dict:
    """Read only the display driver registry value. Leave other probes unavailable."""

    def intel_driver():
        try:
            import winreg

            path = (
                r"SYSTEM\CurrentControlSet\Control\Class"
                r"\{4d36e968-e325-11ce-bfc1-08002be10318}\0000"
            )
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
                version, _ = winreg.QueryValueEx(key, "DriverVersion")
                return version if isinstance(version, str) else None
        except Exception:
            # Registry access is optional, including on hosts without winreg.
            return None

    return {
        "intel_driver": intel_driver,
        "pcie_link": lambda: None,
        "wddm": lambda: None,
        "l0_driver": lambda: None,
        "oneapi": lambda: None,
    }


def collect_report(
    *, env: dict | None = None, providers: dict | None = None, now_iso: str | None = None
) -> dict:
    """Build a report without changing the environment or the probe results.

    Explicit env and providers replace their respective defaults entirely.
    Unknown probes are ignored and missing ones yield None. None settings are
    unset. CC_PROFILE defaults to 'auto'. target_sm defaults to 86 and is an
    integer when parseable, otherwise a redacted string. Only a supplied
    now_iso adds generated_at. A non-string timestamp raises TypeError.
    """
    if now_iso is not None and not isinstance(now_iso, str):
        raise TypeError("now_iso must be a string or None")
    if env is None:
        env = dict(os.environ)
    if providers is None:
        providers = _default_providers()

    overrides = {
        name: value
        for name, value in env.items()
        if isinstance(name, str)
        and name.startswith("CUDA_A770_")
        and value is not None
        and (name not in DOCUMENTED_DEFAULTS or str(value) != DOCUMENTED_DEFAULTS[name])
    }

    def effective(name):
        value = env.get(name)
        return DOCUMENTED_DEFAULTS[name] if value is None else str(value)

    target_text = effective("CUDA_A770_PTX_TARGET_SM")
    try:
        target_sm = int(target_text)
    except ValueError:
        target_sm = redact_text(target_text)

    errors = {}
    report = {
        "schema_version": 1,
        "python_version": redact_text(platform.python_version()),
        "platform": redact_text(platform.platform()),
        "cuda_compatibility": {
            "driver_version": CUDA_COMPAT_DRIVER_VERSION,
            "cuda_runtime_version": CUDA_COMPAT_RUNTIME_VERSION,
            "is_emulated_cuda_label": True,
        },
        "cc_profile": redact_text(effective("CUDA_A770_CC_PROFILE")),
        "target_sm": target_sm,
        "non_default_cuda_a770_env": redact_env(overrides),
        "provider_errors": errors,
    }
    for name, field in _PROVIDER_FIELDS.items():
        probe = providers.get(name)
        report[field] = None
        if probe is not None:
            try:
                report[field] = _sanitize_value(probe())
            except Exception as exc:
                errors[name] = redact_text(type(exc).__name__)
    if now_iso is not None:
        report["generated_at"] = redact_text(now_iso)
    return report


def render_text(report: dict) -> str:
    """Treat null sections like missing sections. Raise TypeError for non-dicts."""
    if not isinstance(report, dict):
        raise TypeError("report must be a dictionary")

    def display(field, source=report):
        value = source.get(field)
        if value is None:
            return "N/A"
        if isinstance(value, dict):
            return json.dumps(value, ensure_ascii=False, sort_keys=True)
        return str(value)

    compat = report.get("cuda_compatibility") or {}
    lines = [
        f"Python: {display('python_version')}",
        f"Platform: {display('platform')}",
    ]
    if "generated_at" in report:
        lines.append(f"Generated at: {display('generated_at')}")
    lines.extend([
        "",
        f"Intel driver: {display('intel_driver_version')}",
        f"CUDA driver: {display('driver_version', compat)}",
        f"CUDA runtime: {display('cuda_runtime_version', compat)}",
        "Note: CUDA driver/runtime versions above are compatibility labels, "
        "not NVIDIA GPU hardware.",
        "",
        f"PCIe link (speed/width): {display('pcie_link')}",
        f"WDDM local memory (budget/usage): {display('wddm_memory')}",
        f"Level Zero (L0) driver: {display('l0_driver_version')}",
        f"oneAPI versions: {display('oneapi_versions')}",
        "",
        f"CC_PROFILE: {display('cc_profile')}",
        f"target_sm: {display('target_sm')}",
        "Non-default CUDA_A770_ environment:",
    ])
    # Callers can also supply reports assembled outside collect_report.
    overrides = redact_env(report.get("non_default_cuda_a770_env") or {})
    lines.extend(f"  {name}={value}" for name, value in overrides.items())
    if not overrides:
        lines.append("  (none)")
    errors = report.get("provider_errors")
    if errors:
        lines.append("Provider errors:")
        lines.extend(f"  {name}: {error}" for name, error in sorted(errors.items()))
    return redact_text("\n".join(lines))


def main(argv=None) -> int:
    """Write a text or JSON report to standard output."""
    parser = argparse.ArgumentParser(description="Show CPU-only cuda_a770 diagnostics.")
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    args = parser.parse_args(argv)
    report = collect_report()
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False))
    else:
        print(render_text(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
