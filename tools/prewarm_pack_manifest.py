"""Validate Intel .a770bin prewarm packs and plan safe, local cache imports.

ROADMAP Phase 0 P0.6 deliverable 4 and P0.8 gate native binaries on both
driver and IGC fingerprints. This module only produces a plan. It never loads
machine code, writes cache files, or probes the GPU.

Use json.load on a UTF-8 manifest file or pass its decoded dictionary directly.
For a small pack, suppose the caller's scanner provides members mapping each
declared name to bytes verified to come from inside the extraction directory.

    from hashlib import sha256
    with open("manifest.json", encoding="utf-8") as stream:
        manifest = json.load(stream)
    available_files = {}
    if validate_manifest(manifest)["ok"]:
        for entry in manifest["entries"]:
            name = entry["name"]
            data = members.get(name)
            if data is not None and len(data) == entry["size_bytes"]:
                available_files[name] = sha256(data).hexdigest()
    plan = plan_cache_import(manifest, current_fingerprint, available_files)

A digest alone gives the planner no actual size to compare. Only supply hashes
for size-matched files. Omitted files are reported as missing_file. Import only
the verified bytes listed in import_entries and recompile skipped kernels locally.

Fingerprints and SHA-256 values accept mixed-case hex. Manifest names and
available_files keys use the same case-insensitive lookup. For example,
"./cache/a.a770bin" matches "cache\\a.a770bin". Leading "./" components are
ignored, while ".cache" remains distinct from "cache" and ".." is forbidden.
Imported entries retain the original spelling of both the name and digest.

Public API
    canonical_json_bytes(obj) -> bytes
        Compact, sorted, ASCII-escaped JSON in UTF-8. Standard json.dumps
        serialization errors propagate to the caller.
    validate_manifest(manifest: dict) -> dict
        Report ok, errors and entry_count. Check version, fingerprints, then
        entries in list order. Entry errors use code:entries[index].field.
        Any structural error invalidates the entire pack. An empty entries list
        is valid and has entry_count=0.
    plan_cache_import(manifest: dict, current_fingerprint: dict,
                      available_files: Mapping[str, str], *,
                      allow_sha_check_deferred: bool = False) -> dict
        Return ok, action, errors, import_entries and skipped. Bad arguments
        (including deferred checks) yield reject_arguments. Structural errors
        yield reject_manifest before comparing fingerprints. A foreign driver
        or IGC is a safe fallback (ok=True, no imports). With matching
        fingerprints, an empty pack or zero matching digests yields
        no_valid_entries (ok=False). Conflicting hashes for one path yield
        sha256_mismatch. Imports are copies sorted by original name. Skips
        preserve input order.

Run the CPU-only suite from the repository root with Python 3.13 or newer
    python -B -m unittest discover -s tests/runtime_reliability -p "test_prewarm_pack_manifest.py" -v

Append -k validate_10000 to run only the stress test. It requires validation
of 10,000 distinct entries in under 1.5 seconds, excluding fixture creation.
It also checks that a duplicate at the last index is detected.
"""

import json
import ntpath
import re
from collections.abc import Mapping
from pathlib import PurePosixPath


FORMAT_VERSION = 1
HEX64_RE = re.compile(r"\A[0-9a-f]{64}\Z")


def canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _hex64(value: object) -> str | None:
    if not isinstance(value, str) or len(value) != 64:
        return None
    digest = value.lower()
    return digest if HEX64_RE.fullmatch(digest) else None


def _path_key(name: object) -> str | None:
    """Use the same case-insensitive relative path for validation and lookup."""
    if not isinstance(name, str):
        return None
    name = name.replace("\\", "/").lower()
    if not name.endswith(".a770bin"):
        return None
    path = PurePosixPath(name)
    if path.is_absolute() or any(part in ("..", "") for part in path.parts):
        return None
    # Also exclude drive-relative names, NTFS streams and Windows device names.
    if ":" in name or ntpath.isreserved(name):
        return None
    return path.as_posix()


def validate_manifest(manifest: dict) -> dict:
    if not isinstance(manifest, dict):
        return {"ok": False, "errors": ["manifest_not_dict"], "entry_count": 0}

    errors = []
    version = manifest.get("format_version")
    if type(version) is not int or version != FORMAT_VERSION:
        errors.append("unsupported_format_version")
    for field in ("driver_fingerprint", "igc_fingerprint"):
        if _hex64(manifest.get(field)) is None:
            errors.append(f"invalid_{field}")

    entries = manifest.get("entries")
    if not isinstance(entries, list):
        errors.append("entries_not_list")
        return {"ok": False, "errors": errors, "entry_count": 0}

    seen = set()
    for index, entry in enumerate(entries):
        location = f"entries[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"entry_not_dict:{location}")
            continue

        key = _path_key(entry.get("name"))
        if key is None:
            errors.append(f"invalid_entry_path:{location}.name")
        elif key in seen:
            errors.append(f"duplicate_entry_name:{location}.name")
        else:
            seen.add(key)

        if _hex64(entry.get("sha256")) is None:
            errors.append(f"invalid_entry_sha256:{location}.sha256")
        size = entry.get("size_bytes")
        if type(size) is not int or size < 0:
            errors.append(f"invalid_entry_size_bytes:{location}.size_bytes")

    return {"ok": not errors, "errors": errors, "entry_count": len(entries)}


def _skip_all(manifest: dict, reason: str) -> list[dict]:
    entries = manifest.get("entries") if isinstance(manifest, dict) else None
    if not isinstance(entries, list):
        return []
    return [
        {"name": entry.get("name"), "reason": reason}
        for entry in entries
        if isinstance(entry, dict)
    ]


def _index_files(available_files: Mapping[str, str]) -> dict[str, str | None]:
    files = {}
    for name, value in available_files.items():
        key = _path_key(name)
        if key is None:
            continue
        digest = _hex64(value)
        # Conflicting aliases must fail regardless of mapping iteration order.
        if key in files and files[key] != digest:
            digest = None
        files[key] = digest
    return files


def plan_cache_import(
    manifest: dict,
    current_fingerprint: dict,
    available_files: Mapping[str, str],
    *,
    allow_sha_check_deferred: bool = False,
) -> dict:
    if (
        not isinstance(available_files, Mapping)
        or not isinstance(current_fingerprint, Mapping)
        or "driver_fingerprint" not in current_fingerprint
        or "igc_fingerprint" not in current_fingerprint
        or allow_sha_check_deferred is not False
    ):
        return {
            "ok": False,
            "action": "reject_arguments",
            "errors": ["bad_arguments"],
            "import_entries": [],
            "skipped": [],
        }

    report = validate_manifest(manifest)
    if not report["ok"]:
        return {
            "ok": False,
            "action": "reject_manifest",
            "errors": report["errors"],
            "import_entries": [],
            "skipped": _skip_all(manifest, "manifest_invalid"),
        }

    for field, reason in (
        ("driver_fingerprint", "driver_mismatch"),
        ("igc_fingerprint", "igc_mismatch"),
    ):
        if _hex64(current_fingerprint[field]) != manifest[field].lower():
            return {
                "ok": True,
                "action": "skip_foreign_driver_recompile_local",
                "errors": [],
                "import_entries": [],
                "skipped": _skip_all(manifest, reason),
            }

    files = _index_files(available_files)
    imports = []
    skipped = []
    for entry in manifest["entries"]:
        name = entry["name"]
        key = _path_key(name)
        if key not in files:
            skipped.append({"name": name, "reason": "missing_file"})
        elif files[key] != entry["sha256"].lower():
            skipped.append({"name": name, "reason": "sha256_mismatch"})
        else:
            imports.append(entry.copy())

    imports.sort(key=lambda entry: entry["name"])
    if not imports:
        action = "no_valid_entries"
    elif skipped:
        action = "partial_import"
    else:
        action = "import_matched"
    return {
        "ok": bool(imports),
        "action": action,
        "errors": [],
        "import_entries": imports,
        "skipped": skipped,
    }
