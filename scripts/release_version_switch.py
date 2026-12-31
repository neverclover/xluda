"""Plan side-by-side Windows releases for ROADMAP.md Phase 5, P5.2.

The caller reads current.json and the releases/<tag>/release_manifest.json
files. These functions only transform the supplied data. They never inspect
the filesystem, run commands, consult the clock, or remove an old release.

Public API
    validate_version_tag(tag: str) -> str
        Return the original vMAJOR.MINOR.PATCH tag, optionally followed by
        -rc.N or -beta.N. Components have no leading zeroes and N starts at 1.
    validate_layout(root_dir: str) -> dict
        Return root, releases_dir, current_json and current_link as absolute
        paths with forward slashes. Either separator works for drive paths
        and UNC paths. Reject volume roots, the C:/Windows tree, device
        paths, parent traversal, dot names for UNC servers or shares, and
        reserved Windows names. Checks use Python 3.13's ntpath.isreserved
        and never contact a UNC server.
    plan_switch(current_state: dict | None, available_manifests: dict[str, dict],
                target_version: str, *, root_dir: str,
                now_iso: str = "2027-01-01T00:00:00Z") -> dict
        Pass None for the first install. A missing manifest gives
        version_not_installed. A present value must be a dict with a nonblank
        commit string and a nonempty files dict. Any other value, including
        None, gives manifest_invalid. These checks precede already_current_noop,
        which preserves the state and timestamp. A switch_ready plan records
        the outgoing version as previous_version and copies now_iso verbatim
        into updated_at.
    plan_rollback(current_state: dict, available_manifests: dict[str, dict], *,
                  root_dir: str, now_iso: str = "2027-01-01T00:00:00Z") -> dict
        Switch to previous_version with the same checks. None gives
        no_previous_version. A malformed previous_version raises the same
        ValueError as a malformed switch target. Each successful rollback
        reverses the pair, so rolling back twice restores the active release.

Invalid tags and roots raise ValueError. Malformed arguments raise TypeError,
ValueError or KeyError. Expected installation failures return ok=False with
a reason and no proposed state. Inputs are never modified.

Executor contract for switch_ready, in strict order
    1. verify_payload checks the target against its manifest.
    2. stage_junction prepares current.__next__ while keeping current intact.
    3. atomic_swap_pointer writes new_state to current.json.tmp and atomically
       replaces current.json only after staging succeeds.
    4. commit_junction promotes the staged link to current.
    5. cleanup_staging removes only a leftover staging link after success.

Stop on failure. The JSON replacement and link promotion are separate
operations. The executor must serialize switches and reconcile a failure
between steps 3 and 4 before starting another switch.

Offline simulation of successful steps
    >>> root = "G:/xluda-install"
    >>> manifests = {
    ...     "v0.1.0": {"commit": "abc123", "files": {"app.dll": 1}},
    ...     "v0.2.0": {"commit": "def456", "files": {"app.dll": 2}},
    ... }
    >>> first = plan_switch(None, manifests, "v0.1.0", root_dir=root)
    >>> upgrade = plan_switch(first["new_state"], manifests, "v0.2.0", root_dir=root)
    >>> back = plan_rollback(upgrade["new_state"], manifests, root_dir=root)
    >>> back["new_state"]["current_version"], back["new_state"]["previous_version"]
    ('v0.1.0', 'v0.2.0')

In production, check ok and noop before executing steps. Use the proposed
state for the next operation only after the current switch succeeds.

Run the example and the full offline test suite from the repository root
    python -B -m doctest scripts/release_version_switch.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_release_version_switch.py" -v
"""

import ntpath
import re
from pathlib import PureWindowsPath


_VERSION_TAG = re.compile(
    r"v(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)"
    r"(?:-(?:rc|beta)\.[1-9]\d*)?",
    re.ASCII,
)
_DEFAULT_TIME = "2027-01-01T00:00:00Z"


def validate_version_tag(tag: str) -> str:
    if not isinstance(tag, str) or not _VERSION_TAG.fullmatch(tag):
        raise ValueError("expected vMAJOR.MINOR.PATCH with optional -rc.N or -beta.N")
    return tag


def validate_layout(root_dir: str) -> dict:
    if not isinstance(root_dir, str) or not root_dir.strip():
        raise ValueError("root_dir must be a non-empty string")
    root = PureWindowsPath(root_dir)
    if not root.is_absolute() or root.drive.startswith(("\\\\?\\", "\\\\.\\")):
        raise ValueError("root_dir must be an absolute Windows directory path")
    if root.drive.startswith("\\\\"):
        # PureWindowsPath groups the UNC server and share into one entry in parts.
        if any(name in (".", "..") for name in root.drive[2:].split("\\")):
            raise ValueError("root_dir has an invalid UNC server or share name")
    elif not re.fullmatch(r"[A-Za-z]:", root.drive):
        raise ValueError("root_dir has an invalid drive letter")
    if "\0" in root_dir or ".." in root.parts or ntpath.isreserved(root):
        raise ValueError("root_dir contains an unsafe path component")
    if not root.name or root.is_relative_to("C:/Windows"):
        raise ValueError("root_dir cannot be a volume root or a Windows system directory")
    return {
        "root": root.as_posix(),
        "releases_dir": (root / "releases").as_posix(),
        "current_json": (root / "current.json").as_posix(),
        "current_link": (root / "current").as_posix(),
    }


def _valid_manifest(manifest: object) -> bool:
    if not isinstance(manifest, dict):
        return False
    commit = manifest.get("commit")
    files = manifest.get("files")
    return (
        isinstance(commit, str)
        and bool(commit.strip())
        and isinstance(files, dict)
        and bool(files)
    )


def _switch_steps(layout: dict, version: str, target_dir: str) -> list[dict]:
    link = layout["current_link"]
    staged = link + ".__next__"
    return [
        {
            "action": "verify_payload",
            "version": version,
            "expected_dir": target_dir,
        },
        {
            "action": "stage_junction",
            "link_name": staged,
            "target_dir": target_dir,
        },
        {
            "action": "atomic_swap_pointer",
            "current_json_path": layout["current_json"],
            "temp_file_suffix": ".tmp",
            "write_then_replace": True,
        },
        {
            "action": "commit_junction",
            "link_path": link,
            "staged_link": staged,
            "target_dir": target_dir,
        },
        {"action": "cleanup_staging", "paths": [staged]},
    ]


def plan_switch(
    current_state: dict | None,
    available_manifests: dict[str, dict],
    target_version: str,
    *,
    root_dir: str,
    now_iso: str = _DEFAULT_TIME,
) -> dict:
    validate_version_tag(target_version)
    layout = validate_layout(root_dir)
    if not isinstance(available_manifests, dict):
        raise TypeError("available_manifests must be a dict keyed by version tag")
    if current_state is not None and not isinstance(current_state, dict):
        raise TypeError("current_state must be a dict or None")
    if not isinstance(now_iso, str) or not now_iso.strip():
        raise ValueError("now_iso must be a non-empty timestamp string")

    if target_version not in available_manifests:
        return {"ok": False, "reason": "version_not_installed"}
    if not _valid_manifest(available_manifests[target_version]):
        return {"ok": False, "reason": "manifest_invalid"}

    previous = None
    if current_state is not None:
        previous = validate_version_tag(current_state["current_version"])
        if previous == target_version:
            return {
                "ok": True,
                "noop": True,
                "reason": "already_current_noop",
                "steps": [],
                "new_state": current_state.copy(),
            }

    target_dir = f"{layout['releases_dir']}/{target_version}"
    return {
        "ok": True,
        "noop": False,
        "reason": "switch_ready",
        "steps": _switch_steps(layout, target_version, target_dir),
        "new_state": {
            "current_version": target_version,
            "previous_version": previous,
            "junction_target": target_dir,
            "updated_at": now_iso,
            "schema_version": 1,
        },
    }


def plan_rollback(
    current_state: dict,
    available_manifests: dict[str, dict],
    *,
    root_dir: str,
    now_iso: str = _DEFAULT_TIME,
) -> dict:
    if not isinstance(current_state, dict):
        raise TypeError("rollback requires a current_state dict")
    previous = current_state["previous_version"]
    if previous is None:
        return {"ok": False, "reason": "no_previous_version"}
    return plan_switch(
        current_state, available_manifests, previous, root_dir=root_dir, now_iso=now_iso
    )
