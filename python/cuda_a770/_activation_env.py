"""Pure shell session and .pth policy for ROADMAP Phase 0, P0.7.

The PowerShell profile and the Python startup hook supply plain dictionaries.
Callers apply the returned changes themselves. No process environment, shell,
filesystem or GPU access is needed. Use the exact keys PATH, CUDA_A770_AUTO_ENABLE,
CUDA_A770_DISABLE and CUDA_A770_GLOBAL_AUTOLOAD with string values. The optional
lowercase 'prompt' key represents shell prompt text. CUDA_A770_SESSION_KEYS is
reserved for the caller. Unrelated entries pass through unchanged.

activate_session(env, bin_dir, *, snapshot_prompt=None, extra_prepend_path=None)
    Returns (new_env, session_state). Move bin_dir and extras to the front of
    PATH in that order, set AUTO_ENABLE to "1" and clear DISABLE. Save the
    original strings verbatim in a version 1 snapshot. None means absent.
deactivate_session(env, session_state)
    Returns a copy with the saved AUTO_ENABLE and PATH, even if edited since
    activation. Restore 'prompt' only if captured. Always set DISABLE to "1"
    so child interpreters stay off even if the saved AUTO_ENABLE was "1".
should_pth_autoload(env, *, opted_in_global=False, is_user_site_disabled=False)
    Returns (allowed, reason_code). Disabled user site wins first, then a
    truthy DISABLE overrides even AUTO_ENABLE=1 and global opt-in. Explicit
    AUTO_ENABLE off/on follows. With AUTO_ENABLE absent or blank, both
    opted_in_global=True and a truthy CUDA_A770_GLOBAL_AUTOLOAD are required.
    Flags ignore surrounding whitespace and case. True values are 1, true,
    on and yes. Explicit off values are 0, false, off and no. An unrecognized
    nonempty AUTO_ENABLE returns (False, "no_opt_in").
merge_path_entries(existing_path, prepend, sep=";")
    Returns a normalized string. Keep existing entries in place and prepend
    only missing ones. Both PATH operations remove paired quotes, including
    nested pairs, and trailing slashes inside or outside them. Blank entries
    are skipped. Roots retain a slash. Matches ignore case and keep the first
    spelling in priority order, with forward slashes as directory separators.

This example captures the prompt separately and activates the same directory twice.

    >>> original = {"PATH": "D:/Tools", ENV_AUTO: "1"}
    >>> active, saved = activate_session(original, '"C:/Bin"/', snapshot_prompt="PS> ")
    >>> again, _ = activate_session(active, '"C:/Bin"/')
    >>> again["PATH"] == active["PATH"] == "C:/Bin;D:/Tools"
    True
    >>> stopped = deactivate_session(again, saved)
    >>> should_pth_autoload(stopped)
    (False, 'disabled_by_env')

Each activation takes its own snapshot. Keep the first snapshot to restore
the original PATH and prompt after repeated activation.

Wrong argument or field types raise TypeError. An empty separator, a bin_dir
or saved managed_bin_dir that normalizes to empty, or an unsupported snapshot
version raises ValueError. Missing snapshot fields raise KeyError. Paths are
handled lexically and are never checked on disk.

Run the offline CPU suite from the repository root. The subprocess smoke
test uses -B -I -S and loads this file directly without package initialization.
Add -k BoundaryTests to select just the boundary and subprocess tests.

    python -B -m unittest discover -s tests/runtime_reliability -p "test_activation_env.py" -v
"""

from __future__ import annotations

ENV_AUTO = "CUDA_A770_AUTO_ENABLE"
ENV_DISABLE = "CUDA_A770_DISABLE"
ENV_OPTIN_GLOBAL = "CUDA_A770_GLOBAL_AUTOLOAD"
ENV_MANAGED_KEYS = "CUDA_A770_SESSION_KEYS"

_TRUE = frozenset(("1", "true", "on", "yes"))
_FALSE = frozenset(("0", "false", "off", "no"))


def _require_type(value: object, expected: type, name: str) -> None:
    if not isinstance(value, expected):
        raise TypeError(
            f"{name} must be {expected.__name__}, got {type(value).__name__}"
        )


def _normalize_entry(entry: str) -> str:
    _require_type(entry, str, "PATH entry")
    entry = entry.strip().replace("\\", "/")
    had_slash = False
    # A shell may append a slash outside an already quoted directory. Peel
    # both together so a second activation sees exactly the same spelling.
    while entry:
        if entry.endswith("/"):
            had_slash = True
            entry = entry.rstrip("/").rstrip()
            if not entry:
                return "/"
        elif len(entry) >= 2 and entry[0] in ("'", '"') and entry[-1] == entry[0]:
            entry = entry[1:-1].strip()
        else:
            break
    # A bare drive letter and colon would resolve relative to that drive's cwd.
    if had_slash and len(entry) == 2 and entry[1] == ":":
        return entry + "/"
    return entry


def _unique_entries(entries: list[str]) -> dict[str, str]:
    unique = {}
    for raw in entries:
        entry = _normalize_entry(raw)
        if entry:
            unique.setdefault(entry.casefold(), entry)
    return unique


def merge_path_entries(
    existing_path: str | None, prepend: list[str], sep: str = ";"
) -> str:
    """Prepend missing entries while keeping the first existing spelling and order."""
    _require_type(sep, str, "sep")
    if not sep:
        raise ValueError("sep must not be empty")
    if existing_path is not None:
        _require_type(existing_path, str, "existing_path")
    _require_type(prepend, list, "prepend")

    existing = _unique_entries((existing_path or "").split(sep))
    requested = _unique_entries(prepend)
    missing = [entry for key, entry in requested.items() if key not in existing]
    return sep.join([*missing, *existing.values()])


def _validate_snapshot(state: dict) -> None:
    _require_type(state, dict, "session_state")
    if type(state["version"]) is not int:
        raise TypeError("session_state version must be an integer")
    if state["version"] != 1:
        raise ValueError("unsupported session_state version (expected 1)")
    _require_type(state["managed_bin_dir"], str, "managed_bin_dir")
    if not _normalize_entry(state["managed_bin_dir"]):
        raise ValueError("managed_bin_dir must not be empty")
    fields = ("previous_auto", "previous_disable", "previous_path", "previous_prompt")
    for field in fields:
        if state[field] is not None:
            _require_type(state[field], str, field)


def activate_session(
    env: dict,
    bin_dir: str,
    *,
    snapshot_prompt: str | None = None,
    extra_prepend_path: list[str] | None = None,
) -> tuple[dict, dict]:
    """Enable a session in a copy and return its exact pre-activation snapshot."""
    _require_type(env, dict, "env")
    _require_type(bin_dir, str, "bin_dir")
    if extra_prepend_path is None:
        extra_prepend_path = []
    _require_type(extra_prepend_path, list, "extra_prepend_path")

    state = {
        "version": 1,
        "previous_auto": env.get(ENV_AUTO),
        "previous_disable": env.get(ENV_DISABLE),
        "previous_path": env.get("PATH"),
        "previous_prompt": snapshot_prompt,
        "managed_bin_dir": _normalize_entry(bin_dir),
    }
    _validate_snapshot(state)

    # Activation gives the requested directories priority even if already on PATH.
    existing = (state["previous_path"] or "").split(";")
    entries = _unique_entries([bin_dir, *extra_prepend_path, *existing])
    active = env.copy()
    active["PATH"] = ";".join(entries.values())
    active[ENV_AUTO] = "1"
    active.pop(ENV_DISABLE, None)
    return active, state


def deactivate_session(env: dict, session_state: dict) -> dict:
    """Restore captured values in a copy and block .pth in child processes."""
    _require_type(env, dict, "env")
    _validate_snapshot(session_state)

    restored = env.copy()
    for key, field in ((ENV_AUTO, "previous_auto"), ("PATH", "previous_path")):
        previous = session_state[field]
        if previous is None:
            restored.pop(key, None)
        else:
            restored[key] = previous
    if session_state["previous_prompt"] is not None:
        restored["prompt"] = session_state["previous_prompt"]
    # The old DISABLE is recorded for inspection only. Off must survive inheritance.
    restored[ENV_DISABLE] = "1"
    return restored


def _flag(env: dict, key: str) -> str:
    value = env.get(key, "")
    _require_type(value, str, key)
    return value.strip().casefold()


def should_pth_autoload(
    env: dict, *, opted_in_global: bool = False, is_user_site_disabled: bool = False
) -> tuple[bool, str]:
    """Decide whether a .pth hook may enable, with a stable reason for each result."""
    _require_type(env, dict, "env")
    _require_type(opted_in_global, bool, "opted_in_global")
    _require_type(is_user_site_disabled, bool, "is_user_site_disabled")

    if is_user_site_disabled:
        return False, "user_site_disabled"
    if _flag(env, ENV_DISABLE) in _TRUE:
        return False, "disabled_by_env"

    auto = _flag(env, ENV_AUTO)
    if auto in _FALSE:
        return False, "auto_enable_explicit_off"
    if auto in _TRUE:
        return True, "explicit_auto_enable"
    if not auto and opted_in_global and _flag(env, ENV_OPTIN_GLOBAL) in _TRUE:
        return True, "opt_in_global"
    return False, "no_opt_in"
