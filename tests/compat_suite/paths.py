"""Shared testbed and build paths for the suite runners."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_build_root(testbed: Path) -> Path:
    override = os.environ.get("CUDA_A770_BUILD_ROOT")
    return Path(override).resolve() if override else testbed / "build"


def _testbed_from_python(executable: str) -> Path | None:
    # Keep the venv path even if python.exe or a parent is a link.
    python = Path(executable).absolute()
    if (
        len(python.parents) >= 4
        and python.name.lower() == "python.exe"
        and python.parent.name.lower() == "scripts"
        and python.parents[2].name.lower() == "venvs"
    ):
        return python.parents[3]
    return None


def _testbed_score(root: Path) -> int:
    bin_dir = root / "build" / "bin" / "Release"
    try:
        has_bin = bin_dir.is_dir()
        if not has_bin and not os.environ.get("CUDA_A770_BUILD_ROOT"):
            return 0
        has_driver = (bin_dir / "test_driver_runtime.exe").is_file()
        has_venv = (root / "venvs" / "xpu-daily" / "Scripts" / "python.exe").is_file()
        return sum((has_bin, has_driver, has_venv))
    except OSError:
        return 0


def resolve_testbed() -> Path:
    override = os.environ.get("CUDA_A770_TESTBED")
    if override:
        return Path(override).resolve()

    # max() keeps the first candidate on ties, including an all-zero score.
    candidates = [REPO_ROOT / ".testbed", REPO_ROOT]
    for executable in (os.environ.get("CUDA_A770_PYTHON"), sys.executable):
        if executable:
            root = _testbed_from_python(executable)
            if root is not None and root not in candidates:
                candidates.append(root)

    local = os.environ.get("LOCALAPPDATA")
    if local:
        marker = Path(local) / "cuda-a770" / "testbed.txt"
        try:
            saved = marker.read_text(encoding="utf-8-sig").strip()
            if saved and Path(saved).is_dir():
                candidates.append(Path(saved).resolve())
        except (OSError, ValueError):
            pass
    return max(candidates, key=_testbed_score)


DEFAULT_TESTBED = resolve_testbed()
DEFAULT_BUILD_ROOT = resolve_build_root(DEFAULT_TESTBED)
DEFAULT_BIN_DIR = DEFAULT_BUILD_ROOT / "bin" / "Release"
DEFAULT_OBJ_DIR = DEFAULT_BUILD_ROOT / "obj"
