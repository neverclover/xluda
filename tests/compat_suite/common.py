"""Shared helpers, data structures, environment builders, and report writers."""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import subprocess
import sys
import time
import winreg
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TESTBED = Path(os.environ.get("CUDA_A770_TESTBED", str(REPO_ROOT / ".testbed")))
DEFAULT_BIN_DIR = DEFAULT_TESTBED / "build" / "bin" / "Release"
DEFAULT_INSTALL_ROOT = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local"))) / "cuda-a770"
DEFAULT_CLI_DIR = DEFAULT_INSTALL_ROOT / "cli"
DEFAULT_INSTALLED_BIN_DIR = DEFAULT_INSTALL_ROOT / "bin"
DEFAULT_PROFILE_PS1 = DEFAULT_INSTALL_ROOT / "profile.ps1"
DEFAULT_LLAMACPP_DIR = DEFAULT_TESTBED / "llamacpp-cuda-a770"
DEFAULT_MODEL_PATH = Path(os.environ.get("CUDA_A770_GGUF_MODEL", ""))
DEFAULT_BLENDER_EXE = Path(r"C:\Program Files\Blender Foundation\Blender 5.1\blender.exe")
DEFAULT_BLENDER_PROBE = REPO_ROOT / "tests" / "blender_probe" / "probe_cycles_cuda.py"
DEFAULT_PYTORCH_DAILY_DIR = REPO_ROOT / "tests" / "pytorch_daily"
DEFAULT_VENV_PYTHON = DEFAULT_TESTBED / "venvs" / "xpu-daily" / "Scripts" / "python.exe"
DEFAULT_ONEAPI_ROOT = Path(r"C:\Program Files (x86)\Intel\oneAPI")
DEFAULT_CACHE_DIR = DEFAULT_TESTBED / "cache" / "ptx_compat_suite"
DEFAULT_JSON_OUT = DEFAULT_TESTBED / "results" / "compat_scorecard.json"
DEFAULT_MD_OUT = DEFAULT_TESTBED / "results" / "compat_scorecard.md"
DEFAULT_COMFY_DIR = Path(os.environ["CUDA_A770_COMFY_DIR"]) if os.environ.get("CUDA_A770_COMFY_DIR") else None
DEFAULT_AILA_DIR = Path(os.environ["CUDA_A770_EXTRA_PROTECTED_DIR"]) if os.environ.get("CUDA_A770_EXTRA_PROTECTED_DIR") else None
DEFAULT_SYS32_NVCUDA = Path(r"C:\Windows\System32\nvcuda.dll")

COMPAT_CATEGORY_ORDER = [
    "driver_runtime",
    "ptx_nvrtc",
    "math_libs",
    "nvml_telemetry",
    "app_llamacpp",
    "app_blender",
    "python_ai_ecosystem",
]

USABILITY_CATEGORY_ORDER = [
    "terminal_ux",
    "startup_cache",
    "diagnostics_safety",
    "performance_parity",
    "isolation_reversibility",
]

ALL_CATEGORIES = COMPAT_CATEGORY_ORDER + USABILITY_CATEGORY_ORDER

HEAVY_CATEGORIES = {"app_llamacpp", "app_blender", "python_ai_ecosystem", "performance_parity"}


@dataclass
class CheckResult:
    name: str
    max_points: float
    points: float
    status: str  # PASS, PARTIAL, FAIL, SKIP, NA
    detail: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)
    duration_s: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["points"] = round(float(self.points), 3)
        d["max_points"] = round(float(self.max_points), 3)
        d["duration_s"] = round(float(self.duration_s), 3)
        return d


@dataclass
class CategoryResult:
    id: str
    pillar: str  # "compatibility" or "usability"
    title: str
    max_points: float
    checks: List[CheckResult] = field(default_factory=list)
    skipped: bool = False
    skip_reason: str = ""

    @property
    def points(self) -> float:
        if self.skipped:
            return 0.0
        return sum(c.points for c in self.checks if c.status != "NA")

    @property
    def applicable_max(self) -> float:
        if self.skipped:
            return 0.0
        return sum(c.max_points for c in self.checks if c.status != "NA")

    @property
    def status(self) -> str:
        if self.skipped:
            return "NA"
        active = [c for c in self.checks if c.status != "NA"]
        if not active:
            return "NA"
        if all(c.status == "PASS" for c in active):
            return "PASS"
        if self.points <= 0.0:
            return "FAIL"
        return "PARTIAL"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "pillar": self.pillar,
            "title": self.title,
            "status": self.status,
            "points": round(self.points, 2),
            "max_points": round(self.max_points, 2),
            "applicable_max": round(self.applicable_max, 2),
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "checks": [c.to_dict() for c in self.checks],
        }


@dataclass
class SuiteContext:
    bin_dir: Path
    install_root: Path
    cli_dir: Path
    profile_ps1: Path
    llamacpp_dir: Path
    model_path: Path
    blender_exe: Path
    blender_probe: Path
    pytorch_daily_dir: Path
    venv_python: Path
    oneapi_root: Path
    cache_dir: Path
    compute_cap: str
    mode: str  # "quick", "full", "only"
    selected_categories: List[str]
    timeout_scale: float = 1.0
    shared_metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def is_quick(self) -> bool:
        return self.mode == "quick"


def get_oneapi_bin_dirs(oneapi_root: Path = DEFAULT_ONEAPI_ROOT) -> List[str]:
    subdirs = [
        r"compiler\latest\bin",
        r"umf\latest\bin",
        r"tcm\latest\bin",
        r"mkl\latest\bin",
        r"dnnl\latest\bin",
        r"tbb\latest\bin",
        r"ocloc\latest\bin",
    ]
    out: List[str] = []
    for sub in subdirs:
        p = oneapi_root / sub
        if p.is_dir():
            out.append(str(p))
    return out


def read_registry_path(hive: int, subkey: str) -> str:
    try:
        with winreg.OpenKey(hive, subkey, 0, winreg.KEY_READ) as k:
            val, _ = winreg.QueryValueEx(k, "Path")
            return str(val) if val else ""
    except OSError:
        return ""


def get_user_path_from_registry() -> str:
    return read_registry_path(winreg.HKEY_CURRENT_USER, r"Environment")


def get_machine_path_from_registry() -> str:
    return read_registry_path(
        winreg.HKEY_LOCAL_MACHINE,
        r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment",
    )


def build_fresh_registry_env() -> Dict[str, str]:
    """Construct a clean environment whose PATH matches a brand-new terminal."""
    env = os.environ.copy()
    machine = get_machine_path_from_registry()
    user = get_user_path_from_registry()
    parts = [p for p in (machine, user) if p]
    env["PATH"] = os.path.expandvars(";".join(parts))
    # Clear any pre-activated cuda-a770 toggle vars so fresh-PATH checks are honest
    for k in (
        "CUDA_A770_BIN_DIR",
        "CUDA_A770_AUTO_ENABLE",
        "CUDA_A770_SPOOF_NAME",
        "CUDA_A770_FP64_MODE",
        "CUDA_A770_TRACE",
        "CUDA_A770_COMPUTE_CAP",
    ):
        env.pop(k, None)
    return env


def build_layer_a_env(ctx: SuiteContext, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = os.environ.copy()
    oneapi_dirs = get_oneapi_bin_dirs(ctx.oneapi_root)
    prepend = [str(ctx.bin_dir)] + oneapi_dirs
    env["PATH"] = ";".join(prepend) + ";" + env.get("PATH", "")
    env["CUDA_A770_BIN_DIR"] = str(ctx.bin_dir)
    env["CUDA_A770_CACHE_DIR"] = str(ctx.cache_dir)
    env["ZES_ENABLE_SYSMAN"] = "1"
    env["UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = "1"
    env["PYTHONUTF8"] = "1"
    if extra:
        env.update(extra)
    return env


def build_python_env(ctx: SuiteContext, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    env = build_layer_a_env(ctx)
    env["CUDA_A770_AUTO_ENABLE"] = "1"
    py_root = str(REPO_ROOT / "python")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{py_root};{existing_pp}" if existing_pp else py_root
    if "HF_HOME" not in env:
        env["HF_HOME"] = str(DEFAULT_TESTBED / "hf_cache")
    if extra:
        env.update(extra)
    return env


def run_subprocess(
    cmd: List[str],
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[Path] = None,
    timeout: float = 120.0,
    stdin_devnull: bool = True,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            cwd=str(cwd) if cwd else None,
            stdin=subprocess.DEVNULL if stdin_devnull else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        dt_s = time.perf_counter() - t0
        return {
            "rc": proc.returncode,
            "stdout": proc.stdout or "",
            "stderr": proc.stderr or "",
            "combined": (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else ""),
            "timed_out": False,
            "duration_s": dt_s,
            "error": None,
        }
    except subprocess.TimeoutExpired as exc:
        dt_s = time.perf_counter() - t0
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return {
            "rc": -1,
            "stdout": out,
            "stderr": err,
            "combined": out + ("\n" + err if err else ""),
            "timed_out": True,
            "duration_s": dt_s,
            "error": f"Timeout after {timeout:.1f}s",
        }
    except OSError as exc:
        dt_s = time.perf_counter() - t0
        return {
            "rc": -2,
            "stdout": "",
            "stderr": "",
            "combined": "",
            "timed_out": False,
            "duration_s": dt_s,
            "error": f"{type(exc).__name__}: {exc}",
        }


def parse_c_suite_summary(output: str) -> Tuple[int, int, int, List[Tuple[str, str, str]]]:
    """Parse TestStats output: lines with [PASS]/[FAIL]/[SKIP] and summary line."""
    entries: List[Tuple[str, str, str]] = []
    for line in output.splitlines():
        m = re.match(r"^\s*\[(PASS|FAIL|SKIP)\]\s+(.+?)(?:\s{2,}(.*))?$", line)
        if m:
            entries.append((m.group(1), m.group(2).strip(), (m.group(3) or "").strip()))

    m_sum = re.search(r"Summary:\s*(\d+)\s+passed,\s*(\d+)\s+failed,\s*(\d+)\s+skipped", output)
    if m_sum:
        return int(m_sum.group(1)), int(m_sum.group(2)), int(m_sum.group(3)), entries

    passed = sum(1 for st, _, _ in entries if st == "PASS")
    failed = sum(1 for st, _, _ in entries if st == "FAIL")
    skipped = sum(1 for st, _, _ in entries if st == "SKIP")
    return passed, failed, skipped, entries


def proportional_status(points: float, max_points: float, failed: int = 0) -> str:
    if max_points <= 0:
        return "NA"
    if failed == 0 and points >= max_points - 1e-6:
        return "PASS"
    if points <= 0.0:
        return "FAIL"
    return "PARTIAL"


def has_garbled_repetition(text: str, min_run: int = 8) -> bool:
    """Detect degenerate single-character repetition like 'GGGGGGGGGGGG'."""
    if not text:
        return True
    cleaned = text.strip()
    if not cleaned:
        return True
    return re.search(r"(.)\1{" + str(min_run - 1) + r",}", cleaned) is not None


def _summarize_pillar(cats: List[CategoryResult]) -> Dict[str, float]:
    raw_pts = sum(c.points for c in cats if not c.skipped)
    raw_max = sum(c.max_points for c in cats)
    app_max = sum(c.applicable_max for c in cats if not c.skipped)
    pct_of_applicable = (raw_pts / app_max * 100.0) if app_max > 0 else 0.0
    return {
        "score": round(raw_pts, 2),
        "max_score": round(raw_max, 2),
        "applicable_max": round(app_max, 2),
        "pct_of_applicable": round(pct_of_applicable, 2),
    }


def build_scorecard(ctx: SuiteContext, categories: List[CategoryResult], elapsed_s: float) -> Dict[str, Any]:
    compat_cats = [c for c in categories if c.pillar == "compatibility"]
    usab_cats = [c for c in categories if c.pillar == "usability"]
    compat_sum = _summarize_pillar(compat_cats)
    usab_sum = _summarize_pillar(usab_cats)

    return {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "mode": ctx.mode,
        "selected_categories": ctx.selected_categories,
        "bin_dir": str(ctx.bin_dir),
        "install_root": str(ctx.install_root),
        "llamacpp_dir": str(ctx.llamacpp_dir),
        "model_path": str(ctx.model_path),
        "compute_cap": ctx.compute_cap,
        "elapsed_s": round(elapsed_s, 2),
        # Top-level explicit scores for automated Phase 3 gating
        "compat_score": compat_sum["score"],
        "compat_max": compat_sum["max_score"],
        "compat_applicable_max": compat_sum["applicable_max"],
        "compat_pct_of_applicable": compat_sum["pct_of_applicable"],
        "usability_score": usab_sum["score"],
        "usability_max": usab_sum["max_score"],
        "usability_applicable_max": usab_sum["applicable_max"],
        "usability_pct_of_applicable": usab_sum["pct_of_applicable"],
        "total_score": round(compat_sum["score"] + usab_sum["score"], 2),
        "total_max": round(compat_sum["max_score"] + usab_sum["max_score"], 2),
        "total_applicable_max": round(compat_sum["applicable_max"] + usab_sum["applicable_max"], 2),
        "categories": [c.to_dict() for c in categories],
        "shared_metrics": ctx.shared_metrics,
    }


def render_markdown(card: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# cuda-a770 Universal Compatibility & Usability Scorecard")
    lines.append("")
    lines.append(f"- **Timestamp**: `{card['timestamp']}`")
    lines.append(f"- **Mode**: `{card['mode']}` (elapsed `{card['elapsed_s']:.2f}s`)")
    lines.append(f"- **Bin Dir**: `{card['bin_dir']}`")
    lines.append(f"- **Install Root**: `{card['install_root']}`")
    lines.append(f"- **Compute Cap**: `{card['compute_cap']}`")
    lines.append("")
    lines.append("## Score Summary")
    lines.append("")
    lines.append("| Pillar | Earned | Applicable Max | Full Rubric Max | % of Applicable |")
    lines.append("| :--- | ---: | ---: | ---: | ---: |")
    lines.append(
        f"| **Compatibility** | **{card['compat_score']:.2f}** | {card['compat_applicable_max']:.2f} | "
        f"{card['compat_max']:.2f} | {card['compat_pct_of_applicable']:.1f}% |"
    )
    lines.append(
        f"| **Usability** | **{card['usability_score']:.2f}** | {card['usability_applicable_max']:.2f} | "
        f"{card['usability_max']:.2f} | {card['usability_pct_of_applicable']:.1f}% |"
    )
    total_app = card["total_applicable_max"]
    total_pct = (card["total_score"] / total_app * 100.0) if total_app > 0 else 0.0
    lines.append(
        f"| **Total** | **{card['total_score']:.2f}** | {total_app:.2f} | "
        f"{card['total_max']:.2f} | {total_pct:.1f}% |"
    )
    lines.append("")

    for pillar_key, pillar_title in (("compatibility", "Compatibility Rubric (100 pts)"), ("usability", "Usability Rubric (100 pts)")):
        lines.append(f"## {pillar_title}")
        lines.append("")
        lines.append("| Category | Status | Score | Detail |")
        lines.append("| :--- | :---: | ---: | :--- |")
        for cat in card["categories"]:
            if cat["pillar"] != pillar_key:
                continue
            if cat["skipped"]:
                lines.append(f"| `{cat['id']}` ({cat['title']}) | `NA` | N/A / {cat['max_points']:.0f} | {cat['skip_reason']} |")
            else:
                lines.append(
                    f"| `{cat['id']}` ({cat['title']}) | `{cat['status']}` | "
                    f"{cat['points']:.2f} / {cat['applicable_max']:.2f} | {len(cat['checks'])} checks |"
                )
        lines.append("")

    lines.append("## Detailed Checks")
    lines.append("")
    for cat in card["categories"]:
        lines.append(f"### `{cat['id']}` — {cat['title']} (`{cat['status']}`)")
        lines.append("")
        if cat["skipped"]:
            lines.append(f"> Skipped / N/A: {cat['skip_reason']}")
            lines.append("")
            continue
        lines.append("| Check | Status | Points | Time (s) | Detail |")
        lines.append("| :--- | :---: | ---: | ---: | :--- |")
        for chk in cat["checks"]:
            det = str(chk["detail"]).replace("|", "/").replace("\n", " ").strip()
            if len(det) > 180:
                det = det[:177] + "..."
            pts_txt = "N/A" if chk["status"] == "NA" else f"{chk['points']:.2f}/{chk['max_points']:.2f}"
            lines.append(f"| `{chk['name']}` | `{chk['status']}` | {pts_txt} | {chk['duration_s']:.2f} | {det} |")
        lines.append("")

    return "\n".join(lines) + "\n"


def print_summary_table(card: Dict[str, Any]) -> None:
    print("\n" + "=" * 86)
    print(f"cuda-a770 Scorecard  |  mode={card['mode']}  |  elapsed={card['elapsed_s']:.2f}s  |  {card['timestamp']}")
    print("=" * 86)
    print(f"{'Pillar':<15} {'Category':<26} {'Status':<8} {'Score':>14}   Detail")
    print("-" * 86)
    for cat in card["categories"]:
        if cat["skipped"]:
            sc = f"N/A/{cat['max_points']:.0f}"
            det = cat["skip_reason"][:36]
        else:
            sc = f"{cat['points']:.2f}/{cat['applicable_max']:.2f}"
            n_pass = sum(1 for c in cat["checks"] if c["status"] == "PASS")
            n_tot = sum(1 for c in cat["checks"] if c["status"] != "NA")
            det = f"{n_pass}/{n_tot} checks passed"
        print(f"{cat['pillar']:<15} {cat['id']:<26} {cat['status']:<8} {sc:>14}   {det}")
    print("-" * 86)
    print(
        f"COMPAT SCORE    : {card['compat_score']:6.2f} / {card['compat_applicable_max']:6.2f} applicable "
        f"(full={card['compat_max']:.0f}, {card['compat_pct_of_applicable']:.1f}%)"
    )
    print(
        f"USABILITY SCORE : {card['usability_score']:6.2f} / {card['usability_applicable_max']:6.2f} applicable "
        f"(full={card['usability_max']:.0f}, {card['usability_pct_of_applicable']:.1f}%)"
    )
    print(
        f"TOTAL SCORE     : {card['total_score']:6.2f} / {card['total_applicable_max']:6.2f} applicable "
        f"(full={card['total_max']:.0f})"
    )
    print("=" * 86)


def write_reports(card: Dict[str, Any], json_path: Optional[Path], md_path: Optional[Path]) -> None:
    if json_path is not None:
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if md_path is not None:
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text(render_markdown(card), encoding="utf-8")
