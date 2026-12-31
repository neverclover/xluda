"""Lazy health probes and cached status snapshot for XLUDA workarounds (ROADMAP P0.5).

Conventions (aligned with ``_workarounds.py``):
- ``healthy`` in probe results means **native upstream capability is healthy**. Healthy probes
  disarm our workaround (``probe_healthy``); failed native probes arm it (``probe_failed``).
- Probes never run at import time or during ``enable()`` startup. ``collect_status_snapshot``
  defaults to ``run_probes=False`` (reads cached results only; uncached probes report
  ``state="pending_probe"`` and ``needs_probe=True`` instead of pretending to have probed).
- ``run_probes=True`` runs real XPU checks lazily through ``WorkaroundRegistry`` single-flight
  resolution and stores results in ``ProbeCache`` keyed by torch metadata version + Windows PnP
  driver version + probe schema version.
- No torch import at module import time.

CLI:
    python -m cuda_a770._workaround_probes status [--run-probes] [--json]
"""
from __future__ import annotations

import argparse
import functools
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import winreg
from typing import Mapping

from ._workarounds import ProbeCache, Workaround, WorkaroundRegistry

PROBE_SCHEMA_VERSION = 1
FP8_WA_ID = "fp8_scaled_mm_bf16_emulation"
GQA_WA_ID = "sdpa_enable_gqa_workaround"
GQA_PROBE_ATOL = 2e-2

DEFAULT_WORKAROUNDS = (
    Workaround(
        id=FP8_WA_ID,
        fixed_in_version="",
        tier="emulation",
        env_var="CUDA_A770_WORKAROUND_FP8",
        probe_version=PROBE_SCHEMA_VERSION,
    ),
    Workaround(
        id=GQA_WA_ID,
        fixed_in_version="",
        tier="exact",
        env_var="CUDA_A770_WORKAROUND_ENABLE_GQA",
        probe_version=PROBE_SCHEMA_VERSION,
    ),
)


def _truthy_state_text() -> str:
    return "xpu"


@functools.lru_cache(maxsize=1)
def _pnp_driver_version() -> str:
    """Read-only Windows PnP display driver version from registry (never raises)."""
    base = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        for sub in ("0000", "0001", "0002"):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, base + "\\" + sub) as key:
                    val, _ = winreg.QueryValueEx(key, "DriverVersion")
                    if val:
                        return str(val)
            except OSError:
                continue
    except Exception:
        pass
    return "unknown"


def _torch_metadata_version() -> str:
    try:
        return importlib.metadata.version("torch")
    except Exception:
        return "unknown"


def default_probe_fingerprint() -> dict:
    """Deterministic probe cache fingerprint without importing torch or touching GPU."""
    return {
        "torch_meta_version": _torch_metadata_version(),
        "driver_pnp": _pnp_driver_version(),
        "probe_schema": PROBE_SCHEMA_VERSION,
    }


def default_cache_dir() -> Path:
    base = os.environ.get("CUDA_A770_CACHE_DIR")
    if base:
        return Path(base) / "probes"
    local = os.environ.get("LOCALAPPDATA")
    if local:
        return Path(local) / "cuda-a770" / "cache" / "probes"
    return Path.home() / ".cache" / "cuda-a770" / "probes"


def probe_enable_gqa_native() -> tuple[bool, dict]:
    """Lazy XPU numerical check of stock ``enable_gqa=True`` vs manual GQA expansion."""
    import torch
    import torch.nn.functional as F

    if not getattr(torch, "xpu", None) or not torch.xpu.is_available():
        return False, {"reason": "torch_xpu_unavailable"}
    dev = "xpu"
    torch.manual_seed(0)
    q = torch.randn((1, 4, 8, 32), device=dev, dtype=torch.bfloat16)
    k = torch.randn((1, 2, 8, 32), device=dev, dtype=torch.bfloat16)
    v = torch.randn((1, 2, 8, 32), device=dev, dtype=torch.bfloat16)
    try:
        out_native = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
    except TypeError as e:
        return False, {"reason": "enable_gqa_type_error", "error": str(e)[:160]}
    k_ref = k.repeat_interleave(2, dim=1)
    v_ref = v.repeat_interleave(2, dim=1)
    out_ref = F.scaled_dot_product_attention(q, k_ref, v_ref, enable_gqa=False)
    max_err = float((out_native.float() - out_ref.float()).abs().max().item())
    healthy = bool(max_err <= GQA_PROBE_ATOL)
    return healthy, {"max_abs_err": round(max_err, 6), "atol": GQA_PROBE_ATOL}


def probe_fp8_scaled_mm_native() -> tuple[bool, dict]:
    """Lazy XPU probe of native FP8 ``_scaled_mm`` accuracy/availability vs FP32 reference."""
    import torch

    if not getattr(torch, "xpu", None) or not torch.xpu.is_available():
        return False, {"reason": "torch_xpu_unavailable"}
    if not hasattr(torch, "float8_e4m3fn") or not hasattr(torch, "_scaled_mm"):
        return False, {"reason": "torch_fp8_api_missing"}
    dev = "xpu"
    m, k, n = 64, 64, 64
    torch.manual_seed(0)
    a_fp = torch.randn((m, k), device=dev, dtype=torch.float32).clamp(-2.0, 2.0)
    b_fp = torch.randn((n, k), device=dev, dtype=torch.float32).clamp(-2.0, 2.0)
    a = a_fp.to(torch.float8_e4m3fn)
    b = b_fp.to(torch.float8_e4m3fn)
    try:
        out = torch._scaled_mm(a, b.t().contiguous(), scale_a=torch.tensor(1.0, device=dev), scale_b=torch.tensor(1.0, device=dev), out_dtype=torch.bfloat16)
    except Exception as e:
        return False, {"reason": "native_fp8_call_unavailable_or_failed", "error_type": type(e).__name__}
    # Reconstruct dequantized FP32 operands from FP8 values to isolate rounding tolerance honestly.
    ref = (a.float() @ b.float().t()).to(torch.bfloat16).float()
    max_err = float((out.float() - ref).abs().max().item())
    atol = 0.25
    healthy = bool(max_err <= atol)
    return healthy, {"max_abs_err": round(max_err, 5), "atol": atol, "shape": [m, n, k]}


def _default_runner_for(w_id: str):
    if w_id == FP8_WA_ID:
        return probe_fp8_scaled_mm_native
    if w_id == GQA_WA_ID:
        return probe_enable_gqa_native
    raise KeyError(f"no default probe registered for {w_id}")


def collect_status_snapshot(
    run_probes: bool = False,
    cache_dir: Path | str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    fingerprint: dict | None = None,
    probe_runner_map: Mapping[str, object] | None = None,
) -> dict:
    """Collect active workaround decisions and cached probe metadata as JSON-safe dict.

    With ``run_probes=False`` no probe function is executed (even if supplied): decisions use
    cached results when present and report ``state='pending_probe'`` where no evidence exists.
    For ``pending_probe`` entries ``armed`` reflects the engine's conservative fallback (True)
    until a probe proves native health; ``state`` and ``needs_probe`` always disambiguate that
    from a probe-confirmed workaround.
    Explicit env overrides (``1``/``on``/``force`` and ``0``/``off``) are honored by the registry;
    ``reprobe`` clears matching cached records and (only when ``run_probes=True``) re-probes.
    """
    src_env = os.environ if env is None else env
    effective_env = dict(src_env)
    cdir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
    fp = dict(fingerprint) if fingerprint is not None else default_probe_fingerprint()

    cache = ProbeCache(str(cdir), fp, max_entries=64)
    reprobe_requested = False
    for w in DEFAULT_WORKAROUNDS:
        if effective_env.get(w.env_var) == "reprobe":
            reprobe_requested = True
            cache.clear_matching(w.id)
            effective_env.pop(w.env_var, None)

    runner = None
    if run_probes:
        def runner(w: Workaround):
            fn = None
            if probe_runner_map is not None and w.id in probe_runner_map:
                fn = probe_runner_map[w.id]
            else:
                fn = _default_runner_for(w.id)
            return fn()

    registry = WorkaroundRegistry()
    for w in DEFAULT_WORKAROUNDS:
        registry.register(w)
    decisions = registry.resolve(
        runtime_version=str(fp.get("torch_meta_version") or "unknown"),
        probe_cache=cache,
        env=effective_env,
        probe_runner=runner,
        fingerprint=fp,
    )

    wa_list = []
    any_pending = False
    for w in DEFAULT_WORKAROUNDS:
        d = decisions[w.id]
        needs = bool(d.needs_probe)
        any_pending = any_pending or needs
        state = "pending_probe" if needs else ("armed" if d.armed else "inactive")
        wa_list.append({
            "id": w.id,
            "state": state,
            "armed": bool(d.armed),
            "needs_probe": needs,
            "reason": d.reason,
            "tier": w.tier,
            "env_var": w.env_var,
        })

    warnings = []
    if any_pending and not run_probes:
        warnings.append("pending_probes_not_executed_pass_live_probes_to_measure")
    if run_probes:
        warnings.append("live_probes_executed_and_cached")
    if reprobe_requested and not run_probes:
        warnings.append("reprobe_cache_cleared_but_live_probes_off")

    return {
        "cache_dir": str(cdir),
        "runtime_version": str(fp.get("torch_meta_version") or "unknown"),
        "fingerprint": fp,
        "live_probes": bool(run_probes),
        "workarounds": wa_list,
        "warnings": warnings,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="XLUDA workaround health/status CLI")
    parser.add_argument("action", nargs="?", default="status", choices=["status"])
    parser.add_argument("--run-probes", action="store_true", help="Execute live XPU health probes and cache results")
    parser.add_argument("--json", action="store_true", help="Print JSON snapshot")
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args(argv)
    snap = collect_status_snapshot(run_probes=args.run_probes, cache_dir=args.cache_dir)
    if args.json:
        print(json.dumps(snap, indent=2, sort_keys=True))
    else:
        for w in snap["workarounds"]:
            print(f"{w['id']}: state={w['state']} reason={w['reason']} tier={w['tier']} override_env={w['env_var']}")
        for note in snap["warnings"]:
            print(f"note: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
