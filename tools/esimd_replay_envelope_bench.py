#!/usr/bin/env python3
"""Measured-only ESIMD kernel envelope benchmark via Level Zero command-list replay.

Why L0 command-list replay instead of eager launch loops:
On WDDM immediate queues each standalone kernel submission carries a ~45-50 us launch
quantum on reference Xeon D-1581 / A770 hosts. Micro-kernels (e.g. ~4 us LayerNorm)
measured in per-launch eager loops report launch-quantum noise rather than GPU kernel
duration. Recording N back-to-back kernel nodes into a prebuilt Level Zero command list
(L0ReplaySession) and replaying with one submission removes per-kernel host launch
overhead so XPU events measure sustained GPU kernel execution.

Statistics design (anti-outlier, paired interleaved):
Each round measures baseline and candidate back-to-back interleaved (order alternated
across batches to cancel clock drift) and forms paired ratios baseline_us/candidate_us
(>1 means candidate is faster). Rather than ratio-of-minimums (which is inflated by any
one-sided WDDM stall spike on baseline), this tool reports median ratio and 10th-percentile
(P10) ratio over rounds, and marks a point `qualifies` only when BOTH configured bounds
hold (defaults: median_ratio >= 1.02 and p10_ratio >= 1.0). All thresholds are explicit
CLI/config parameters and all reported ratios are computed strictly from timed runs.

`derive_grid_boxes` extracts maximal axis-aligned qualifying rectangles from measured
points on a complete Cartesian grid and refuses rectangles that enclose missing or
non-qualifying points (no extrapolation over unmeasured holes).

Module import is pure stdlib and torch-free; Level Zero / torch imports happen lazily
inside the hardware runner so unit tests run offline on CPU.

CLI example (on A770, under gpu_lock.py):
  python -B tools/esimd_replay_envelope_bench.py --family gemv_bf16 \
    --candidate-stem gemv_bf16_t2b_opt --baseline-stem gemv_bf16_r1 \
    --grid '[{"M":64,"K":8192},{"M":4096,"K":1024}]' --out report.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import statistics
import sys

REPORT_KIND = "esimd_replay_envelope_bench"
SCHEMA_VERSION = 1
RATIO_DIRECTION = "baseline_us_per_node/candidate_us_per_node (>1 means candidate faster)"


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def _is_pos_int(v) -> bool:
    return type(v) is int and v >= 1


def percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        raise ValueError("percentile of empty sequence")
    if not (0.0 <= q <= 1.0):
        raise ValueError(f"q must be in [0, 1], got {q}")
    vals = sorted(sorted_vals)
    if len(vals) == 1:
        return float(vals[0])
    pos = q * (len(vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(vals[lo])
    frac = pos - lo
    return float(vals[lo] * (1.0 - frac) + vals[hi] * frac)


def validate_config(config: dict) -> list[str]:
    errors: list[str] = []
    if not isinstance(config, dict):
        return ["config must be a dict"]
    for key in ("chain_len", "rounds", "reps_per_round", "batches_per_round"):
        if not _is_pos_int(config.get(key)):
            errors.append(f"config.{key} must be a positive int")
    for key in ("min_median_ratio", "min_p10_ratio"):
        if not _is_num(config.get(key)) or config.get(key, 0) < 0:
            errors.append(f"config.{key} must be finite and >= 0")
    return errors


def normalize_config(config: dict | None = None) -> dict:
    base = {
        "chain_len": 32,
        "rounds": 7,
        "reps_per_round": 8,
        "batches_per_round": 4,
        "min_median_ratio": 1.02,
        "min_p10_ratio": 1.0,
    }
    if config is not None:
        if not isinstance(config, dict):
            raise ValueError("config must be a dict or None")
        unknown = sorted(set(config) - set(base))
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        base.update(config)
    errs = validate_config(base)
    if errs:
        raise ValueError("invalid config: " + "; ".join(errs))
    return base


def analyze_pairs(pairs, *, min_median_ratio: float = 1.02, min_p10_ratio: float = 1.0) -> dict:
    if not isinstance(pairs, (list, tuple)) or len(pairs) == 0:
        raise ValueError("pairs must be a non-empty sequence of (baseline_us, candidate_us)")
    clean: list[tuple[float, float]] = []
    for i, item in enumerate(pairs):
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"pairs[{i}] must be a 2-element sequence")
        b, c = item
        if not _is_num(b) or not _is_num(c) or b <= 0 or c <= 0:
            raise ValueError(f"pairs[{i}] durations must be finite and > 0, got {(b, c)}")
        clean.append((float(b), float(c)))
    if not (_is_num(min_median_ratio) and min_median_ratio >= 0 and _is_num(min_p10_ratio) and min_p10_ratio >= 0):
        raise ValueError("thresholds must be finite numbers >= 0")

    bases = [b for b, _ in clean]
    cands = [c for _, c in clean]
    ratios = [b / c for b, c in clean]
    med_ratio = statistics.median(ratios)
    p10 = percentile(ratios, 0.10)
    p75 = percentile(ratios, 0.75)
    p25 = percentile(ratios, 0.25)
    med_ratio_r = round(med_ratio, 4)
    p10_r = round(p10, 4)
    qualifies = bool(med_ratio_r >= min_median_ratio and p10_r >= min_p10_ratio)
    return {
        "rounds": len(clean),
        "baseline_us_per_node_median": round(statistics.median(bases), 4),
        "candidate_us_per_node_median": round(statistics.median(cands), 4),
        "ratio_of_medians": round(statistics.median(bases) / statistics.median(cands), 4),
        "median_ratio": med_ratio_r,
        "p10_ratio": p10_r,
        "min_ratio": round(min(ratios), 4),
        "max_ratio": round(max(ratios), 4),
        "iqr_ratio": round(p75 - p25, 4),
        "qualifies": qualifies,
        "ratio_direction": RATIO_DIRECTION,
    }


def derive_grid_boxes(results: list, *, x_key: str, y_key: str) -> list[dict]:
    """Maximal qualifying rectangles over complete measured Cartesian grids (no holes).

    Each result item must have meta[x_key] and meta[y_key] integers and measurement.qualifies bool.
    A candidate box over coordinate intervals [x0, x1] and [y0, y1] is valid only if every point
    in the Cartesian product of the sorted distinct x coords in [x0, x1] and distinct y coords in
    [y0, y1] exists in results and has qualifies == True. A valid box is reported only when maximal
    under inclusion among valid boxes (deduplicating subsumed boxes). Output order is canonical.
    """
    if not isinstance(results, list):
        raise ValueError("results must be a list")
    grid: dict[tuple, dict] = {}
    for i, r in enumerate(results):
        if not isinstance(r, dict) or not isinstance(r.get("meta"), dict) or not isinstance(r.get("measurement"), dict):
            raise ValueError(f"results[{i}] malformed")
        x = r["meta"].get(x_key)
        y = r["meta"].get(y_key)
        q = r["measurement"].get("qualifies")
        if type(x) is not int or type(y) is not int or type(q) is not bool:
            raise ValueError(f"results[{i}] requires int meta.{x_key}/{y_key} and bool measurement.qualifies")
        if (x, y) in grid:
            raise ValueError(f"duplicate grid coordinate {(x, y)}")
        mr = r["measurement"].get("median_ratio")
        if not _is_num(mr):
            raise ValueError(f"results[{i}] measurement.median_ratio must be numeric")
        grid[(x, y)] = {"qualifies": q, "median_ratio": float(mr)}

    if not grid:
        return []
    xs_all = sorted({x for x, _ in grid})
    ys_all = sorted({y for _, y in grid})
    xi_map = {x: i for i, x in enumerate(xs_all)}
    yi_map = {y: i for i, y in enumerate(ys_all)}
    nx, ny = len(xs_all), len(ys_all)

    # Build prefix sum of (present and qualifying) and total present over dense index grid.
    qual_cnt = [[0] * (ny + 1) for _ in range(nx + 1)]
    pres_cnt = [[0] * (ny + 1) for _ in range(nx + 1)]
    for ix in range(nx):
        for iy in range(ny):
            cell = grid.get((xs_all[ix], ys_all[iy]))
            qv = 1 if (cell and cell["qualifies"]) else 0
            pv = 1 if cell is not None else 0
            qual_cnt[ix + 1][iy + 1] = qv + qual_cnt[ix][iy + 1] + qual_cnt[ix + 1][iy] - qual_cnt[ix][iy]
            pres_cnt[ix + 1][iy + 1] = pv + pres_cnt[ix][iy + 1] + pres_cnt[ix + 1][iy] - pres_cnt[ix][iy]

    def box_counts(i0: int, i1: int, j0: int, j1: int) -> tuple[int, int]:
        qc = qual_cnt[i1 + 1][j1 + 1] - qual_cnt[i0][j1 + 1] - qual_cnt[i1 + 1][j0] + qual_cnt[i0][j0]
        pc = pres_cnt[i1 + 1][j1 + 1] - pres_cnt[i0][j1 + 1] - pres_cnt[i1 + 1][j0] + pres_cnt[i0][j0]
        return qc, pc

    valid = []
    for i0 in range(nx):
        for i1 in range(i0, nx):
            for j0 in range(ny):
                for j1 in range(j0, ny):
                    qc, pc = box_counts(i0, i1, j0, j1)
                    expected = (i1 - i0 + 1) * (j1 - j0 + 1)
                    if qc == expected and pc == expected:
                        valid.append((i0, i1, j0, j1))

    maximal = []
    valid_set = set(valid)
    for v in valid:
        i0, i1, j0, j1 = v
        subsumed = False
        for nb_i0, nb_i1, nb_j0, nb_j1 in (
            (i0 - 1, i1, j0, j1), (i0, i1 + 1, j0, j1), (i0, i1, j0 - 1, j1), (i0, i1, j0, j1 + 1),
        ):
            if (nb_i0, nb_i1, nb_j0, nb_j1) in valid_set:
                subsumed = True
                break
        # Also check subsumption by non-unit expansions (unit steps suffice because any superset box expands by unit steps).
        if not subsumed:
            maximal.append(v)

    out = []
    for i0, i1, j0, j1 in sorted(maximal, key=lambda t: (t[0], t[2], t[1], t[3])):
        x0, x1 = xs_all[i0], xs_all[i1]
        y0, y1 = ys_all[j0], ys_all[j1]
        pts = [grid[(x, y)]["median_ratio"] for (x, y) in grid if x0 <= x <= x1 and y0 <= y <= y1]
        out.append({
            x_key + "_range": [x0, x1],
            y_key + "_range": [y0, y1],
            "point_count": (i1 - i0 + 1) * (j1 - j0 + 1),
            "min_median_ratio": round(min(pts), 4),
            "mean_median_ratio": round(sum(pts) / len(pts), 4),
        })
    return out


def build_report(case_specs: list, measure_fn, *, candidate_stem: str, baseline_stem: str, config: dict | None = None) -> dict:
    cfg = normalize_config(config)
    if not isinstance(candidate_stem, str) or not candidate_stem.strip():
        raise ValueError("candidate_stem must be a non-empty string")
    if not isinstance(baseline_stem, str) or not baseline_stem.strip():
        raise ValueError("baseline_stem must be a non-empty string")
    if candidate_stem == baseline_stem:
        raise ValueError("candidate_stem and baseline_stem must differ (avoid comparing a stem to itself)")
    if not callable(measure_fn):
        raise ValueError("measure_fn must be callable")
    if not isinstance(case_specs, list) or not case_specs:
        raise ValueError("case_specs must be a non-empty list")

    seen_ids = set()
    results = []
    for i, spec in enumerate(case_specs):
        if not isinstance(spec, dict):
            raise ValueError(f"case_specs[{i}] must be a dict")
        cid = spec.get("case_id")
        if not isinstance(cid, str) or not cid.strip():
            raise ValueError(f"case_specs[{i}].case_id must be a non-empty string")
        if cid in seen_ids:
            raise ValueError(f"duplicate case_id {cid!r}")
        seen_ids.add(cid)
        meta = spec.get("meta", {})
        if not isinstance(meta, dict):
            raise ValueError(f"case_specs[{i}].meta must be a dict")
        pairs = measure_fn(spec, cfg)
        meas = analyze_pairs(pairs, min_median_ratio=cfg["min_median_ratio"], min_p10_ratio=cfg["min_p10_ratio"])
        results.append({"case_id": cid, "meta": dict(meta), "measurement": meas})

    qual_n = sum(1 for r in results if r["measurement"]["qualifies"])
    ratios = [r["measurement"]["median_ratio"] for r in results]
    summary = {
        "total_cases": len(results),
        "qualified_cases": qual_n,
        "qualified_fraction": round(qual_n / len(results), 4),
        "min_observed_median_ratio": round(min(ratios), 4),
        "max_observed_median_ratio": round(max(ratios), 4),
        "mean_observed_median_ratio": round(sum(ratios) / len(ratios), 4),
    }
    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "candidate_stem": candidate_stem,
        "baseline_stem": baseline_stem,
        "config": cfg,
        "summary": summary,
        "results": results,
    }
    errs = validate_report(report)
    if errs:
        raise ValueError("internal report validation failed: " + "; ".join(errs))
    return report


def _validate_measurement(m: dict, label: str, errors: list[str]) -> None:
    if not isinstance(m, dict):
        errors.append(f"{label} must be a dict")
        return
    if not _is_pos_int(m.get("rounds")):
        errors.append(f"{label}.rounds must be positive int")
    for k in ("baseline_us_per_node_median", "candidate_us_per_node_median"):
        if not _is_num(m.get(k)) or m.get(k, 0) <= 0:
            errors.append(f"{label}.{k} must be finite > 0")
    for k in ("ratio_of_medians", "median_ratio", "p10_ratio", "min_ratio", "max_ratio"):
        if not _is_num(m.get(k)) or m.get(k, 0) <= 0:
            errors.append(f"{label}.{k} must be finite > 0")
    if not _is_num(m.get("iqr_ratio")) or m.get("iqr_ratio", -1) < 0:
        errors.append(f"{label}.iqr_ratio must be finite >= 0")
    if type(m.get("qualifies")) is not bool:
        errors.append(f"{label}.qualifies must be bool")
    if m.get("ratio_direction") != RATIO_DIRECTION:
        errors.append(f"{label}.ratio_direction mismatch")


def validate_report(report) -> list[str]:
    errors: list[str] = []
    if not isinstance(report, dict):
        return ["report must be a dict"]
    if type(report.get("schema_version")) is not int or report.get("schema_version") != SCHEMA_VERSION:
        errors.append("schema_version must equal 1")
    if report.get("kind") != REPORT_KIND:
        errors.append("kind mismatch")
    cs, bs = report.get("candidate_stem"), report.get("baseline_stem")
    if not isinstance(cs, str) or not cs.strip() or not isinstance(bs, str) or not bs.strip():
        errors.append("candidate_stem and baseline_stem must be non-empty strings")
    elif cs == bs:
        errors.append("candidate_stem and baseline_stem must differ")
    cfg_errs = validate_config(report.get("config"))
    errors.extend(cfg_errs)
    results = report.get("results")
    if not isinstance(results, list) or not results:
        errors.append("results must be a non-empty list")
        results = []
    ids = set()
    qual_count = 0
    for i, r in enumerate(results):
        if not isinstance(r, dict):
            errors.append(f"results[{i}] must be a dict")
            continue
        cid = r.get("case_id")
        if not isinstance(cid, str) or not cid.strip():
            errors.append(f"results[{i}].case_id invalid")
        elif cid in ids:
            errors.append(f"duplicate case_id {cid!r}")
        else:
            ids.add(cid)
        if not isinstance(r.get("meta"), dict):
            errors.append(f"results[{i}].meta must be a dict")
        m = r.get("measurement")
        _validate_measurement(m, f"results[{i}].measurement", errors)
        if isinstance(m, dict) and type(m.get("qualifies")) is bool:
            if m["qualifies"]:
                qual_count += 1
            cfg = report.get("config")
            if not validate_config(cfg) and isinstance(m.get("median_ratio"), (int, float)) and isinstance(m.get("p10_ratio"), (int, float)):
                expected_q = (m["median_ratio"] >= cfg["min_median_ratio"] and m["p10_ratio"] >= cfg["min_p10_ratio"])
                if m["qualifies"] != expected_q:
                    errors.append(f"results[{i}].measurement.qualifies inconsistent with ratios and thresholds")

    summary = report.get("summary")
    if not isinstance(summary, dict):
        errors.append("summary must be a dict")
    elif results:
        if summary.get("total_cases") != len(results):
            errors.append("summary.total_cases != len(results)")
        if summary.get("qualified_cases") != qual_count:
            errors.append("summary.qualified_cases mismatch")
    if "derived_boxes" in report and not isinstance(report["derived_boxes"], list):
        errors.append("derived_boxes must be a list when present")
    if "family" in report and not isinstance(report["family"], str):
        errors.append("family must be a string when present")
    if "chain_len_actual" in report and not _is_pos_int(report["chain_len_actual"]):
        errors.append("chain_len_actual must be positive int when present")
    return errors


class L0ReplayPairRunner:
    """Hardware runner executing paired interleaved L0 command-list replays (lazy torch import)."""

    def __init__(self, esimd_l0_path, *, kernel_dir=None, dll_path=None, l0_replay_path=None):
        self.esimd_l0_path = Path(esimd_l0_path).resolve()
        if kernel_dir is not None:
            os.environ["CUDA_A770_ESIMD_KERNEL_DIR"] = str(Path(kernel_dir).resolve())
        if dll_path is not None:
            os.environ["CUDA_A770_LAYERB_L0_DLL"] = str(Path(dll_path).resolve())

        spec = importlib.util.spec_from_file_location("_env_bench_esimd_l0", self.esimd_l0_path)
        es = importlib.util.module_from_spec(spec)
        sys.modules["_env_bench_esimd_l0"] = es
        spec.loader.exec_module(es)

        lr_path = Path(l0_replay_path).resolve() if l0_replay_path else self.esimd_l0_path.parents[1] / "l0_replay.py"
        lspec = importlib.util.spec_from_file_location("_env_bench_l0_replay", lr_path)
        lr = importlib.util.module_from_spec(lspec)
        sys.modules["_env_bench_l0_replay"] = lr
        lspec.loader.exec_module(lr)

        import torch
        self._torch = torch
        self._es = es
        self._lr = lr
        torch.xpu.init()
        lib = es._native_lib()
        if lib is None:
            raise RuntimeError(f"native layerb_l0 DLL unavailable: {es._NATIVE_LIB_ERROR}")
        self._lib = lib
        self._sess = lr.L0ReplaySession.create(lib=lib, esimd_mod=es)
        if self._sess is None:
            raise RuntimeError("L0ReplaySession unavailable on this device/driver")
        self._keepalive = []
        self._closed = False

    def _time_batch_us_per_node(self, g, chain_len: int, reps: int) -> float:
        torch = self._torch
        s_ev = torch.xpu.Event(enable_timing=True)
        e_ev = torch.xpu.Event(enable_timing=True)
        s_ev.record()
        for _ in range(reps):
            if not g.run():
                raise RuntimeError("RecordedL0Graph.run() returned False during timing")
        e_ev.record()
        torch.xpu.synchronize()
        return s_ev.elapsed_time(e_ev) * 1000.0 / (reps * chain_len)

    def measure_node_pair(self, cand_nodes: list, base_nodes: list, config: dict) -> list[tuple[float, float]]:
        if self._closed:
            raise RuntimeError("runner already closed")
        if not cand_nodes or len(cand_nodes) != len(base_nodes):
            raise ValueError("cand_nodes and base_nodes must be non-empty lists of equal length")
        chain_len = len(cand_nodes)
        # Create graphs (one per side, each containing chain_len nodes). Graph keeps tensor keepalive refs.
        g_cand = self._sess.create_graph(list(cand_nodes))
        g_base = self._sess.create_graph(list(base_nodes))
        if g_cand is None or g_base is None:
            if g_cand is not None:
                g_cand.close()
            if g_base is not None:
                g_base.close()
            raise RuntimeError("L0ReplaySession.create_graph failed for candidate or baseline nodes")

        torch = self._torch
        try:
            for _ in range(4):
                if not g_cand.run() or not g_base.run():
                    raise RuntimeError("graph warmup run failed")
            torch.xpu.synchronize()
            pairs = []
            for _r in range(config["rounds"]):
                b_batches: list[float] = []
                c_batches: list[float] = []
                for bi in range(config["batches_per_round"]):
                    # Counterbalance order each batch to cancel clock/frequency drift
                    if bi % 2 == 0:
                        b_us = self._time_batch_us_per_node(g_base, chain_len, config["reps_per_round"])
                        c_us = self._time_batch_us_per_node(g_cand, chain_len, config["reps_per_round"])
                    else:
                        c_us = self._time_batch_us_per_node(g_cand, chain_len, config["reps_per_round"])
                        b_us = self._time_batch_us_per_node(g_base, chain_len, config["reps_per_round"])
                    b_batches.append(b_us)
                    c_batches.append(c_us)
                pairs.append((statistics.median(b_batches), statistics.median(c_batches)))
            return pairs
        finally:
            g_cand.close()
            g_base.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._keepalive.clear()
            self._sess.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Measured-only ESIMD envelope benchmark via L0 command-list replay (no hand-written thresholds).")
    ap.add_argument("--family", choices=("gemv_bf16", "layernorm_f16"), required=True)
    ap.add_argument("--candidate-stem", required=True)
    ap.add_argument("--baseline-stem", required=True)
    ap.add_argument("--grid", required=True, help="JSON list of shapes or path to JSON file containing a list")
    ap.add_argument("--chain-len", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--reps-per-round", type=int, default=8)
    ap.add_argument("--batches-per-round", type=int, default=4)
    ap.add_argument("--min-median-ratio", type=float, default=1.02)
    ap.add_argument("--min-p10-ratio", type=float, default=1.0)
    ap.add_argument("--esimd-l0-path", default="", help="path to esimd_l0.py (default: repo's python/cuda_a770/shims/esimd_l0.py)")
    ap.add_argument("--kernel-dir", default="", help="optional CUDA_A770_ESIMD_KERNEL_DIR override")
    ap.add_argument("--dll", default="", help="optional CUDA_A770_LAYERB_L0_DLL override")
    ap.add_argument("--derive-boxes", action="store_true", help="include maximal qualifying rectangles from measured results")
    ap.add_argument("--out", default="", help="optional atomic JSON output path")
    args = ap.parse_args(argv)

    cfg = normalize_config({
        "chain_len": args.chain_len,
        "rounds": args.rounds,
        "reps_per_round": args.reps_per_round,
        "batches_per_round": args.batches_per_round,
        "min_median_ratio": args.min_median_ratio,
        "min_p10_ratio": args.min_p10_ratio,
    })
    try:
        shapes = json.loads(Path(args.grid).read_text(encoding="utf-8")) if Path(args.grid).is_file() else json.loads(args.grid)
    except Exception as e:
        print(f"[FAIL] cannot parse --grid: {e}", file=sys.stderr)
        return 2
    if not isinstance(shapes, list) or not shapes:
        print("[FAIL] --grid must be a non-empty JSON list", file=sys.stderr)
        return 2

    try:
        meta_list = _validate_family_shapes(args.family, shapes, args.candidate_stem, args.baseline_stem, args.derive_boxes)
    except ValueError as e:
        print(f"[FAIL] invalid shapes or stems: {e}", file=sys.stderr)
        return 2

    es_path = Path(args.esimd_l0_path).resolve() if args.esimd_l0_path else (Path(__file__).resolve().parents[1] / "python/cuda_a770/shims/esimd_l0.py")
    try:
        runner = L0ReplayPairRunner(es_path, kernel_dir=args.kernel_dir or None, dll_path=args.dll or None)
    except Exception as e:
        print(f"[FAIL] L0 replay runner init failed: {e}", file=sys.stderr)
        return 2

    keep_all = []
    try:
        spec_cases = [{"case_id": f"case_{i:04d}", "meta": meta} for i, meta in enumerate(meta_list)]

        def measure_fn(spec, c_cfg):
            meta = spec["meta"]
            cand_nodes, base_nodes, extra_keep = build_family_chain_nodes(runner._es, args.family, meta, args.candidate_stem, args.baseline_stem, c_cfg["chain_len"])
            keep_all.append(extra_keep)
            return runner.measure_node_pair(cand_nodes, base_nodes, c_cfg)

        report = build_report(spec_cases, measure_fn, candidate_stem=args.candidate_stem, baseline_stem=args.baseline_stem, config=cfg)
        report["family"] = args.family
        report["chain_len_actual"] = cfg["chain_len"]
        if args.derive_boxes:
            if args.family == "gemv_bf16":
                report["derived_boxes"] = derive_grid_boxes(report["results"], x_key="M", y_key="K")
            else:
                report["derived_boxes"] = derive_grid_boxes(report["results"], x_key="cols", y_key="rows")
        errs = validate_report(report)
        if errs:
            raise ValueError("report validation failed: " + "; ".join(errs))
    finally:
        runner.close()

    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_p.with_name(f"{out_p.name}.tmp_{os.getpid()}")
        tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, out_p)
    s = report["summary"]
    print(f"ENVELOPE_BENCH_OK family={args.family} cases={s['total_cases']} qualified={s['qualified_cases']} median_ratio_range=[{s['min_observed_median_ratio']}, {s['max_observed_median_ratio']}]")
    for r in report["results"]:
        m = r["measurement"]
        print(f"  {r['meta']}: base={m['baseline_us_per_node_median']}us cand={m['candidate_us_per_node_median']}us med_ratio={m['median_ratio']} p10={m['p10_ratio']} qualifies={m['qualifies']}")
    return 0


def _validate_family_shapes(family: str, shapes: list, cand_stem: str, base_stem: str, require_unique: bool) -> list[dict]:
    if cand_stem == base_stem:
        raise ValueError("candidate_stem must differ from baseline_stem")
    out = []
    seen = set()
    for sh in shapes:
        if not isinstance(sh, dict):
            raise ValueError(f"shape must be dict, got {sh!r}")
        if family == "gemv_bf16":
            m, k = sh.get("M"), sh.get("K")
            if type(m) is not int or type(k) is not int or m < 1 or k < 1:
                raise ValueError(f"GEMV shape needs positive int M, K: {sh}")
            key = (m, k)
            meta = {"M": m, "K": k}
        elif family == "layernorm_f16":
            rows, cols = sh.get("rows"), sh.get("cols")
            if type(rows) is not int or type(cols) is not int or rows < 1 or cols < 1:
                raise ValueError(f"LayerNorm shape needs positive int rows, cols: {sh}")
            key = (cols, rows)
            meta = {"rows": rows, "cols": cols}
        else:
            raise ValueError(f"unknown family {family!r}")
        if require_unique and key in seen:
            raise ValueError(f"duplicate shape for box derivation: {sh}")
        seen.add(key)
        out.append(meta)
    return out


def build_family_chain_nodes(es, family: str, meta: dict, cand_stem: str, base_stem: str, chain: int):
    """Build `chain` candidate and `chain` baseline nodes with distinct output buffers.

    Signature checked against es._KERNEL_SPECS so wrong ABI stems fail fast before launch.
    Returns (cand_nodes, base_nodes, keepalive_tensors).
    """
    _validate_family_shapes(family, [meta], cand_stem, base_stem, True)
    if type(chain) is not int or chain < 1:
        raise ValueError("chain must be a positive int")
    if cand_stem not in es._KERNEL_SPECS or base_stem not in es._KERNEL_SPECS:
        raise ValueError(f"stems must exist in _KERNEL_SPECS: {cand_stem}, {base_stem}")

    import torch
    keep = []
    cand_nodes, base_nodes = [], []
    if family == "gemv_bf16":
        m, k = meta["M"], meta["K"]
        if es._KERNEL_SPECS[cand_stem].sig != "pppii" or es._KERNEL_SPECS[base_stem].sig != "pppiii":
            raise ValueError("gemv_bf16 builder requires candidate sig pppii and baseline sig pppiii")
        w = (torch.randn(m, k, dtype=torch.float32) * 0.05).to(torch.bfloat16).xpu()
        x = (torch.randn(1, k, dtype=torch.float32) * 0.5).to(torch.bfloat16).xpu()
        keep.extend([w, x])
        for _ in range(chain):
            yc = torch.empty((1, m), dtype=torch.bfloat16, device="xpu")
            yb = torch.empty((1, m), dtype=torch.bfloat16, device="xpu")
            keep.extend([yc, yb])
            cand_nodes.append((cand_stem, (m + 3) // 4, (w, x, yc, m, k)))
            base_nodes.append((base_stem, (m + 15) // 16, (w, x, yb, m, k, 1)))
    else:
        rows, cols = meta["rows"], meta["cols"]
        if es._KERNEL_SPECS[cand_stem].sig != "ppppif" or es._KERNEL_SPECS[base_stem].sig != "ppppif":
            raise ValueError("layernorm_f16 builder requires sig ppppif for both stems")
        w = torch.ones(cols, dtype=torch.float16, device="xpu")
        b = torch.zeros(cols, dtype=torch.float16, device="xpu")
        keep.extend([w, b])
        for _ in range(chain):
            x = torch.randn(rows, cols, dtype=torch.float32).to(torch.float16).xpu()
            yc = torch.empty_like(x)
            yb = torch.empty_like(x)
            keep.extend([x, yc, yb])
            cand_nodes.append((cand_stem, rows, (x, w, b, yc, cols, 1e-5)))
            base_nodes.append((base_stem, rows, (x, w, b, yb, cols, 1e-5)))
    return cand_nodes, base_nodes, keep


if __name__ == "__main__":
    sys.exit(main())
