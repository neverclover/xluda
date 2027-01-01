"""CPU-only Wave N2 scenarios. All results are estimates, never benchmark data.

R1/R2 are conditional public-call budgets. Preserve unassigned wall time
when replacing particular control stages. No lab timing prices a public op.
R3 models queued, pre-bound native calls, with overlapping device and host
service. The FA decode metric is a regression control outside that segment.
"""

import math


def build_default_params() -> dict:
    """Return an independent, JSON-compatible snapshot and editable assumptions."""
    return {
        "measured_inputs": {
            # ai_ops_scorecard.json, tracks[].metrics and top-level score.
            "total_score": 100.0,
            "fused_recurrent_gated_delta_rule_ms": 2.1678400022210553,
            "fi_paged_prefill_b2_q256_kv512_ms": 3.762,
            "fa_kvcache_paged_decode_b8_s1024_ms": 0.297,
            # test_rope_kv_append_f16_lab.py, test_pipeline, per queued step.
            "rope_append_pair_us": 119.67,
            "rope_append_fused_us": 59.45,
            # shims/decode_replay.py, _EMBEDDED_MODEL_PARAMS. Fitted host
            # calibration for one list and warm reset, including prod.
            "immediate": {
                "cl_replay_host_us": 17.5965,
                # l0_graph_policy.py, calibration point 1, replay_run_host_us.
                "single_replay_host_us": 19.907,
                "cl_create_overhead_us": 0.0,
                "rerecord_per_node_us": 10.32816,
            },
            "queue": {
                "cl_replay_host_us": 73.7845,
                "single_replay_host_us": 41.983,
                "cl_create_overhead_us": 60.962397,
                "rerecord_per_node_us": 60.753762,
            },
        },
        "assumed_params": {
            "batch_sync_ms": 0.90,  # exposed final drain per batch
            "fuse_gdn_prep": True,
            "gdn_match": True,
            "gdn_write_bthd": True,
            # Frozen reference charges protect the unassigned balance when
            # varying candidate service times. These are NOT stage measurements.
            "gdn_control_fixed_ms": 0.42 + 0.05 + 0.085 + 0.90 / 10,
            "gdn_prep_ms": 0.70,
            "gdn_kernel_ms": 0.42,
            "gdn_fused_work_ms": 0.12,  # extra input work only
            "gdn_bthd_write_ms": 0.02,
            "gdn_restore_ms": 0.09,
            "gdn_launch_ms": 0.05,
            "gdn_python_ms": 0.085,
            "eliminate_kv_gather": True,
            "prefill_match": True,
            "tile_gathered_prefill": False,  # intermediate control with contiguous KV
            "prefill_control_fixed_ms": 0.035 + 0.05 + 0.075 + 0.90 / 20,
            "prefill_legacy_gather_ms": 1.35,
            "prefill_legacy_backend_ms": 1.80,
            "prefill_kernel_ms": 0.43,
            "prefill_page_walk_ms": 0.055,
            "prefill_prep_ms": 0.035,
            "prefill_launch_ms": 0.05,
            "prefill_python_ms": 0.075,
            "replay_chain": True,
            "fuse_rope_append": False,  # isolate replay of the production pair
            "is_immediate_stream": True,
            "replays_per_recording": 16,
            "rope_pair_device_us": 30.0,
            "rope_fused_device_us": 20.0,
            "replay_dispatch_us": 6.0,
            "replay_extra_node_us": 2.0,
            "pair_replay_host_us": None,  # override the cross-size proxy for this stream
            # Conditional on warm replay. None selects the old 1/R scenario.
            "signature_change_rate": None,
            # Disjoint fractions of all steps. Supply costs for nonzero rates.
            "cold_rate": 0.0,
            "new_stream_rate": 0.0,
            "direct_rate": 0.0,
            "fallback_rate": 0.0,
            "cold_setup_us": None,  # extra recording cost on successful replay
            "new_stream_setup_us": None,  # new qptr/context miss, including drain
            "direct_step_us": None,  # inclusive wall, including any failed attempts
            "fallback_step_us": None,
        },
    }


def _validate(values: dict, defaults: dict) -> None:
    unknown = values.keys() - defaults.keys()
    if unknown:
        raise ValueError(f"unknown parameter(s) {sorted(unknown)}")
    for key, value in values.items():
        default = defaults[key]
        if isinstance(default, dict):
            _validate(value, default)
        elif default is None and value is None:
            continue
        elif isinstance(default, bool):
            if type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        elif key == "replays_per_recording":
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        elif type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        elif key.endswith("_rate") and value > 1:
            raise ValueError(f"{key} must be at most one")


def _result(route_id, layer, metric, baseline_ms, phases, assumptions):
    if any(v < 0 or not math.isfinite(v) for v in phases.values()):
        raise ValueError(f"{route_id} control assumptions exceed the baseline")
    estimated_ms = math.fsum(phases.values())
    if baseline_ms <= 0 or estimated_ms <= 0 or not math.isfinite(estimated_ms):
        raise ValueError(f"{route_id} requires finite, positive totals")
    return {
        "route_id": route_id,
        "model_kind": "estimated_route_model",
        "layer": layer,
        "metric": metric,
        "baseline_ms": baseline_ms,
        "estimated_ms": estimated_ms,
        "speedup": baseline_ms / estimated_ms,
        "phases_ms": phases,
        "assumptions": assumptions,
    }


def _gdn(m, a):
    metric = "fused_recurrent_gated_delta_rule_ms"
    baseline = m[metric]
    fused = a["fuse_gdn_prep"] and a["gdn_match"]
    native_output = fused and a["gdn_write_bthd"]
    phases = {
        "kernel": a["gdn_kernel_ms"],
        "launch": a["gdn_launch_ms"],
        "python_overhead": a["gdn_python_ms"],
        "batch_tail": a["batch_sync_ms"] / 10,
    }
    # Control and candidate refer to the SAME canonical inputs. When
    # profiling the control itself its fixed costs can also be re-budgeted.
    fixed = a["gdn_control_fixed_ms"] if fused else math.fsum(phases.values())
    phases["unattributed"] = baseline - math.fsum((fixed, a["gdn_prep_ms"], a["gdn_restore_ms"]))
    phases["prep"] = 0.0 if fused else a["gdn_prep_ms"]
    phases["fused_work"] = a["gdn_fused_work_ms"] if fused else 0.0
    phases["restore_layout"] = 0.0 if native_output else a["gdn_restore_ms"]
    phases["bthd_write"] = a["gdn_bthd_write_ms"] if native_output else 0.0
    return _result("R1", "canonical_ai_ops", metric, baseline, phases, [
        "whitelist_note = same XPU, contiguous FP32 BTHD, equal heads, 1<=K,V<=64, "
        "Q/K L2 on, no grad, cu_seqlens=None, no external state. Miss uses the original wrapper.",
        "Only the canonical shape is priced. Other shapes and autograd/varlen need their own baselines.",
        "Unprofiled costs survive. No extra final-state copy or second recurrent launch.",
        "Hypothetical fused input prep replaces norm, scale and packing once." if fused
        else "Production control with torch prep.",
        "Assume a new BTHD output writer." if native_output else "Retain the output layout copy.",
    ])


def _prefill(m, a):
    metric = "fi_paged_prefill_b2_q256_kv512_ms"
    baseline = m[metric]
    direct = a["prefill_match"] and a["eliminate_kv_gather"]
    tiled = direct or (a["prefill_match"] and a["tile_gathered_prefill"])
    phases = {
        "prep": a["prefill_prep_ms"],
        "launch": a["prefill_launch_ms"],
        "python_overhead": a["prefill_python_ms"],
        "batch_tail": a["batch_sync_ms"] / 20,
    }
    fixed = a["prefill_control_fixed_ms"] if tiled else math.fsum(phases.values())
    gather = a["prefill_legacy_gather_ms"]
    backend = a["prefill_legacy_backend_ms"]
    phases["unattributed"] = baseline - math.fsum((fixed, gather, backend))
    phases["kv_gather"] = 0.0 if direct else gather
    phases["page_walk"] = a["prefill_page_walk_ms"] if direct else 0.0
    phases["legacy_attention"] = 0.0 if tiled else backend
    phases["kernel"] = a["prefill_kernel_ms"] if tiled else 0.0
    return _result("R2", "canonical_ai_ops", metric, baseline, phases, [
        "whitelist_note = warm causal FP16 NHD, device CSR, no grad, position encoding, "
        "custom mask, window, cap or LSE. Miss retains the original paged wrapper.",
        "Canonical shape only. Preserve unattributed wall time across backend changes.",
        "Gather includes its torch dispatches. Launch covers the attention call only.",
        "Direct CSR reads." if direct else "Contiguous KV materialized by torch.",
        "Hypothetical complete tiled QK, causal mask, online softmax, PV and output layout. "
        "The QK-only lab does not price this stage." if tiled else "Production attention control.",
    ])


def _replay_phases_us(cal, a, nodes, device_us, tail_us):
    """Partition steps by final path before amortizing setup and reset."""
    cold, fresh = a["cold_rate"], a["new_stream_rate"]
    direct, fallback = a["direct_rate"], a["fallback_rate"]
    other = math.fsum((cold, fresh, direct, fallback))
    if other > 1:
        raise ValueError("disjoint replay path rates exceed one")
    warm = 1.0 - other
    replay = math.fsum((warm, cold, fresh))
    change = a["signature_change_rate"]
    if change is None:
        change = 1 / a["replays_per_recording"]
    reset = warm * change
    hit = warm - reset

    def weighted(rate, key):
        if not rate:
            return 0.0
        if not a[key]:
            raise ValueError(f"positive {key} required for this traffic mix")
        return rate * a[key]

    # One-node calibration is available. Two-node host timing needs a
    # same-stream sample, otherwise use the existing policy's batch mean.
    host = a["pair_replay_host_us"]
    if nodes == 1:
        host = cal["single_replay_host_us"]
        source = "one-node calibration"
    elif host is None:
        host = cal["cl_replay_host_us"]
        source = "cross-size proxy for two nodes"
    else:
        source = "supplied two-node host budget"
    host += a["replay_dispatch_us"] + (nodes - 1) * a["replay_extra_node_us"]
    reset_us = cal["cl_create_overhead_us"] + nodes * cal["rerecord_per_node_us"]
    # D + exposed submit = max(D, H) on successful replays only. Setup
    # and reset are exclusive incremental costs. Terminal direct/legacy
    # wall costs already include attempted work, device service and tail.
    costs = {
        "kernel": replay * device_us,
        "launch": replay * max(0.0, host - device_us),
        "rebind": reset * reset_us,
        "cold_setup": weighted(cold, "cold_setup_us"),
        "new_stream_setup": weighted(fresh, "new_stream_setup_us"),
        "direct": weighted(direct, "direct_step_us"),
        "fallback": weighted(fallback, "fallback_step_us"),
        "batch_tail": replay * tail_us,
    }
    mix = (f"{source}, fractions hit={hit:.6g}, reset={reset:.6g}, cold={cold:.6g}, "
           f"new_stream={fresh:.6g}, direct={direct:.6g}, fallback={fallback:.6g}.")
    return costs, mix


def _rope(m, a):
    fused = a["fuse_rope_append"]
    replay = a["replay_chain"]
    stream = "immediate" if a["is_immediate_stream"] else "queue"
    nodes = 1 if fused else 2
    device_us = a["rope_fused_device_us"] if fused else a["rope_pair_device_us"]
    tail_us = 1000 * a["batch_sync_ms"] / 100
    if replay:
        costs, mix = _replay_phases_us(m[stream], a, nodes, device_us, tail_us)
        dispatch = f"Scenario for {stream}, {nodes} node(s), {mix}"
    else:
        # Partition the actual wall sample. An impossible decomposition
        # must not silently inflate the direct benchmark.
        sample_us = m["rope_append_fused_us"] if fused else m["rope_append_pair_us"]
        costs = {"kernel": device_us, "launch": sample_us - tail_us - device_us,
                 "rebind": 0.0, "batch_tail": tail_us}
        dispatch = f"Direct lab control, {nodes} node(s), launch is the unprofiled balance."
    phases = {key: value / 1000 for key, value in costs.items()}
    return _result("R3", "prebound_native_wall", "rope_append_pair_us",
                   m["rope_append_pair_us"] / 1000, phases, [
        "whitelist_note = pre-bound K-only RoPE plus paged append, no Q rotation or decode. "
        "On replay failure use direct L0 then legacy fallback.",
        "Lab reference stream unspecified. Ratios require same-stream confirmation.",
        "Warm signature changes include pointer and scalar churn. New stream means graph miss.",
        "Replay launch is exposed host time. Direct and fallback fractions include all attempts.",
        dispatch,
    ])


def evaluate_routes(params: dict) -> list[dict]:
    """Evaluate in R1/R2/R3 order, accepting earlier parameter snapshots."""
    defaults = build_default_params()
    _validate(params, defaults)
    measured = dict(params["measured_inputs"])
    for stream in ("immediate", "queue"):
        measured[stream] = defaults["measured_inputs"][stream] | measured[stream]
    supplied = params["assumed_params"]
    assumed = defaults["assumed_params"] | supplied
    if "gdn_bthd_write_ms" not in supplied and "gdn_fused_work_ms" in supplied:
        # The original fused_work budget already included output addressing.
        assumed["gdn_bthd_write_ms"] = 0.0
    return [_gdn(measured, assumed), _prefill(measured, assumed), _rope(measured, assumed)]
