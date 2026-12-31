"""用同一进程、同一实例的前后快照审计一次负载的 ESIMD 启动记录。

对应 ROADMAP.md 原则 2、3、5（Never-Silent-Wrong）。只比较调用方传入的
Mapping，无需加载 shim 或 GPU 运行时。验证通过只说明区间内有满足策略的
启动记录，不能证明性能提升。采样时应隔离并发负载并等待被测工作结束。

真实 `esimd_l0.get_stats()` 键名对照
-----------------------------------
python/cuda_a770/shims/esimd_l0.py 的 get_stats() 复制 _STAT 并附带状态字段。
默认口径与 _launch 的两级分派一致。

* total → None。没有记录所有尝试次数的标量计数器。
* success → launches_native_total，原生 L0 启动成功次数。
* fallback → launches_python_total，回退到 Python L0 后启动成功的次数。
* errors → internal_exceptions，捕获的内部异常次数。

两条 L0 路径都能启动同一份 ESIMD 二进制。默认分类中的命中和纯命中都指
原生启动路径。fallback_reasons 是按原因记录的字典，一次调用可能涉及多个
原因。快照无法覆盖所有绕过 L0 的 torch/oneDNN 回退。要审计整个负载的
调用比例，请传入带有相应计数的快照和 schema。

公开 API 与边界
---------------
* extract_counters(snapshot, schema=None) 按四个角色提取计数。缺失、未提供
  或禁用的计数为 None，非法计数抛 ValueError。schema 可逐项覆盖默认键名，
  None 或空串禁用该角色，禁用项不影响 diff 的 complete。例如没有错误计数器
  时可传 schema={"errors": None}，此时无法判断区间内是否有内部异常。
* validate_snapshot(snapshot, schema=None) 报告存在、缺失及非法的字段。
  快照须为 Mapping，计数只接受非负整数（排除 bool）或 None，否则 ok 为 False。
* diff_snapshots(before, after, schema=None) 只减两边都有数值的计数器。
  complete 表示启用的角色都有差值。负差值仅供诊断，计数器倒退时 ok 和
  valid 均为 False，必须重新采集基线，禁止用负差值计算比例。自定义 total
  统计同一批互斥的命中和回退，增量可以包含其他调用，但不能小于两者之和。
* audit_esimd_claim(before, after, *, require_zero_fallbacks=False,
  min_hit_fraction=0.0, schema=None) 要求有命中且没有已知错误增量。
  缺 success 或 fallback 无法验证。缺 total 时用 success + fallback 的增量
  作分母并在 notes 记录降级。分母为零时 hit_fraction 为 None，空跑不通过。
  errors 增量为正时总会警告并拒绝验证，若已因其他条件拒绝则保留原分类。
  命中率等于下限时通过，比较容差为 1e-12。下限超出 [0, 1] 或为 bool 时
  抛 ValueError。布尔值异常也兼容原有的 TypeError 捕获逻辑。
* compare_claims_pairwise(runs) 按输入顺序汇总每项的 name、before、after
  对应的默认审计结果。非列表抛 TypeError，坏记录单独标为 malformed_run_entry，
  缺失或非字符串的 name 返回 None。

示例（before 和 after 由调用方在负载两侧采集，可并发审计只读快照）
    import json
    result = audit_esimd_claim(before, after, min_hit_fraction=0.9, require_zero_fallbacks=True)
    report = json.dumps(result, allow_nan=False)
    if not result["claim_verified"]:
        raise ValueError(result["reason"])

离线测试（追加 -k ShimStatsBoundaryTests 可单跑边界、32 线程和 JSON 测试）
    python -B -m unittest discover -s tests/runtime_reliability -p "test_shim_stats_audit.py" -v
"""

from collections.abc import Mapping


DEFAULT_COUNTER_SCHEMA = {
    "total": None,
    "success": "launches_native_total",
    "fallback": "launches_python_total",
    "errors": "internal_exceptions",
}


class _BooleanHitFractionError(ValueError, TypeError):
    """Keep existing TypeError handlers working for this invalid numeric value."""


def _counter_schema(schema: dict | None) -> dict:
    if schema is None:
        return DEFAULT_COUNTER_SCHEMA
    if not isinstance(schema, Mapping):
        raise TypeError("schema must be a mapping of counter roles to field names")
    for role, key in schema.items():
        if role not in DEFAULT_COUNTER_SCHEMA:
            raise ValueError(f"unknown counter role {role!r}")
        if key is not None and not isinstance(key, str):
            raise TypeError(f"schema[{role!r}] must be a string or None")
    keys = {**DEFAULT_COUNTER_SCHEMA, **schema}
    enabled = [key for key in keys.values() if key]
    if len(enabled) != len(set(enabled)):
        raise ValueError("enabled counter roles must use distinct field names")
    return keys


def extract_counters(snapshot: Mapping, schema: dict | None = None) -> dict:
    """Extract validated counts without coercion or zero filling."""
    if not isinstance(snapshot, Mapping):
        raise TypeError("snapshot must be a mapping")
    report = validate_snapshot(snapshot, schema)
    if not report["ok"]:
        raise ValueError(", ".join(report["invalid_fields"]))
    return {
        role: snapshot.get(key) if key else None
        for role, key in _counter_schema(schema).items()
    }


def validate_snapshot(snapshot: Mapping, schema: dict | None = None) -> dict:
    """Report physical field names, counting an explicit None as present."""
    keys = _counter_schema(schema)
    missing = []
    invalid = []
    present = []
    if not isinstance(snapshot, Mapping):
        invalid.append(f"snapshot must be a Mapping, got {type(snapshot).__name__}")
    else:
        for key in keys.values():
            if not key:
                continue
            if key not in snapshot:
                missing.append(key)
                continue
            present.append(key)
            value = snapshot[key]
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                invalid.append(f"{key} must be a non-negative int or None, got {type(value).__name__}")
            elif value < 0:
                invalid.append(f"{key} is a negative int")
    return {
        "ok": not invalid,
        "missing_keys": missing,
        "invalid_fields": invalid,
        "present_keys": present,
    }


def diff_snapshots(before: Mapping, after: Mapping, schema: dict | None = None) -> dict:
    """Return per-role changes and separate validity from counter coverage."""
    errors = []
    for side, snapshot in (("before", before), ("after", after)):
        if not validate_snapshot(snapshot, schema)["ok"]:
            errors.append(f"invalid_{side}_snapshot")

    deltas = dict.fromkeys(DEFAULT_COUNTER_SCHEMA)
    regressed = []
    incomplete = []
    if not errors:
        for role, key in _counter_schema(schema).items():
            if not key:
                continue
            start, end = before.get(key), after.get(key)
            if start is None or end is None:
                incomplete.append(role)
                continue
            delta = end - start
            deltas[role] = delta
            if delta < 0:
                regressed.append(role)

    # A fully observed interval can still be invalid.
    complete = not errors and not incomplete
    total, hits, fallbacks = deltas["total"], deltas["success"], deltas["fallback"]
    if regressed:
        errors.append("counter_reset_or_regression_detected")
    elif total is not None and hits is not None and fallbacks is not None:
        if total < hits + fallbacks:
            errors.append("total_below_success_plus_fallback")
    return {
        "ok": not errors,
        "valid": not errors,
        "complete": complete,
        "deltas": deltas,
        "counter_reset_or_regression_detected": bool(regressed),
        "regressed_fields": regressed,
        "incomplete_roles": incomplete,
        "errors": errors,
    }


def audit_esimd_claim(
    before: Mapping,
    after: Mapping,
    *,
    require_zero_fallbacks: bool = False,
    min_hit_fraction: float = 0.0,
    schema: dict | None = None,
) -> dict:
    """Verify observed hits for one interval, with optional coverage requirements."""
    if not isinstance(require_zero_fallbacks, bool):
        raise TypeError("require_zero_fallbacks must be a bool")
    if isinstance(min_hit_fraction, bool):
        raise _BooleanHitFractionError("min_hit_fraction must be a number between 0 and 1, got bool")
    if not isinstance(min_hit_fraction, (int, float)):
        raise TypeError("min_hit_fraction must be a number")
    if not 0 <= min_hit_fraction <= 1:
        raise ValueError("min_hit_fraction must be between 0 and 1")

    diff = diff_snapshots(before, after, schema)
    deltas = diff["deltas"]
    total = deltas["total"]
    hits = deltas["success"]
    fallbacks = deltas["fallback"]
    errors = deltas["errors"]
    has_errors = errors is not None and errors > 0
    warnings = ["error_delta_nonzero"] if has_errors else []
    notes = []
    attempts = None
    fraction = None
    verified = False
    reason = None

    if not diff["valid"] or not diff["ok"]:
        classification = "invalid_stats_counters"
        reason = ", ".join(diff["errors"])
    elif hits is None or fallbacks is None:
        classification = "insufficient_counter_data"
    else:
        attempts = total
        if attempts is None:
            attempts = hits + fallbacks
            notes.append("total_missing_using_success_plus_fallback_as_denominator")
        fraction = hits / attempts if attempts else None
        if fraction is None:
            classification = "no_calls_observed"
            reason = "zero_tracked_calls_nothing_executed_on_esimd"
        elif hits == 0:
            classification = "all_fallback_no_esimd_hits"
        elif fraction + 1e-12 < min_hit_fraction:
            classification = "hit_fraction_below_requirement"
        elif require_zero_fallbacks and fallbacks > 0:
            classification = "unexpected_fallbacks_present"
        elif has_errors:
            classification = "esimd_errors_observed"
        else:
            verified = True
            classification = (
                "esimd_active_with_partial_fallback" if fallbacks else "esimd_active_pure"
            )

    return {
        "claim_verified": verified,
        "classification": classification,
        "reason": reason or classification,
        "diff": diff,
        "deltas": deltas,
        "attempts_eff": attempts,
        "hit_fraction": fraction,
        "warnings": warnings,
        "notes": notes,
    }


def compare_claims_pairwise(runs: list[dict]) -> list[dict]:
    """Audit each named interval independently, retaining malformed entries."""
    if not isinstance(runs, list):
        raise TypeError("runs must be a list of named snapshot pairs")
    summaries = []
    for run in runs:
        name = run.get("name") if isinstance(run, Mapping) else None
        if not isinstance(name, str) or "before" not in run or "after" not in run:
            summaries.append({
                "name": name if isinstance(name, str) else None,
                "claim_verified": False,
                "classification": "malformed_run_entry",
                "hit_fraction": None,
            })
            continue
        result = audit_esimd_claim(run["before"], run["after"])
        summaries.append({
            "name": name,
            "claim_verified": result["claim_verified"],
            "classification": result["classification"],
            "hit_fraction": result["hit_fraction"],
        })
    return summaries
