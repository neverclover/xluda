"""Plan waves for the one-click release gate runner.

See ROADMAP.md Phase 0 P0.4 and Section 4 (Release Gate Matrix).

This CPU-only module computes schedules, budgets and skip decisions in memory.
It never runs a gate or acquires a GPU lock. Check the plan's ok flag before
executing waves in order. Reordering a valid gate list leaves the waves unchanged.

For example, inspect the default schedule and its budgets in seconds.

    >>> gates = default_release_gates()
    >>> plan = plan_parallel_waves(gates)
    >>> plan["ok"], plan["total_waves"]
    (True, 6)
    >>> plan["serial_budget_upper_s"], plan["estimated_critical_path_s"]
    (8880, 7080)

If the AI operations gate fails, the frontier gate can still run. The runner
must continue to enforce GPU exclusivity among dependency-ready gates.

    >>> completed = {"unit_cpu", "ptx_audit_cpu", "quick_140"}
    >>> status = plan_after_failures(gates, {"ai_ops_100"}, completed)
    >>> status["runnable_now"]
    ['frontier_96']
    >>> status["transitively_blocked"]
    ['production_apps', 'scorecard_verify']

Public API
    default_release_gates() -> list[dict]
        Return a deep copy of DEFAULT_GATES, including each dependency list.
    validate_gate_spec(gates: list[dict]) -> dict
        Return ok, errors and gate_count. An empty list is valid. Each gate
        needs a unique nonblank string id, resource "gpu" or "cpu" and a positive
        integer timeout_s (bool excluded). IDs are matched exactly. The optional
        deps list names other gate IDs and defaults to []. Repeated edges count
        once. Unknown references and self-dependencies are validation errors.
    detect_cycle(gates: list[dict]) -> list[str] | None
        Follow gate-to-dependency edges and return a closed path or None.
        Only id and deps are needed. Unknown references are skipped. Malformed
        graph entries and duplicate IDs raise ValueError.
    plan_parallel_waves(gates: list[dict], *, policy: str = "gpu_exclusive_waves") -> dict
        Recheck readiness after each wave. Run all ready CPUs together first,
        otherwise run the lexicographically first ready GPU gate alone.
        serial_budget_upper_s sums the largest timeout in each sequential wave.
        estimated_critical_path_s sums timeouts along the longest dependency
        path, ignoring resource limits and wave barriers. Empty budgets are zero.
        Invalid specs and cycles return ok=False with details or a cycle path.
        Any other policy raises ValueError.
    plan_after_failures(gates: list[dict], failed_gate_ids: Iterable[str],
                        completed_gate_ids: Iterable[str] = ()) -> dict
        Partition IDs into sorted failed, completed, transitively_blocked,
        runnable_now and pending_unblocked_future lists. Completed history stands
        even if a dependency failed. Failure reachability still passes through
        completed gates to unfinished descendants. Invalid specs, cycles, unknown
        IDs and overlapping failed/completed sets raise ValueError.

Run the examples and the offline suite from the repository root. The suite
includes 20 reproducible random DAGs of up to 15 gates and shuffled input tests.

    python -B -m doctest scripts/release_gate_plan.py
    python -B -m unittest discover -s tests/runtime_reliability -p "test_release_gate_plan.py" -v
"""

from collections.abc import Iterable
from copy import deepcopy


_Dependencies = dict[str, tuple[str, ...]]
RESOURCE_TAGS = ("gpu", "cpu")
DEFAULT_GATES = [
    {"id": "unit_cpu", "resource": "cpu", "timeout_s": 120, "deps": []},
    {"id": "ptx_audit_cpu", "resource": "cpu", "timeout_s": 60, "deps": []},
    {"id": "quick_140", "resource": "gpu", "timeout_s": 900, "deps": ["unit_cpu"]},
    {"id": "ai_ops_100", "resource": "gpu", "timeout_s": 1800, "deps": ["quick_140"]},
    {"id": "frontier_96", "resource": "gpu", "timeout_s": 2400, "deps": ["quick_140"]},
    {
        "id": "production_apps",
        "resource": "gpu",
        "timeout_s": 3600,
        "deps": ["ai_ops_100", "frontier_96"],
    },
    {
        "id": "scorecard_verify",
        "resource": "cpu",
        "timeout_s": 60,
        "deps": ["production_apps"],
    },
]


def default_release_gates() -> list[dict]:
    """Return independent, editable gate specifications."""
    return deepcopy(DEFAULT_GATES)


def _read_dependencies(gates: list[dict]) -> tuple[_Dependencies, list[str]]:
    """Collect unique edges in declaration order, without resolving references."""
    graph = {}
    errors = []
    if not isinstance(gates, list):
        return {}, ["invalid_gates_type:expected_list"]

    for index, gate in enumerate(gates):
        if not isinstance(gate, dict):
            errors.append(f"invalid_gate:{index}")
            continue
        gate_id = gate.get("id")
        if not isinstance(gate_id, str) or not gate_id.strip():
            errors.append(f"invalid_gate_id:{index}")
            continue
        if gate_id in graph:
            errors.append(f"duplicate_gate_id:{gate_id}")
            continue
        deps = gate.get("deps", [])
        if not isinstance(deps, list) or not all(isinstance(dep, str) for dep in deps):
            errors.append(f"invalid_deps:{gate_id}")
            deps = []
        graph[gate_id] = tuple(dict.fromkeys(deps))
    return graph, errors


def _validate(gates: list[dict]) -> tuple[dict, _Dependencies]:
    graph, errors = _read_dependencies(gates)
    if isinstance(gates, list):
        for gate in gates:
            if not isinstance(gate, dict):
                continue
            gate_id = gate.get("id")
            if gate.get("resource") not in RESOURCE_TAGS:
                errors.append(f"invalid_resource:{gate_id}")
            timeout = gate.get("timeout_s")
            if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
                errors.append(f"invalid_timeout:{gate_id}")

    for gate_id, deps in graph.items():
        for dep in deps:
            if dep == gate_id:
                errors.append(f"self_dependency:{gate_id}")
            elif dep not in graph:
                errors.append(f"unknown_dep:{gate_id}->{dep}")

    count = len(gates) if isinstance(gates, list) else 0
    return {"ok": not errors, "errors": errors, "gate_count": count}, graph


def validate_gate_spec(gates: list[dict]) -> dict:
    """Check gate fields and references. An empty list is a valid zero-gate spec."""
    validation, _ = _validate(gates)
    return validation


def _find_cycle(graph: _Dependencies) -> list[str] | None:
    """Iterative DFS. Active nodes map to their positions on the current path."""
    done = set()
    for start in graph:
        if start in done:
            continue
        stack = [(start, iter(graph[start]))]
        active = {start: 0}
        while stack:
            gate_id, edges = stack[-1]
            dep = next(edges, None)
            if dep is None:
                stack.pop()
                del active[gate_id]
                done.add(gate_id)
            elif dep in active:
                return [node for node, _ in stack[active[dep]:]] + [dep]
            elif dep in graph and dep not in done:
                active[dep] = len(stack)
                stack.append((dep, iter(graph[dep])))
    return None


def detect_cycle(gates: list[dict]) -> list[str] | None:
    """Return a closed dependency path, ignoring edges to unknown gate IDs."""
    graph, errors = _read_dependencies(gates)
    if errors:
        raise ValueError(f"Invalid gate graph: {errors}")
    return _find_cycle(graph)


def plan_parallel_waves(gates: list[dict], *, policy: str = "gpu_exclusive_waves") -> dict:
    """Plan CPU-first waves. An unsupported policy raises ValueError.

    The serial upper bound includes wave barriers and GPU exclusivity. The
    critical path is the longest sum of timeouts connected by dependencies alone.
    """
    if policy != "gpu_exclusive_waves":
        raise ValueError(f"Unsupported release gate policy: {policy!r}")
    validation, graph = _validate(gates)
    if not validation["ok"]:
        return {"ok": False, "error": "invalid_gate_spec", "details": validation, "waves": []}
    cycle = _find_cycle(graph)
    if cycle is not None:
        return {"ok": False, "error": "cycle_detected", "cycle": cycle, "waves": []}

    by_id = {gate["id"]: gate for gate in gates}
    remaining = {gate_id: set(deps) for gate_id, deps in graph.items()}
    completed = set()
    finish = {}
    waves = []
    while remaining:
        ready = [gate_id for gate_id, deps in remaining.items() if deps <= completed]
        if not ready:
            raise RuntimeError("No ready gates in a validated acyclic graph")
        cpu = sorted(gate_id for gate_id in ready if by_id[gate_id]["resource"] == "cpu")
        gate_ids = cpu or [min(ready)]
        waves.append(
            {
                "wave_index": len(waves),
                "parallel": bool(cpu),
                "resource": "cpu" if cpu else "gpu",
                "gate_ids": gate_ids,
                "wave_timeout_s": max(by_id[gate_id]["timeout_s"] for gate_id in gate_ids),
            }
        )

        # This wave is a topological batch, so all dependency distances are final.
        for gate_id in gate_ids:
            deps = remaining.pop(gate_id)
            earliest = max((finish[dep] for dep in deps), default=0)
            finish[gate_id] = earliest + by_id[gate_id]["timeout_s"]
        completed.update(gate_ids)

    return {
        "ok": True,
        "waves": waves,
        "total_waves": len(waves),
        "serial_budget_upper_s": sum(wave["wave_timeout_s"] for wave in waves),
        "estimated_critical_path_s": max(finish.values(), default=0),
    }


def _known_ids(ids: Iterable[str], graph: _Dependencies, field: str) -> set[str]:
    result = set()
    for gate_id in ids:
        if not isinstance(gate_id, str) or gate_id not in graph:
            raise ValueError(f"Unknown gate ID in {field}: {gate_id!r}")
        result.add(gate_id)
    return result


def plan_after_failures(
    gates: list[dict],
    failed_gate_ids: Iterable[str],
    completed_gate_ids: Iterable[str] = (),
) -> dict:
    """Classify every gate once, preserving completed and failed history.

    Completed gates retain their status even if they depend on a failure. Only
    unfinished, nonfailed descendants are blocked, including those reachable
    through completed gates. Readiness here concerns dependencies only.
    """
    validation, graph = _validate(gates)
    if not validation["ok"]:
        raise ValueError(f"Invalid gate spec: {validation['errors']}")
    cycle = _find_cycle(graph)
    if cycle is not None:
        raise ValueError(f"Dependency cycle: {' -> '.join(cycle)}")

    failed = _known_ids(failed_gate_ids, graph, "failed_gate_ids")
    completed = _known_ids(completed_gate_ids, graph, "completed_gate_ids")
    overlap = failed & completed
    if overlap:
        raise ValueError(f"Gates cannot be both failed and completed: {sorted(overlap)}")

    dependents = {gate_id: [] for gate_id in graph}
    for gate_id, deps in graph.items():
        for dep in deps:
            dependents[dep].append(gate_id)

    affected = failed.copy()
    stack = list(failed)
    while stack:
        for child in dependents[stack.pop()]:
            if child not in affected:
                affected.add(child)
                stack.append(child)

    blocked = affected - failed - completed
    pending = graph.keys() - affected - completed
    runnable = {gate_id for gate_id in pending if completed.issuperset(graph[gate_id])}
    return {
        "failed": sorted(failed),
        "completed": sorted(completed),
        "transitively_blocked": sorted(blocked),
        "runnable_now": sorted(runnable),
        "pending_unblocked_future": sorted(pending - runnable),
    }
