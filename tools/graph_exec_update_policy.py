"""Pure-Python oracle for CUDA graph executable updates.

The result codes follow CUDA 12 constants.  The names and values are
``CUDA_GRAPH_UPDATE_SUCCESS = 0``, ``CUDA_GRAPH_UPDATE_ERROR = 1``,
``CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED = 2``,
``CUDA_GRAPH_UPDATE_ERROR_NODE_TYPE_CHANGED = 3``,
``CUDA_GRAPH_UPDATE_ERROR_FUNCTION_CHANGED = 4``,
``CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED = 5``, and
``CUDA_GRAPH_UPDATE_ERROR_NOT_SUPPORTED = 6``.
This model treats a parameter-only update as successful and updatable when
``allow_param_value_change`` is true.  It returns code 5 for that update, so
``updatable`` is true exactly for result codes 0 and 5 when parameter changes
are allowed.  Kernel function changes always use code 4 in this model.

Typical use is ``compare_graphs(old_nodes, new_nodes)`` followed by
``apply_graph_update(exec_nodes, new_nodes)``.  Both functions accept the
``allow_param_value_change`` keyword and never mutate caller-owned objects.
The focused test command is
``python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p
"test_graph_exec_update_policy.py" -v``.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from typing import Any


CUDA_GRAPH_UPDATE_SUCCESS = 0
CUDA_GRAPH_UPDATE_ERROR = 1
CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED = 2
CUDA_GRAPH_UPDATE_ERROR_NODE_TYPE_CHANGED = 3
CUDA_GRAPH_UPDATE_ERROR_FUNCTION_CHANGED = 4
CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED = 5
CUDA_GRAPH_UPDATE_ERROR_NOT_SUPPORTED = 6

_ALLOWED_KINDS = frozenset(
    {"kernel", "memcpy", "memset", "host", "event_record", "event_wait", "empty"}
)


def _is_int(value: Any) -> bool:
    return type(value) is int


def _is_allowed_value(value: Any, active: set[int] | None = None) -> bool:
    """Validate recursively supported parameter values without mutating them."""
    if active is None:
        active = set()
    if value is None or isinstance(value, (bool, int, float, str)):
        return True
    value_id = id(value)
    if isinstance(value, (list, tuple)):
        if value_id in active:
            return False
        active.add(value_id)
        try:
            return all(_is_allowed_value(item, active) for item in value)
        finally:
            active.remove(value_id)
    if isinstance(value, dict):
        if value_id in active:
            return False
        active.add(value_id)
        try:
            return all(
                _is_allowed_value(key, active) and _is_allowed_value(item, active)
                for key, item in value.items()
            )
        finally:
            active.remove(value_id)
    return False


def _canonical(value: Any, active: set[int] | None = None) -> tuple[Any, ...]:
    """Build a type-aware, order-independent representation for comparison."""
    if active is None:
        active = set()
    if value is None:
        return ("none",)
    if type(value) is bool:
        return ("bool", value)
    if type(value) is int:
        return ("int", value)
    if type(value) is float:
        if math.isnan(value):
            return ("float", "nan")
        if math.isinf(value):
            return ("float", "-inf" if value < 0 else "inf")
        # Python treats both signed zero values as the same float parameter.
        return ("float", 0.0 if value == 0.0 else value)
    if isinstance(value, str):
        return ("str", value)
    value_id = id(value)
    if value_id in active:
        raise ValueError("cyclic parameter value")
    active.add(value_id)
    try:
        if isinstance(value, list):
            return ("list", tuple(_canonical(item, active) for item in value))
        if isinstance(value, tuple):
            return ("tuple", tuple(_canonical(item, active) for item in value))
        if isinstance(value, dict):
            items = [(_canonical(key, active), _canonical(item, active)) for key, item in value.items()]
            items.sort(key=repr)
            return ("dict", tuple(items))
    finally:
        active.remove(value_id)
    raise ValueError(f"unsupported parameter value type: {type(value).__name__}")


def _params_signature(params: dict[str, Any]) -> tuple[Any, ...]:
    items = [(key, _canonical(value)) for key, value in params.items()]
    return tuple(sorted(items, key=lambda item: item[0]))


def _add_required_field_issue(issues: list[str], node_label: str, node: dict[str, Any], field: str) -> bool:
    if field not in node:
        issues.append(f"{node_label} missing required field '{field}'")
        return False
    return True


def validate_graph(nodes: list[dict]) -> list[str]:
    """Return deterministic validation issues for a graph description."""
    if not isinstance(nodes, list):
        return ["nodes must be a list"]

    issues: list[str] = []
    valid_id_nodes: dict[str, dict[str, Any]] = {}
    node_ids: list[str | None] = []

    for index, node in enumerate(nodes):
        label = f"node[{index}]"
        if not isinstance(node, dict):
            issues.append(f"{label} must be a dict")
            node_ids.append(None)
            continue

        node_id = node.get("id")
        if not isinstance(node_id, str) or not node_id:
            issues.append(f"{label} id must be a non-empty str")
            node_ids.append(None)
        else:
            node_ids.append(node_id)
            if node_id in valid_id_nodes:
                issues.append(f"duplicate id '{node_id}'")
            else:
                valid_id_nodes[node_id] = node

        kind = node.get("kind")
        if not isinstance(kind, str) or kind not in _ALLOWED_KINDS:
            issues.append(f"{label} kind must be one of {sorted(_ALLOWED_KINDS)}")

        deps = node.get("deps")
        if not isinstance(deps, list) or not all(isinstance(dep, str) for dep in deps):
            issues.append(f"{label} deps must be a list[str]")
        else:
            for dep in deps:
                if isinstance(node_id, str) and dep == node_id:
                    issues.append(f"self-loop at '{node_id}'")

        if kind == "kernel":
            if _add_required_field_issue(issues, label, node, "func"):
                if not isinstance(node.get("func"), str) or not node.get("func"):
                    issues.append(f"{label} func must be a non-empty str")
            if _add_required_field_issue(issues, label, node, "params"):
                params = node.get("params")
                if not isinstance(params, dict):
                    issues.append(f"{label} params must be a dict")
                else:
                    bad_key = next((key for key in params if not isinstance(key, str)), None)
                    if bad_key is not None:
                        issues.append(f"{label} params keys must be str")
                    bad_value = next(
                        (key for key, value in params.items() if not _is_allowed_value(value)), None
                    )
                    if bad_value is not None:
                        issues.append(f"{label} params value for '{bad_value}' has unsupported type or cycle")
        elif kind == "memcpy":
            if _add_required_field_issue(issues, label, node, "bytes"):
                if not _is_int(node.get("bytes")) or node.get("bytes") < 0:
                    issues.append(f"{label} bytes must be a non-negative int")
            if _add_required_field_issue(issues, label, node, "kind_flag"):
                if not isinstance(node.get("kind_flag"), str):
                    issues.append(f"{label} kind_flag must be a str")
        elif kind == "memset":
            if _add_required_field_issue(issues, label, node, "bytes"):
                if not _is_int(node.get("bytes")) or node.get("bytes") < 0:
                    issues.append(f"{label} bytes must be a non-negative int")
        elif kind in {"event_record", "event_wait"}:
            if _add_required_field_issue(issues, label, node, "event"):
                if not isinstance(node.get("event"), str):
                    issues.append(f"{label} event must be a str")

    # Check references once all ids are known so forward references are accepted.
    known_ids = set(valid_id_nodes)
    for index, node in enumerate(nodes):
        if not isinstance(node, dict):
            continue
        deps = node.get("deps")
        if not isinstance(deps, list) or not all(isinstance(dep, str) for dep in deps):
            continue
        node_id = node_ids[index]
        for dep in deps:
            if dep not in known_ids:
                issues.append(f"unknown dependency '{dep}' referenced by node[{index}]")
            if isinstance(node_id, str) and dep == node_id:
                # The first pass already reports this, so do not duplicate it.
                pass

    # Kahn's algorithm reports a cycle independently of field-level problems.
    if valid_id_nodes and not any("duplicate id" in issue for issue in issues):
        indegree = {node_id: 0 for node_id in known_ids}
        outgoing: dict[str, set[str]] = {node_id: set() for node_id in known_ids}
        for node_id, node in valid_id_nodes.items():
            deps = node.get("deps")
            if not isinstance(deps, list) or not all(isinstance(dep, str) for dep in deps):
                continue
            for dep in set(deps):
                if dep in known_ids:
                    indegree[node_id] += 1
                    outgoing[dep].add(node_id)
        queue = [node_id for node_id, degree in indegree.items() if degree == 0]
        processed = 0
        while queue:
            current = queue.pop()
            processed += 1
            for child in outgoing[current]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    queue.append(child)
        if processed != len(known_ids):
            issues.append("cycle detected")

    return sorted(set(issues))


def _node_map(nodes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {node["id"]: node for node in nodes}


def _edge_set(nodes: list[dict[str, Any]]) -> set[tuple[str, str]]:
    return {(dep, node["id"]) for node in nodes for dep in node["deps"]}


def _parameter_signature(node: dict[str, Any]) -> Any:
    kind = node["kind"]
    if kind == "kernel":
        return ("kernel", _params_signature(node["params"]))
    if kind == "memcpy":
        return ("memcpy", node["bytes"], node["kind_flag"])
    if kind == "memset":
        return ("memset", node["bytes"])
    if kind in {"event_record", "event_wait"}:
        return (kind, node["event"])
    return (kind,)


def _changed_for_topology(
    base_nodes: list[dict[str, Any]], new_nodes: list[dict[str, Any]]
) -> list[str]:
    base_ids = {node.get("id") for node in base_nodes if isinstance(node, dict) and isinstance(node.get("id"), str)}
    new_ids = {node.get("id") for node in new_nodes if isinstance(node, dict) and isinstance(node.get("id"), str)}
    affected = (base_ids ^ new_ids)
    base_edges = {
        edge for edge in _edge_set(base_nodes) if isinstance(edge[0], str) and isinstance(edge[1], str)
    } if all(isinstance(node, dict) and isinstance(node.get("deps"), list) for node in base_nodes) else set()
    new_edges = {
        edge for edge in _edge_set(new_nodes) if isinstance(edge[0], str) and isinstance(edge[1], str)
    } if all(isinstance(node, dict) and isinstance(node.get("deps"), list) for node in new_nodes) else set()
    for source, target in base_edges ^ new_edges:
        affected.add(source)
        affected.add(target)
    return sorted(affected)


def _empty_checks(base_valid: bool, new_valid: bool) -> dict[str, bool]:
    return {
        "base_valid": base_valid,
        "new_valid": new_valid,
        "topology_same": False,
        "kinds_same": False,
        "functions_same": False,
        "params_same": False,
        "sizes_same": False,
    }


def compare_graphs(
    base_nodes: list[dict],
    new_nodes: list[dict],
    *,
    allow_param_value_change: bool = True,
) -> dict:
    """Classify whether ``new_nodes`` can update an executable graph."""
    if not isinstance(allow_param_value_change, bool):
        raise ValueError("allow_param_value_change must be a bool")

    base_issues = validate_graph(base_nodes)
    new_issues = validate_graph(new_nodes)
    base_valid = not base_issues
    new_valid = not new_issues
    checks = _empty_checks(base_valid, new_valid)
    if not base_valid or not new_valid:
        return {
            "update_result": CUDA_GRAPH_UPDATE_ERROR,
            "updatable": False,
            "error_node": None,
            "reason": "invalid_graph: base or new graph failed validation",
            "changed_nodes": [],
            "checks": checks,
        }

    base_map = _node_map(base_nodes)
    new_map = _node_map(new_nodes)
    base_ids = set(base_map)
    new_ids = set(new_map)
    base_edges = _edge_set(base_nodes)
    new_edges = _edge_set(new_nodes)
    topology_same = base_ids == new_ids and base_edges == new_edges
    checks["topology_same"] = topology_same
    checks["kinds_same"] = base_ids == new_ids and all(
        base_map[node_id]["kind"] == new_map[node_id]["kind"] for node_id in base_ids & new_ids
    )
    checks["functions_same"] = base_ids == new_ids and all(
        base_map[node_id]["kind"] == new_map[node_id]["kind"]
        and (
            base_map[node_id]["kind"] != "kernel"
            or base_map[node_id]["func"] == new_map[node_id]["func"]
        )
        for node_id in base_ids & new_ids
    )
    checks["params_same"] = base_ids == new_ids and all(
        base_map[node_id]["kind"] == new_map[node_id]["kind"]
        and _parameter_signature(base_map[node_id]) == _parameter_signature(new_map[node_id])
        for node_id in base_ids & new_ids
    )
    checks["sizes_same"] = base_ids == new_ids and all(
        base_map[node_id]["kind"] == new_map[node_id]["kind"]
        and (
            base_map[node_id]["kind"] not in {"memcpy", "memset"}
            or base_map[node_id]["bytes"] == new_map[node_id]["bytes"]
        )
        for node_id in base_ids & new_ids
    )

    common_ids = base_ids & new_ids
    attribute_changed = {
        node_id
        for node_id in common_ids
        if base_map[node_id]["kind"] != new_map[node_id]["kind"]
        or (
            base_map[node_id]["kind"] == "kernel"
            and base_map[node_id]["func"] != new_map[node_id]["func"]
        )
        or _parameter_signature(base_map[node_id]) != _parameter_signature(new_map[node_id])
    }

    if not topology_same:
        return {
            "update_result": CUDA_GRAPH_UPDATE_ERROR_TOPOLOGY_CHANGED,
            "updatable": False,
            "error_node": None,
            "reason": "topology_changed: node ids or edge set differs",
            "changed_nodes": sorted(set(_changed_for_topology(base_nodes, new_nodes)) | attribute_changed),
            "checks": checks,
        }

    kind_changed = sorted(node_id for node_id in base_ids if base_map[node_id]["kind"] != new_map[node_id]["kind"])
    if kind_changed:
        return {
            "update_result": CUDA_GRAPH_UPDATE_ERROR_NODE_TYPE_CHANGED,
            "updatable": False,
            "error_node": kind_changed[0],
            "reason": "node_type_changed",
            "changed_nodes": sorted(attribute_changed),
            "checks": checks,
        }

    function_changed = sorted(
        node_id
        for node_id in base_ids
        if base_map[node_id]["kind"] == "kernel" and base_map[node_id]["func"] != new_map[node_id]["func"]
    )
    if function_changed:
        return {
            "update_result": CUDA_GRAPH_UPDATE_ERROR_FUNCTION_CHANGED,
            "updatable": False,
            "error_node": function_changed[0],
            "reason": "function_changed",
            "changed_nodes": sorted(attribute_changed),
            "checks": checks,
        }

    parameter_changed = sorted(
        node_id
        for node_id in base_ids
        if _parameter_signature(base_map[node_id]) != _parameter_signature(new_map[node_id])
    )
    if parameter_changed:
        return {
            "update_result": CUDA_GRAPH_UPDATE_ERROR_PARAMETERS_CHANGED,
            "updatable": allow_param_value_change,
            "error_node": parameter_changed[0],
            "reason": "parameters_changed",
            "changed_nodes": sorted(attribute_changed),
            "checks": checks,
        }

    return {
        "update_result": CUDA_GRAPH_UPDATE_SUCCESS,
        "updatable": True,
        "error_node": None,
        "reason": "graphs equivalent",
        "changed_nodes": [],
        "checks": checks,
    }


def apply_graph_update(
    exec_graph: list[dict],
    new_nodes: list[dict],
    *,
    allow_param_value_change: bool = True,
) -> dict:
    """Apply an accepted graph update while isolating both caller inputs."""
    comparison = compare_graphs(
        exec_graph,
        new_nodes,
        allow_param_value_change=allow_param_value_change,
    )
    if not comparison["updatable"]:
        return {
            "ok": False,
            "graph": copy.deepcopy(exec_graph),
            "update_result": comparison["update_result"],
            "error_node": comparison["error_node"],
        }
    return {
        "ok": True,
        "graph": copy.deepcopy(new_nodes),
        "update_result": comparison["update_result"],
        "error_node": None,
    }
