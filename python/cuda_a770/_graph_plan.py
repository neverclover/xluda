"""Plan CUDA stream capture for Level Zero command-list replay.

ROADMAP.md Phase 3, P3.1 covers CUDA Graph capture and fast instantiation.
This CPU-only module models dependencies and compares caller-supplied payload
hashes. Recording commands, computing hashes and device access belong to the
runtime.

* CaptureGraph() starts an empty capture. Call
  add_node(node_id, *, stream, kind, deps=(), payload_hash="",
  event_record=None, event_wait=None) -> str in issue order. Node IDs and
  kinds are nonempty strings. Common kinds are kernel, memcpy, memset, host,
  event_record and event_wait. The event arguments control synchronization
  independently of kind. Each wait binds to the latest earlier record.
  Streams are nonnegative integers (excluding bool) or nonempty names.
  Stream 0 follows the same FIFO rule as every other stream. Per-stream
  positions start at zero. Explicit dependencies can be sets or one-shot
  generators. They are consumed once and deduplicated together with FIFO
  and event edges. Treat the public capture tables as read-only.
* topological_levels() -> list[list[str]] groups ready commands into parallel
  batches sorted by ID. Iterative scheduling keeps each predecessor in a
  strictly earlier batch. topological_order() -> list[str] flattens the batches.
  validate_dag() -> dict reports node, edge, level, stream and cross-stream
  edge counts on success. A cycle raises GraphBuildError.
* find_cycle_path(adj) -> list[str] | None follows outgoing edges in mapping
  and list order, sorting set-valued neighbors and ignoring external targets.
  The first cycle includes its starting node twice.
* plan_replay_update(old_hashes, new_hashes) -> dict reports sorted changed,
  added and removed IDs. Instant replay requires identical IDs and hashes
  regardless of mapping insertion order.
  Callers must cover all relevant arguments and pointers in the hashes and
  ensure dependencies are unchanged when reusing the same IDs.

GraphBuildError(code, message) is a ValueError with a stable .code. A rejected
insertion publishes no state of its own. If a dependency generator captures
the same ID, that capture is preserved and the outer call raises duplicate_node.
Forward references raise unknown_node_dep. Waiting before the first record
raises unrecorded_event. Self-dependencies and longer cycles raise cycle_detected.

    >>> graph = CaptureGraph()
    >>> graph.add_node("r", stream=0, kind="event_record", event_record="ready")
    'r'
    >>> graph.add_node("k", stream=1, kind="kernel", event_wait="ready")
    'k'
    >>> graph.topological_levels()
    [['r'], ['k']]
    >>> graph.validate_dag()["cross_stream_edges"]
    1
    >>> plan_replay_update({"r": "", "k": "p1"}, {"k": "p2", "r": ""})["changed_nodes"]
    ['k']

Run all CPU tests from the repository root with
    python -B -m unittest discover -s tests/runtime_reliability -p "test_graph_plan.py" -v

Append ``-k GraphPlanBoundaryTests`` to run just the fork/join, event, iterable,
500-node chain and replay ordering cases.
"""

from collections.abc import Iterable, Iterator, Mapping


class GraphBuildError(ValueError):
    """A capture error with a machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def find_cycle_path(adj: Mapping[str, Iterable[str]]) -> list[str] | None:
    """Follow input order (sorted for sets) and return the first closed cycle."""
    if not isinstance(adj, Mapping):
        raise TypeError("adj must map node IDs to iterables of successors")

    # White nodes are unseen. Gray nodes have an index in the active DFS
    # stack, so a back edge gives the exact cycle without the entry path.
    gray: dict[str, int] = {}
    black: set[str] = set()
    stack: list[tuple[str, Iterator[str]]] = []

    def enter(node: str) -> None:
        neighbors = adj[node]
        if isinstance(neighbors, (set, frozenset)):
            neighbors = sorted(neighbors)
        gray[node] = len(stack)
        stack.append((node, iter(neighbors)))

    for start in adj:
        if not isinstance(start, str):
            raise TypeError("adj must have string node IDs")
        if start in black:
            continue
        enter(start)
        while stack:
            node, successors = stack[-1]
            for child in successors:
                if not isinstance(child, str):
                    raise TypeError(f"successors of {node!r} must be string node IDs")
                if child not in adj or child in black:
                    continue
                if child in gray:
                    return [name for name, _ in stack[gray[child]:]] + [child]
                enter(child)
                break
            else:
                stack.pop()
                del gray[node]
                black.add(node)
    return None


class CaptureGraph:
    """Accumulate commands in capture order, with one FIFO per stream."""

    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.event_records: dict[str, str] = {}
        self.last_on_stream: dict[int | str, str] = {}
        self.streams_used: set[int | str] = set()

    def add_node(
        self,
        node_id: str,
        *,
        stream: int | str,
        kind: str,
        deps: Iterable[str] = (),
        payload_hash: str = "",
        event_record: str | None = None,
        event_wait: str | None = None,
    ) -> str:
        """Merge explicit, FIFO and event dependencies and append one command."""
        if not isinstance(node_id, str) or not node_id:
            raise GraphBuildError("invalid_node_id", "node_id must be a nonempty string")
        if node_id in self.nodes:
            raise GraphBuildError("duplicate_node", f"node {node_id!r} already exists")
        if not (
            isinstance(stream, int) and not isinstance(stream, bool) and stream >= 0
            or isinstance(stream, str) and stream
        ):
            raise GraphBuildError("invalid_stream", f"invalid stream {stream!r} for {node_id!r}")
        if not isinstance(kind, str) or not kind:
            raise GraphBuildError("invalid_kind", "kind must be a nonempty string")
        if not isinstance(payload_hash, str):
            raise TypeError("payload_hash must be a string")
        if event_record is not None and not isinstance(event_record, str):
            raise TypeError("event_record must be a string or None")
        if event_wait is not None and not isinstance(event_wait, str):
            raise TypeError("event_wait must be a string or None")
        if isinstance(deps, (str, bytes)):
            raise TypeError("deps must be an iterable of node IDs, not a single string")

        parents: set[str] = set()
        for dep in deps:
            if dep == node_id:
                raise GraphBuildError("cycle_detected", f"node {node_id!r} depends on itself")
            if not isinstance(dep, str) or dep not in self.nodes:
                raise GraphBuildError(
                    "unknown_node_dep", f"{node_id!r} depends on unknown node {dep!r}"
                )
            parents.add(dep)

        # Iterating user-provided deps can call add_node again. Preserve
        # any such command instead of overwriting its stream and event data.
        if node_id in self.nodes:
            raise GraphBuildError(
                "duplicate_node", f"node {node_id!r} was added while reading deps"
            )

        previous = self.last_on_stream.get(stream)
        position = 0
        if previous is not None:
            parents.add(previous)
            position = self.nodes[previous]["order_in_stream"] + 1
        if event_wait is not None:
            if event_wait not in self.event_records:
                raise GraphBuildError(
                    "unrecorded_event", f"event {event_wait} waited before record in capture"
                )
            parents.add(self.event_records[event_wait])

        # A new cycle needs an edge both into and out of the candidate.
        # Only a stale forward reference in the public tables can supply
        # the outgoing edge. Run DFS in that case before committing state.
        if parents and (
            node_id in parents or any(node_id in node["deps"] for node in self.nodes.values())
        ):
            dependencies = {name: node["deps"] for name, node in self.nodes.items()}
            dependencies[node_id] = parents
            cycle = find_cycle_path(dependencies)
            if cycle:
                # DFS followed dependencies, opposite to execution order.
                raise GraphBuildError("cycle_detected", " -> ".join(reversed(cycle)))

        self.nodes[node_id] = {
            "node_id": node_id,
            "stream": stream,
            "kind": kind,
            "payload_hash": payload_hash,
            "deps": parents,
            "order_in_stream": position,
        }
        if event_record is not None:
            self.event_records[event_record] = node_id
        self.last_on_stream[stream] = node_id
        self.streams_used.add(stream)
        return node_id

    def topological_levels(self) -> list[list[str]]:
        """Run Kahn's algorithm one complete ready batch at a time."""
        successors: dict[str, list[str]] = {name: [] for name in self.nodes}
        indegree = {}
        for name, node in self.nodes.items():
            indegree[name] = len(node["deps"])
            for parent in node["deps"]:
                if parent not in successors:
                    raise GraphBuildError(
                        "unknown_node_dep", f"{name!r} depends on unknown node {parent!r}"
                    )
                successors[parent].append(name)

        ready = [name for name, count in indegree.items() if count == 0]
        levels = []
        processed = 0
        while ready:
            level = sorted(ready)
            levels.append(level)
            processed += len(level)
            ready = []
            for name in level:
                for child in successors[name]:
                    indegree[child] -= 1
                    if indegree[child] == 0:
                        ready.append(child)
        if processed != len(self.nodes):
            cycle = find_cycle_path(successors)
            detail = " -> ".join(cycle) if cycle else "cannot schedule all captured nodes"
            raise GraphBuildError("cycle_detected", detail)
        return levels

    def topological_order(self) -> list[str]:
        """Flatten the sorted levels without reordering across level boundaries."""
        return [name for level in self.topological_levels() for name in level]

    def validate_dag(self) -> dict:
        """Return counts for a valid DAG, raising GraphBuildError on invalid edges."""
        levels = self.topological_levels()
        return {
            "ok": True,
            "node_count": len(self.nodes),
            "edge_count": sum(len(node["deps"]) for node in self.nodes.values()),
            "levels": len(levels),
            "stream_count": len(self.streams_used),
            "cross_stream_edges": sum(
                self.nodes[parent]["stream"] != node["stream"]
                for node in self.nodes.values()
                for parent in node["deps"]
            ),
        }


def plan_replay_update(old_hashes: Mapping[str, str], new_hashes: Mapping[str, str]) -> dict:
    """Compare node membership and payloads, reporting only retained IDs as changed."""
    for name, hashes in (("old_hashes", old_hashes), ("new_hashes", new_hashes)):
        if not isinstance(hashes, Mapping):
            raise TypeError(f"{name} must be a mapping")
        for node_id, payload in hashes.items():
            if not isinstance(node_id, str) or not node_id:
                raise ValueError(f"{name} must use nonempty string node IDs")
            if not isinstance(payload, str):
                raise TypeError(f"{name}[{node_id!r}] must be a string")

    old_ids = old_hashes.keys()
    new_ids = new_hashes.keys()
    added = sorted(new_ids - old_ids)
    removed = sorted(old_ids - new_ids)
    changed = sorted(
        node_id for node_id, payload in old_hashes.items()
        if node_id in new_hashes and new_hashes[node_id] != payload
    )
    reuse = not (added or removed or changed)
    return {
        "can_reuse_graph": reuse,
        "changed_nodes": changed,
        "added_nodes": added,
        "removed_nodes": removed,
        "reason": (
            "all_payloads_identical_instant_replay"
            if reuse
            else "params_or_topology_changed_requires_recapture_or_node_update"
        ),
    }
