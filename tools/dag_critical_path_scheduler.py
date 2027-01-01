"""Deterministic, non-preemptive scheduling on identical workers.

Map string task IDs to positive integer durations. Provide each task's direct
predecessors as a list or tuple. Omitted keys have no predecessors. The list
scheduler takes any positive integer worker count. For up to nine tasks and
one to four workers, compare its makespan with the exact minimum.

    >>> from tools.dag_critical_path_scheduler import (
    ...     brute_force_optimal_makespan, critical_path_schedule,
    ... )
    >>> times = {"read": 2, "left": 3, "right": 1}
    >>> edges = {"left": ["read"], "right": ("read",)}
    >>> result = critical_path_schedule(times, edges, 2)
    >>> result["makespan"], brute_force_optimal_makespan(times, edges, 2)
    (5, 5)
    >>> result["worker_timelines"]["0"]
    [['read', 0, 2], ['left', 2, 5]]

Run the examples and the full CPU-only scheduler suite from the repository root.

    python -B -X utf8 -m doctest tools/dag_critical_path_scheduler.py
    python -B -X utf8 -m unittest discover -s tests/runtime_reliability -p "test_dag_critical_path_scheduler.py" -v

Kahn rounds give the earliest unweighted levels. Two passes over those levels
give weighted path lengths including both endpoints. The list scheduler uses
heaps for ready tasks, free workers and completion events. All completions at
one time take effect before the next dispatch. Runtime depends on graph size
and worker count, independently of the number of ticks in a task.

The small-graph oracle searches subsets of ready tasks, including deliberate
idling. Given any feasible schedule, fix each worker's task order and move
tasks left until blocked by a predecessor or the previous task on that worker.
Thus an optimum exists with starts only at zero and at completion events.
Worker labels are interchangeable, but each finish time must stay attached to
its task because different completions can release different successors.
"""

from functools import cache
from heapq import heapify, heappop, heappush
from itertools import combinations


def _positive_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _analyze(durations: dict, deps: dict) -> tuple[list[str], list[list[str]], dict]:
    """Collect diagnostics and run Kahn rounds on the distinct valid edges."""
    if not isinstance(durations, dict) or not isinstance(deps, dict):
        return ["BAD_GRAPH_INPUT"], [], {}

    errors = set()
    children = {}
    for node, duration in durations.items():
        if isinstance(node, str):
            children[node] = []
        else:
            errors.add(f"BAD_NODE_ID:{node}")
        if not _positive_int(duration):
            errors.add(f"BAD_DURATION:{node}")

    indegree = dict.fromkeys(children, 0)
    for node, parents in deps.items():
        if node not in children:
            errors.add(f"UNKNOWN_NODE:{node}")
        if not isinstance(parents, (list, tuple)):
            errors.add(f"BAD_DEPS:{node}")
            continue
        seen = set()
        for parent in parents:
            if not isinstance(parent, str):
                errors.add(f"UNKNOWN_DEP:{node}->{parent}")
                continue
            if parent in seen:
                errors.add(f"DUPLICATE_DEP:{node}")
                continue
            seen.add(parent)
            if parent not in children:
                errors.add(f"UNKNOWN_DEP:{node}->{parent}")
            if parent == node:
                errors.add(f"SELF_LOOP:{node}")
            elif node in children and parent in children:
                children[parent].append(node)
                indegree[node] += 1

    levels = []
    frontier = [node for node, count in indegree.items() if count == 0]
    while frontier:
        levels.append(sorted(frontier))
        frontier = []
        for node in levels[-1]:
            for child in children[node]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    frontier.append(child)

    diagnostics = sorted(errors)
    if any(indegree.values()):
        diagnostics.append("CYCLE")
    return diagnostics, levels, children


def validate_dag(durations: dict, deps: dict) -> list[str]:
    """Return sorted, distinct input errors followed by any cycle diagnostic."""
    return _analyze(durations, deps)[0]


def _validated_graph(durations: dict, deps: dict) -> tuple[list[list[str]], dict]:
    errors, levels, children = _analyze(durations, deps)
    if errors:
        raise ValueError("invalid DAG: " + ", ".join(errors))
    return levels, children


def topological_levels(durations: dict, deps: dict) -> list[list[str]]:
    """Return sorted Kahn frontiers, starting with all sources."""
    return _validated_graph(durations, deps)[0]


def _downstream(durations, levels, children) -> dict:
    lengths = {}
    for level in reversed(levels):
        for node in level:
            lengths[node] = durations[node] + max(
                (lengths[child] for child in children[node]), default=0
            )
    return lengths


def critical_path_lengths(durations: dict, deps: dict) -> tuple[dict, dict]:
    """Return longest inclusive durations to a sink and from a source."""
    levels, children = _validated_graph(durations, deps)
    upstream = {}
    for level in levels:
        for node in level:
            upstream[node] = durations[node] + max(
                (upstream[parent] for parent in deps.get(node, ())), default=0
            )
    return _downstream(durations, levels, children), upstream


def _check_workers(num_workers: int) -> None:
    if not _positive_int(num_workers):
        raise ValueError("num_workers must be a positive integer")


def critical_path_schedule(durations: dict, deps: dict, num_workers: int) -> dict:
    """Dispatch the highest-priority ready task to the lowest free worker."""
    _check_workers(num_workers)
    levels, children = _validated_graph(durations, deps)
    downstream = _downstream(durations, levels, children)
    remaining = {node: len(deps.get(node, ())) for node in durations}

    def priority(node):
        return -downstream[node], -durations[node], node

    ready = [priority(node) for node in levels[0]] if levels else []
    heapify(ready)
    free = list(range(num_workers)) if levels else []
    timelines = {str(worker): [] for worker in free}
    running = []
    schedule = []
    now = 0
    while running or len(schedule) < len(durations):
        while running and running[0][0] <= now:
            _, worker, node = heappop(running)
            heappush(free, worker)
            for child in children[node]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    heappush(ready, priority(child))

        # Time increases between batches and workers increase within a batch,
        # so the output is already ordered by (start, worker, node).
        while free and ready:
            _, _, node = heappop(ready)
            worker = heappop(free)
            finish = now + durations[node]
            heappush(running, (finish, worker, node))
            schedule.append(
                {"node": node, "worker": worker, "start": now, "finish": finish}
            )
            timelines[str(worker)].append([node, now, finish])

        if running:
            now = running[0][0]
        elif len(schedule) < len(durations):
            raise RuntimeError("no completion event can release pending tasks")

    return {
        "makespan": now,
        "schedule": schedule,
        "worker_timelines": timelines,
        "priority_policy": "cp_desc_dur_desc_id_asc",
    }


def brute_force_optimal_makespan(durations: dict, deps: dict, num_workers: int) -> int:
    """Find the exact minimum for up to nine tasks and one to four workers."""
    _check_workers(num_workers)
    if num_workers > 4 or (isinstance(durations, dict) and len(durations) > 9):
        raise ValueError("exact scheduling supports at most 9 tasks and 4 workers")
    levels, children = _validated_graph(durations, deps)
    downstream = _downstream(durations, levels, children)
    parents = {node: frozenset(deps.get(node, ())) for node in durations}

    def batch_order(batch):
        # Try large batches with long paths first to find a good upper bound.
        return -len(batch), -sum(downstream[node] for node in batch), batch

    @cache
    def search(done: frozenset[str], running: tuple[tuple[str, int], ...], now: int) -> int:
        # On entry all simultaneous completions have already been settled.
        pending = parents.keys() - done - {node for node, _ in running}
        if not pending:
            return max((finish for _, finish in running), default=now)

        work = sum(durations[node] for node in pending)
        earliest = now + max(downstream[node] for node in pending)
        for node, finish in running:
            work += finish - now
            # Only the unfinished part of this node remains on its path.
            earliest = max(earliest, finish + downstream[node] - durations[node])
        lower = max(earliest, now + (work + num_workers - 1) // num_workers)
        # Waiting for running tasks, then executing serially, costs at most work.
        best = now + work
        if best == lower:
            return best

        ready = sorted(node for node in pending if parents[node] <= done)
        free = num_workers - len(running)
        batches = {
            batch
            for size in range(min(free, len(ready)) + 1)
            for batch in combinations(ready, size)
        }
        if not running:
            batches.discard(())  # Waiting requires a future completion.

        for batch in sorted(batches, key=batch_order):
            active = running + tuple((node, now + durations[node]) for node in batch)
            event = min(finish for _, finish in active)
            # Skip only branches that provably cannot beat a feasible bound.
            # Unused capacity until the next event cannot be recovered later.
            idle = (free - len(batch)) * (event - now)
            if work + idle > (best - now - 1) * num_workers:
                continue
            if any(event + downstream[node] >= best for node in ready if node not in batch):
                continue

            completed = frozenset(node for node, finish in active if finish == event)
            still_running = tuple(sorted(pair for pair in active if pair[1] > event))
            best = min(best, search(done | completed, still_running, event))
            if best == lower:
                break
        return best

    return search(frozenset(), (), 0)
