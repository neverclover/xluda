"""CPU-only dispatch estimates for an ordered batch of N A770 kernels.

Use choose_dispatch(WorkloadSignature(16, replays_per_recording=200)) at
planning time. Cache the decision by signature, calibration and feature flags
outside the enqueue loop. Run the default sweep from the repository root with

    python -B tools/l0_graph_policy.py --demo
    python -B tools/l0_graph_policy.py --demo --json

To compare the current plan with the earliest competitive Graph replay,
use the same workload, calibration and permissions for both queries.

    workload = WorkloadSignature(1, replays_per_recording=300)
    model = CostModel(graph_instantiate_us=800)
    plan = choose_dispatch(workload, model=model, enable_graph=True)
    first = break_even_replays(workload, "graph_replay", model=model, enable_graph=True)

Here Graph wins at 300 executions. It first matches or beats every alternative
at 232, since 12 + 800/R <= 15 + 105/R and CL already beats direct and torch.
The solver checks a fixed number of crossings even for millions of replays.
Run all CPU tests from the repository root with

    python -B -m unittest discover -s tests/runtime_reliability -p "test_l0_graph_policy.py" -v

Append -k PolicyBoundaryTests to run the cost sweeps and schema stress tests alone.

Scope and calibration
---------------------
Track 2 keeps native torch operators where they win. Windows A770 lacks full
SYCL Graph coverage, so the replay baseline is a regular Level Zero command
list (CL) appended to the current immediate list after ext_oneapi_prod, or
executed on a native queue with an extra ordering cost. Native L0 Graph is a
separate opt-in. The caller must establish device capabilities, equivalent
kernel semantics, stream ordering and buffer lifetimes before enabling a
path. This planner never probes a driver or makes an unsupported launch safe.

On the Xeon D-1581, a770_lb_launch took about 48.8 us and the Python layernorm
path about 129.5 us, including roughly 80 us of wrapper work. The default
20 us wrapper assumes optimization. Set it to 80 to model the measured path.
Queue lookup (~8.2 us) belongs in wrapper calibration if performed per node.
Replay, setup and torch enqueue defaults are estimates. Calibrate per operator
and dtype. For example, bf16 4096x4096 B=1 GEMV measured 257.8 us for ESIMD
and 150.5 us for torch, while fp16 measured 137.7 vs 229 us. Pipeline times
cannot isolate host costs or GPU speedup ratios. Measure enqueue separately
and drain once after many iterations. Per-iteration synchronization would add
the WDDM blocking floor (~930 us) and destroy overlap.

Units and reuse
---------------
R is the number of executions served by one recording, including the first.
Any change to baked pointers, arguments or group sizes ends that run. Dynamic
shapes force R=1 for both replay paths even if buffers remain stable. A large
batch may still justify fresh recording on every execution. Graph setup is
the all-in cost per binding (capture and instantiation, or a calibrated safe
update). No free argument update or reuse of stale bindings is assumed.

Every output time is in microseconds per node. For each mode, let B be host
work per batch, C one-time setup and G GPU time per node. F covers at most
one ordering flush per batch, including for direct launches. Batch costs are

    direct  (N * (launch + wrapper) + F, 0)
    CL      (cl_replay + F + non_immediate_queue_extra, create + N * record)
    Graph   (graph_replay + F, graph_instantiate)
    torch   (N * torch_op, 0)

Only regular CL execution on a non-immediate queue pays the queue extra.
G defaults to the model's 8 us torch estimate, overridden by the workload.
For all ESIMD modes divide that estimate by esimd_speedup_vs_torch. Assuming
steady, overlapping host submission and serialized GPU execution, throughput
cost per node is max(B + C/R, N*G)/N = max(b + c/R, G), b=B/N, c=C/N.
This excludes pipeline fill, drain, stalls and isolated first-call latency.
Minimize (pipeline time, host time), breaking exact ties in the order direct,
CL, Graph, torch. Disabling replay excludes both replay modes. Graph also
requires enable_graph and graph_supported. Disabling the torch preference
excludes torch on XPU only. Non-XPU always uses torch.

Break-even is the first feasible integer R >= 1 with pipeline time <= every
other eligible mode at that same R. Host tie-breaking does not enter this
threshold. Check R=1 and each crossing ceil((c-d)/(a-b)) where a > b and
a + d/R is a competing host term or GPU floor (d=0). Recheck all alternatives
at each candidate, since a mode can later lose to another replay path. Return
None for no competitor or no crossing. break_even_replays also evaluates
losing modes. Compare decimal inputs as exact fractions before rounding
output times.

The policy JSON is exactly CostModel.to_dict(), with every field required.
Use save_policy(path, model.to_dict()) and CostModel.from_dict(load_policy(path)).
Unknown, duplicate, missing and invalid fields raise ValueError. Loading also
rejects excessive nesting and nonzero JSON numbers that round to zero during
float conversion. Workload facts and runtime permissions stay out of the file.
"""

import argparse
from dataclasses import asdict, dataclass, fields
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import tempfile


def _valid_cost(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:  # An integer outside the finite float range.
        return False


def _check_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name}: expected a positive integer")


def _check_flags(**flags: bool) -> None:
    for name, value in flags.items():
        if not isinstance(value, bool):
            raise ValueError(f"{name}: expected a boolean")


@dataclass(frozen=True)
class CostModel:
    """Host calibration and default torch GPU time in microseconds."""

    direct_launch_host_us: float = 49.0
    wrapper_overhead_us: float = 20.0
    prod_flush_us: float = 0.0
    cl_replay_host_us: float = 15.0
    rerecord_per_node_us: float = 45.0
    graph_replay_host_us: float = 12.0
    graph_instantiate_us: float = 800.0
    torch_op_host_us: float = 70.0
    gpu_kernel_us_per_node: float = 8.0
    cl_create_overhead_us: float = 60.0
    non_imm_queue_extra_us: float = 5.0

    def __post_init__(self) -> None:
        for field in fields(self):
            if not _valid_cost(getattr(self, field.name)):
                raise ValueError(f"{field.name}: expected a nonnegative finite number")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "CostModel":
        errors = validate_policy_dict(d)
        if errors:
            raise ValueError("\n".join(errors))
        return cls(**d)


@dataclass(frozen=True)
class WorkloadSignature:
    """An average GPU time of None inherits CostModel.gpu_kernel_us_per_node."""

    num_nodes: int
    replays_per_recording: int = 1
    avg_gpu_kernel_us: float | None = None
    is_immediate_stream: bool = True
    is_xpu_device: bool = True
    requires_dynamic_shapes: bool = False
    graph_supported: bool = True
    esimd_speedup_vs_torch: float = 1.0

    def __post_init__(self) -> None:
        _check_positive_int("num_nodes", self.num_nodes)
        _check_positive_int("replays_per_recording", self.replays_per_recording)
        if self.avg_gpu_kernel_us is not None and not _valid_cost(self.avg_gpu_kernel_us):
            raise ValueError("avg_gpu_kernel_us: expected a nonnegative finite number")
        if not _valid_cost(self.esimd_speedup_vs_torch) or self.esimd_speedup_vs_torch == 0:
            raise ValueError("esimd_speedup_vs_torch: expected a positive finite number")
        _check_flags(
            is_immediate_stream=self.is_immediate_stream,
            is_xpu_device=self.is_xpu_device,
            requires_dynamic_shapes=self.requires_dynamic_shapes,
            graph_supported=self.graph_supported,
        )


@dataclass(frozen=True)
class DispatchDecision:
    """Selected mode, machine-readable reason and per-node estimates."""

    mode: str
    reason: str
    est_host_us_per_call: float
    est_e2e_us_per_call: float
    amortized_record_us_per_call: float
    break_even_replays: int | None

    def __post_init__(self) -> None:
        for name in ("est_host_us_per_call", "est_e2e_us_per_call", "amortized_record_us_per_call"):
            if not _valid_cost(getattr(self, name)):
                raise ValueError(f"{name}: expected a nonnegative finite number")
        if self.break_even_replays is not None:
            _check_positive_int("break_even_replays", self.break_even_replays)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _Cost:
    """One mode's per-node costs before amortization."""

    mode: str
    base: Fraction
    setup: Fraction
    gpu: Fraction

    def score(self, replays: int) -> tuple[Fraction, Fraction]:
        host = self.base + self.setup / replays
        return max(host, self.gpu), host


def _exact(value: float) -> Fraction:
    return Fraction(str(value))


def _choices(
    workload: WorkloadSignature,
    model: CostModel,
    enable_replay: bool,
    enable_graph: bool,
    prefer_torch_when_faster: bool,
) -> list[_Cost]:
    _check_flags(
        enable_replay=enable_replay,
        enable_graph=enable_graph,
        prefer_torch_when_faster=prefer_torch_when_faster,
    )
    avg = workload.avg_gpu_kernel_us
    torch_gpu = _exact(model.gpu_kernel_us_per_node if avg is None else avg)
    torch_cost = _Cost("torch_fallback", _exact(model.torch_op_host_us), Fraction(0), torch_gpu)
    if not workload.is_xpu_device:
        return [torch_cost]

    n = workload.num_nodes
    gpu = torch_gpu / _exact(workload.esimd_speedup_vs_torch)
    flush = _exact(model.prod_flush_us)
    direct = _exact(model.direct_launch_host_us) + _exact(model.wrapper_overhead_us)
    choices = [_Cost("direct_l0", direct + flush / n, Fraction(0), gpu)]
    if enable_replay:
        queue = 0 if workload.is_immediate_stream else _exact(model.non_imm_queue_extra_us)
        cl_submit = _exact(model.cl_replay_host_us) + flush + queue
        cl_record = _exact(model.cl_create_overhead_us) + n * _exact(model.rerecord_per_node_us)
        choices.append(_Cost("command_list_replay", cl_submit / n, cl_record / n, gpu))
        if enable_graph and workload.graph_supported:
            graph_submit = _exact(model.graph_replay_host_us) + flush
            graph_setup = _exact(model.graph_instantiate_us)
            choices.append(_Cost("graph_replay", graph_submit / n, graph_setup / n, gpu))
    if prefer_torch_when_faster:
        choices.append(torch_cost)
    return choices


def _break_even(target: _Cost, choices: list[_Cost], dynamic: bool) -> int | None:
    """Check only R=1 and closed-form starts of pairwise winning intervals.

    Each competitor's E(R) is nonincreasing. If target first wins at R>1,
    its constant GPU floor cannot be what just became affordable. Its host
    line must cross a competitor's host line or GPU floor from above. Against
    a + d/R, that requires a > b and starts at ceil((c-d)/(a-b)). Check the
    full lower envelope there, since another competitor can overtake us.
    """
    others = [cost for cost in choices if cost is not target]
    if not others:
        return None
    thresholds = {1}
    if not dynamic:
        for other in others:
            for base, setup in ((other.base, other.setup), (other.gpu, 0)):
                gain = base - target.base
                extra = target.setup - setup
                if extra > gain > 0:
                    thresholds.add(math.ceil(extra / gain))
    for r in sorted(thresholds):
        e2e = target.score(r)[0]
        if all(e2e <= other.score(r)[0] for other in others):
            return r
    return None


def break_even_replays(
    workload: WorkloadSignature,
    mode: str,
    *,
    model: CostModel = CostModel(),
    enable_replay: bool = True,
    enable_graph: bool = False,
    prefer_torch_when_faster: bool = True,
) -> int | None:
    """Find the threshold for any eligible mode, independent of planned reuse."""
    choices = _choices(workload, model, enable_replay, enable_graph, prefer_torch_when_faster)
    for cost in choices:
        if cost.mode == mode:
            return _break_even(cost, choices, workload.requires_dynamic_shapes)
    raise ValueError(f"unknown or ineligible mode: {mode!r}")


def choose_dispatch(
    workload: WorkloadSignature,
    *,
    model: CostModel = CostModel(),
    enable_replay: bool = True,
    enable_graph: bool = False,
    prefer_torch_when_faster: bool = True,
) -> DispatchDecision:
    """Choose the lowest steady-state cost among semantically eligible modes."""
    choices = _choices(workload, model, enable_replay, enable_graph, prefer_torch_when_faster)
    r = 1 if workload.requires_dynamic_shapes else workload.replays_per_recording
    choices.sort(key=lambda cost: cost.score(r))
    best = choices[0]
    e2e, host = best.score(r)
    if not workload.is_xpu_device:
        reason = "non_xpu"
    elif len(choices) == 1:
        reason = "only_candidate"
    else:
        next_e2e, next_host = choices[1].score(r)
        if e2e < next_e2e:
            reason = "lowest_e2e"
        elif host < next_host:
            reason = "lower_host_on_tie"
        else:
            reason = "stable_tie_break"
    try:
        return DispatchDecision(
            mode=best.mode,
            reason=reason,
            est_host_us_per_call=float(host),
            est_e2e_us_per_call=float(e2e),
            amortized_record_us_per_call=float(best.setup / r),
            break_even_replays=_break_even(best, choices, workload.requires_dynamic_shapes),
        )
    except OverflowError as exc:
        raise ValueError("dispatch estimate exceeds the finite float range") from exc


def estimate_sweep(
    num_nodes_list=(1, 2, 4, 8, 16, 32),
    replays_list=(1, 2, 5, 20, 100),
) -> list[dict]:
    """Return the Cartesian product in input order, with node count outermost."""
    rows = []
    replays = tuple(replays_list)
    for n in num_nodes_list:
        for r in replays:
            decision = choose_dispatch(WorkloadSignature(n, replays_per_recording=r))
            rows.append({"num_nodes": n, "replays_per_recording": r, **decision.to_dict()})
    return rows


def validate_policy_dict(d: dict) -> list[str]:
    """Collect all schema and value errors in a flat CostModel calibration."""
    if not isinstance(d, dict):
        return ["policy: expected an object"]
    errors = []
    names = [field.name for field in fields(CostModel)]
    for name in names:
        if name not in d:
            errors.append(f"{name}: missing field")
        elif not _valid_cost(d[name]):
            errors.append(f"{name}: expected a nonnegative finite number")
    for name in sorted(d.keys() - names, key=repr):
        errors.append(f"{name!r}: unexpected field")
    return errors


def save_policy(path: str | Path, policy_dict: dict) -> None:
    """Validate before writing and close the sibling file before Windows rename."""
    policy = CostModel.from_dict(policy_dict)
    payload = json.dumps(policy.to_dict(), indent=2, allow_nan=False) + "\n"
    temp = tempfile.NamedTemporaryFile(dir=Path(path).parent, delete=False)
    try:
        with temp:
            temp.write(payload.encode("utf-8"))
        os.replace(temp.name, path)
    except BaseException:
        Path(temp.name).unlink(missing_ok=True)
        raise


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON field {name!r}")
        result[name] = value
    return result


def _parse_policy_float(literal: str) -> float:
    """Catch underflow before a negative cost can pass validation as -0.0."""
    value = float(literal)
    if value == 0:
        significand = literal.lower().partition("e")[0]
        if any(digit in "123456789" for digit in significand):
            raise ValueError("policy number underflows to zero")
    return value


def load_policy(path: str | Path) -> dict:
    """Raise ValueError for malformed calibrations and propagate I/O failures."""
    text = Path(path).read_text(encoding="utf-8-sig")
    try:
        data = json.loads(text, object_pairs_hook=_unique_fields, parse_float=_parse_policy_float)
    except RecursionError as exc:
        raise ValueError("policy JSON exceeds the decoder nesting limit") from exc
    return CostModel.from_dict(data).to_dict()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estimate A770 dispatch costs without a GPU.")
    parser.add_argument("--demo", action="store_true", help="print the default sweep")
    parser.add_argument("--json", action="store_true", help="print sweep rows as JSON")
    args = parser.parse_args(argv)
    if not (args.demo or args.json):
        parser.print_help()
        return 0
    rows = estimate_sweep()
    if args.json:
        print(json.dumps(rows, allow_nan=False))
    else:
        print("num_nodes  replays_per_recording  mode                 break_even_replays")
        for row in rows:
            print(
                f"{row['num_nodes']:9}  {row['replays_per_recording']:21}  "
                f"{row['mode']:21}  {row['break_even_replays']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
