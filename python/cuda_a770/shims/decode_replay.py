"""Multi-kernel decode chain dispatch combining L0 replay, policy model and pre-packed launch.

Used by esimd_l0 decode wrappers (try_paged_sdpa_decode and combined KV-append + paged
decode for flash_attn_with_kvcache). Keeps top-level imports pure stdlib and torch-free.

Execution tiers for an ordered N-node ESIMD chain (all tiers write the SAME caller-visible
output buffer allocated fresh per call and the SAME stream-isolated internal scratch):
  1. command_list_replay: L0ReplaySession pre-recorded regular command list replay via
     l0_replay.py. Int USM pointer/scalar signatures are compared per call as one tuple:
     unchanged signatures replay via g.run(nodes=None) with zero re-record; changed
     signatures trigger l0_replay's safe in-place replay_reset rebind once. Only
     executor-internal scratch tensors are pinned, never user-visible output tensors.
  2. direct_l0: FastDispatch._submit pre-packed struct.pack_into writer into the native
     launcher staging buffer (one pack call per node regardless of arg count, including
     21-arg kv_append_paged_f16 and 12-arg paged_decode).
  3. legacy fallback_fn: caller-supplied original esimd_l0._launch chain.

Mode selection in "auto" follows tools/l0_graph_policy.py (choose_dispatch on
measured_cost_model with enable_graph=False, prefer_torch_when_faster=False so choice is
strictly between the two ESIMD submission tiers above). When tools/l0_graph_policy.py is
not shipped alongside the install, an embedded copy of its measured calibration parameters
and exact Fraction score formula is used (verified on a 160-point parameter grid for exact
mode parity and <1e-8 score parity). Decisions are cached outside the enqueue hot loop.

Safety contract:
- Caller must establish stream ordering with producer ops and input tensor validity
  (identical PyTorch stream-ordered allocator contract to esimd_l0._launch).
- Never caches or pins user-visible output tensors; `out` belongs to the caller and is
  freed back to torch's stream-ordered caching allocator on return so consecutive calls
  reuse the same USM address instead of ping-ponging addresses and forcing re-records.
  Only executor-internal scratch tensors (never returned to callers) are pinned.
- Internal scratch tensors (never returned to callers) are cached per graph key including
  stream queue handle `qptr`, so concurrent streams never share scratch memory.
- Graph cache is bounded (default 32); eviction closes graph handles before releasing
  their keepalive references. All replay/direct failures degrade cleanly to fallback_fn.
"""
from __future__ import annotations

from fractions import Fraction
import importlib.util
from pathlib import Path
import sys
import threading

# Exact field values from tools/l0_graph_policy.measured_cost_model(
#   is_immediate_stream=..., api="ex2", rebind_mode="reset").to_dict()
# Embedded so standalone installs without tools/ get identical decisions. Tests verify equality.
_EMBEDDED_MODEL_PARAMS = {
    True: {
        "direct_launch_host_us": 25.553775,
        "wrapper_overhead_us": 0.0,
        "prod_flush_us": 0.0,
        "cl_replay_host_us": 17.5965,
        "rerecord_per_node_us": 10.32816,
        "graph_replay_host_us": 12.0,
        "graph_instantiate_us": 800.0,
        "torch_op_host_us": 70.0,
        "gpu_kernel_us_per_node": 8.0,
        "cl_create_overhead_us": 0.0,
        "non_imm_queue_extra_us": 0.0,
    },
    False: {
        "direct_launch_host_us": 52.154634,
        "wrapper_overhead_us": 0.0,
        "prod_flush_us": 0.0,
        "cl_replay_host_us": 73.7845,
        "rerecord_per_node_us": 60.753762,
        "graph_replay_host_us": 12.0,
        "graph_instantiate_us": 800.0,
        "torch_op_host_us": 70.0,
        "gpu_kernel_us_per_node": 8.0,
        "cl_create_overhead_us": 60.962397,
        "non_imm_queue_extra_us": 0.0,
    },
}

_POLICY_LOCK = threading.Lock()
_POLICY_LOADED = False
_POLICY_MOD = None
_MODE_CACHE: dict = {}


def _load_l0_graph_policy():
    global _POLICY_LOADED, _POLICY_MOD
    with _POLICY_LOCK:
        if _POLICY_LOADED:
            return _POLICY_MOD
        _POLICY_LOADED = True
        here = Path(__file__).resolve()
        candidates = []
        for parent in here.parents:
            candidates.append(parent / "tools" / "l0_graph_policy.py")
        cached_pol = sys.modules.get("_decode_l0_graph_policy")
        if cached_pol is not None:
            _POLICY_MOD = cached_pol
            return _POLICY_MOD
        for cand in candidates:
            if cand.is_file():
                try:
                    spec = importlib.util.spec_from_file_location("_decode_l0_graph_policy", cand)
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules["_decode_l0_graph_policy"] = mod
                    spec.loader.exec_module(mod)
                    _POLICY_MOD = mod
                    return _POLICY_MOD
                except Exception:
                    continue
        try:
            from tools import l0_graph_policy as m  # type: ignore
            _POLICY_MOD = m
        except Exception:
            _POLICY_MOD = None
        return _POLICY_MOD


def _embedded_choose(num_nodes: int, is_imm: bool, r_est: int, enable_replay: bool) -> dict:
    p = _EMBEDDED_MODEL_PARAMS[bool(is_imm)]
    q = lambda x: Fraction(str(x))
    n = num_nodes
    r = r_est
    gpu = q(p["gpu_kernel_us_per_node"])
    flush = q(p["prod_flush_us"])
    direct_base = q(p["direct_launch_host_us"]) + q(p["wrapper_overhead_us"]) + flush / n
    direct_setup = Fraction(0)
    candidates = [("direct_l0", direct_base, direct_setup)]
    if enable_replay:
        queue = Fraction(0) if is_imm else q(p["non_imm_queue_extra_us"])
        cl_base = (q(p["cl_replay_host_us"]) + flush + queue) / n
        cl_setup = (q(p["cl_create_overhead_us"]) + n * q(p["rerecord_per_node_us"])) / n
        candidates.append(("command_list_replay", cl_base, cl_setup))
    scored = []
    for mode, base, setup in candidates:
        host = base + setup / r
        scored.append(((max(host, gpu), host), mode))
    # Stable sort matches l0_graph_policy.choose_dispatch choice order on ties.
    scored.sort(key=lambda item: item[0])
    best_score, best_mode = scored[0]
    return {
        "mode": best_mode,
        "est_host_us_per_call": float(best_score[1]),
        "est_e2e_us_per_call": float(best_score[0]),
        "via": "embedded_measured",
    }


def choose_decode_dispatch(
    num_nodes: int,
    *,
    is_immediate_stream: bool = True,
    replays_per_recording: int = 16,
    enable_replay: bool = True,
    policy_module=None,
    use_embedded: bool = False,
) -> dict:
    """Return dispatch decision dict with mode in {'direct_l0', 'command_list_replay'}."""
    if type(num_nodes) is not int or num_nodes < 1:
        raise ValueError("num_nodes must be a positive int")
    if type(replays_per_recording) is not int or replays_per_recording < 1:
        raise ValueError("replays_per_recording must be a positive int")
    if type(is_immediate_stream) is not bool or type(enable_replay) is not bool or type(use_embedded) is not bool:
        raise ValueError("boolean flag arguments must be bool")

    pol = None if use_embedded else (policy_module if policy_module is not None else _load_l0_graph_policy())
    if pol is not None:
        cm = pol.measured_cost_model(is_immediate_stream=is_immediate_stream, api="ex2", rebind_mode="reset")
        w = pol.WorkloadSignature(
            num_nodes=num_nodes,
            replays_per_recording=replays_per_recording,
            is_immediate_stream=is_immediate_stream,
            is_xpu_device=True,
        )
        d = pol.choose_dispatch(w, model=cm, enable_replay=enable_replay, enable_graph=False, prefer_torch_when_faster=False)
        mode = d.mode if d.mode in ("direct_l0", "command_list_replay") else "direct_l0"
        return {
            "mode": mode,
            "est_host_us_per_call": float(d.est_host_us_per_call),
            "est_e2e_us_per_call": float(d.est_e2e_us_per_call),
            "via": "l0_graph_policy",
        }
    return _embedded_choose(num_nodes, is_immediate_stream, replays_per_recording, enable_replay)


def choose_decode_mode_cached(num_nodes: int, is_immediate_stream: bool, replays_per_recording: int = 16, enable_replay: bool = True) -> str:
    key = (int(num_nodes), bool(is_immediate_stream), int(replays_per_recording), bool(enable_replay))
    with _POLICY_LOCK:
        hit = _MODE_CACHE.get(key)
        if hit is not None:
            return hit
    detail = choose_decode_dispatch(
        num_nodes, is_immediate_stream=is_immediate_stream, replays_per_recording=replays_per_recording, enable_replay=enable_replay
    )
    mode = detail["mode"]
    with _POLICY_LOCK:
        if len(_MODE_CACHE) >= 128:
            _MODE_CACHE.clear()
        _MODE_CACHE[key] = mode
    return mode


def _load_sibling_module(alias: str, path: Path):
    hit = sys.modules.get(alias)
    if hit is not None:
        return hit
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


class DecodeChainExecutor:
    """Bounded graph cache + policy-driven replay/direct/legacy tiered execution."""

    def __init__(
        self,
        esimd_l0_module,
        *,
        max_graphs: int = 32,
        replays_per_recording: int = 16,
        l0_replay_module=None,
        fast_dispatch_module=None,
        torch_module=None,
        l0_session_factory=None,
        fast_dispatch_factory=None,
    ):
        if type(max_graphs) is not int or max_graphs < 1:
            raise ValueError("max_graphs must be >= 1")
        self._es = esimd_l0_module
        self._max_graphs = max_graphs
        self._r_est = int(replays_per_recording)
        self._lr_mod = l0_replay_module
        self._fd_mod = fast_dispatch_module
        self._torch_mod = torch_module
        self._sess_factory = l0_session_factory
        self._fd_factory = fast_dispatch_factory
        self._sess = None
        self._sess_init_done = False
        self._fd = None
        self._fd_init_done = False
        self._graphs: dict = {}  # gkey -> (graph, scratch_tuple, keepalive_extra)
        self._scratch: dict = {}  # (gkey, name) -> tensor
        self._lock = threading.RLock()
        self._closed = False
        self._stats = {
            "replay_runs": 0,
            "replay_failures": 0,
            "direct_runs": 0,
            "direct_failures": 0,
            "legacy_fallback_runs": 0,
            "graphs_created": 0,
            "graphs_evicted_closed": 0,
        }

    def _import_torch(self):
        if self._torch_mod is None:
            import torch
            self._torch_mod = torch
        return self._torch_mod

    def _load_fd_module(self):
        if self._fd_mod is None:
            self._fd_mod = _load_sibling_module("_decode_esimd_fastpath_lab", Path(__file__).resolve().parent / "esimd_fastpath_lab.py")
        return self._fd_mod

    def _load_lr_module(self):
        if self._lr_mod is None:
            self._lr_mod = _load_sibling_module("_decode_l0_replay", Path(__file__).resolve().parents[1] / "l0_replay.py")
        return self._lr_mod

    def _ensure_fd_locked(self):
        if self._fd_init_done:
            return self._fd
        self._fd_init_done = True
        try:
            if self._fd_factory is not None:
                self._fd = self._fd_factory(self._es)
            else:
                fd_mod = self._load_fd_module()
                self._fd = fd_mod.FastDispatch(self._es)
        except Exception:
            self._fd = None
        return self._fd

    def _ensure_sess_locked(self):
        if self._sess_init_done:
            return self._sess
        self._sess_init_done = True
        try:
            if self._sess_factory is not None:
                self._sess = self._sess_factory(self._es)
                return self._sess
            if hasattr(self._es, "_native_launch_allowed") and not self._es._native_launch_allowed():
                self._sess = None
                return None
            lib = self._es._native_lib() if hasattr(self._es, "_native_lib") else None
            if lib is None:
                self._sess = None
                return None
            lr_mod = self._load_lr_module()
            self._sess = lr_mod.L0ReplaySession.create(lib=lib, esimd_mod=self._es)
        except Exception:
            self._sess = None
        return self._sess

    def get_scratch(self, gkey, name: str, shape: tuple, dtype, device):
        """Return cached internal scratch tensor keyed by (gkey, name) (never user-returned)."""
        with self._lock:
            if self._closed:
                raise RuntimeError("DecodeChainExecutor closed")
            sk = (gkey, str(name))
            hit = self._scratch.get(sk)
            if hit is not None:
                return hit
            torch = self._import_torch()
            t = torch.empty(shape, dtype=dtype, device=device)
            if len(self._scratch) >= self._max_graphs * 2:
                # Never evict scratch referenced by a live graph entry; evict oldest unreferenced entries.
                referenced = set()
                for _g, srefs, _sig in self._graphs.values():
                    for ref in srefs:
                        referenced.add(id(ref))
                for old_k in list(self._scratch.keys()):
                    if id(self._scratch[old_k]) not in referenced:
                        self._scratch.pop(old_k, None)
                        break
            self._scratch[sk] = t
            return t

    def _evict_oldest_graph_locked(self) -> None:
        if not self._graphs:
            return
        oldest_key = next(iter(self._graphs))
        old_g, _srefs, _last_sig = self._graphs.pop(oldest_key)
        try:
            old_g.close()
            self._stats["graphs_evicted_closed"] += 1
        except Exception:
            pass
        for sk in [k for k in self._scratch if k[0] == oldest_key]:
            self._scratch.pop(sk, None)

    def execute(
        self,
        gkey,
        *,
        nodes: list,
        scratch_tensors: tuple,
        mode: str,
        is_immediate_stream: bool,
        device_index: int,
        fallback_fn,
    ) -> bool:
        """Run chain on caller-provided buffers; returns True iff a tier succeeded.

        `nodes` is a list of `(stem, gx, vals_ints)` triples with int USM addresses and
        scalars shared by replay recording/rebind and FastDispatch._submit packing.
        Unchanged `(stem, gx, vals)` signature replays via `g.run(nodes=None)` with zero
        re-record; changed signature rebinds once via `g.run(nodes=nodes)`. Internal
        `scratch_tensors` are pinned per graph entry and never returned to callers.
        `fallback_fn() -> bool` runs legacy launches.
        """
        if mode not in ("auto", "replay", "direct"):
            raise ValueError(f"invalid mode {mode!r} (expected auto/replay/direct)")
        if not nodes or not isinstance(nodes, (list, tuple)):
            raise ValueError("nodes must be a non-empty list/tuple of (stem, gx, vals) triples")
        for item in nodes:
            if not isinstance(item, (tuple, list)) or len(item) != 3 or int(item[1]) <= 0:
                raise ValueError("each node must be a (stem, gx>0, vals) triple")

        with self._lock:
            if self._closed:
                return bool(fallback_fn())

            chosen = "direct_l0"
            if mode == "replay":
                chosen = "command_list_replay" if self._ensure_sess_locked() is not None else "direct_l0"
            elif mode == "auto":
                full_key = ("exec", len(nodes), bool(is_immediate_stream), self._r_est)
                pol_mode = _MODE_CACHE.get(full_key)
                if pol_mode is None:
                    pol_mode = choose_decode_dispatch(
                        len(nodes), is_immediate_stream=bool(is_immediate_stream), replays_per_recording=self._r_est, enable_replay=True
                    )["mode"]
                    if len(_MODE_CACHE) >= 128:
                        _MODE_CACHE.clear()
                    _MODE_CACHE[full_key] = pol_mode
                chosen = pol_mode
                if chosen == "command_list_replay" and self._ensure_sess_locked() is None:
                    chosen = "direct_l0"

            if chosen == "command_list_replay":
                sess = self._ensure_sess_locked()
                if sess is not None:
                    sig_key = tuple((n[0], int(n[1]), tuple(n[2])) for n in nodes)
                    entry = self._graphs.get(gkey)
                    entry_closed = False
                    if entry is not None and entry[0] is not None:
                        try:
                            entry_closed = bool(entry[0].stats().get("closed", False))
                        except Exception:
                            entry_closed = True
                    if entry is None or entry[0] is None or entry_closed:
                        while len(self._graphs) >= self._max_graphs:
                            self._evict_oldest_graph_locked()
                        g = None
                        try:
                            g = sess.create_graph(nodes)
                        except Exception:
                            g = None
                        if g is not None:
                            srefs = tuple(scratch_tensors)
                            self._graphs[gkey] = (g, srefs, sig_key)
                            self._stats["graphs_created"] += 1
                            entry = (g, srefs, sig_key)
                    if entry is not None:
                        g = entry[0]
                        ok = False
                        try:
                            if entry[2] == sig_key:
                                ok = bool(g.run(nodes=None))
                            else:
                                ok = bool(g.run(nodes=nodes))
                        except Exception:
                            ok = False
                        if ok:
                            self._graphs[gkey] = (g, entry[1], sig_key)
                            self._stats["replay_runs"] += 1
                            return True
                        # Replay failed: drop broken graph and fall through to direct pre-packed submission
                        self._stats["replay_failures"] += 1
                        self._graphs.pop(gkey, None)
                        try:
                            g.close()
                        except Exception:
                            pass

            # Direct pre-packed _submit tier
            fd = self._ensure_fd_locked()
            if fd is not None:
                ok_d = True
                try:
                    for stem, gx, vals_i in nodes:
                        if not fd._submit(stem, gx, tuple(vals_i), int(device_index)):
                            ok_d = False
                            break
                except Exception:
                    ok_d = False
                if ok_d:
                    self._stats["direct_runs"] += 1
                    return True
                self._stats["direct_failures"] += 1

            # Legacy fallback_fn tier
            self._stats["legacy_fallback_runs"] += 1
            try:
                return bool(fallback_fn())
            except Exception:
                return False

    def stats(self) -> dict:
        with self._lock:
            out = dict(self._stats)
            rerecords = 0
            replay_runs_sum = 0
            for g, _s, _sig in self._graphs.values():
                try:
                    st = g.stats()
                    rerecords += int(st.get("rerecords", 0))
                    replay_runs_sum += int(st.get("runs", 0))
                except Exception:
                    pass
            out["live_graphs"] = len(self._graphs)
            out["scratch_tensors_cached"] = len(self._scratch)
            out["graph_rerecords_total_live"] = rerecords
            out["graph_runs_total_live"] = replay_runs_sum
            return out

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            graphs = list(self._graphs.values())
            self._graphs.clear()
            self._scratch.clear()
            for g, _s, _sig in graphs:
                try:
                    g.close()
                except Exception:
                    pass
            if self._sess is not None:
                try:
                    self._sess.close()
                except Exception:
                    pass
                self._sess = None


_SINGLETON_LOCK = threading.Lock()
_SINGLETON_EXEC = None


def get_executor(esimd_l0_module) -> DecodeChainExecutor:
    global _SINGLETON_EXEC
    with _SINGLETON_LOCK:
        if _SINGLETON_EXEC is None or _SINGLETON_EXEC._closed:
            _SINGLETON_EXEC = DecodeChainExecutor(esimd_l0_module, max_graphs=32, replays_per_recording=16)
        return _SINGLETON_EXEC


def get_executor_stats() -> dict:
    with _SINGLETON_LOCK:
        if _SINGLETON_EXEC is None:
            return {"initialized": False, "replay_runs": 0, "direct_runs": 0, "legacy_fallback_runs": 0, "replay_failures": 0}
        out = _SINGLETON_EXEC.stats()
        out["initialized"] = True
        return out
