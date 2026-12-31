"""Opt-in Level Zero command-list record & replay on torch's current XPU stream.

Wraps the pre-recorded regular command-list replay exports of
``cuda_a770_layerb_l0.dll`` (``a770_lb_replay_create/append/close/run/reset/
stats/destroy`` and ``a770_lb_launch_ex2``). A chain of ESIMD kernels is recorded
once into regular command lists and replayed with one L0 submission per call on an
immediate stream (after ``ext_oneapi_prod`` for SYCL/torch stream ordering).

Safety contract:
- Recorded command lists bake argument *values* (including pointers).
  ``RecordedL0Graph.run(nodes=...)`` automatically re-records when any argument
  value or the current stream queue handle differs from the last recording.
- Tensor arguments are converted to ``data_ptr()`` and held by strong reference
  (``_keepalive``) for as long as those pointers remain recorded. Old handles are
  drained and destroyed by C++ before old keepalive tensors are released.
- All operations run under one re-entrant lock; session ``close()`` closes replay
  handles before releasing owned native kernel handles.
- Anything unavailable or returning an L0 error returns ``None``/``False`` (or runs
  the supplied ``fallback_fn``) so callers never get silently wrong results.

Usage (with XPU torch on a stream)::

    from cuda_a770.l0_replay import L0ReplaySession
    with L0ReplaySession.create() as sess:
        if sess is not None:
            g = sess.create_graph([
                ("layernorm_f16_wb", rows, (x, w, b, out, cols, eps)),
            ])
            if g is None or not g.run():
                ...  # fall back to direct launch
"""
from __future__ import annotations

import ctypes as C
import threading
from typing import Iterable

_LOCK = threading.RLock()

_REPLAY_EXPORTS = (
    "a770_lb_replay_create",
    "a770_lb_replay_append",
    "a770_lb_replay_close",
    "a770_lb_replay_run",
    "a770_lb_replay_reset",
    "a770_lb_replay_stats",
    "a770_lb_replay_destroy",
)


def _import_torch():
    import torch
    return torch


def is_replay_supported(lib) -> bool:
    if lib is None:
        return False
    return all(hasattr(lib, name) for name in _REPLAY_EXPORTS)


def configure_replay_api(lib) -> bool:
    if not is_replay_supported(lib):
        return False
    P, U, Q, I = C.c_void_p, C.c_uint32, C.c_uint64, C.c_int32
    PP, PQ, PI = C.POINTER(P), C.POINTER(Q), C.POINTER(I)
    specs = [
        ("a770_lb_replay_create", I, [P, P, PP]),
        ("a770_lb_replay_append", I, [P, P, U]),
        ("a770_lb_replay_close", I, [P]),
        ("a770_lb_replay_run", I, [P, P]),
        ("a770_lb_replay_reset", I, [P]),
        ("a770_lb_replay_stats", I, [P, PQ, PQ, PI]),
        ("a770_lb_replay_destroy", I, [P]),
        ("a770_lb_launch_ex2", I, [P, P, U, U]),
    ]
    for name, rest, args in specs:
        if hasattr(lib, name):
            fn = getattr(lib, name)
            try:
                fn.restype = rest
                fn.argtypes = args
            except AttributeError:
                pass
    return True


def _default_error(lib, fallback: str) -> str:
    try:
        msg = lib.a770_lb_get_last_error()
        if msg:
            return msg.decode("utf-8", errors="replace") if isinstance(msg, (bytes, bytearray)) else str(msg)
    except Exception:
        pass
    return fallback


def _normalize_nodes(nodes: Iterable, specs: dict) -> tuple:
    """Return (norm_nodes, int_vals_per_node, keepalive_tensors).

    ``norm_nodes`` is tuple of (stem, gx, tuple_of_normalized_values) and is
    directly comparable for change detection. ``vals`` entries may be Python
    ints/floats or Tensor-like objects exposing ``data_ptr()`` (non-null).
    """
    norm = []
    keep = []
    int_vals_all = []
    count = 0
    for item in nodes:
        count += 1
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            raise ValueError("each node must be a (stem, gx, vals) triple")
        stem, gx, vals = item
        spec = specs.get(stem)
        if spec is None:
            raise ValueError(f"unknown kernel stem {stem!r}")
        if isinstance(gx, bool) or not isinstance(gx, int) or gx <= 0:
            raise ValueError(f"node gx must be a positive int, got {gx!r}")
        vals_t = tuple(vals)
        if len(vals_t) != len(spec.sig):
            raise ValueError(f"{stem}: expected {len(spec.sig)} args for sig {spec.sig!r}, got {len(vals_t)}")
        int_vals = []
        for ch, v in zip(spec.sig, vals_t):
            if hasattr(v, "data_ptr") and callable(v.data_ptr):
                if ch != "p":
                    raise ValueError(f"{stem}: tensor passed for non-pointer arg kind {ch!r}")
                dev = getattr(v, 'device', None)
                if dev is not None and getattr(dev, 'type', None) != 'xpu':
                    raise ValueError(f'{stem}: tensor kernel pointer must be on xpu device, got {dev}')
                keep.append(v)
                pv = int(v.data_ptr())
                if pv == 0:
                    raise ValueError(f"null data_ptr on tensor for stem {stem}")
                int_vals.append(pv)
            elif isinstance(v, bool):
                raise ValueError("bool is not a valid kernel argument")
            elif ch == "f":
                if not isinstance(v, (int, float)):
                    raise ValueError(f"{stem}: float arg expected int/float, got {type(v).__name__}")
                fv = float(v)
                if fv != fv or fv in (float("inf"), float("-inf")):
                    raise ValueError(f"{stem}: non-finite float kernel arg")
                int_vals.append(fv)
            elif isinstance(v, int):
                int_vals.append(int(v))
            else:
                raise ValueError(f"{stem}: pointer/int arg expected int, got {type(v).__name__}")
        norm.append((stem, int(gx), tuple(int_vals)))
        int_vals_all.append(tuple(int_vals))
    if count == 0 or not norm:
        raise ValueError("replay chain must contain at least one node")
    return tuple(norm), int_vals_all, keep


def _sample_ptr_for(stem_sig_norm) -> int:
    for stem, _gx, vals_i, sig in stem_sig_norm:
        for ch, v in zip(sig, vals_i):
            if ch == "p" and isinstance(v, int) and v > 0:
                return v
    raise ValueError("replay chain must contain at least one non-null pointer argument")


class _OwnedKernel:
    __slots__ = ("nk", "h", "refs")

    def __init__(self, nk):
        self.nk = nk
        self.h = int(nk.h)
        self.refs = nk.refs


class L0ReplaySession:
    """Owns native kernel handles shared by recorded graphs in one runtime."""

    def __init__(self, lib, esimd_mod):
        if not configure_replay_api(lib):
            raise RuntimeError("layerb_l0 replay exports unavailable")
        self._lib = lib
        self._es = esimd_mod
        self._kernels = {}
        self._graphs = set()
        self._closed = False

    @classmethod
    def create(cls, *, lib=None, esimd_mod=None):
        if esimd_mod is None:
            from .shims import esimd_l0 as esimd_mod
        if lib is None:
            lib = esimd_mod._native_lib()
        if not is_replay_supported(lib):
            return None
        try:
            return cls(lib, esimd_mod)
        except Exception:
            return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _current_stream_info(self):
        torch = _import_torch()
        rt = self._es._rt()
        if rt is None:
            raise RuntimeError("esimd_l0 Python runtime unavailable")
        qptr, ze_ctx, _nat, _is_imm = rt._stream_info(torch)
        return torch, int(qptr), int(ze_ctx)

    def _get_kernel_locked(self, stem: str, ze_ctx: int, sample_ptr: int) -> _OwnedKernel:
        spec = self._es._KERNEL_SPECS[stem]
        key = (stem, int(ze_ctx))
        ok = self._kernels.get(key)
        if ok is None:
            kdir = self._es._find_kernel_dir()
            if kdir is None:
                raise RuntimeError("ESIMD kernel directory not found")
            nk = self._es._create_native_kernel(self._lib, spec, kdir, int(sample_ptr), _import_torch())
            if nk is None:
                reasons = self._es.get_stats().get("fallback_reasons", {})
                raise RuntimeError(f"native kernel create failed for {stem}: {reasons}")
            ok = _OwnedKernel(nk)
            self._kernels[key] = ok
        return ok

    def create_graph(self, nodes: Iterable):
        with _LOCK:
            if self._closed:
                return None
            norm, int_vals_all, keep = _normalize_nodes(nodes, self._es._KERNEL_SPECS)
            g = RecordedL0Graph(self)
            try:
                if not g._rebind_locked(norm, int_vals_all, keep):
                    g.close()
                    return None
            except Exception:
                g.close()
                return None
            self._graphs.add(g)
            return g

    def stats(self) -> dict:
        with _LOCK:
            graphs = list(self._graphs) if not self._closed else []
            return {
                "closed": self._closed,
                "graph_count": len(graphs),
                "kernels_owned": len(self._kernels),
                "graphs": [g.stats() for g in graphs],
            }

    def close(self) -> None:
        with _LOCK:
            if self._closed:
                return
            for g in list(self._graphs):
                g.close()
            self._graphs.clear()
            for ok in list(self._kernels.values()):
                try:
                    if ok.h:
                        self._lib.a770_lb_destroy_kernel(C.c_void_p(int(ok.h)))
                except Exception:
                    pass
                ok.h = 0
            self._kernels.clear()
            self._closed = True


class RecordedL0Graph:
    """A closed command-list graph bound to one specific stream and ze_ctx."""

    def __init__(self, session: L0ReplaySession):
        self._sess = session
        self._lib = session._lib
        self._h = 0
        self._closed = False
        self._recorded = None
        self._qptr = None
        self._ze_ctx = None
        self._keepalive = []
        self.runs = 0
        self.rerecords = 0
        self.sync_fallback_runs = 0
        self.last_error = ""

    def _destroy_handle_locked(self, h: int) -> None:
        if h:
            try:
                self._lib.a770_lb_replay_destroy(C.c_void_p(int(h)))
            except Exception:
                pass

    def _resolve_handles_locked(self, norm, int_vals_all, ze_ctx: int):
        stem_sig = [
            (norm[i][0], norm[i][1], int_vals_all[i], self._sess._es._KERNEL_SPECS[norm[i][0]].sig)
            for i in range(len(norm))
        ]
        sample_ptr = _sample_ptr_for(stem_sig)
        handles = []
        for i in range(len(norm)):
            stem = norm[i][0]
            nk = self._sess._get_kernel_locked(stem, ze_ctx, sample_ptr)
            handles.append((nk, int(norm[i][1]), int_vals_all[i]))
        return handles

    def _append_and_close_into_locked(self, h: int, handles) -> None:
        for ok, gx, vals_i in handles:
            for r, v in zip(ok.refs, vals_i):
                r.value = v
            arc = self._lib.a770_lb_replay_append(C.c_void_p(int(h)), C.c_void_p(int(ok.h)), C.c_uint32(int(gx)))
            if arc != 0:
                raise RuntimeError(_default_error(self._lib, f"replay_append rc={arc}"))
        crc = self._lib.a770_lb_replay_close(C.c_void_p(int(h)))
        if crc != 0:
            raise RuntimeError(_default_error(self._lib, f"replay_close rc={crc}"))

    def _create_closed_handle_locked(self, handles, qptr: int) -> int:
        anchor_h = int(handles[0][0].h)
        out_id = C.c_void_p(0)
        rc = self._lib.a770_lb_replay_create(C.c_void_p(int(qptr)), C.c_void_p(anchor_h), C.byref(out_id))
        if rc != 0 or not out_id.value:
            raise RuntimeError(_default_error(self._lib, f"replay_create rc={rc}"))
        new_h = int(out_id.value)
        try:
            self._append_and_close_into_locked(new_h, handles)
        except Exception:
            self._destroy_handle_locked(new_h)
            raise
        return new_h

    def record(self, nodes: Iterable) -> bool:
        norm, int_vals_all, keep = _normalize_nodes(nodes, self._es_specs())
        with _LOCK:
            if self._closed or self._sess._closed:
                return False
            return self._rebind_locked(norm, int_vals_all, keep)

    def _rebind_locked(self, norm, int_vals_all, keep) -> bool:
        with _LOCK:
            if self._closed or self._sess._closed:
                return False
            _torch, cur_qptr, ze_ctx = self._sess._current_stream_info()
            had_recording = self._recorded is not None
            handles = self._resolve_handles_locked(norm, int_vals_all, ze_ctx)

            same_stream = (
                self._h != 0
                and self._qptr == int(cur_qptr)
                and self._ze_ctx == int(ze_ctx)
            )
            if same_stream:
                # In-place warm reset reuses command lists and drains prior GPU work first.
                rrc = self._lib.a770_lb_replay_reset(C.c_void_p(int(self._h)))
                if rrc != 0:
                    self.last_error = _default_error(self._lib, f"replay_reset rc={rrc}")
                    return False
                try:
                    self._append_and_close_into_locked(int(self._h), handles)
                except Exception as e:
                    # C++ leaves state in NeedsReset (run is rejected until next reset).
                    self._recorded = None
                    self.last_error = f"{type(e).__name__}: {e}"
                    return False
            else:
                # Stream/queue changed: Replay object is bound to its creation stream.
                # Build a new handle for the new stream first, then swap & drain old handle.
                try:
                    new_h = self._create_closed_handle_locked(handles, int(cur_qptr))
                except Exception as e:
                    self.last_error = f"{type(e).__name__}: {e}"
                    return False
                old_h = self._h
                self._h = new_h
                self._destroy_handle_locked(old_h)

            self._recorded = norm
            self._qptr = int(cur_qptr)
            self._ze_ctx = int(ze_ctx)
            self._keepalive = list(keep)
            self.last_error = ""
            if had_recording:
                self.rerecords += 1
            return True

    def _es_specs(self):
        return self._sess._es._KERNEL_SPECS

    def run(self, nodes: Iterable | None = None, *, fallback_fn=None) -> bool:
        """Run graph on its recorded stream; auto re-record when args/queue change.

        ``nodes=None`` replays the previously recorded node values verbatim (for
        callers who mutate tensor contents in place at fixed pointers). If the
        graph is closed/broken or replay fails, invokes ``fallback_fn()`` when
        supplied and returns its boolean result, else returns ``False``.
        """
        with _LOCK:
            if self._closed or self._sess._closed:
                return bool(fallback_fn()) if fallback_fn is not None else False

            torch = _import_torch()
            rt = self._sess._es._rt()
            if rt is None:
                return bool(fallback_fn()) if fallback_fn is not None else False
            cur_qptr = None
            xpu_mod = getattr(torch, 'xpu', None)
            if xpu_mod is not None and self._qptr is not None and self._ze_ctx is not None:
                try:
                    q_now = int(xpu_mod.current_stream().sycl_queue)
                    if q_now == self._qptr:
                        cur_qptr, cur_ctx = q_now, int(self._ze_ctx)
                except Exception:
                    cur_qptr = None
            if cur_qptr is None:
                qptr, ze_ctx, _nat, _is_imm = rt._stream_info(torch)
                cur_qptr, cur_ctx = int(qptr), int(ze_ctx)

            if nodes is not None:
                norm, int_vals_all, keep = _normalize_nodes(nodes, self._es_specs())
                args_changed = norm != self._recorded
            elif self._recorded is not None:
                norm, int_vals_all, keep = self._recorded, None, self._keepalive
                args_changed = False
            else:
                return bool(fallback_fn()) if fallback_fn is not None else False

            need_record = (
                (self._h == 0)
                or (self._recorded is None)
                or args_changed
                or (cur_qptr != self._qptr)
            )
            if need_record:
                if not self._rebind_locked(norm, int_vals_all, keep):
                    return bool(fallback_fn()) if fallback_fn is not None else False

            if cur_ctx != int(self._ze_ctx):
                self.last_error = "context changed unexpectedly after record"
                return bool(fallback_fn()) if fallback_fn is not None else False

            rc = self._lib.a770_lb_replay_run(C.c_void_p(int(self._h)), C.c_void_p(cur_qptr))
            if rc < 0:
                self.last_error = _default_error(self._lib, f"replay_run rc={rc}")
                return bool(fallback_fn()) if fallback_fn is not None else False
            if int(rc) == 1:
                self.sync_fallback_runs += 1
            self.runs += 1
            self.last_error = ""
            return True

    def stats(self) -> dict:
        with _LOCK:
            nodes = 0
            c_runs = 0
            last = 0
            if self._h and not self._closed:
                n_c, r_c, l_c = C.c_uint64(0), C.c_uint64(0), C.c_int32(0)
                if self._lib.a770_lb_replay_stats(
                    C.c_void_p(int(self._h)), C.byref(n_c), C.byref(r_c), C.byref(l_c)
                ) == 0:
                    nodes, c_runs, last = int(n_c.value), int(r_c.value), int(l_c.value)
            return {
                "closed": self._closed,
                "nodes": nodes,
                "runs": self.runs,
                "rerecords": self.rerecords,
                "sync_fallback_runs": self.sync_fallback_runs,
                "c_runs": c_runs,
                "last_status": last,
                "last_error": self.last_error,
            }

    def close(self) -> None:
        with _LOCK:
            if self._closed:
                return
            self._destroy_handle_locked(self._h)
            self._h = 0
            self._keepalive = []
            self._recorded = None
            self._closed = True
            self._sess._graphs.discard(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
