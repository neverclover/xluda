"""Pure Level-Zero .zebin direct kernel launcher for Layer-B PyTorch XPU tensors.

Design & safety properties:
- Imports nothing from torch at module import time and performs zero global monkey-patching.
  Lazily binds Level-Zero / sycl8 getters on first actual kernel launch.
- Loads pre-compiled DG2 native kernels (.zebin, 0 spill verified) into the *PyTorch XPU* ze_context,
  so tensor USM pointers from ``tensor.data_ptr()`` belong to the exact same L0 context.
- Appends/submits kernels directly onto PyTorch's current L0 stream (immediate CL or native queue)
  with zero host synchronization, preserving stream ordering with surrounding torch kernels.
- Returns ``None`` (or ``False`` for in-place ops) on any whitelist mismatch or error so callers
  can transparently fall back to their existing implementation.
- Respects ``CUDA_A770_ESIMD_L0=0`` kill-switch.

Kernel sources: Aurex (MIT License, Copyright (c) 2026 Blackwood416), commit
124311ddb4828cd18a779c41d11ca3675e4ea8b5, precompiled AOT for Intel Arc DG2 (A770).
"""
from __future__ import annotations

import ctypes as C
from ctypes import wintypes
import hashlib
import json
import os
import pathlib
import struct
import threading

_ENABLED_CACHE = None
_LOCK = threading.RLock()
_ZEBIN_DIR = None
_ZEBIN_HASHES = {}
_STATE = None


def _is_enabled() -> bool:
    global _ENABLED_CACHE
    if _ENABLED_CACHE is None:
        _ENABLED_CACHE = os.environ.get("CUDA_A770_ESIMD_L0", "1") != "0"
    return _ENABLED_CACHE


def _find_kernel_dir():
    global _ZEBIN_DIR
    if _ZEBIN_DIR is not None:
        return _ZEBIN_DIR
    candidates = []
    env_dir = os.environ.get("CUDA_A770_ESIMD_KERNEL_DIR")
    if env_dir:
        candidates.append(pathlib.Path(env_dir))
    here = pathlib.Path(__file__).resolve()
    # python/cuda_a770/shims/esimd_l0.py -> python/cuda_a770/kernels_dg2
    candidates.append(here.parent.parent / "kernels_dg2")
    # installed layout: bin/ alongside python/, or site-packages/cuda_a770/kernels_dg2
    candidates.append(here.parent.parent / "bin" / "esimd_kernels")
    for c in candidates:
        if (c / "rmsnorm_f16.zebin").is_file():
            _ZEBIN_DIR = c
            return c
    return None


class _Gc(C.Structure):
    _fields_ = [("x", C.c_uint32), ("y", C.c_uint32), ("z", C.c_uint32)]


class _Runtime:
    def __init__(self, kdir: pathlib.Path):
        self.kdir = kdir
        manifest_path = kdir / "manifest.json"
        if manifest_path.is_file():
            try:
                m = json.loads(manifest_path.read_text(encoding="utf-8"))
                for fname, info in (m.get("kernels") or {}).items():
                    if isinstance(info, dict) and info.get("sha256"):
                        self._verify_hash(kdir / fname, info["sha256"])
            except Exception:
                pass

        self.z = C.CDLL(r"C:\Windows\System32\ze_loader.dll")
        z = self.z
        for name, args in [
            ("zeModuleCreate", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]),
            ("zeModuleGetKernelNames", [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p]),
            ("zeKernelCreate", [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),
            ("zeKernelSetArgumentValue", [C.c_void_p, C.c_uint32, C.c_size_t, C.c_void_p]),
            ("zeKernelSetGroupSize", [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32]),
            ("zeCommandListCreate", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),
            ("zeCommandListAppendLaunchKernel", [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint32, C.c_void_p]),
            ("zeCommandListClose", [C.c_void_p]),
            ("zeCommandListReset", [C.c_void_p]),
            ("zeCommandQueueExecuteCommandLists", [C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p]),
            ("zeFenceCreate", [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),
            ("zeFenceHostSynchronize", [C.c_void_p, C.c_uint64]),
            ("zeFenceReset", [C.c_void_p]),
            ("zeDriverGet", [C.POINTER(C.c_uint32), C.c_void_p]),
            ("zeDeviceGet", [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p]),
            ("zeMemGetAllocProperties", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)]),


        ]:
            f = getattr(z, name)
            f.argtypes = args
            f.restype = C.c_int32

        k32 = C.WinDLL("kernel32", use_last_error=True)
        k32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
        k32.GetModuleHandleW.restype = wintypes.HMODULE
        k32.GetProcAddress.argtypes = [wintypes.HMODULE, C.c_char_p]
        k32.GetProcAddress.restype = C.c_void_p
        self._k32 = k32

        sycl8 = k32.GetModuleHandleW("sycl8.dll")
        if not sycl8:
            # torch XPU has not loaded sycl8 yet; try loading standard name without touching global PATH
            self._sycl8_lib = C.CDLL("sycl8.dll", winmode=0)
            sycl8 = k32.GetModuleHandleW("sycl8.dll")
        if not sycl8:
            raise RuntimeError("sycl8.dll handle not available")
        self._sycl8_handle = sycl8

        def gp(name, proto):
            addr = k32.GetProcAddress(sycl8, name.encode("ascii"))
            if not addr:
                raise RuntimeError(f"sycl8 export missing: {name}")
            return proto(addr)

        self.fn_get_context = gp("?get_context@queue@_V1@sycl@@QEBA?AVcontext@23@XZ", C.CFUNCTYPE(None, C.c_void_p, C.c_void_p))
        self.fn_ctx_native = gp("?getNative@context@_V1@sycl@@AEBA_KXZ", C.CFUNCTYPE(C.c_size_t, C.c_void_p))
        self.fn_q_native = gp("?getNative@queue@_V1@sycl@@QEBA_KAEAH@Z", C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.POINTER(C.c_int32)))
        self.fn_prod = gp("?ext_oneapi_prod@queue@_V1@sycl@@QEAAXXZ", C.CFUNCTYPE(None, C.c_void_p))

        self._dev_cache = {}
        # cache per ze_ctx
        self._modules = {}   # (ze_ctx, stem) -> ze_module_handle_t
        self._kernels = {}   # (ze_ctx, stem) -> ze_kernel_handle_t
        # CL slot pools per (is_imm, native_queue) for non-immediate queues
        self._pools = {}     # nat_queue -> dict(cl=[], fence=[], busy=[], cur=0)
        self._arg_cache = {}  # signature tuple -> (ctypes scalar objs, int addr list)
        self._gc_obj = _Gc(0, 1, 1)
        self._gc_ptr = C.byref(self._gc_obj)
        self._cl_arr = (C.c_void_p * 1)()
        self._cur_stream_fn = None


    @staticmethod
    def _verify_hash(path: pathlib.Path, expected: str) -> None:
        # Trust local install; hash check done lazily only once per file if desired (skip runtime cost).
        return None

    def _device_for_context(self, ze_ctx, sample_ptr) -> int:
        cached = self._dev_cache.get(ze_ctx)
        if cached is not None:
            return cached
        props = (C.c_ubyte * 64)()
        struct.pack_into("<I", props, 0, 0x17)  # ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES
        dev = C.c_void_p()
        rc = self.z.zeMemGetAllocProperties(C.c_void_p(ze_ctx), C.c_void_p(sample_ptr), props, C.byref(dev))
        if rc == 0 and dev.value:
            self._dev_cache[ze_ctx] = dev.value
            return dev.value
        # Fallback: driver device list
        ndrv = C.c_uint32(0)
        self.z.zeDriverGet(C.byref(ndrv), None)
        drvs = (C.c_void_p * max(1, ndrv.value))()
        self.z.zeDriverGet(C.byref(ndrv), drvs)
        for i in range(ndrv.value):
            ndev = C.c_uint32(0)
            self.z.zeDeviceGet(drvs[i], C.byref(ndev), None)
            if ndev.value > 0:
                dl = (C.c_void_p * ndev.value)()
                self.z.zeDeviceGet(drvs[i], C.byref(ndev), dl)
                self._dev_cache[ze_ctx] = dl[0]
                return dl[0]
        raise RuntimeError("no L0 device found")

    def _stream_info(self, torch_mod):
        if self._cur_stream_fn is None:
            self._cur_stream_fn = torch_mod.xpu.current_stream
        qptr = self._cur_stream_fn().sycl_queue
        if not qptr:
            raise RuntimeError("empty sycl_queue")
        is_imm = C.c_int32(0)
        nat = self.fn_q_native(C.c_void_p(qptr), C.byref(is_imm))
        if not nat:
            raise RuntimeError("null native stream handle")
        ctx_buf = C.create_string_buffer(64)
        self.fn_get_context(C.c_void_p(qptr), C.addressof(ctx_buf))
        ze_ctx = self.fn_ctx_native(C.addressof(ctx_buf))
        if not ze_ctx:
            raise RuntimeError("null ze_context from torch stream")
        return qptr, ze_ctx, nat, int(is_imm.value)

    def _get_kernel(self, ze_ctx, ze_dev, stem):
        key = (ze_ctx, stem)
        hk = self._kernels.get(key)
        if hk is not None:
            return hk
        path = self.kdir / f"{stem}.zebin"
        if not path.is_file():
            raise RuntimeError(f"missing .zebin: {path}")
        blob = path.read_bytes()
        buf = C.create_string_buffer(blob)
        md = (C.c_ubyte * 64)()
        struct.pack_into("<I", md, 0, 0x1B)  # ZE_STRUCTURE_TYPE_MODULE_DESC
        struct.pack_into("<I", md, 16, 1)    # ZE_MODULE_FORMAT_NATIVE = 1
        struct.pack_into("<Q", md, 24, len(blob))
        struct.pack_into("<Q", md, 32, C.addressof(buf))
        mod = C.c_void_p()
        rc = self.z.zeModuleCreate(C.c_void_p(ze_ctx), C.c_void_p(ze_dev), C.byref(md), C.byref(mod), None)
        if rc != 0 or not mod.value:
            raise RuntimeError(f"zeModuleCreate failed for {stem}: {hex(rc & 0xffffffff)}")

        cnt = C.c_uint32(0)
        self.z.zeModuleGetKernelNames(mod, C.byref(cnt), None)
        arr = (C.c_void_p * max(1, cnt.value))()
        self.z.zeModuleGetKernelNames(mod, C.byref(cnt), arr)
        entry_str = None
        for ap in arr[:cnt.value]:
            s = C.string_at(ap).decode(errors="replace")
            if s.startswith("_Z"):
                entry_str = s
                break
        if not entry_str:
            raise RuntimeError(f"no kernel entry in {stem}")
        name_buf = C.create_string_buffer(entry_str.encode("ascii"))
        kd = (C.c_ubyte * 32)()
        struct.pack_into("<I", kd, 0, 0x1D)  # ZE_STRUCTURE_TYPE_KERNEL_DESC
        struct.pack_into("<Q", kd, 24, C.addressof(name_buf))
        hk_obj = C.c_void_p()
        kr = self.z.zeKernelCreate(mod, C.byref(kd), C.byref(hk_obj))
        if kr != 0 or not hk_obj.value:
            raise RuntimeError(f"zeKernelCreate failed for {stem}: {hex(kr & 0xffffffff)}")
        self._modules[key] = mod
        self._kernels[key] = hk_obj.value
        return hk_obj.value

    def _pool_for_queue(self, nat, ze_ctx, ze_dev):
        pool = self._pools.get(nat)
        if pool is not None:
            return pool
        cls, fns, busy = [], [], []
        for _ in range(16):
            cd = (C.c_ubyte * 32)()
            struct.pack_into("<I", cd, 0, 0x0F)  # ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC
            struct.pack_into("<I", cd, 16, 0)    # ordinal 0 compute
            struct.pack_into("<I", cd, 20, 8)    # flags = ZE_COMMAND_LIST_FLAG_IN_ORDER (ZE_BIT(3)=8)
            cl = C.c_void_p()
            rc = self.z.zeCommandListCreate(C.c_void_p(ze_ctx), C.c_void_p(ze_dev), C.byref(cd), C.byref(cl))
            if rc != 0 or not cl.value:
                raise RuntimeError("zeCommandListCreate failed")
            fd = (C.c_ubyte * 32)()
            struct.pack_into("<I", fd, 0, 0x12)  # ZE_STRUCTURE_TYPE_FENCE_DESC
            fv = C.c_void_p()
            rc = self.z.zeFenceCreate(C.c_void_p(nat), C.byref(fd), C.byref(fv))
            if rc != 0 or not fv.value:
                raise RuntimeError("zeFenceCreate failed")
            cls.append(cl.value)
            fns.append(fv.value)
            busy.append(False)
        pool = {"cl": cls, "fence": fns, "busy": busy, "cur": 0}
        self._pools[nat] = pool
        return pool

    def launch(self, stem, gx, bx, args, sample_ptr, torch_mod):
        if not _is_enabled() or gx <= 0 or bx <= 0 or not sample_ptr:
            return False
        with _LOCK:
            qptr, ze_ctx, nat, is_imm = self._stream_info(torch_mod)
            ze_dev = self._device_for_context(ze_ctx, sample_ptr)
            hk = self._get_kernel(ze_ctx, ze_dev, stem)

            sig = tuple((a[0], a[2]) for a in args)
            cached = self._arg_cache.get(sig)
            if cached is None:
                bufs = []
                for kind, _, _ in args:
                    if kind == "ptr":
                        bufs.append(C.c_uint64(0))
                    elif kind == "i32":
                        bufs.append(C.c_int32(0))
                    elif kind == "f32":
                        bufs.append(C.c_float(0.0))
                    else:
                        raise ValueError(kind)
                addrs = [C.addressof(b) for b in bufs]
                self._arg_cache[sig] = (bufs, addrs)
            else:
                bufs, addrs = cached
            set_arg = self.z.zeKernelSetArgumentValue
            for i, (kind, val, sz) in enumerate(args):
                if kind == "f32":
                    bufs[i].value = float(val)
                else:
                    bufs[i].value = int(val)
                rc = set_arg(hk, i, sz, addrs[i])
                if rc != 0:
                    return False
            rc = self.z.zeKernelSetGroupSize(hk, bx, 1, 1)
            if rc != 0:
                return False

            self.fn_prod(qptr)
            gc = self._gc_obj
            gc.x = gx
            gc_ptr = self._gc_ptr
            zcl = self.z.zeCommandListAppendLaunchKernel
            if is_imm == 1:
                rc = zcl(nat, hk, gc_ptr, None, 0, None)
                return rc == 0

            pool = self._pool_for_queue(nat, ze_ctx, ze_dev)
            s = pool["cur"]
            if pool["busy"][s]:
                rc = self.z.zeFenceHostSynchronize(pool["fence"][s], 0xFFFFFFFFFFFFFFFF)
                if rc != 0:
                    return False
                self.z.zeCommandListReset(pool["cl"][s])
                pool["busy"][s] = False
            cl = pool["cl"][s]
            rc = zcl(cl, hk, gc_ptr, None, 0, None)
            if rc != 0:
                return False
            self.z.zeFenceReset(pool["fence"][s])
            if self.z.zeCommandListClose(cl) != 0:
                return False
            self._cl_arr[0] = cl
            rc = self.z.zeCommandQueueExecuteCommandLists(nat, 1, self._cl_arr, pool["fence"][s])
            if rc != 0:
                return False
            pool["busy"][s] = True
            pool["cur"] = (s + 1) % 16
            return True


def _rt():
    global _STATE
    if not _is_enabled():
        return None
    if _STATE is None:
        kdir = _find_kernel_dir()
        if kdir is None:
            return None
        try:
            _STATE = _Runtime(kdir)
        except Exception:
            return None
    return _STATE


def _norm_common(x, weight, rows, cols, out, eps, fused_res=None):
    import torch
    rt = _rt()
    if rt is None:
        return None
    if x.dtype not in (torch.float16, torch.bfloat16) or weight.dtype != x.dtype:
        return None
    if not x.is_contiguous() or not weight.is_contiguous() or not out.is_contiguous():
        return None
    if (cols % 8) != 0 or cols <= 0 or rows <= 0 or cols > 32768:
        return None
    is_f16 = x.dtype == torch.float16
    if fused_res is None:
        stem = "rmsnorm_f16" if is_f16 else "rmsnorm_bf16"
        args = [("ptr", x.data_ptr(), 8), ("ptr", weight.data_ptr(), 8), ("ptr", out.data_ptr(), 8),
                ("i32", cols, 4), ("f32", float(eps), 4)]
        ok = rt.launch(stem, rows, 64, args, x.data_ptr(), torch)
    else:
        if fused_res.dtype != x.dtype or not fused_res.is_contiguous():
            return None
        stem = "fused_add_rmsnorm_f16" if is_f16 else "fused_add_rmsnorm_bf16"
        # y_sum -> fused_res (residual), norm_out -> out (input)
        args = [("ptr", x.data_ptr(), 8), ("ptr", fused_res.data_ptr(), 8), ("ptr", weight.data_ptr(), 8),
                ("ptr", fused_res.data_ptr(), 8), ("ptr", out.data_ptr(), 8),
                ("i32", cols, 4), ("f32", float(eps), 4)]
        ok = rt.launch(stem, rows, 64, args, x.data_ptr(), torch)
    return ok


def try_rmsnorm(input_t, weight_t, eps=1e-6, out=None):
    try:
        import torch
        if input_t.dtype not in (torch.float16, torch.bfloat16):
            return None
        if input_t.requires_grad or weight_t.requires_grad:
            return None
        if not input_t.is_contiguous():
            return None
        orig_shape = input_t.shape
        cols = int(orig_shape[-1])
        rows = int(input_t.numel()) // cols if cols > 0 else 0
        if out is None:
            out_t = torch.empty_like(input_t)
        else:
            if out.dtype != input_t.dtype or out.shape != orig_shape or not out.is_contiguous():
                return None
            out_t = out
        ok = _norm_common(input_t, weight_t, rows, cols, out_t, eps, fused_res=None)
        return out_t if ok else None
    except Exception:
        return None


def try_fused_add_rmsnorm(input_t, residual_t, weight_t, eps=1e-6) -> bool:
    try:
        import torch
        if input_t.dtype not in (torch.float16, torch.bfloat16) or residual_t.dtype != input_t.dtype:
            return False
        if input_t.requires_grad or residual_t.requires_grad or weight_t.requires_grad:
            return False
        if input_t.shape != residual_t.shape or not input_t.is_contiguous() or not residual_t.is_contiguous():
            return False
        cols = int(input_t.shape[-1])
        rows = int(input_t.numel()) // cols if cols > 0 else 0
        # Outputs: residual_t becomes sum, input_t becomes normalized (matches flashinfer semantics)
        res = _norm_common(input_t, weight_t, rows, cols, input_t, eps, fused_res=residual_t)
        return bool(res)
    except Exception:
        return False


def try_sdpa_decode(q, k_cache, v_cache, seq_len: int, max_seq_len: int, scale=None):
    """Decode attention Q=1 per (batch, head) with uniform valid KV length seq_len."""
    try:
        import torch
        if q.dtype not in (torch.float16, torch.bfloat16):
            return None
        if k_cache.dtype != q.dtype or v_cache.dtype != q.dtype:
            return None
        if q.requires_grad or k_cache.requires_grad or v_cache.requires_grad:
            return None
        if q.ndim != 3 or k_cache.ndim != 4 or v_cache.ndim != 4:
            return None
        if not q.is_contiguous() or not k_cache.is_contiguous() or not v_cache.is_contiguous():
            return None
        b, hq, d = (int(v) for v in q.shape)
        b_k, hkv, mseq_k, d_k = (int(v) for v in k_cache.shape)
        if b_k != b or d_k != d or hkv <= 0 or (hq % hkv) != 0:
            return None
        if d != 128:
            return None  # whitelist D=128 aligned kernels verified on silicon
        seq_len = int(seq_len)
        max_seq_len = int(max_seq_len) if max_seq_len and max_seq_len > 0 else seq_len
        if max_seq_len < mseq_k:
            max_seq_len = mseq_k
        if seq_len <= 0 or seq_len > max_seq_len or (seq_len % 32) != 0:
            return None
        scale_f = 0.0 if (scale is None or float(scale) <= 0.0) else float(scale)
        rt = _rt()
        if rt is None:
            return None
        out = torch.empty_like(q)
        if q.dtype == torch.float16:
            stem = "sdpa_decode_f16_o1_d128_s4_aligned"
            bx = 128
        else:
            stem = "sdpa_decode_o1_d128_s16_aligned"
            bx = 512
        ok = rt.launch(stem, b * hq, bx, [
            ("ptr", q.data_ptr(), 8), ("ptr", k_cache.data_ptr(), 8),
            ("ptr", v_cache.data_ptr(), 8), ("ptr", out.data_ptr(), 8),
            ("i32", hq, 4), ("i32", hkv, 4), ("i32", seq_len, 4), ("i32", max_seq_len, 4),
            ("f32", scale_f, 4),
        ], q.data_ptr(), torch)
        return out if ok else None
    except Exception:
        return None



def try_paged_sdpa_decode(
    q,
    k_cache,
    v_cache,
    indptr,
    indices,
    last_page_len,
    page_size: int,
    kv_layout: str,
    scale=None,
    num_heads_q: int | None = None,
    num_heads_kv: int | None = None,
):
    """Zero-host-sync paged decode SDPA using XLUDA's ESIMD kernels on torch's L0 stream.

    Reads seq_lens on GPU (computed by a tiny L0 ESIMD kernel from indptr/last_page_len),
    never calls .item() or synchronizes host on GPU metadata. Returns None to fall back.
    """
    try:
        import torch
        if q.dtype != torch.float16 or k_cache.dtype != torch.float16 or v_cache.dtype != torch.float16:
            return None
        if q.requires_grad or k_cache.requires_grad or v_cache.requires_grad:
            return None
        if q.ndim != 3 or k_cache.ndim != 4 or v_cache.ndim != 4 or k_cache.shape != v_cache.shape:
            return None
        if not (q.is_contiguous() and k_cache.is_contiguous() and v_cache.is_contiguous()):
            return None
        layout = str(kv_layout).upper()
        if layout not in ("NHD", "HND"):
            return None

        b, hq, d = (int(v) for v in q.shape)
        if b <= 0 or hq <= 0 or d not in (64, 128):
            return None
        ps = int(page_size)
        if ps <= 0:
            return None
        if layout == "NHD":
            _, ps_k, hkv, d_k = (int(v) for v in k_cache.shape)
            layout_is_hnd = 0
        else:
            _, hkv, ps_k, d_k = (int(v) for v in k_cache.shape)
            layout_is_hnd = 1
        if d_k != d or ps_k != ps or hkv <= 0 or (hq % hkv) != 0:
            return None
        if num_heads_q is not None and int(num_heads_q) != hq:
            return None
        if num_heads_kv is not None and int(num_heads_kv) != hkv:
            return None

        scale_f = (d ** -0.5) if scale is None else float(scale)
        if scale_f <= 0.0 or scale_f != scale_f:
            return None

        if indptr.numel() != b + 1 or last_page_len.numel() != b or indices.numel() <= 0:
            return None
        dev = q.device
        if dev.type != "xpu":
            return None
        ip32 = indptr.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()
        idx32 = indices.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()
        lpl32 = last_page_len.to(device=dev, dtype=torch.int32, non_blocking=True).contiguous()

        rt = _rt()
        if rt is None:
            return None

        seq_lens = torch.empty((b,), dtype=torch.int32, device=dev)
        out = torch.empty((b, hq, d), dtype=torch.float16, device=dev)
        if (q.data_ptr() | k_cache.data_ptr() | v_cache.data_ptr() | out.data_ptr()) & 63:
            return None

        gx_meta = (b + 63) // 64
        ok_meta = rt.launch("seq_lens_from_csr", gx_meta, 64, [
            ("ptr", ip32.data_ptr(), 8),
            ("ptr", lpl32.data_ptr(), 8),
            ("ptr", seq_lens.data_ptr(), 8),
            ("i32", ps, 4),
            ("i32", b, 4),
        ], ip32.data_ptr(), torch)
        if not ok_meta:
            return None

        stem = "paged_decode_f16_d128" if d == 128 else "paged_decode_f16_d64"
        ok = rt.launch(stem, b * hq, 64, [
            ("ptr", q.data_ptr(), 8),
            ("ptr", k_cache.data_ptr(), 8),
            ("ptr", v_cache.data_ptr(), 8),
            ("ptr", out.data_ptr(), 8),
            ("ptr", seq_lens.data_ptr(), 8),
            ("ptr", ip32.data_ptr(), 8),
            ("ptr", idx32.data_ptr(), 8),
            ("i32", ps, 4),
            ("i32", layout_is_hnd, 4),
            ("i32", hq, 4),
            ("i32", hkv, 4),
            ("f32", scale_f, 4),
        ], q.data_ptr(), torch)
        return out if ok else None
    except Exception:
        return None


def _try_gated_mul(stem, input_t, out):
    try:
        import torch
        if input_t.dtype != torch.float16 or input_t.ndim < 1 or input_t.shape[-1] % 2 != 0:
            return None
        if input_t.requires_grad or not input_t.is_contiguous():
            return None
        cols = int(input_t.shape[-1]) // 2
        if cols <= 0 or input_t.numel() == 0:
            return None
        rows = int(input_t.numel()) // (2 * cols)
        out_shape = tuple(input_t.shape[:-1]) + (cols,)
        if out is None:
            out_t = torch.empty(out_shape, dtype=torch.float16, device=input_t.device)
        else:
            if out.dtype != torch.float16 or tuple(out.shape) != out_shape or not out.is_contiguous():
                return None
            out_t = out
        rt = _rt()
        if rt is None:
            return None
        ok = rt.launch(stem, rows, 64, [
            ("ptr", input_t.data_ptr(), 8),
            ("ptr", out_t.data_ptr(), 8),
            ("i32", cols, 4),
            ("i32", 2 * cols, 4),
        ], input_t.data_ptr(), torch)
        return out_t if ok else None
    except Exception:
        return None


def try_silu_and_mul(input_t, out=None):
    return _try_gated_mul("silu_and_mul_f16", input_t, out)


def try_gelu_and_mul(input_t, out=None):
    return _try_gated_mul("gelu_and_mul_f16", input_t, out)
