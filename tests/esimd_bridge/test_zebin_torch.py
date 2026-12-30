"""Pure-L0 .zebin direct dispatch onto PyTorch XPU streams (zero C++ bridge DLL, zero sycl9 calls).

Run with xpu-daily python and CUDA_A770_DISABLE=1 (so torch is pristine).
"""
import ctypes as C
from ctypes import wintypes
import math
import os
import pathlib
import struct
import sys
import time

import torch

assert torch.xpu.is_available()
ZEBIN_DIR = pathlib.Path(os.environ.get("ZEBIN_DIR", r"G:\xluda-esimd\zeebin_dump"))

# ---------------- Level Zero C API bindings ----------------
z = C.CDLL(r"C:\Windows\System32\ze_loader.dll")


def _sig(name, args):
    f = getattr(z, name)
    f.argtypes = args
    f.restype = C.c_int32
    return f


zeInit = _sig("zeInit", [C.c_uint32])
zeModuleCreate = _sig("zeModuleCreate", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p])
zeModuleGetKernelNames = _sig("zeModuleGetKernelNames", [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p])
zeKernelCreate = _sig("zeKernelCreate", [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)])
zeKernelSetArgumentValue = _sig("zeKernelSetArgumentValue", [C.c_void_p, C.c_uint32, C.c_size_t, C.c_void_p])
zeKernelSetGroupSize = _sig("zeKernelSetGroupSize", [C.c_void_p, C.c_uint32, C.c_uint32, C.c_uint32])
zeKernelGetProperties = _sig("zeKernelGetProperties", [C.c_void_p, C.c_void_p])
zeCommandListCreate = _sig("zeCommandListCreate", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)])
zeCommandListAppendLaunchKernel = _sig("zeCommandListAppendLaunchKernel", [C.c_void_p, C.c_void_p, C.c_void_p, C.c_void_p, C.c_uint32, C.c_void_p])
zeCommandListAppendMemoryCopy = _sig("zeCommandListAppendMemoryCopy", [C.c_void_p, C.c_void_p, C.c_void_p, C.c_size_t, C.c_void_p, C.c_uint32, C.c_void_p])
zeCommandListClose = _sig("zeCommandListClose", [C.c_void_p])
zeCommandListReset = _sig("zeCommandListReset", [C.c_void_p])
zeCommandListHostSynchronize = _sig("zeCommandListHostSynchronize", [C.c_void_p, C.c_uint64])
zeCommandQueueExecuteCommandLists = _sig("zeCommandQueueExecuteCommandLists", [C.c_void_p, C.c_uint32, C.c_void_p, C.c_void_p])
zeFenceCreate = _sig("zeFenceCreate", [C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)])
zeFenceHostSynchronize = _sig("zeFenceHostSynchronize", [C.c_void_p, C.c_uint64])
zeFenceReset = _sig("zeFenceReset", [C.c_void_p])
zeFenceQueryStatus = _sig("zeFenceQueryStatus", [C.c_void_p])
zeMemGetAllocProperties = _sig("zeMemGetAllocProperties", [C.c_void_p, C.c_void_p, C.c_void_p, C.POINTER(C.c_void_p)])

# ---------------- sycl8.dll getters (verified recipe from agent-7) ----------------
kernel32 = C.WinDLL("kernel32", use_last_error=True)
kernel32.GetModuleHandleW.argtypes = [wintypes.LPCWSTR]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE
kernel32.GetProcAddress.argtypes = [wintypes.HMODULE, ctypes_char_p := C.c_char_p]
kernel32.GetProcAddress.restype = C.c_void_p

_sycl8 = kernel32.GetModuleHandleW("sycl8.dll")
if not _sycl8:
    C.CDLL(r"C:\ProgramData\miniconda3\envs\comfyui\Library\bin\sycl8.dll", winmode=0)
    _sycl8 = kernel32.GetModuleHandleW("sycl8.dll")
assert _sycl8, "sycl8.dll not loaded in process"


def _proc(name, proto):
    addr = kernel32.GetProcAddress(_sycl8, name.encode("ascii"))
    assert addr, f"missing export {name}"
    return proto(addr)


fn_get_context = _proc("?get_context@queue@_V1@sycl@@QEBA?AVcontext@23@XZ", C.CFUNCTYPE(None, C.c_void_p, C.c_void_p))
fn_ctx_native = _proc("?getNative@context@_V1@sycl@@AEBA_KXZ", C.CFUNCTYPE(C.c_size_t, C.c_void_p))
fn_q_native = _proc("?getNative@queue@_V1@sycl@@QEBA_KAEAH@Z", C.CFUNCTYPE(C.c_size_t, C.c_void_p, C.POINTER(C.c_int32)))
fn_prod = _proc("?ext_oneapi_prod@queue@_V1@sycl@@QEAAXXZ", C.CFUNCTYPE(None, C.c_void_p))


class Gc(C.Structure):
    _fields_ = [("x", C.c_uint32), ("y", C.c_uint32), ("z", C.c_uint32)]


def get_torch_stream_l0():
    qptr = torch.xpu.current_stream().sycl_queue
    is_imm = C.c_int32(0)
    nat = fn_q_native(qptr, C.byref(is_imm))
    ctx_buf = C.create_string_buffer(64)
    fn_get_context(qptr, C.addressof(ctx_buf))
    ze_ctx = fn_ctx_native(C.addressof(ctx_buf))
    return qptr, ze_ctx, nat, is_imm.value


class KernelEntry:
    def __init__(self, hk):
        self.hk = hk


class ZebinKernelCache:
    """Load .zebin native binary into a specific target ze_context (e.g. torch's ze_ctx)."""

    def __init__(self, ze_ctx, ze_dev):
        self.ze_ctx = ze_ctx
        self.ze_dev = ze_dev
        self._modules = {}  # stem -> ze_module_handle_t
        self._kernels = {}  # stem -> KernelEntry

    def get(self, stem):
        if stem in self._kernels:
            return self._kernels[stem]
        blob = (ZEBIN_DIR / f"{stem}.zebin").read_bytes()
        buf = C.create_string_buffer(blob)
        md = (C.c_ubyte * 64)()
        struct.pack_into("<I", md, 0, 0x1b)  # MODULE_DESC
        struct.pack_into("<I", md, 16, 1)    # NATIVE = 1
        struct.pack_into("<Q", md, 24, len(blob))
        struct.pack_into("<Q", md, 32, C.addressof(buf))
        mod = C.c_void_p()
        rc = zeModuleCreate(self.ze_ctx, self.ze_dev, md, C.byref(mod), None)
        assert rc == 0, f"zeModuleCreate({stem}) failed: {hex(rc & 0xffffffff)}"
        cnt = C.c_uint32(0)
        zeModuleGetKernelNames(mod, C.byref(cnt), None)
        arr = (C.c_void_p * max(1, cnt.value))()
        zeModuleGetKernelNames(mod, C.byref(cnt), arr)
        real_entry = None
        for ap in arr[:cnt.value]:
            nm = C.string_at(ap).decode(errors="replace")
            if nm.startswith("_ZTS") or nm.startswith("_Z"):
                real_entry = nm
                break
        assert real_entry is not None, f"no real kernel entry found in {stem} (cnt={cnt.value})"
        kd = (C.c_ubyte * 32)()
        struct.pack_into("<I", kd, 0, 0x1d)  # KERNEL_DESC
        struct.pack_into("<Q", kd, 24, C.addressof(C.create_string_buffer(real_entry.encode())))
        # Keep string buffer alive during call
        name_buf = C.create_string_buffer(real_entry.encode())
        struct.pack_into("<Q", kd, 24, C.addressof(name_buf))
        hk = C.c_void_p()
        kr = zeKernelCreate(mod, kd, C.byref(hk))
        assert kr == 0, f"zeKernelCreate({stem}) failed: {hex(kr & 0xffffffff)}"
        self._modules[stem] = mod
        entry = KernelEntry(hk)
        self._kernels[stem] = entry
        return entry


class TorchL0Runner:
    def __init__(self):
        qptr, ze_ctx, nat, is_imm = get_torch_stream_l0()
        # Get A770 ze_device handle via zeDriverGet + zeDeviceGet (same physical device for this ze_ctx)
        z.zeDriverGet.argtypes = [C.POINTER(C.c_uint32), C.c_void_p]
        z.zeDriverGet.restype = C.c_int32
        z.zeDeviceGet.argtypes = [C.c_void_p, C.POINTER(C.c_uint32), C.c_void_p]
        z.zeDeviceGet.restype = C.c_int32
        ndrv = C.c_uint32(0)
        assert z.zeDriverGet(C.byref(ndrv), None) == 0
        drvs = (C.c_void_p * ndrv.value)()
        assert z.zeDriverGet(C.byref(ndrv), drvs) == 0
        found_dev = None
        for di in range(ndrv.value):
            ndev = C.c_uint32(0)
            assert z.zeDeviceGet(drvs[di], C.byref(ndev), None) == 0
            dlist = (C.c_void_p * ndev.value)()
            assert z.zeDeviceGet(drvs[di], C.byref(ndev), dlist) == 0
            for dj in range(ndev.value):
                # device properties to check name/vendor? Use first discrete GPU index 0
                if found_dev is None:
                    found_dev = dlist[dj]
        assert found_dev is not None, "no ze_device found"
        self.ze_dev = found_dev
        self.ze_ctx = ze_ctx
        self.cache = ZebinKernelCache(ze_ctx, self.ze_dev)

        # For non-immediate mode, pre-create 16 CL slots + fences bound to native queue
        self.cl_slots = []
        self.fences = []
        self.slot_in_flight = [False] * 16
        self.cur_slot = 0
        if is_imm == 0:
            for _ in range(16):
                cd = (C.c_ubyte * 32)()
                struct.pack_into("<I", cd, 0, 0x0f)  # COMMAND_LIST_DESC
                struct.pack_into("<I", cd, 16, 0)    # commandQueueGroupOrdinal = 0 (compute)
                struct.pack_into("<I", cd, 20, 8)    # flags = ZE_COMMAND_LIST_FLAG_IN_ORDER = ZE_BIT(3) = 8
                cl = C.c_void_p()
                assert zeCommandListCreate(ze_ctx, self.ze_dev, cd, C.byref(cl)) == 0
                fd = (C.c_ubyte * 32)()
                struct.pack_into("<I", fd, 0, 0x12)  # FENCE_DESC
                fv = C.c_void_p()
                assert zeFenceCreate(C.c_void_p(nat), fd, C.byref(fv)) == 0
                self.cl_slots.append(cl)
                self.fences.append(fv)

    def refresh_stream(self):
        qptr, ze_ctx, nat, is_imm = get_torch_stream_l0()
        return qptr, nat, is_imm

    def launch(self, stem, gx, bx, args):
        """args: list of tuples (kind, value, size) where kind='ptr'/'i32'/'f32'/'raw'"""
        entry = self.cache.get(stem)
        hk = entry.hk
        qptr, nat, is_imm = self.refresh_stream()
        fn_prod(C.c_void_p(qptr))

        arg_bufs = []
        ptr_arr = []
        for i, (kind, val, sz) in enumerate(args):
            if kind == "ptr":
                b = (C.c_uint64 * 1)(int(val))
            elif kind == "i32":
                b = (C.c_int32 * 1)(int(val))
            elif kind == "f32":
                b = (C.c_float * 1)(float(val))
            else:
                raise ValueError(kind)
            arg_bufs.append(b)
            ptr_arr.append(C.addressof(b))
        arr_ptrs = (C.c_void_p * len(args))(*ptr_arr)
        arr_sz = (C.c_size_t * len(args))(*[sz for _, _, sz in args])

        # Set kernel args under Python GIL (single thread); set group size and launch
        for i in range(len(args)):
            rc = zeKernelSetArgumentValue(hk, i, arr_sz[i], arr_ptrs[i])
            assert rc == 0, f"SetArg {i} rc={rc}"
        rc = zeKernelSetGroupSize(hk, bx, 1, 1)
        assert rc == 0, f"SetGroupSize rc={rc}"
        gc = Gc(gx, 1, 1)

        if is_imm == 1:
            rc = zeCommandListAppendLaunchKernel(C.c_void_p(nat), hk, C.byref(gc), None, 0, None)
            assert rc == 0, f"AppendLaunch imm rc={rc}"
        else:
            s = self.cur_slot
            if self.slot_in_flight[s]:
                zeFenceHostSynchronize(self.fences[s], C.c_uint64(0xFFFFFFFFFFFFFFFF))
                zeCommandListReset(self.cl_slots[s])
                self.slot_in_flight[s] = False
            cl = self.cl_slots[s]
            # CL is reset and open; append into it
            rc = zeCommandListAppendLaunchKernel(cl, hk, C.byref(gc), None, 0, None)
            assert rc == 0, f"AppendLaunch cl rc={rc}"
            zeFenceReset(self.fences[s])
            assert zeCommandListClose(cl) == 0
            cl_arr = (C.c_void_p * 1)(cl.value)
            rc = zeCommandQueueExecuteCommandLists(C.c_void_p(nat), 1, cl_arr, self.fences[s])
            assert rc == 0, f"ExecuteCommandLists rc={rc}"
            self.slot_in_flight[s] = True
            self.cur_slot = (s + 1) % 16

    def sync(self):
        qptr, nat, is_imm = self.refresh_stream()
        fn_prod(C.c_void_p(qptr))
        torch.xpu.synchronize()


def main():
    print("torch:", torch.__version__, "UR_L0_USE_IMMEDIATE_COMMANDLISTS env:", os.environ.get("UR_L0_USE_IMMEDIATE_COMMANDLISTS"), flush=True)
    r = TorchL0Runner()
    _, _, is_imm = r.refresh_stream()
    print(f"detected is_imm={is_imm}", flush=True)
    assert r.ze_ctx is not None and r.ze_ctx != 0

    passed = 0
    failed = 0

    def check(name, cond, detail=""):
        nonlocal passed, failed
        if cond:
            passed += 1
            print(f"[PASS] {name} {detail}", flush=True)
        else:
            failed += 1
            print(f"[FAIL] {name} {detail}", flush=True)

    # 1) RMSNorm BF16 interleaved with torch ops on same stream (no host sync between!)
    rows, cols = 128, 4096
    torch.manual_seed(0)
    x = torch.randn(rows, cols, device="xpu", dtype=torch.bfloat16)
    w = (torch.rand(cols, device="xpu", dtype=torch.float32) + 0.5).bfloat16()
    out = torch.zeros_like(x)

    x_orig = x.clone()
    x.add_(0.5)
    r.launch("rmsnorm_bf16", rows, 64, [
        ("ptr", x.data_ptr(), 8), ("ptr", w.data_ptr(), 8), ("ptr", out.data_ptr(), 8),
        ("i32", cols, 4), ("f32", 1e-6, 4),
    ])
    out.mul_(2.0)
    torch.xpu.synchronize()

    x_expected = (x_orig.float() + 0.5)
    inv = torch.rsqrt((x_expected ** 2).mean(dim=-1, keepdim=True) + 1e-6)
    ref = (x_expected * inv * w.float()) * 2.0
    err = (out.float() - ref).abs().max().item()
    cos = torch.nn.functional.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item()
    check("rmsnorm_bf16 torch-stream interleaved (add_ -> L0 -> mul_)", cos > 0.999, f"cos={cos:.6f} max_abs={err:.5f}")

    # 2) RMSNorm F16 across varying shapes
    for (rr, cc) in [(64, 1024), (96, 4096), (48, 11008), (16, 512)]:
        xx = torch.randn(rr, cc, device="xpu", dtype=torch.float16)
        ww = (torch.rand(cc, device="xpu", dtype=torch.float32) + 0.3).half()
        oo = torch.empty_like(xx)
        r.launch("rmsnorm_f16", rr, 64, [
            ("ptr", xx.data_ptr(), 8), ("ptr", ww.data_ptr(), 8), ("ptr", oo.data_ptr(), 8),
            ("i32", cc, 4), ("f32", 1e-5, 4),
        ])
        torch.xpu.synchronize()
        xf = xx.float()
        rf = (xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + 1e-5)) * ww.float()
        e = (oo.float() - rf).abs().max().item()
        check(f"rmsnorm_f16 {rr}x{cc}", e < 0.01, f"max_abs={e:.5f}")

    # 3) GEMV BF16 rows=1: y[N] = W[N,K] @ x[K]
    n, k = 4096, 4096
    torch.manual_seed(3)
    W = torch.randn(n, k, device="xpu", dtype=torch.bfloat16)
    xv = torch.randn(k, device="xpu", dtype=torch.bfloat16)
    yv = torch.zeros(n, device="xpu", dtype=torch.bfloat16)
    # Poison y to ensure written
    r.launch("gemv_bf16_r1", (n + 15) // 16, 256, [
        ("ptr", W.data_ptr(), 8), ("ptr", xv.data_ptr(), 8), ("ptr", yv.data_ptr(), 8),
        ("i32", n, 4), ("i32", k, 4), ("i32", 1, 4),
    ])
    torch.xpu.synchronize()
    yref = (W.float() @ xv.float())
    gerr = (yv.float() - yref).abs().max().item()
    gcos = torch.nn.functional.cosine_similarity(yv.float(), yref, dim=0).item()
    check("gemv_bf16_r1 N=4096 K=4096", gcos > 0.999, f"cos={gcos:.6f} max_abs={gerr:.4f}")

    # 4) Softmax F16
    sr, sc = 32, 8192
    sx = torch.randn(sr, sc, device="xpu", dtype=torch.float16) * 4
    so = torch.zeros_like(sx)
    r.launch("softmax_f16", sr, 128, [
        ("ptr", sx.data_ptr(), 8), ("ptr", so.data_ptr(), 8), ("i32", sc, 4),
    ])
    torch.xpu.synchronize()
    sref = torch.softmax(sx.float(), dim=-1)
    serr = (so.float() - sref).abs().max().item()
    check("softmax_f16 32x8192", serr < 1e-3, f"max_abs={serr:.6f}")

    # 5) SDPA decode F16 D=128 Split=4 kWG=128: large vocab/LLM decode shape
    B, Hq, Hkv, D, S = 8, 32, 8, 128, 1024
    torch.manual_seed(7)
    q = torch.randn(B, Hq, D, device="xpu", dtype=torch.float16)
    kc = torch.randn(B, Hkv, S, D, device="xpu", dtype=torch.float16)
    vc = torch.randn(B, Hkv, S, D, device="xpu", dtype=torch.float16)
    o = torch.zeros_like(q)
    r.launch("sdpa_decode_f16_o1_d128_s4_aligned", B * Hq, 128, [
        ("ptr", q.data_ptr(), 8), ("ptr", kc.data_ptr(), 8), ("ptr", vc.data_ptr(), 8), ("ptr", o.data_ptr(), 8),
        ("i32", Hq, 4), ("i32", Hkv, 4), ("i32", S, 4), ("i32", S, 4), ("f32", 1.0 / math.sqrt(D), 4),
    ])
    torch.xpu.synchronize()

    kf = kc.float().repeat_interleave(Hq // Hkv, dim=1)
    vf = vc.float().repeat_interleave(Hq // Hkv, dim=1)
    scores = torch.einsum("bhd,bhsd->bhs", q.float(), kf) / math.sqrt(D)
    ref_o = torch.einsum("bhs,bhsd->bhd", torch.softmax(scores, dim=-1), vf)
    oe = (o.float() - ref_o).abs().max().item()
    ocos = torch.nn.functional.cosine_similarity(o.float().flatten(), ref_o.flatten(), dim=0).item()
    check("sdpa_decode_f16 D=128 GQA 4:1 matches FP32 ref", ocos > 0.9999 and oe < 0.005, f"cos={ocos:.6f} max_abs={oe:.5f}")

    # Extra: fused_add_rmsnorm in-place mapping (y_sum -> residual, norm -> input)
    fr, fc = 64, 1024
    fx = torch.randn(fr, fc, device="xpu", dtype=torch.float16)
    fres = torch.randn(fr, fc, device="xpu", dtype=torch.float16)
    fw = torch.rand(fc, device="xpu", dtype=torch.float32).half() + 0.5
    x_orig, r_orig = fx.clone(), fres.clone()
    # y_sum_out = residual (yp), norm_out = input (np)
    r.launch("fused_add_rmsnorm_f16", fr, 64, [
        ("ptr", fx.data_ptr(), 8), ("ptr", fres.data_ptr(), 8), ("ptr", fw.data_ptr(), 8),
        ("ptr", fres.data_ptr(), 8), ("ptr", fx.data_ptr(), 8),
        ("i32", fc, 4), ("f32", 1e-6, 4),
    ])
    torch.xpu.synchronize()
    r_exp = (x_orig.float() + r_orig.float())
    n_exp = r_exp * torch.rsqrt((r_exp * r_exp).mean(-1, keepdim=True) + 1e-6) * fw.float()
    err_r = (fres.float() - r_exp).abs().max().item()
    err_n = (fx.float() - n_exp).abs().max().item()
    check("fused_add_rmsnorm_f16 in-place y_sum->residual norm->input", err_r < 0.01 and err_n < 0.01, f"err_r={err_r:.5f} err_n={err_n:.5f}")

    # Extra: BF16 SDPA decode D=128 Split=16 kWG=512
    b_d = torch.randn(B, Hq, D, device="xpu", dtype=torch.bfloat16)
    k_d = torch.randn(B, Hkv, S, D, device="xpu", dtype=torch.bfloat16)
    v_d = torch.randn(B, Hkv, S, D, device="xpu", dtype=torch.bfloat16)
    o_d = torch.zeros_like(b_d)
    r.launch("sdpa_decode_o1_d128_s16_aligned", B * Hq, 512, [
        ("ptr", b_d.data_ptr(), 8), ("ptr", k_d.data_ptr(), 8), ("ptr", v_d.data_ptr(), 8), ("ptr", o_d.data_ptr(), 8),
        ("i32", Hq, 4), ("i32", Hkv, 4), ("i32", S, 4), ("i32", S, 4), ("f32", 1.0 / math.sqrt(D), 4),
    ])
    torch.xpu.synchronize()
    kdf = k_d.float().repeat_interleave(Hq // Hkv, dim=1)
    vdf = v_d.float().repeat_interleave(Hq // Hkv, dim=1)
    sd = torch.einsum("bhd,bhsd->bhs", b_d.float(), kdf) / math.sqrt(D)
    ref_d = torch.einsum("bhs,bhsd->bhd", torch.softmax(sd, dim=-1), vdf)
    ed = (o_d.float() - ref_d).abs().max().item()
    cosd = torch.nn.functional.cosine_similarity(o_d.float().flatten(), ref_d.flatten(), dim=0).item()
    check("sdpa_decode_bf16 kWG=512 D=128 matches ref", cosd > 0.999 and ed < 0.02, f"cos={cosd:.6f} max_abs={ed:.5f}")

    # Benchmark pure L0 SDPA decode on torch stream vs native torch SDPA vs repeated batches
    def bench(fn, iters=200):
        for _ in range(20):
            fn()
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.xpu.synchronize()
        return (time.perf_counter() - t0) / iters * 1e6

    def run_l0():
        r.launch("sdpa_decode_f16_o1_d128_s4_aligned", B * Hq, 128, [
            ("ptr", q.data_ptr(), 8), ("ptr", kc.data_ptr(), 8), ("ptr", vc.data_ptr(), 8), ("ptr", o.data_ptr(), 8),
            ("i32", Hq, 4), ("i32", Hkv, 4), ("i32", S, 4), ("i32", S, 4), ("f32", 1.0 / math.sqrt(D), 4),
        ])

    t_l0 = bench(run_l0, 300)

    # Native torch F.scaled_dot_product_attention with GQA
    q4 = q.unsqueeze(2)
    t_torch_sdpa = None
    try:
        t_torch_sdpa = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q4, kc, vc, enable_gqa=True), 200)
    except Exception as e:
        print("torch F.scaled_dot_product_attention failed:", e, flush=True)

    # Native torch non-GQA equivalent with K/V repeated to Hq
    q_rep = q.unsqueeze(2)  # [B, Hq, 1, D]
    kc_rep = kc.repeat_interleave(Hq // Hkv, dim=1)
    vc_rep = vc.repeat_interleave(Hq // Hkv, dim=1)
    t_torch_plain = bench(lambda: torch.nn.functional.scaled_dot_product_attention(q_rep, kc_rep, vc_rep), 200)

    print(f"PERF_SUMMARY is_imm={is_imm} sdpa_decode_f16 B={B} Hq={Hq} Hkv={Hkv} D={D} S={S}:")
    print(f"  pure L0 .zebin on torch stream : {t_l0:.2f} us/iter")
    if t_torch_sdpa is not None and not math.isnan(t_torch_sdpa):
        print(f"  torch F.scaled_dot_product_attn: {t_torch_sdpa:.2f} us/iter")
    print(f"  torch SDPA (repeated Hq=Hkv)   : {t_torch_plain:.2f} us/iter")
    print(f"  speedup vs torch SDPA(GQA)     : {(t_torch_sdpa / t_l0):.2f}x" if t_torch_sdpa and not math.isnan(t_torch_sdpa) else "", flush=True)

    print(f"SUMMARY is_imm={is_imm} passed={passed} failed={failed}", flush=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
