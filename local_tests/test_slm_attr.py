"""XLUDA SLM / function-attribute tests on an Arc A770.

Run via the GPU serialization lock:
    python G:\\xluda-esimd\\gpu_lock.py --wait-timeout 1800 --cmd-timeout 300 -- python -u local_tests/test_slm_attr.py
Or build (outside lock) and test (inside lock) together:
    local_tests\\run_slm_attr.bat
"""

import ctypes as C
import os
from pathlib import Path
import subprocess
import sys
from contextlib import ExitStack


ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
BIN = BUILD / "bin" / "Release"
ONEAPI = Path(r"C:\Program Files (x86)\Intel\oneAPI")

SUCCESS = 0
INVALID_VALUE = 1
OUT_OF_MEMORY = 2
INVALID_DEVICE = 101
INVALID_HANDLE = 400
LAUNCH_OUT_OF_RESOURCES = 701
LAUNCH_FAILED = 719
UNKNOWN = 999

MAX_THREADS = 0
STATIC_SLM = 1
LOCAL_MEM_ATTR = 3
NUM_REGS = 4
PTX_VERSION = 5
BINARY_VERSION = 6
CACHE_MODE_CA = 7
MAX_DYNAMIC_SLM = 8
CARVEOUT = 9
MAX_SHARED_PER_BLOCK = 8
MAX_SHARED_PER_BLOCK_OPTIN = 97
SLM_CAPACITY = 65536
STATIC_16K = 16384

I, U, Z, H, Q, S = C.c_int, C.c_uint32, C.c_size_t, C.c_void_p, C.c_uint64, C.c_char_p
P = C.POINTER
ref = C.byref


class ComputeProperties(C.Structure):
    _fields_ = [
        ("stype", I), ("pNext", H), ("maxTotalGroupSize", U),
        ("maxGroupSize", U * 3), ("maxGroupCount", U * 3),
        ("maxSharedLocalMemory", U), ("numSubGroupSizes", U), ("subGroupSizes", U * 8),
    ]


class FuncAttributes(C.Structure):
    _fields_ = [
        ("sharedSizeBytes", Z), ("constSizeBytes", Z), ("localSizeBytes", Z),
        ("maxThreadsPerBlock", I), ("numRegs", I), ("ptxVersion", I),
        ("binaryVersion", I), ("cacheModeCA", I), ("maxDynamicSharedSizeBytes", I),
        ("preferredShmemCarveout", I), ("clusterDimMustBeSet", I),
        ("requiredClusterWidth", I), ("requiredClusterHeight", I), ("requiredClusterDepth", I),
        ("clusterSchedulingPolicyPreference", I), ("nonPortableClusterSizeAllowed", I),
        ("reserved", I * 16),
    ]


class Dim3(C.Structure):
    _fields_ = [("x", U), ("y", U), ("z", U)]


PTX_HEADER = """.version 8.0
.target sm_80
.address_size 64
"""


def dyn_body(name, shared_decl):
    return f"""
{shared_decl}
.visible .entry {name}(.param .u64 out, .param .u32 span) {{
    .reg .u32 %r<32>;
    .reg .u64 %rd<8>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r5, [span];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %ctaid.x;
    shr.b32 %r6, %r5, 2;
    sub.u32 %r7, %r6, %r2;
    add.u32 %r8, %r7, %r1;
    shl.b32 %r9, %r8, 2;
    mov.u32 %r10, dyn_smem;
    add.u32 %r11, %r10, %r9;
    shl.b32 %r12, %r3, 7;
    add.u32 %r12, %r12, %r1;
    add.u32 %r12, %r12, 10000;
    st.volatile.shared.u32 [%r11], %r12;
    bar.sync 0;
    add.u32 %r13, %r1, 1;
    sub.u32 %r14, %r2, 1;
    and.b32 %r13, %r13, %r14;
    add.u32 %r8, %r7, %r13;
    shl.b32 %r9, %r8, 2;
    add.u32 %r11, %r10, %r9;
    ld.volatile.shared.u32 %r15, [%r11];
    mul.lo.u32 %r16, %r3, %r2;
    add.u32 %r16, %r16, %r1;
    shl.b32 %r17, %r16, 2;
    cvt.u64.u32 %rd2, %r17;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r15;
    ret;
}}
"""


def static_body(name):
    return f"""
.shared .align 4 .b8 s_arr[{STATIC_16K}];
.visible .entry {name}(.param .u64 out) {{
    .reg .u32 %r<24>;
    .reg .u64 %rd<8>;
    ld.param.u64 %rd1, [out];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %ctaid.x;
    shl.b32 %r9, %r1, 2;
    mov.u32 %r10, s_arr;
    add.u32 %r11, %r10, %r9;
    shl.b32 %r12, %r3, 7;
    add.u32 %r12, %r12, %r1;
    add.u32 %r12, %r12, 7000;
    st.volatile.shared.u32 [%r11], %r12;
    bar.sync 0;
    add.u32 %r13, %r1, 1;
    sub.u32 %r14, %r2, 1;
    and.b32 %r13, %r13, %r14;
    shl.b32 %r9, %r13, 2;
    add.u32 %r11, %r10, %r9;
    ld.volatile.shared.u32 %r15, [%r11];
    mul.lo.u32 %r16, %r3, %r2;
    add.u32 %r16, %r16, %r1;
    shl.b32 %r17, %r16, 2;
    cvt.u64.u32 %rd2, %r17;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r15;
    ret;
}}
"""


def mix_body(name):
    return f"""
.shared .align 4 .b8 s_arr[{STATIC_16K}];
.extern .shared .align 4 .b8 dyn_smem[];
.visible .entry {name}(.param .u64 out, .param .u32 span) {{
    .reg .u32 %r<40>;
    .reg .u64 %rd<8>;
    ld.param.u64 %rd1, [out];
    ld.param.u32 %r5, [span];
    mov.u32 %r1, %tid.x;
    mov.u32 %r2, %ntid.x;
    mov.u32 %r3, %ctaid.x;
    shr.b32 %r6, %r5, 2;
    sub.u32 %r7, %r6, %r2;
    add.u32 %r8, %r7, %r1;
    shl.b32 %r9, %r8, 2;
    shl.b32 %r22, %r1, 2;
    mov.u32 %r20, s_arr;
    add.u32 %r21, %r20, %r22;
    shl.b32 %r23, %r3, 7;
    add.u32 %r23, %r23, %r1;
    add.u32 %r24, %r23, 7000;
    st.volatile.shared.u32 [%r21], %r24;
    mov.u32 %r10, dyn_smem;
    add.u32 %r11, %r10, %r9;
    add.u32 %r25, %r23, 50000;
    st.volatile.shared.u32 [%r11], %r25;
    bar.sync 0;
    add.u32 %r13, %r1, 1;
    sub.u32 %r14, %r2, 1;
    and.b32 %r13, %r13, %r14;
    shl.b32 %r22, %r13, 2;
    add.u32 %r21, %r20, %r22;
    ld.volatile.shared.u32 %r26, [%r21];
    add.u32 %r27, %r7, %r13;
    shl.b32 %r27, %r27, 2;
    add.u32 %r27, %r10, %r27;
    ld.volatile.shared.u32 %r28, [%r27];
    mul.lo.u32 %r29, %r3, %r2;
    add.u32 %r29, %r29, %r1;
    shl.b32 %r29, %r29, 3;
    cvt.u64.u32 %rd2, %r29;
    add.u64 %rd3, %rd1, %rd2;
    st.global.u32 [%rd3], %r26;
    add.u32 %r29, %r29, 4;
    cvt.u64.u32 %rd4, %r29;
    add.u64 %rd5, %rd1, %rd4;
    st.global.u32 [%rd5], %r28;
    ret;
}}
"""


DUMMY_ENTRIES = "".join(f".visible .entry dummy_entry_{i}() {{ ret; }}\n" for i in range(4)).encode("ascii")

DYN_PTX = (PTX_HEADER + dyn_body("k_dyn", ".extern .shared .align 4 .b8 dyn_smem[];")).encode("ascii")
LAZY_DYN_PTX = DYN_PTX + DUMMY_ENTRIES
STATIC_PTX = (PTX_HEADER + static_body("k_static")).encode("ascii")
LAZY_STATIC_PTX = STATIC_PTX + DUMMY_ENTRIES
MIX_PTX = (PTX_HEADER + mix_body("k_mix")).encode("ascii")


def bind(dll, name, result, *types):
    fn = getattr(dll, name)
    fn.restype, fn.argtypes = result, types
    return fn


def expect(actual, expected, label):
    if actual != expected:
        raise AssertionError(f"{label}: got {actual}, expected {expected}")


def expect_in(actual, allowed, label):
    if actual not in allowed:
        raise AssertionError(f"{label}: got {actual}, expected one of {sorted(allowed)}")


def check(fn, *args, expected=SUCCESS):
    got = fn(*args)
    expect(got, expected, fn.__name__)


def property_value(fn, kernel, attr):
    val = I(-1)
    check(fn, ref(val), attr, kernel)
    return val.value


def load_function(driver, stack, ptx, name):
    mod, fn = H(), H()
    buf = C.create_string_buffer(ptx)
    check(driver.cuModuleLoadData, ref(mod), buf)
    stack.callback(check, driver.cuModuleUnload, mod)
    check(driver.cuModuleGetFunction, ref(fn), mod, name)
    return fn


def level_zero_kernel_properties(core, ptx_dll, dev, ptx, name):
    """Compile an independent copy and query zeKernelGetProperties via the core wrapper."""
    compile_image = bind(ptx_dll, "a770_ptx_compile_image", I, H, Z, S, I, S, P(H), H, Z)
    get_binary = bind(ptx_dll, "a770_compiled_get_binary", I, H, P(H), P(Z), P(I))
    create_module = bind(core, "a770_module_create_from_binary", I, I, H, Z, I, S, P(H))
    create_kernel = bind(core, "a770_module_get_kernel", I, H, S, P(H))
    properties = bind(core, "a770_kernel_get_properties", I, H, *([P(U)] * 6))
    with ExitStack() as resources:
        compiled, binary, mod, kernel = H(), H(), H(), H()
        size, spirv, error = Z(), I(), C.create_string_buffer(4096)
        check(compile_image, C.create_string_buffer(ptx), len(ptx), b"dg2", 0, None,
              ref(compiled), error, len(error))
        resources.callback(bind(ptx_dll, "a770_compiled_destroy", None, H), compiled)
        check(get_binary, compiled, ref(binary), ref(size), ref(spirv))
        check(create_module, dev, binary, size, spirv, None, ref(mod))
        resources.callback(bind(core, "a770_module_destroy", None, H), mod)
        check(create_kernel, mod, name, ref(kernel))
        resources.callback(bind(core, "a770_kernel_destroy", None, H), kernel)
        max_threads, slm, private, spill = U(), U(), U(), U()
        check(properties, kernel, None, ref(max_threads), ref(slm), ref(private), ref(spill), None)
        return max_threads.value, slm.value, private.value + spill.value


def runtime_stub(runtime, resources, ptx, name):
    register_fat = bind(runtime, "__cudaRegisterFatBinary", H, H)
    unregister_fat = bind(runtime, "__cudaUnregisterFatBinary", None, H)
    register_fn = bind(runtime, "__cudaRegisterFunction", None, H, H, S, S, I, H, H, H, H, H)
    image = C.create_string_buffer(ptx)
    stub = C.create_string_buffer(1)
    handle = register_fat(image)
    if not handle:
        raise AssertionError("__cudaRegisterFatBinary returned NULL")
    resources.callback(lambda: unregister_fat(handle) if image is not None and stub is not None else None)
    register_fn(handle, stub, name, name, -1, None, None, None, None, None)
    return stub


def run_tests():
    with ExitStack() as dll_paths:
        for directory in os.environ["PATH"].split(os.pathsep):
            if Path(directory).is_dir():
                dll_paths.enter_context(os.add_dll_directory(directory))
        driver = C.WinDLL(str(BIN / "nvcuda.dll"))
        runtime = C.WinDLL(str(BIN / "cudart64_12.dll"))
        core = C.WinDLL(str(BIN / "cuda_a770_core.dll"))
        ptx_dll = C.WinDLL(str(BIN / "cuda_a770_ptx.dll"))
        l0 = C.WinDLL("ze_loader.dll")
        return test_device(driver, runtime, core, ptx_dll, l0)


def test_device(driver, runtime, core, ptx_dll, l0):
    bind(driver, "cuInit", I, U)
    bind(driver, "cuDeviceGet", I, P(I), I)
    bind(driver, "cuDeviceGetAttribute", I, P(I), I, I)
    bind(driver, "cuCtxCreate_v2", I, P(H), U, I)
    bind(driver, "cuCtxDestroy_v2", I, H)
    bind(driver, "cuCtxSynchronize", I)
    bind(driver, "cuModuleLoadData", I, P(H), H)
    bind(driver, "cuModuleUnload", I, H)
    bind(driver, "cuModuleGetFunction", I, P(H), H, S)
    bind(driver, "cuFuncGetAttribute", I, P(I), I, H)
    bind(driver, "cuFuncSetAttribute", I, H, I, I)
    bind(driver, "cuMemAlloc_v2", I, P(Q), Z)
    bind(driver, "cuMemFree_v2", I, Q)
    bind(driver, "cuMemcpyDtoH_v2", I, H, Q, Z)
    bind(driver, "cuMemcpyHtoD_v2", I, Q, H, Z)
    bind(driver, "cuLaunchKernel", I, H, *([U] * 7), H, P(H), H)
    get_ze_dev = bind(core, "a770_get_ze_device", H, I)
    get_compute = bind(l0, "zeDeviceGetComputeProperties", U, H, P(ComputeProperties))

    get_attr = driver.cuFuncGetAttribute
    set_attr = driver.cuFuncSetAttribute
    dev, ctx = I(), H()
    check(driver.cuInit, 0)
    check(driver.cuDeviceGet, ref(dev), 0)
    check(driver.cuCtxCreate_v2, ref(ctx), 0, dev)
    try:
        return run_cases(driver, runtime, core, ptx_dll, get_ze_dev, get_compute, dev, ctx, get_attr, set_attr)
    finally:
        check(driver.cuCtxDestroy_v2, ctx)


def run_cases(driver, runtime, core, ptx_dll, get_ze_dev, get_compute, dev, ctx, get_attr, set_attr):
    cases = []

    def case(label):
        def register(test):
            cases.append((label, test))
            return test
        return register

    @case("device SLM limits from Level Zero")
    def _():
        compute = ComputeProperties(stype=0x4)
        check(get_compute, get_ze_dev(dev), ref(compute))
        expect(compute.maxSharedLocalMemory, SLM_CAPACITY, "Level Zero maxSharedLocalMemory")
        for attr in (MAX_SHARED_PER_BLOCK, MAX_SHARED_PER_BLOCK_OPTIN):
            expect(property_value(driver.cuDeviceGetAttribute, dev, attr), SLM_CAPACITY, f"device attr {attr}")
        rt_attr = bind(runtime, "cudaDeviceGetAttribute", I, P(I), I, I)
        for attr in (MAX_SHARED_PER_BLOCK, MAX_SHARED_PER_BLOCK_OPTIN):
            val = I(0)
            check(rt_attr, ref(val), attr, dev.value)
            expect(val.value, SLM_CAPACITY, f"cudaDeviceGetAttribute {attr}")
        return f"maxSharedLocalMemory={compute.maxSharedLocalMemory} B, driver/cudart per-block SLM attrs=65536 B"

    @case("dynamic-only kernel cuFuncSet/GetAttribute boundaries (eager)")
    def _():
        with ExitStack() as stack:
            fn = load_function(driver, stack, DYN_PTX, b"k_dyn")
            expect(property_value(get_attr, fn, STATIC_SLM), 0, "static SLM")
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), SLM_CAPACITY, "default max dynamic SLM")
            check(set_attr, fn, MAX_DYNAMIC_SLM, SLM_CAPACITY)
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), SLM_CAPACITY, "readback 65536")
            for bad in (69632, 65537, -1, -2147483648, 2147483647):
                check(set_attr, fn, MAX_DYNAMIC_SLM, bad, expected=INVALID_VALUE)
                expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), SLM_CAPACITY, f"readback after bad {bad}")
            check(set_attr, fn, MAX_DYNAMIC_SLM, 8192)
            for bad in (69632, 65537, -1):
                check(set_attr, fn, MAX_DYNAMIC_SLM, bad, expected=INVALID_VALUE)
                expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), 8192, f"unchanged 8192 after {bad}")
            check(set_attr, fn, MAX_DYNAMIC_SLM, 0)
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), 0, "zero cap allowed")
            check(set_attr, fn, MAX_DYNAMIC_SLM, -1, expected=INVALID_VALUE)
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), 0, "readback still 0")
        return "default 65536; 65536->0; 69632/65537/-1/INT_MIN/INT_MAX->1 (unchanged); 8192->0 survives bad sets; 0->0"

    @case("dynamic-only lazy PTX set/get before launch")
    def _():
        with ExitStack() as stack:
            fn = load_function(driver, stack, LAZY_DYN_PTX, b"k_dyn")
            check(set_attr, fn, MAX_DYNAMIC_SLM, SLM_CAPACITY)
            for bad in (65537, 69632, -1):
                check(set_attr, fn, MAX_DYNAMIC_SLM, bad, expected=INVALID_VALUE)
                expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), SLM_CAPACITY, f"lazy readback after {bad}")
            check(set_attr, fn, MAX_DYNAMIC_SLM, 12288)
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), 12288, "lazy custom readback")
        with ExitStack() as stack:
            fn2 = load_function(driver, stack, LAZY_DYN_PTX, b"k_dyn")
            expect(property_value(get_attr, fn2, MAX_DYNAMIC_SLM), SLM_CAPACITY, "fresh lazy default cap")
            expect(property_value(get_attr, fn2, STATIC_SLM), 0, "fresh lazy static SLM")
        return "lazy 65536->0, 65537/69632/-1->1 with readback unchanged; fresh lazy default cap=65536 without launch"

    @case("static 16 KiB kernel SHARED_SIZE_BYTES and combined cap (eager)")
    def _():
        with ExitStack() as stack:
            fn = load_function(driver, stack, STATIC_PTX, b"k_static")
            native = level_zero_kernel_properties(core, ptx_dll, dev.value, STATIC_PTX, b"k_static")
            observed = tuple(property_value(get_attr, fn, a) for a in (MAX_THREADS, STATIC_SLM, LOCAL_MEM_ATTR))
            expect(observed, native, "(max threads, static SLM, local bytes) vs Level Zero")
            expect(observed[1], STATIC_16K, "static SLM non-zero and exact")
            cap = SLM_CAPACITY - observed[1]
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), cap, "default cap = hw - static")
            check(set_attr, fn, MAX_DYNAMIC_SLM, cap)
            for bad in (cap + 1, SLM_CAPACITY, 69632, -1):
                check(set_attr, fn, MAX_DYNAMIC_SLM, bad, expected=INVALID_VALUE)
                expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), cap, f"unchanged cap after {bad}")
        return f"L0 static SLM={observed[1]} B, local={observed[2]} B, max threads={observed[0]}, dynamic cap={cap} B; cap->0, cap+1/65536/69632/-1->1"

    @case("lazy PTX static SLM reported before first launch")
    def _():
        with ExitStack() as stack:
            fn = load_function(driver, stack, LAZY_STATIC_PTX, b"k_static")
            static_slm = property_value(get_attr, fn, STATIC_SLM)
            expect(static_slm, STATIC_16K, "lazy static SLM before launch")
            cap = SLM_CAPACITY - static_slm
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), cap, "lazy default cap")
            check(set_attr, fn, MAX_DYNAMIC_SLM, cap)
            check(set_attr, fn, MAX_DYNAMIC_SLM, cap + 1, expected=INVALID_VALUE)
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), cap, "unchanged readback")
        return f"unlaunched lazy fn reports real SHARED_SIZE_BYTES={static_slm} B and cap={cap} B"

    @case("mixed static+dynamic SLM kernel attribute & launch boundaries")
    def _():
        with ExitStack() as stack:
            fn = load_function(driver, stack, MIX_PTX, b"k_mix")
            static_slm = property_value(get_attr, fn, STATIC_SLM)
            expect(static_slm, STATIC_16K, "mixed static SLM")
            cap = SLM_CAPACITY - static_slm
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), cap, "mixed default dynamic cap")
            check(set_attr, fn, MAX_DYNAMIC_SLM, cap)
            check(set_attr, fn, MAX_DYNAMIC_SLM, cap + 1, expected=INVALID_VALUE)
            expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), cap, "cap readback")

            check(set_attr, fn, MAX_DYNAMIC_SLM, 8192)
            ptr, vals = Q(), (U * 192)()
            check(driver.cuMemAlloc_v2, ref(ptr), C.sizeof(vals))
            stack.callback(check, driver.cuMemFree_v2, ptr)
            reset_output(driver, ptr, vals)

            args = launch_args(ptr, 4096)
            check(driver.cuLaunchKernel, fn, 3, 1, 1, 32, 1, 1, 4096, None, args, None)
            check(driver.cuCtxSynchronize)
            check(driver.cuMemcpyDtoH_v2, vals, ptr, C.sizeof(vals))
            expected = mix_expected(3, 32)
            expect(list(vals), expected, "mixed static+dynamic SLM GPU output")

            reset_output(driver, ptr, vals)
            check(driver.cuLaunchKernel, fn, 3, 1, 1, 32, 1, 1, 8193, None, args, None, expected=INVALID_VALUE)
            assert_untouched(driver, ptr, vals, "8193 B launch above configured attribute")

            check(set_attr, fn, MAX_DYNAMIC_SLM, cap)
            for bad in (cap + 1, SLM_CAPACITY, 65537, 69632, 0xFFFFFFFF):
                check(driver.cuLaunchKernel, fn, 3, 1, 1, 32, 1, 1, bad, None, args, None,
                      expected=INVALID_VALUE)
                assert_untouched(driver, ptr, vals, f"{bad} B launch above static+dynamic SLM limit")
            expect(property_value(get_attr, fn, STATIC_SLM), static_slm, "static SLM unchanged after launches")
        return f"static={static_slm} B, cap={cap} B; 16K static + 4K dynamic launch verified on GPU; 8193 (over attr) and cap+1/65536/65537/69632/UINT_MAX (over hw) launches -> 1 with no GPU writes"

    @case("CUkernel Get/SetAttribute consistency and validation")
    def _():
        load_lib = bind(driver, "cuLibraryLoadData", I, P(H), H, H, H, U, H, H, U)
        unload_lib = bind(driver, "cuLibraryUnload", I, H)
        get_kernel = bind(driver, "cuLibraryGetKernel", I, P(H), H, S)
        kget = bind(driver, "cuKernelGetAttribute", I, P(I), I, H, I)
        kset = bind(driver, "cuKernelSetAttribute", I, I, I, H, I)
        with ExitStack() as stack:
            lib = H()
            check(load_lib, ref(lib), C.create_string_buffer(LAZY_DYN_PTX), None, None, 0, None, None, 0)
            stack.callback(check, unload_lib, lib)
            kernel = H()
            check(get_kernel, ref(kernel), lib, b"k_dyn")
            check(kset, MAX_DYNAMIC_SLM, SLM_CAPACITY, kernel, dev)
            for bad in (69632, 65537, -1):
                check(kset, MAX_DYNAMIC_SLM, bad, kernel, dev, expected=INVALID_VALUE)
            val = I()
            check(kget, ref(val), MAX_DYNAMIC_SLM, kernel, dev)
            expect(val.value, SLM_CAPACITY, "CUkernel readback")
            check(kset, MAX_DYNAMIC_SLM, 4096, kernel, dev.value + 1, expected=INVALID_DEVICE)
            check(kget, ref(val), MAX_DYNAMIC_SLM, kernel, dev.value + 1, expected=INVALID_DEVICE)
            check(kget, None, MAX_DYNAMIC_SLM, kernel, dev, expected=INVALID_VALUE)
            check(kget, ref(val), MAX_DYNAMIC_SLM, H(0x12345678), dev, expected=INVALID_HANDLE)
        return "CUkernel 65536->0, 69632/65537/-1->1 unchanged; wrong dev->101, NULL pi->1, bad handle->400"

    @case("cudart cudaFuncSet/GetAttributes and non-sticky cudaGetLastError")
    def _():
        get_rt = bind(runtime, "cudaFuncGetAttributes", I, P(FuncAttributes), H)
        set_rt = bind(runtime, "cudaFuncSetAttribute", I, H, I, I)
        get_fn = bind(runtime, "cudaGetFuncBySymbol", I, P(H), H)
        last_error = bind(runtime, "cudaGetLastError", I)
        for ptx, name, label in ((STATIC_PTX, b"k_static", "16K static"), (DYN_PTX, b"k_dyn", "dynamic")):
            with ExitStack() as stack:
                stub = runtime_stub(runtime, stack, ptx, name)
                fn = H()
                check(get_fn, ref(fn), stub)
                attr = FuncAttributes()
                check(get_rt, ref(attr), stub)
                for field, drv_attr in (("sharedSizeBytes", STATIC_SLM), ("constSizeBytes", 2),
                                       ("localSizeBytes", LOCAL_MEM_ATTR), ("maxThreadsPerBlock", MAX_THREADS),
                                       ("numRegs", NUM_REGS), ("ptxVersion", PTX_VERSION),
                                       ("binaryVersion", BINARY_VERSION), ("cacheModeCA", CACHE_MODE_CA),
                                       ("maxDynamicSharedSizeBytes", MAX_DYNAMIC_SLM), ("preferredShmemCarveout", CARVEOUT)):
                    expect(getattr(attr, field), property_value(get_attr, fn, drv_attr), f"{label} field {field}")
                static_slm = attr.sharedSizeBytes
                if name == b"k_static":
                    expect(static_slm, STATIC_16K, "runtime sharedSizeBytes")
                else:
                    expect(static_slm, 0, "runtime dynamic kernel sharedSizeBytes")
                available = SLM_CAPACITY - static_slm
                for good in (4096, available):
                    check(set_rt, stub, MAX_DYNAMIC_SLM, good)
                    check(get_rt, ref(attr), stub)
                    expect(attr.maxDynamicSharedSizeBytes, good, "cudaFuncGetAttributes maxDynamicSharedSizeBytes")
                    expect(property_value(get_attr, fn, MAX_DYNAMIC_SLM), good, "driver readback matches runtime")
                    check(last_error, expected=SUCCESS)
                saved = attr.maxDynamicSharedSizeBytes
                for bad in (available + 1, 69632, 65537, -1):
                    check(set_rt, stub, MAX_DYNAMIC_SLM, bad, expected=INVALID_VALUE)
                    check(last_error, expected=INVALID_VALUE)
                    check(last_error, expected=SUCCESS)
                    check(last_error, expected=SUCCESS)
                    check(get_rt, ref(attr), stub)
                    expect(attr.maxDynamicSharedSizeBytes, saved, f"{label} unchanged after bad {bad}")
                    check(last_error, expected=SUCCESS)
                check(get_rt, None, stub, expected=INVALID_VALUE)
                check(last_error, expected=INVALID_VALUE)
                check(last_error, expected=SUCCESS)
        return "both 16K static and pure dynamic stubs match driver; bad set -> 1 + last error 1 then 0 (non-sticky) and value unchanged"

    @case("runtime cudaLaunchKernel SLM boundary and error state")
    def _():
        launch_rt = bind(runtime, "cudaLaunchKernel", I, H, Dim3, Dim3, P(H), Z, H)
        last_error = bind(runtime, "cudaGetLastError", I)
        set_rt = bind(runtime, "cudaFuncSetAttribute", I, H, I, I)
        with ExitStack() as stack:
            stub = runtime_stub(runtime, stack, DYN_PTX, b"k_dyn")
            check(set_rt, stub, MAX_DYNAMIC_SLM, 4096)
            ptr, vals = Q(), (U * 32)()
            check(driver.cuMemAlloc_v2, ref(ptr), C.sizeof(vals))
            stack.callback(check, driver.cuMemFree_v2, ptr)
            args = launch_args(ptr, 4096)
            check(launch_rt, stub, Dim3(1, 1, 1), Dim3(32, 1, 1), args, 4096, None)
            check(driver.cuCtxSynchronize)
            check(driver.cuMemcpyDtoH_v2, vals, ptr, C.sizeof(vals))
            expect(list(vals), dyn_expected(1, 32), "cudaLaunchKernel 4096 B output")

            reset_output(driver, ptr, vals)
            check(launch_rt, stub, Dim3(1, 1, 1), Dim3(32, 1, 1), args, 4097, None, expected=INVALID_VALUE)
            check(last_error, expected=INVALID_VALUE)
            check(last_error, expected=SUCCESS)
            check(launch_rt, stub, Dim3(1, 1, 1), Dim3(32, 1, 1), args, 65537, None, expected=INVALID_VALUE)
            check(last_error, expected=INVALID_VALUE)
            check(last_error, expected=SUCCESS)
            assert_untouched(driver, ptr, vals, "cudaLaunchKernel rejected SLM")
        return "cudaLaunchKernel 4096 B runs correctly on GPU; 4097 (over attr) and 65537 -> 1 + last error 1 then 0, no GPU writes"

    @case("occupancy available dynamic SLM and max active blocks")
    def _():
        occ = bind(driver, "cuOccupancyMaxActiveBlocksPerMultiprocessor", I, P(I), H, I, Z)
        occ_flags = bind(driver, "cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags", I, P(I), H, I, Z, U)
        avail_fn = bind(driver, "cuOccupancyAvailableDynamicSMemPerBlock", I, P(Z), H, I, I)
        rt_occ = bind(runtime, "cudaOccupancyMaxActiveBlocksPerMultiprocessor", I, P(I), H, I, Z)
        set_rt = bind(runtime, "cudaFuncSetAttribute", I, H, I, I)

        def avail_of(fn):
            v = Z()
            check(avail_fn, ref(v), fn, 128, 0)
            return v.value

        with ExitStack() as stack:
            dyn = load_function(driver, stack, DYN_PTX, b"k_dyn")
            expect(avail_of(dyn), SLM_CAPACITY, "default available dynamic SLM")
            check(set_attr, dyn, MAX_DYNAMIC_SLM, 16384)
            expect(avail_of(dyn), 16384, "available dynamic SLM follows configured attribute")
            check(set_attr, dyn, MAX_DYNAMIC_SLM, SLM_CAPACITY)

            blocks = I()
            check(occ, ref(blocks), dyn, 128, 4096)
            expect_true(blocks.value > 0, "legal occupancy blocks > 0")
            base_blocks = blocks.value
            check(occ, ref(blocks), dyn, 128, SLM_CAPACITY)
            expect_true(blocks.value >= 1, "full 64 KiB dynamic SLM occupancy >= 1")
            for bad_dyn in (SLM_CAPACITY + 1, (1 << 64) - 1):
                check(occ, ref(blocks), dyn, 128, bad_dyn)
                expect(blocks.value, 0, f"occupancy blocks for {bad_dyn}")
            check(occ, ref(blocks), dyn, 2048, 0)
            expect(blocks.value, 0, "occupancy blocks above max threads per block")
            check(occ, ref(blocks), dyn, 0, 0, expected=INVALID_VALUE)
            check(occ_flags, ref(blocks), dyn, 128, SLM_CAPACITY + 1, 1)
            expect(blocks.value, 0, "WithFlags over-limit blocks == 0")
            check(avail_fn, None, dyn, 128, 0, expected=INVALID_VALUE)
            check(set_attr, dyn, MAX_DYNAMIC_SLM, 8192)
            check(occ, ref(blocks), dyn, 128, 8192)
            expect_true(blocks.value > 0, "blocks at configured cap > 0")
            check(occ, ref(blocks), dyn, 128, 8193)
            expect(blocks.value, 0, "blocks above configured cap == 0")

        with ExitStack() as stack:
            stat = load_function(driver, stack, STATIC_PTX, b"k_static")
            expect(avail_of(stat), SLM_CAPACITY - STATIC_16K, "16K static kernel default available dynamic SLM")

        with ExitStack() as stack:
            lazy_fn = load_function(driver, stack, LAZY_DYN_PTX, b"k_dyn")
            expect(avail_of(lazy_fn), SLM_CAPACITY, "unlaunched lazy fn available dynamic SLM")

        with ExitStack() as stack:
            stub = runtime_stub(runtime, stack, DYN_PTX, b"k_dyn")
            fn = H()
            check(bind(runtime, "cudaGetFuncBySymbol", I, P(H), H), ref(fn), stub)
            check(set_rt, stub, MAX_DYNAMIC_SLM, 8192)
            b_drv, b_rt = I(), I()
            check(occ, ref(b_drv), fn, 128, 4096)
            check(rt_occ, ref(b_rt), stub, 128, 4096)
            expect(b_rt.value, b_drv.value, "runtime vs driver occupancy")
            check(rt_occ, ref(b_rt), stub, 128, 8193)
            expect(b_rt.value, 0, "runtime occupancy above cap")
        return f"available SLM: default 65536, static16K {SLM_CAPACITY - STATIC_16K}, lazy 65536; 4096 B -> {base_blocks} blocks; over-limit/SIZE_MAX -> 0"

    @case("cuLaunchKernel SLM precheck, error passthrough, map_core_err")
    def _():
        with ExitStack() as stack:
            fn = load_function(driver, stack, DYN_PTX, b"k_dyn")
            ptr, vals = Q(), (U * 32)()
            check(driver.cuMemAlloc_v2, ref(ptr), C.sizeof(vals))
            stack.callback(check, driver.cuMemFree_v2, ptr)
            args = launch_args(ptr, 4096)
            check(driver.cuLaunchKernel, fn, 1, 1, 1, 32, 1, 1, 4096, None, args, None)
            check(driver.cuCtxSynchronize)
            check(driver.cuMemcpyDtoH_v2, vals, ptr, C.sizeof(vals))
            expect(list(vals), dyn_expected(1, 32), "4096 B GPU execution output")
            expect(property_value(get_attr, fn, STATIC_SLM), 0, "static SLM unchanged after dynamic launch")

            for bad in (65537, 69632, 0xFFFFFFFF):
                reset_output(driver, ptr, vals)
                check(driver.cuLaunchKernel, fn, 1, 1, 1, 32, 1, 1, bad, None, args, None,
                      expected=INVALID_VALUE)
                assert_untouched(driver, ptr, vals, f"{bad} B launch on 0-static kernel")

            reset_output(driver, ptr, vals)
            big_block_rc = driver.cuLaunchKernel(fn, 1, 1, 1, 2048, 1, 1, 0, None, args, None)
            expect_in(big_block_rc, (INVALID_VALUE, LAUNCH_OUT_OF_RESOURCES), "blockDim=2048 passthrough code")
            assert big_block_rc not in (LAUNCH_FAILED, UNKNOWN), big_block_rc
            check(driver.cuCtxSynchronize)
            assert_untouched(driver, ptr, vals, "invalid blockDim launch")
            check(driver.cuLaunchKernel, fn, 0, 1, 1, 32, 1, 1, 0, None, args, None, expected=INVALID_VALUE)

            ok_ptr = Q()
            check(driver.cuMemAlloc_v2, ref(ok_ptr), 1024)
            check(driver.cuMemFree_v2, ok_ptr)
            huge_ptr = Q(12345)
            oom_rc = driver.cuMemAlloc_v2(ref(huge_ptr), 1 << 40)
            expect_in(oom_rc, (INVALID_VALUE, OUT_OF_MEMORY), "1 TiB cuMemAlloc error passthrough")
            expect(oom_rc != UNKNOWN, True, "OOM not mapped to UNKNOWN(999)")
            expect(huge_ptr.value, 12345, "failed alloc leaves pointer untouched")
        return f"4096 B launch output=expected; 65537/69632/UINT_MAX smem -> 1 (no exec); blockDim=2048 -> {big_block_rc} (not 719/999); 1 TiB alloc -> {oom_rc} (not 999)"

    @case("graph capture kernel node shared_mem_bytes and launch")
    def _():
        stream_create = bind(driver, "cuStreamCreate", I, P(H), U)
        stream_destroy = bind(driver, "cuStreamDestroy_v2", I, H)
        stream_sync = bind(driver, "cuStreamSynchronize", I, H)
        begin_cap = bind(driver, "cuStreamBeginCapture_v2", I, H, I)
        end_cap = bind(driver, "cuStreamEndCapture", I, H, P(H))
        is_cap = bind(driver, "cuStreamIsCapturing", I, H, P(I))
        graph_get_nodes = bind(driver, "cuGraphGetNodes", I, H, P(H), P(Z))
        node_type_fn = bind(driver, "cuGraphNodeGetType", I, H, P(I))
        inst = bind(driver, "cuGraphInstantiateWithFlags", I, P(H), H, U)
        glaunch = bind(driver, "cuGraphLaunch", I, H, H)
        gexec_destroy = bind(driver, "cuGraphExecDestroy", I, H)
        gdestroy = bind(driver, "cuGraphDestroy", I, H)

        with ExitStack() as stack:
            fn = load_function(driver, stack, DYN_PTX, b"k_dyn")
            check(set_attr, fn, MAX_DYNAMIC_SLM, 8192)
            ptr, vals = Q(), (U * 64)()
            check(driver.cuMemAlloc_v2, ref(ptr), C.sizeof(vals))
            stack.callback(check, driver.cuMemFree_v2, ptr)
            s = H()
            check(stream_create, ref(s), 1)
            stack.callback(check, stream_destroy, s)

            reset_output(driver, ptr, vals)
            check(begin_cap, s, 0)
            status = I()
            check(is_cap, s, ref(status))
            expect(status.value, 1, "stream capturing active")
            args = launch_args(ptr, 4096)
            check(driver.cuLaunchKernel, fn, 2, 1, 1, 32, 1, 1, 4096, s, args, None)
            check(driver.cuLaunchKernel, fn, 2, 1, 1, 32, 1, 1, 65537, s, args, None,
                  expected=INVALID_VALUE)
            graph = H()
            check(end_cap, s, ref(graph))
            stack.callback(check, gdestroy, graph)
            check(is_cap, s, ref(status))
            expect(status.value, 0, "capture ended")

            count = Z()
            check(graph_get_nodes, graph, None, ref(count))
            expect(count.value, 1, "only valid kernel node recorded")
            nodes = (H * 1)()
            check(graph_get_nodes, graph, nodes, ref(count))
            ntype = I(-1)
            check(node_type_fn, nodes[0], ref(ntype))
            expect(ntype.value, 0, "CU_GRAPH_NODE_TYPE_KERNEL")
            assert_untouched(driver, ptr, vals, "capture must not execute kernel inline")

            gexec = H()
            check(inst, ref(gexec), graph, 0)
            stack.callback(check, gexec_destroy, gexec)
            for _ in range(2):
                check(glaunch, gexec, s)
                check(stream_sync, s)
                check(driver.cuMemcpyDtoH_v2, vals, ptr, C.sizeof(vals))
                expect(list(vals), dyn_expected(2, 32), "graph replay output with 4096 B dynamic SLM")
                reset_output(driver, ptr, vals)
        return "captured kernel node count=1/type=0, over-limit 65537 capture rejected (rc=1), replayed twice on GPU with exact 4096 B SLM results"

    failures, passed = [], []
    for label, test in cases:
        try:
            details = test()
        except Exception as error:
            failures.append(label)
            print(f"FAIL {label}: {type(error).__name__}: {error}", flush=True)
        else:
            passed.append(label)
            print(f"PASS {label}: {details}", flush=True)
    print(f"SLM summary: {len(passed)} PASS, {len(failures)} FAIL", flush=True)
    if failures:
        print("Failed cases:", ", ".join(failures), flush=True)
    return 1 if failures else 0


SENTINEL = 0xDEADBEEF


def expect_true(cond, label):
    if not cond:
        raise AssertionError(label)


def dyn_expected(grid, block):
    out = []
    for b in range(grid):
        for t in range(block):
            out.append(b * 128 + ((t + 1) % block) + 10000)
    return out


def mix_expected(grid, block):
    out = []
    for b in range(grid):
        for t in range(block):
            tn = (t + 1) % block
            out.extend((b * 128 + tn + 7000, b * 128 + tn + 50000))
    return out


def launch_args(ptr, span_bytes):
    span = U(span_bytes)
    args = (H * 2)(C.addressof(ptr), C.addressof(span))
    args._keepalive = span
    return args


def reset_output(driver, ptr, vals):
    host = (U * len(vals))(*([SENTINEL] * len(vals)))
    check(driver.cuMemcpyHtoD_v2, ptr, host, C.sizeof(host))
    check(driver.cuCtxSynchronize)


def assert_untouched(driver, ptr, vals, label):
    check(driver.cuCtxSynchronize)
    got = (U * len(vals))()
    check(driver.cuMemcpyDtoH_v2, got, ptr, C.sizeof(got))
    for i, v in enumerate(got):
        if v != SENTINEL:
            raise AssertionError(f"{label}: output[{i}] written ({v:#x}), expected untouched sentinel")


def run_isolated():
    for folder in ("tmp", "ptx-cache", "sycl-cache", "neo-cache", "localappdata", "appdata"):
        (BUILD / folder).mkdir(parents=True, exist_ok=True)
    child = {name: os.environ[name] for name in ("SystemRoot", "SystemDrive", "WINDIR") if name in os.environ}
    path = [BIN, *(ONEAPI / component / "latest" / "bin" for component in
                   ("compiler", "umf", "tcm", "mkl", "dnnl", "tbb", "ocloc")),
            Path(child["SystemRoot"]) / "System32"]
    child.update(PATH=os.pathsep.join(map(str, path)), TEMP=str(BUILD / "tmp"), TMP=str(BUILD / "tmp"),
                 LOCALAPPDATA=str(BUILD / "localappdata"), APPDATA=str(BUILD / "appdata"),
                 CUDA_A770_CACHE_DIR=str(BUILD / "ptx-cache"), SYCL_CACHE_DIR=str(BUILD / "sycl-cache"),
                 NEO_CACHE_DIR=str(BUILD / "neo-cache"), PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-u", str(Path(__file__).resolve()), "--child"],
                          cwd=BIN, env=child, check=False).returncode


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        sys.exit(run_tests())
    try:
        sys.exit(run_isolated())
    except (AssertionError, OSError) as exc:
        print(f"FAIL setup or cleanup: {exc}", file=sys.stderr, flush=True)
        sys.exit(1)
