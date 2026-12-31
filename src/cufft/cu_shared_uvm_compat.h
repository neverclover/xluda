#pragma once

// Internal shared-USM allocation compatibility helper for CuPy runtime callers.
// On WDDM Level Zero, device-only USM allocations (zeMemAllocDevice) return GPU
// virtual addresses with bit 63 set (e.g. 0xffffb802...). CuPy stores pointers in
// signed intptr_t (BaseMemory.ptr / runtime.malloc) and passes .data.ptr from pure
// Python code to Cython size_t parameters, which rejects negative Python ints with
// OverflowError. CuPy's runtime module embeds cudart_static, which caches resolved
// nvcuda driver entry points in its .data section. We redirect only those cached
// cuMemAlloc/cuMemAlloc_v2 and cuPointerGetAttributes slots inside CuPy's runtime
// module to unified shared USM allocations (a770_malloc_shared), whose addresses
// are canonical host pointers (bit 63 clear) accessible to both GPU and CPU.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <tlhelp32.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cwchar>
#include <mutex>

#include "cuda_a770/a770_core_abi.h"

namespace a770_cu_uvm_compat {

using cu_mem_alloc_sig = int (*)(uint64_t*, size_t);
using cu_ptr_get_attrs_sig = int (*)(unsigned int, int*, void**, uint64_t);

inline cu_mem_alloc_sig orig_cu_mem_alloc() {
    static cu_mem_alloc_sig fn = []() -> cu_mem_alloc_sig {
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        return h ? reinterpret_cast<cu_mem_alloc_sig>(GetProcAddress(h, "cuMemAlloc_v2")) : nullptr;
    }();
    return fn;
}

inline cu_ptr_get_attrs_sig orig_cu_ptr_get_attrs() {
    static cu_ptr_get_attrs_sig fn = []() -> cu_ptr_get_attrs_sig {
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        return h ? reinterpret_cast<cu_ptr_get_attrs_sig>(GetProcAddress(h, "cuPointerGetAttributes")) : nullptr;
    }();
    return fn;
}

inline int hook_cu_mem_alloc(uint64_t* dptr, size_t size) {
    if (!dptr) return 1; // CUDA_ERROR_INVALID_VALUE
    if (size == 0) {
        *dptr = 0;
        return 0;
    }
    void* p = nullptr;
    int dev = a770_get_current_device();
    if (dev < 0) dev = 0;
    int rc = a770_malloc_shared(dev, size, &p);
    if (rc == 0 && p && ((reinterpret_cast<uintptr_t>(p) >> 63) == 0)) {
        *dptr = reinterpret_cast<uint64_t>(p);
        return 0;
    }
    if (p) a770_free(p);
    cu_mem_alloc_sig orig = orig_cu_mem_alloc();
    return orig ? orig(dptr, size) : 3; // CUDA_ERROR_NOT_INITIALIZED
}

inline int hook_cu_pointer_get_attributes(
    unsigned int num_attributes, int* attributes, void** data, uint64_t ptr) {
    cu_ptr_get_attrs_sig orig = orig_cu_ptr_get_attrs();
    if (!orig) return 1;
    int rc = orig(num_attributes, attributes, data, ptr);
    if (rc == 0 && attributes && data) {
        for (unsigned int i = 0; i < num_attributes; ++i) {
            // CUDA 12 cudart_static maps MEMORY_TYPE 1/2 (+ IS_MANAGED) to
            // cudaMemoryTypeHost/Device/Managed and rejects CU_MEMORYTYPE_UNIFIED(4).
            if (attributes[i] == 2 && data[i]) {
                int* mtype = static_cast<int*>(data[i]);
                if (*mtype == 4) *mtype = 2; // CU_MEMORYTYPE_DEVICE
            }
        }
    }
    return rc;
}

struct PyApi {
    using gil_ensure_fn = int (__cdecl*)();
    using gil_release_fn = void (__cdecl*)(int);
    using import_mod_fn = void* (__cdecl*)(const char*);
    using get_attr_fn = void* (__cdecl*)(void*, const char*);
    using call0_fn = void* (__cdecl*)(void*);
    using decref_fn = void (__cdecl*)(void*);
    using err_clear_fn = void (__cdecl*)();

    gil_ensure_fn ensure_gil = nullptr;
    gil_release_fn release_gil = nullptr;
    import_mod_fn import_mod = nullptr;
    get_attr_fn get_attr = nullptr;
    call0_fn call0 = nullptr;
    decref_fn decref = nullptr;
    err_clear_fn err_clear = nullptr;
    bool ok = false;
};

inline void* find_cupy_runtime_base() {
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, GetCurrentProcessId());
    if (snap == INVALID_HANDLE_VALUE) return nullptr;
    MODULEENTRY32W me{};
    me.dwSize = sizeof(me);
    void* found = nullptr;
    if (Module32FirstW(snap, &me)) {
        do {
            if (std::wcsstr(me.szExePath, L"cupy_backends") &&
                std::wcsstr(me.szExePath, L"cuda\\api\\runtime") &&
                std::wcsstr(me.szExePath, L".pyd")) {
                found = reinterpret_cast<void*>(me.modBaseAddr);
                break;
            }
        } while (Module32NextW(snap, &me));
    }
    CloseHandle(snap);
    return found;
}

inline HMODULE find_python_dll() {
    const char* candidates[] = {
        "python313.dll", "python312.dll", "python311.dll", "python310.dll",
        "python39.dll", "python38.dll", "python37.dll"
    };
    for (const char* name : candidates) {
        HMODULE h = GetModuleHandleA(name);
        if (h) return h;
    }
    HANDLE snap = CreateToolhelp32Snapshot(TH32CS_SNAPMODULE | TH32CS_SNAPMODULE32, GetCurrentProcessId());
    if (snap == INVALID_HANDLE_VALUE) return nullptr;
    MODULEENTRY32W me{};
    me.dwSize = sizeof(me);
    HMODULE found = nullptr;
    if (Module32FirstW(snap, &me)) {
        do {
            const wchar_t* m = me.szModule;
            if (_wcsnicmp(m, L"python3", 7) == 0 && m[7] >= L'0' && m[7] <= L'9') {
                found = reinterpret_cast<HMODULE>(me.hModule);
                break;
            }
        } while (Module32NextW(snap, &me));
    }
    CloseHandle(snap);
    return found;
}

inline const PyApi& py_api() {
    static PyApi api = []() -> PyApi {
        PyApi a{};
        HMODULE py = find_python_dll();
        if (!py) return a;
        a.ensure_gil = reinterpret_cast<PyApi::gil_ensure_fn>(GetProcAddress(py, "PyGILState_Ensure"));
        a.release_gil = reinterpret_cast<PyApi::gil_release_fn>(GetProcAddress(py, "PyGILState_Release"));
        a.import_mod = reinterpret_cast<PyApi::import_mod_fn>(GetProcAddress(py, "PyImport_ImportModule"));
        a.get_attr = reinterpret_cast<PyApi::get_attr_fn>(GetProcAddress(py, "PyObject_GetAttrString"));
        a.call0 = reinterpret_cast<PyApi::call0_fn>(GetProcAddress(py, "PyObject_CallNoArgs"));
        a.decref = reinterpret_cast<PyApi::decref_fn>(GetProcAddress(py, "Py_DecRef"));
        a.err_clear = reinterpret_cast<PyApi::err_clear_fn>(GetProcAddress(py, "PyErr_Clear"));
        a.ok = a.ensure_gil && a.release_gil && a.import_mod && a.get_attr && a.call0 && a.decref;
        return a;
    }();
    return api;
}

inline void warm_cudart_static_table() {
    const PyApi& py = py_api();
    if (!py.ok) return;
    int gil = py.ensure_gil();
    void* mod = py.import_mod("cupy_backends.cuda.api.runtime");
    void* fn = mod ? py.get_attr(mod, "memGetInfo") : nullptr;
    void* res = fn ? py.call0(fn) : nullptr;
    if (fn) py.decref(fn);
    if (mod) py.decref(mod);
    if (!res && py.err_clear) py.err_clear();
    if (res) py.decref(res);
    py.release_gil(gil);
}

inline void disable_cupy_pool_and_release() {
    const PyApi& py = py_api();
    if (!py.ok) return;
    int gil = py.ensure_gil();
    void* cmod = py.import_mod("cupy.cuda");
    if (cmod) {
        // Release existing free pool chunks via public API (best effort).
        void* get_alloc = py.get_attr(cmod, "get_allocator");
        void* alloc = get_alloc ? py.call0(get_alloc) : nullptr;
        void* pool = alloc ? py.get_attr(alloc, "__self__") : nullptr;
        void* fn = pool ? py.get_attr(pool, "free_all_blocks") : nullptr;
        void* res = fn ? py.call0(fn) : nullptr;
        if (fn) py.decref(fn);
        if (pool) py.decref(pool);
        if (alloc) py.decref(alloc);
        if (get_alloc) py.decref(get_alloc);
        if (!res && py.err_clear) py.err_clear();
        if (res) py.decref(res);

        // Use CuPy's documented non-pooled raw allocator (set_allocator(None), default arg None).
        // Memory(size) then calls runtime.malloc -> our patched cuMemAlloc slot (shared USM), and
        // Memory.__dealloc__ calls runtime.free -> a770_free. No cached high-VA pool fragments remain.
        void* set_alloc = py.get_attr(cmod, "set_allocator");
        void* sres = set_alloc ? py.call0(set_alloc) : nullptr;
        if (set_alloc) py.decref(set_alloc);
        if (!sres && py.err_clear) py.err_clear();
        if (sres) py.decref(sres);
    }
    py.release_gil(gil);
}

inline bool write_slot(uintptr_t slot_addr, uintptr_t new_value) {
    DWORD old_prot = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(slot_addr), sizeof(uintptr_t), PAGE_EXECUTE_READWRITE, &old_prot)) {
        return false;
    }
    uintptr_t cur = 0;
    std::memcpy(&cur, reinterpret_cast<const void*>(slot_addr), sizeof(cur));
    bool ok = true;
    if (cur != new_value) {
        std::memcpy(reinterpret_cast<void*>(slot_addr), &new_value, sizeof(new_value));
    }
    DWORD tmp = 0;
    if (!VirtualProtect(reinterpret_cast<void*>(slot_addr), sizeof(uintptr_t), old_prot, &tmp)) {
        ok = false;
    }
    return ok;
}

inline bool is_sibling_hook_ptr(uintptr_t val) {
    if (!val) return false;
    HMODULE hm = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            reinterpret_cast<LPCSTR>(val), &hm) || !hm) {
        return false;
    }
    wchar_t path[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(hm, path, MAX_PATH);
    if (!n || n >= MAX_PATH) return false;
    const wchar_t* base = std::wcsrchr(path, L'\\');
    base = base ? base + 1 : path;
    return _wcsicmp(base, L"cublas64_12.dll") == 0 ||
           _wcsicmp(base, L"cublas64_11.dll") == 0 ||
           _wcsicmp(base, L"cublas64_13.dll") == 0 ||
           _wcsicmp(base, L"curand64_10.dll") == 0 ||
           _wcsicmp(base, L"cusparse64_12.dll") == 0 ||
           _wcsicmp(base, L"cusparse64_11.dll") == 0 ||
           _wcsicmp(base, L"cusolver64_11.dll") == 0 ||
           _wcsicmp(base, L"cusolver64_10.dll") == 0;
}

inline int scan_slots(uintptr_t runtime_base, uintptr_t orig_alloc_v2, uintptr_t orig_alloc,
                      uintptr_t orig_ptr_attrs, bool do_patch, int& patched_alloc) {
    const auto* dos = reinterpret_cast<const IMAGE_DOS_HEADER*>(runtime_base);
    if (dos->e_magic != IMAGE_DOS_SIGNATURE) return 0;
    const auto* nt = reinterpret_cast<const IMAGE_NT_HEADERS64*>(runtime_base + dos->e_lfanew);
    if (nt->Signature != IMAGE_NT_SIGNATURE) return 0;
    const IMAGE_SECTION_HEADER* sec = IMAGE_FIRST_SECTION(nt);
    int found_orig = 0;
    patched_alloc = 0;
    bool found_hook = false;
    const uintptr_t hook_alloc = reinterpret_cast<uintptr_t>(&hook_cu_mem_alloc);
    const uintptr_t hook_attrs = reinterpret_cast<uintptr_t>(&hook_cu_pointer_get_attributes);
    for (unsigned short i = 0; i < nt->FileHeader.NumberOfSections; ++i) {
        if (std::memcmp(sec[i].Name, ".data", 5) != 0) continue;
        const uintptr_t begin = runtime_base + sec[i].VirtualAddress;
        size_t size = sec[i].Misc.VirtualSize ? sec[i].Misc.VirtualSize : sec[i].SizeOfRawData;
        for (size_t off = 0; off + sizeof(uintptr_t) <= size; off += sizeof(uintptr_t)) {
            uintptr_t val = 0;
            std::memcpy(&val, reinterpret_cast<const void*>(begin + off), sizeof(val));
            if (val == orig_alloc_v2 || val == orig_alloc) {
                found_orig++;
                if (do_patch && write_slot(begin + off, hook_alloc)) patched_alloc++;
            } else if (val == hook_alloc || is_sibling_hook_ptr(val)) {
                found_hook = true;
            } else if (orig_ptr_attrs && val == orig_ptr_attrs) {
                if (do_patch) write_slot(begin + off, hook_attrs);
            }
        }
    }
    if (patched_alloc > 0) return 1;
    if (found_orig > 0) return 2;
    if (found_hook) return 1;
    return 0;
}

inline void ensure_cupy_runtime_uvm_compat() noexcept {
    static std::atomic<bool> local_done{false};
    static std::atomic<int> attempts{0};
    if (local_done.load(std::memory_order_acquire)) return;
    if (attempts.load(std::memory_order_relaxed) >= 32) return;

    static std::mutex mu; // intra-process, per-DLL only

    try {
        void* runtime_base = find_cupy_runtime_base();
        HMODULE h_nv = GetModuleHandleA("nvcuda.dll");
        if (!runtime_base || !h_nv) return;

        uintptr_t orig_alloc_v2 = reinterpret_cast<uintptr_t>(GetProcAddress(h_nv, "cuMemAlloc_v2"));
        uintptr_t orig_alloc = reinterpret_cast<uintptr_t>(GetProcAddress(h_nv, "cuMemAlloc"));
        uintptr_t orig_attrs = reinterpret_cast<uintptr_t>(GetProcAddress(h_nv, "cuPointerGetAttributes"));
        uintptr_t base_addr = reinterpret_cast<uintptr_t>(runtime_base);

        int pa = 0;
        int st = 0;
        {
            std::lock_guard<std::mutex> lk(mu);
            st = scan_slots(base_addr, orig_alloc_v2, orig_alloc, orig_attrs, false, pa);
        }
        if (st == 0) {
            // Warm cudart_static's lazy driver table outside the mutex (calls Python).
            warm_cudart_static_table();
            attempts.fetch_add(1, std::memory_order_relaxed);
        }

        bool became_done = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (local_done.load(std::memory_order_acquire)) return;
            pa = 0;
            st = scan_slots(base_addr, orig_alloc_v2, orig_alloc, orig_attrs, true, pa);
            if (st == 1 || pa > 0) {
                local_done.store(true, std::memory_order_release);
                became_done = true;
            }
        }
        if (became_done) {
            // Disable CuPy pool reuse of legacy high-VA blocks and release cached free blocks (outside lock).
            disable_cupy_pool_and_release();
        }
    } catch (...) {
    }
}

} // namespace a770_cu_uvm_compat
