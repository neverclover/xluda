#include "cuda_a770/a770_layerb_l0.h"

#include <level_zero/ze_api.h>
#include <windows.h>

#include <atomic>
#include <cstdarg>
#include <string>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

thread_local char g_err_msg[512] = {0};
thread_local uint32_t g_last_l0_rc = 0u;

std::atomic<uint64_t> g_stat_imm{0};
std::atomic<uint64_t> g_stat_ring{0};
std::atomic<uint64_t> g_stat_err{0};
std::atomic<uint64_t> g_stat_created{0};
std::atomic<uint64_t> g_stat_destroyed{0};

using FnGetContext = void (*)(void* qptr, void* ctx_sret);
using FnCtxGetNative = uint64_t (*)(void* ctx_obj);
using FnQueueGetNative = uint64_t (*)(void* qptr, int32_t* is_imm_out);
using FnQueueProd = void (*)(void* qptr);

struct Sycl8Api {
    HMODULE dll = nullptr;
    FnGetContext get_context = nullptr;
    FnCtxGetNative ctx_native = nullptr;
    FnQueueGetNative q_native = nullptr;
    FnQueueProd prod = nullptr;
};

Sycl8Api g_sycl8;
std::mutex g_init_mu;

void set_err(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(g_err_msg, sizeof(g_err_msg), fmt, ap);
    va_end(ap);
}

int fail_l0(const char* where, ze_result_t rc) {
    g_last_l0_rc = static_cast<uint32_t>(rc);
    ++g_stat_err;
    set_err("%s failed: ze_result_t=0x%08x", where, static_cast<uint32_t>(rc));
    return A770_LB_ERR_L0;
}

int fail_code(int code, const char* msg) {
    ++g_stat_err;
    set_err("%s", msg);
    return code;
}

int ensure_sycl8() {
    if (g_sycl8.prod) {
        return A770_LB_OK;
    }
    std::lock_guard<std::mutex> lk(g_init_mu);
    if (g_sycl8.prod) {
        return A770_LB_OK;
    }
    HMODULE h = GetModuleHandleW(L"sycl8.dll");
    if (!h) {
        h = LoadLibraryExW(L"sycl8.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS | LOAD_LIBRARY_SEARCH_USER_DIRS);
    }
    if (!h) {
        return fail_code(A770_LB_ERR_SYCL8_EXPORT, "sycl8.dll module handle not available");
    }
    auto p_ctx = reinterpret_cast<FnGetContext>(GetProcAddress(h, "?get_context@queue@_V1@sycl@@QEBA?AVcontext@23@XZ"));
    auto p_cnat = reinterpret_cast<FnCtxGetNative>(GetProcAddress(h, "?getNative@context@_V1@sycl@@AEBA_KXZ"));
    auto p_qnat = reinterpret_cast<FnQueueGetNative>(GetProcAddress(h, "?getNative@queue@_V1@sycl@@QEBA_KAEAH@Z"));
    auto p_prod = reinterpret_cast<FnQueueProd>(GetProcAddress(h, "?ext_oneapi_prod@queue@_V1@sycl@@QEAAXXZ"));
    if (!p_ctx || !p_cnat || !p_qnat || !p_prod) {
        return fail_code(A770_LB_ERR_SYCL8_EXPORT, "one or more required sycl8.dll exports missing");
    }
    g_sycl8.dll = h;
    g_sycl8.get_context = p_ctx;
    g_sycl8.ctx_native = p_cnat;
    g_sycl8.q_native = p_qnat;
    g_sycl8.prod = p_prod;
    return A770_LB_OK;
}

struct StreamHandleInfo {
    uint64_t ze_ctx = 0;
    uint64_t native_handle = 0;
    int is_imm = 0;
};

int resolve_stream(void* qptr, StreamHandleInfo& out) {
    if (!qptr) {
        return fail_code(A770_LB_ERR_INVALID_ARG, "null sycl_queue pointer");
    }
    int rc_init = ensure_sycl8();
    if (rc_init != A770_LB_OK) {
        return rc_init;
    }
    int32_t is_imm = 0;
    uint64_t nat = g_sycl8.q_native(qptr, &is_imm);
    if (!nat) {
        return fail_code(A770_LB_ERR_INVALID_ARG, "null native stream handle from torch sycl queue");
    }
    alignas(16) unsigned char ctx_buf[128] = {};
    g_sycl8.get_context(qptr, ctx_buf);
    uint64_t ze_ctx = g_sycl8.ctx_native(ctx_buf);
    if (!ze_ctx) {
        return fail_code(A770_LB_ERR_INVALID_ARG, "null ze_context from torch sycl queue");
    }
    out.ze_ctx = ze_ctx;
    out.native_handle = nat;
    out.is_imm = (is_imm != 0) ? 1 : 0;
    return A770_LB_OK;
}

struct CommandListPool {
    ze_context_handle_t ze_ctx = nullptr;
    ze_device_handle_t ze_dev = nullptr;
    ze_command_queue_handle_t queue = nullptr;
    std::vector<ze_command_list_handle_t> cls;
    std::vector<ze_fence_handle_t> fences;
    std::vector<bool> busy;
    size_t cur = 0;
    bool ready = false;
};

constexpr size_t kRingSlots = 32;
std::mutex g_pool_mu;
std::vector<CommandListPool*> g_pools;

CommandListPool* get_or_create_pool(ze_context_handle_t ze_ctx, ze_device_handle_t ze_dev, ze_command_queue_handle_t queue) {
    std::lock_guard<std::mutex> lk(g_pool_mu);
    for (auto* p : g_pools) {
        if (p->ze_ctx == ze_ctx && p->ze_dev == ze_dev && p->queue == queue) {
            return p;
        }
    }
    auto* p = new CommandListPool();
    p->ze_ctx = ze_ctx;
    p->ze_dev = ze_dev;
    p->queue = queue;
    p->cls.resize(kRingSlots, nullptr);
    p->fences.resize(kRingSlots, nullptr);
    p->busy.assign(kRingSlots, false);

    ze_command_list_desc_t cd = {};
    cd.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    cd.commandQueueGroupOrdinal = 0;
    cd.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    for (size_t i = 0; i < kRingSlots; ++i) {
        ze_result_t rc = zeCommandListCreate(ze_ctx, ze_dev, &cd, &p->cls[i]);
        if (rc != ZE_RESULT_SUCCESS || !p->cls[i]) {
            for (size_t j = 0; j < i; ++j) {
                if (p->fences[j]) zeFenceDestroy(p->fences[j]);
                if (p->cls[j]) zeCommandListDestroy(p->cls[j]);
            }
            delete p;
            fail_l0("zeCommandListCreate (need explicit device)", rc);
            return nullptr;
        }
        ze_fence_desc_t fd = {};
        fd.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
        fd.flags = 0;
        ze_result_t frc = zeFenceCreate(queue, &fd, &p->fences[i]);
        if (frc != ZE_RESULT_SUCCESS || !p->fences[i]) {
            for (size_t j = 0; j <= i; ++j) {
                if (p->cls[j]) zeCommandListDestroy(p->cls[j]);
                if (j < i && p->fences[j]) zeFenceDestroy(p->fences[j]);
            }
            delete p;
            fail_l0("zeFenceCreate", frc);
            return nullptr;
        }
    }
    p->ready = true;
    g_pools.push_back(p);
    return p;
}

struct LBKernelData {
    ze_context_handle_t ze_ctx = nullptr;
    ze_device_handle_t ze_dev = nullptr;
    ze_module_handle_t mod = nullptr;
    ze_kernel_handle_t hk = nullptr;
    uint32_t num_args = 0;
    uint32_t bx = 0;
    uint32_t local_mem = 0;
    uint32_t private_mem = 0;
    uint32_t spill_mem = 0;
    uint32_t sizes[A770_LB_MAX_ARGS] = {};
    uint32_t offsets[A770_LB_MAX_ARGS] = {};
    void* arg_ptrs[A770_LB_MAX_ARGS] = {};
    alignas(64) unsigned char arg_storage[2048] = {};
};

}  // namespace

A770_LB_API int a770_lb_runtime_check(void) {
    return ensure_sycl8();
}

A770_LB_API const char* a770_lb_get_last_error(void) {
    return g_err_msg;
}

A770_LB_API uint32_t a770_lb_last_l0_result(void) {
    return g_last_l0_rc;
}

A770_LB_API a770_lb_kernel_t a770_lb_create_kernel(
    uint64_t ze_ctx_u64,
    uint64_t ze_dev_u64,
    const void* module_bytes,
    size_t module_size,
    const char* entry_name_or_null,
    const uint32_t* arg_sizes,
    uint32_t num_args,
    uint32_t group_size_x,
    int* out_status) {
    auto set_st = [&](int st) { if (out_status) *out_status = st; };
    if (!ze_ctx_u64 || !module_bytes || !module_size || !arg_sizes) {
        set_st(fail_code(A770_LB_ERR_INVALID_ARG, "invalid create_kernel argument"));
        return nullptr;
    }
    if (group_size_x == 0 || group_size_x > 128) {
        set_st(fail_code(A770_LB_ERR_GROUP_SIZE, "group_size_x must be in [1,128] for DG2 ESIMD kernels"));
        return nullptr;
    }
    if (num_args == 0 || num_args > A770_LB_MAX_ARGS) {
        set_st(fail_code(A770_LB_ERR_TOO_MANY_ARGS, "num_args must be in [1,64]"));
        return nullptr;
    }

    ze_context_handle_t ze_ctx = reinterpret_cast<ze_context_handle_t>(ze_ctx_u64);
    ze_device_handle_t ze_dev = reinterpret_cast<ze_device_handle_t>(ze_dev_u64);
    if (!ze_dev) {
        ze_dev = nullptr;
    }

    ze_module_desc_t md = {};
    md.stype = ZE_STRUCTURE_TYPE_MODULE_DESC;
    md.format = ZE_MODULE_FORMAT_NATIVE;
    md.inputSize = module_size;
    md.pInputModule = static_cast<const uint8_t*>(module_bytes);
    ze_module_handle_t mod = nullptr;
    ze_result_t rc = zeModuleCreate(ze_ctx, ze_dev, &md, &mod, nullptr);
    if (rc != ZE_RESULT_SUCCESS || !mod) {
        set_st(fail_l0("zeModuleCreate", rc));
        return nullptr;
    }

    std::string chosen_name;
    if (entry_name_or_null && entry_name_or_null[0]) {
        chosen_name = entry_name_or_null;
    } else {
        uint32_t cnt = 0;
        zeModuleGetKernelNames(mod, &cnt, nullptr);
        if (cnt == 0) {
            zeModuleDestroy(mod);
            set_st(fail_code(A770_LB_ERR_ENTRY_NOT_FOUND, "module exports zero kernel names"));
            return nullptr;
        }
        std::vector<const char*> names(cnt, nullptr);
        zeModuleGetKernelNames(mod, &cnt, names.data());
        for (uint32_t i = 0; i < cnt; ++i) {
            if (names[i] && names[i][0] == '_' && names[i][1] == 'Z') {
                chosen_name = names[i];
                break;
            }
        }
        if (chosen_name.empty() && names[0]) {
            chosen_name = names[0];
        }
    }
    if (chosen_name.empty()) {
        zeModuleDestroy(mod);
        set_st(fail_code(A770_LB_ERR_ENTRY_NOT_FOUND, "no kernel entry point name resolved"));
        return nullptr;
    }

    ze_kernel_desc_t kd = {};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = chosen_name.c_str();
    ze_kernel_handle_t hk = nullptr;
    rc = zeKernelCreate(mod, &kd, &hk);
    if (rc != ZE_RESULT_SUCCESS || !hk) {
        zeModuleDestroy(mod);
        set_st(fail_l0("zeKernelCreate", rc));
        return nullptr;
    }

    ze_kernel_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    rc = zeKernelGetProperties(hk, &props);
    if (rc != ZE_RESULT_SUCCESS) {
        zeKernelDestroy(hk);
        zeModuleDestroy(mod);
        set_st(fail_l0("zeKernelGetProperties", rc));
        return nullptr;
    }
    if (props.numKernelArgs != num_args) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "kernel '%s' numKernelArgs=%u != expected %u (ABI mismatch refused)",
                      chosen_name.c_str(), props.numKernelArgs, num_args);
        zeKernelDestroy(hk);
        zeModuleDestroy(mod);
        set_st(fail_code(A770_LB_ERR_ARG_COUNT_MISMATCH, buf));
        return nullptr;
    }
    rc = zeKernelSetGroupSize(hk, group_size_x, 1, 1);
    if (rc != ZE_RESULT_SUCCESS) {
        zeKernelDestroy(hk);
        zeModuleDestroy(mod);
        set_st(fail_l0("zeKernelSetGroupSize", rc));
        return nullptr;
    }

    auto* k = new LBKernelData();
    k->ze_ctx = ze_ctx;
    k->ze_dev = ze_dev;
    k->mod = mod;
    k->hk = hk;
    k->num_args = num_args;
    k->bx = group_size_x;
    k->local_mem = props.localMemSize;
    k->private_mem = props.privateMemSize;
    k->spill_mem = props.spillMemSize;

    size_t cur_off = 0;
    for (uint32_t i = 0; i < num_args; ++i) {
        uint32_t sz = arg_sizes[i];
        if (sz == 0 || sz > 256) {
            zeKernelDestroy(hk);
            zeModuleDestroy(mod);
            delete k;
            set_st(fail_code(A770_LB_ERR_LAYOUT, "invalid argument byte size in layout"));
            return nullptr;
        }
        size_t align = sz < 8 ? sz : 8;
        if ((align & (align - 1)) != 0) {
            align = 8;
        }
        cur_off = (cur_off + align - 1) & ~(align - 1);
        if (cur_off + sz > sizeof(k->arg_storage)) {
            zeKernelDestroy(hk);
            zeModuleDestroy(mod);
            delete k;
            set_st(fail_code(A770_LB_ERR_LAYOUT, "argument staging buffer overflow"));
            return nullptr;
        }
        k->sizes[i] = sz;
        k->offsets[i] = static_cast<uint32_t>(cur_off);
        k->arg_ptrs[i] = k->arg_storage + cur_off;
        cur_off += sz;
    }

    ++g_stat_created;
    set_st(A770_LB_OK);
    g_err_msg[0] = '\0';
    return reinterpret_cast<a770_lb_kernel_t>(k);
}

A770_LB_API void a770_lb_destroy_kernel(a770_lb_kernel_t kernel) {
    if (!kernel) {
        return;
    }
    auto* k = reinterpret_cast<LBKernelData*>(kernel);
    if (k->hk) zeKernelDestroy(k->hk);
    if (k->mod) zeModuleDestroy(k->mod);
    delete k;
    ++g_stat_destroyed;
}

A770_LB_API void* a770_lb_arg_storage(a770_lb_kernel_t kernel) {
    if (!kernel) return nullptr;
    return reinterpret_cast<LBKernelData*>(kernel)->arg_storage;
}

A770_LB_API int a770_lb_arg_offset(a770_lb_kernel_t kernel, uint32_t index, uint32_t* out_offset) {
    if (!kernel || !out_offset) return A770_LB_ERR_INVALID_ARG;
    auto* k = reinterpret_cast<LBKernelData*>(kernel);
    if (index >= k->num_args) return A770_LB_ERR_INVALID_ARG;
    *out_offset = k->offsets[index];
    return A770_LB_OK;
}

A770_LB_API uint32_t a770_lb_num_args(a770_lb_kernel_t kernel) {
    if (!kernel) return 0;
    return reinterpret_cast<LBKernelData*>(kernel)->num_args;
}

A770_LB_API uint64_t a770_lb_kernel_properties(a770_lb_kernel_t kernel, uint32_t* local_mem, uint32_t* private_mem, uint32_t* spill_mem) {
    if (!kernel) return 0;
    auto* k = reinterpret_cast<LBKernelData*>(kernel);
    if (local_mem) *local_mem = k->local_mem;
    if (private_mem) *private_mem = k->private_mem;
    if (spill_mem) *spill_mem = k->spill_mem;
    return k->num_args;
}

A770_LB_API int a770_lb_launch(void* sycl_queue_ptr, a770_lb_kernel_t kernel, uint32_t gx) {
    if (!kernel || gx == 0) {
        return fail_code(A770_LB_ERR_INVALID_ARG, "null kernel or zero group count");
    }
    auto* k = reinterpret_cast<LBKernelData*>(kernel);
    StreamHandleInfo si;
    int src = resolve_stream(sycl_queue_ptr, si);
    if (src != A770_LB_OK) {
        return src;
    }
    if (si.ze_ctx != reinterpret_cast<uint64_t>(k->ze_ctx)) {
        char buf[200];
        std::snprintf(buf, sizeof(buf), "stream ze_ctx (0x%llx) != kernel ze_ctx (0x%llx); refusing cross-context launch",
                      static_cast<unsigned long long>(si.ze_ctx), static_cast<unsigned long long>(reinterpret_cast<uint64_t>(k->ze_ctx)));
        return fail_code(A770_LB_ERR_CONTEXT_MISMATCH, buf);
    }

    ze_result_t rc = ZE_RESULT_SUCCESS;
    for (uint32_t i = 0; i < k->num_args; ++i) {
        rc = zeKernelSetArgumentValue(k->hk, i, k->sizes[i], k->arg_ptrs[i]);
        if (rc != ZE_RESULT_SUCCESS) {
            return fail_l0("zeKernelSetArgumentValue", rc);
        }
    }

    g_sycl8.prod(sycl_queue_ptr);
    ze_group_count_t gc = {gx, 1, 1};

    if (si.is_imm == 1) {
        rc = zeCommandListAppendLaunchKernel(reinterpret_cast<ze_command_list_handle_t>(si.native_handle), k->hk, &gc, nullptr, 0, nullptr);
        if (rc != ZE_RESULT_SUCCESS) {
            return fail_l0("zeCommandListAppendLaunchKernel(immediate)", rc);
        }
        ++g_stat_imm;
        return A770_LB_OK;
    }

    auto nat_q = reinterpret_cast<ze_command_queue_handle_t>(si.native_handle);
    auto* pool = get_or_create_pool(k->ze_ctx, k->ze_dev, nat_q);
    if (!pool) {
        ++g_stat_err;
        return A770_LB_ERR_L0;
    }

    size_t s = pool->cur;
    if (pool->busy[s]) {
        rc = zeFenceHostSynchronize(pool->fences[s], UINT64_MAX);
        if (rc != ZE_RESULT_SUCCESS) {
            return fail_l0("zeFenceHostSynchronize(ring slot)", rc);
        }
        rc = zeCommandListReset(pool->cls[s]);
        if (rc != ZE_RESULT_SUCCESS) {
            return fail_l0("zeCommandListReset", rc);
        }
        pool->busy[s] = false;
    }

    ze_command_list_handle_t cl = pool->cls[s];
    rc = zeCommandListAppendLaunchKernel(cl, k->hk, &gc, nullptr, 0, nullptr);
    if (rc != ZE_RESULT_SUCCESS) {
        return fail_l0("zeCommandListAppendLaunchKernel(ring cl)", rc);
    }
    zeFenceReset(pool->fences[s]);
    rc = zeCommandListClose(cl);
    if (rc != ZE_RESULT_SUCCESS) {
        return fail_l0("zeCommandListClose", rc);
    }
    ze_command_list_handle_t cl_arr[1] = {cl};
    rc = zeCommandQueueExecuteCommandLists(nat_q, 1, cl_arr, pool->fences[s]);
    if (rc != ZE_RESULT_SUCCESS) {
        return fail_l0("zeCommandQueueExecuteCommandLists", rc);
    }
    pool->busy[s] = true;
    pool->cur = (s + 1) % kRingSlots;
    ++g_stat_ring;
    return A770_LB_OK;
}

A770_LB_API void a770_lb_get_stats(a770_lb_stats_t* out_stats) {
    if (!out_stats) return;
    out_stats->launches_immediate = g_stat_imm.load(std::memory_order_relaxed);
    out_stats->launches_queue_ring = g_stat_ring.load(std::memory_order_relaxed);
    out_stats->errors_total = g_stat_err.load(std::memory_order_relaxed);
    out_stats->kernels_created = g_stat_created.load(std::memory_order_relaxed);
    out_stats->kernels_destroyed = g_stat_destroyed.load(std::memory_order_relaxed);
}
