/*
 * Layer B Level Zero launcher and replay lab (Windows x64, SDK 1.33.1).
 * The public v1 header stays unchanged. The lab adds these C exports.
 *   a770_lb_launch_ex2(queue, kernel, gx, flags) consumes the same staged
 *   arguments as launch. Use 0 for ordered launches, 2 only for benchmarks
 *   with no pending SYCL producer.
 *   a770_lb_replay_create(queue, anchor_kernel, &record) binds a stream and
 *   takes the device/context from the anchor. Stage each node, then call
 *   a770_lb_replay_append(record, kernel, gx), a770_lb_replay_close(record),
 *   a770_lb_replay_run(record, queue) as often as needed on that stream.
 *   a770_lb_replay_stats(record, &nodes64, &runs64, &last_status32) is
 *   non-mutating. a770_lb_replay_reset(record) drains and opens an empty
 *   recording, preserving lifetime runs. Queue mode records 32 copies so
 *   each in-flight submission has its own fenced list. Immediate mode
 *   appends a single closed list. a770_lb_replay_destroy(record)
 *   drains before release. Status 0 = success, +1 = ordered native queue
 *   fallback for an immediate stream, <0 = see a770_lb_get_last_error().
 *
 * Handles are opaque. Recording snapshots argument values, including USM
 * addresses, and retains native kernels. Keep tensors and borrowed torch
 * streams alive through completion and release. The DLL serializes handle
 * operations. As in v1, serialize external writes to arg_storage with
 * append/launch/destroy. Recording never submits GPU work.
 * Pass the exact zebin ABI widths (8-byte USM addresses, 4-byte int/float
 * for the lab kernels). Creation checks widths against the selected entry's
 * DG2 .ze_info payload before exposing storage. For missing metadata or
 * split aggregates the caller remains responsible for widths, as in v1.
 *
 * Test with xpu-daily under gpu_lock.py, CUDA_A770_DISABLE=1 and -B -X utf8
 * -m unittest discover -s tests/esimd_bridge -p test_layerb_l0_replay_lab.py -v
 * in this checkout. Repeat with UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 to exercise
 * immediate append. The suite rebuilds its private DLL and covers stream
 * ordering, 32-node chains, 500 submissions, concurrent callers and reset.
 */
#include "cuda_a770/a770_layerb_l0.h"

#include <level_zero/ze_api.h>
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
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
using FnCtxDestroy = void (*)(void* ctx_obj);
using FnQueueGetNative = uint64_t (*)(void* qptr, int32_t* is_imm_out);
using FnQueueProd = void (*)(void* qptr);

struct Sycl8Api {
    HMODULE dll = nullptr;
    FnGetContext get_context = nullptr;
    FnCtxGetNative ctx_native = nullptr;
    FnCtxDestroy ctx_destroy = nullptr;
    FnQueueGetNative q_native = nullptr;
    FnQueueProd prod = nullptr;
};

Sycl8Api g_sycl8;
std::atomic<bool> g_initialized{false};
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
    if (g_initialized.load(std::memory_order_acquire)) {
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
    auto p_dtor = reinterpret_cast<FnCtxDestroy>(GetProcAddress(h, "??1context@_V1@sycl@@QEAA@XZ"));
    auto p_qnat = reinterpret_cast<FnQueueGetNative>(GetProcAddress(h, "?getNative@queue@_V1@sycl@@QEBA_KAEAH@Z"));
    auto p_prod = reinterpret_cast<FnQueueProd>(GetProcAddress(h, "?ext_oneapi_prod@queue@_V1@sycl@@QEAAXXZ"));
    if (!p_ctx || !p_cnat || !p_dtor || !p_qnat || !p_prod) {
        return fail_code(A770_LB_ERR_SYCL8_EXPORT, "one or more required sycl8.dll exports missing");
    }
    g_sycl8.dll = h;
    g_sycl8.get_context = p_ctx;
    g_sycl8.ctx_native = p_cnat;
    g_sycl8.ctx_destroy = p_dtor;
    g_sycl8.q_native = p_qnat;
    g_sycl8.prod = p_prod;
    g_initialized.store(true, std::memory_order_release);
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
    uint64_t ze_ctx = 0;
    if (is_imm) {
        // Query the actual submission target without constructing a SYCL context.
        ze_context_handle_t ctx = nullptr;
        auto rc = zeCommandListGetContextHandle(reinterpret_cast<ze_command_list_handle_t>(nat), &ctx);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListGetContextHandle", rc);
        ze_ctx = reinterpret_cast<uint64_t>(ctx);
    } else {
        // get_context returns a SYCL object by value via the MSVC sret ABI.
        struct Context {
            alignas(16) unsigned char storage[128] = {};
            explicit Context(void* q) { g_sycl8.get_context(q, storage); }
            ~Context() { g_sycl8.ctx_destroy(storage); }
        } ctx(qptr);
        ze_ctx = g_sycl8.ctx_native(ctx.storage);
    }
    if (!ze_ctx) {
        return fail_code(A770_LB_ERR_INVALID_ARG, "null ze_context from torch sycl queue");
    }
    out.ze_ctx = ze_ctx;
    out.native_handle = nat;
    out.is_imm = (is_imm != 0) ? 1 : 0;
    return A770_LB_OK;
}

// Serialize lookup through submission/retirement, including the shared queue
// ring cursor. The v1 caller's per-kernel lock alone cannot protect that cursor.
std::mutex g_calls;
// A queue submission may patch its regular list. Each in-flight execution
// therefore owns a distinct list and fence. Immediate append needs no fence.
struct CommandSlot {
    ze_command_list_handle_t cl = nullptr;
    ze_fence_handle_t fence = nullptr;
    bool pending = false;

    int create(ze_context_handle_t ctx, ze_device_handle_t dev,
               uint32_t ordinal, ze_command_queue_handle_t queue) {
        ze_command_list_desc_t cd = {};
        cd.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
        cd.commandQueueGroupOrdinal = ordinal;
        cd.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
        auto rc = zeCommandListCreate(ctx, dev, &cd, &cl);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListCreate", rc);
        if (queue) {
            ze_fence_desc_t fd = {};
            fd.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
            rc = zeFenceCreate(queue, &fd, &fence);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeFenceCreate", rc);
        }
        return 0;
    }

    int wait() {
        if (!pending) return 0;
        auto rc = zeFenceHostSynchronize(fence, UINT64_MAX);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeFenceHostSynchronize", rc);
        rc = zeFenceReset(fence);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeFenceReset", rc);
        pending = false;
        return 0;
    }

    int execute(ze_command_queue_handle_t queue) {
        auto rc = zeCommandQueueExecuteCommandLists(queue, 1, &cl, fence);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandQueueExecuteCommandLists", rc);
        pending = true;
        return 0;
    }

    int reset() {
        if (int status = wait()) return status;
        auto rc = zeCommandListReset(cl);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListReset", rc);
        return 0;
    }

    int destroy() {
        if (int status = wait()) return status;
        if (fence) {
            auto rc = zeFenceDestroy(fence);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeFenceDestroy", rc);
            fence = nullptr;
        }
        if (cl) {
            auto rc = zeCommandListDestroy(cl);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListDestroy", rc);
            cl = nullptr;
        }
        return 0;
    }
};

constexpr size_t kRingSlots = 32;
struct CommandListPool {
    ze_context_handle_t ze_ctx;
    ze_device_handle_t ze_dev;
    ze_command_queue_handle_t queue;
    CommandSlot slots[kRingSlots] = {};
    a770_lb_kernel_t owner[kRingSlots] = {};
    size_t cur = 0;

    int retire(size_t i) {
        if (!owner[i]) return 0;
        if (int status = slots[i].reset()) return status;
        owner[i] = nullptr;
        return 0;
    }

    ~CommandListPool() {
        for (auto& slot : slots) slot.destroy();
    }
};

std::vector<CommandListPool*> g_pools;

CommandListPool* get_or_create_pool(ze_context_handle_t ctx, ze_device_handle_t dev, ze_command_queue_handle_t queue) {
    for (auto* p : g_pools) {
        if (p->ze_ctx == ctx && p->ze_dev == dev && p->queue == queue) return p;
    }
    uint32_t ordinal = 0;
    auto rc = zeCommandQueueGetOrdinal(queue, &ordinal);
    if (rc != ZE_RESULT_SUCCESS) {
        fail_l0("zeCommandQueueGetOrdinal(ring)", rc);
        return nullptr;
    }
    auto p = std::make_unique<CommandListPool>();
    p->ze_ctx = ctx;
    p->ze_dev = dev;
    p->queue = queue;
    for (auto& slot : p->slots) {
        if (slot.create(ctx, dev, ordinal, queue)) return nullptr;
    }
    g_pools.push_back(p.get());
    return p.release();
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
    std::vector<ze_command_list_handle_t> immediate_streams;

    ~LBKernelData() {
        if (hk) zeKernelDestroy(hk);
        if (mod) zeModuleDestroy(mod);
    }
};

// Never dereference caller-supplied IDs. Monotonic IDs also prevent a stale
// handle from aliasing an object subsequently allocated at the same address.
uintptr_t g_next_id = 0x100000000ull;
using Kernel = std::shared_ptr<LBKernelData>;
std::unordered_map<a770_lb_kernel_t, Kernel> g_kernels;

LBKernelData* lookup(a770_lb_kernel_t id) {
    auto it = g_kernels.find(id);
    if (it != g_kernels.end()) return it->second.get();
    fail_code(A770_LB_ERR_INVALID_ARG, "invalid or destroyed kernel handle");
    return nullptr;
}

// Level Zero reports the argument count but WithArguments takes no sizes.
// The DG2 driver also accepts undersized buffers in zeKernelSetArgumentValue.
// Read only the bounded ELF64 little-endian SHT_ZEBIN_ZEINFO section.
template<typename T>
T read_field(const char* p) {
    T value;
    std::memcpy(&value, p, sizeof(value));
    return value;
}

std::string_view ze_info(std::string_view image) {
    if (image.size() < 64 || !image.starts_with("\x7f" "ELF\x02\x01")) return {};
    auto table = read_field<uint64_t>(image.data() + 40);
    auto stride = read_field<uint16_t>(image.data() + 58);
    auto count = read_field<uint16_t>(image.data() + 60);
    if (table > image.size() || stride < 64 || count > (image.size() - table) / stride) return {};
    for (size_t i = 0; i < count; ++i) {
        auto* section = image.data() + table + i * stride;
        if (read_field<uint32_t>(section + 4) != 0xff000011u) continue;
        auto offset = read_field<uint64_t>(section + 24);
        auto bytes = read_field<uint64_t>(section + 32);
        if (offset <= image.size() && bytes <= image.size() - offset)
            return image.substr(offset, bytes);
    }
    return {};
}

// The DG2 compiler emits one key/value per line. Only stateless pointers
// describe USM widths. A bindless index or buffer_offset for the same argument
// is a separate driver payload field, typically just four bytes.
int check_argument_widths(std::string_view info, std::string_view entry,
                          const uint32_t* sizes, uint32_t count) {
    uint32_t widths[A770_LB_MAX_ARGS] = {};
    bool split[A770_LB_MAX_ARGS] = {};
    bool selected = false;
    std::string_view type, mode;
    uint32_t index = count, width = 0, source_offset = 0;
    auto finish = [&] {
        if (index >= count || !width) return;
        if (type == "arg_bypointer" && mode == "stateless") {
            widths[index] = width;
        } else if (type == "arg_byvalue") {
            // A field of a split aggregate cannot establish its full ABI size.
            split[index] = source_offset != 0 || widths[index] != 0;
            widths[index] = width;
        }
    };
    while (!info.empty()) {
        auto line = info.substr(0, info.find('\n'));
        info.remove_prefix(line.size() + (line.size() < info.size()));
        auto colon = line.find(':');
        if (colon == line.npos) continue;
        auto first = line.find_first_not_of(" \t");
        auto key = line.substr(first, colon - first);
        auto value = line.substr(colon + 1);
        auto start = value.find_first_not_of(" \t");
        if (start == value.npos) continue;
        value.remove_prefix(start);
        value = value.substr(0, value.find_first_of(" \t\r"));
        if (key == "- name") {
            if (selected) break;
            selected = value == entry;
        } else if (selected && key == "- arg_type") {
            finish();
            type = value;
            mode = {};
            index = count;
            width = source_offset = 0;
        } else if (selected && !type.empty()) {
            auto number = [&](uint32_t& dst) {
                std::from_chars(value.data(), value.data() + value.size(), dst);
            };
            if (key == "arg_index") number(index);
            else if (key == "size") number(width);
            else if (key == "source_offset") number(source_offset);
            else if (key == "addrmode") mode = value;
        }
    }
    finish();
    for (uint32_t i = 0; i < count; ++i) {
        if (!split[i] && widths[i] && widths[i] != sizes[i]) {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "argument %u has %u bytes, zebin requires %u", i, sizes[i], widths[i]);
            return fail_code(A770_LB_ERR_LAYOUT, msg);
        }
    }
    return 0;
}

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
    int* out_status) try {
    auto set_st = [&](int st) { if (out_status) *out_status = st; };
    if (!ze_ctx_u64 || !ze_dev_u64 || !module_bytes || !module_size || !arg_sizes) {
        set_st(fail_code(A770_LB_ERR_INVALID_ARG, "invalid create_kernel argument"));
        return nullptr;
    }
    if (group_size_x == 0 || group_size_x > 1024) {
        set_st(fail_code(A770_LB_ERR_GROUP_SIZE, "group_size_x must be in [1,1024] for DG2 kernels"));
        return nullptr;
    }
    if (num_args == 0 || num_args > A770_LB_MAX_ARGS) {
        set_st(fail_code(A770_LB_ERR_TOO_MANY_ARGS, "num_args must be in [1,64]"));
        return nullptr;
    }

    ze_context_handle_t ze_ctx = reinterpret_cast<ze_context_handle_t>(ze_ctx_u64);
    ze_device_handle_t ze_dev = reinterpret_cast<ze_device_handle_t>(ze_dev_u64);
    auto k = std::make_shared<LBKernelData>();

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
    k->mod = mod;

    std::string chosen_name;
    if (entry_name_or_null && entry_name_or_null[0]) {
        chosen_name = entry_name_or_null;
    } else {
        uint32_t cnt = 0;
        rc = zeModuleGetKernelNames(mod, &cnt, nullptr);
        if (rc != ZE_RESULT_SUCCESS) {
            set_st(fail_l0("zeModuleGetKernelNames(count)", rc));
            return nullptr;
        }
        if (cnt == 0) {
            set_st(fail_code(A770_LB_ERR_ENTRY_NOT_FOUND, "module exports zero kernel names"));
            return nullptr;
        }
        std::vector<const char*> names(cnt, nullptr);
        rc = zeModuleGetKernelNames(mod, &cnt, names.data());
        if (rc != ZE_RESULT_SUCCESS) {
            set_st(fail_l0("zeModuleGetKernelNames", rc));
            return nullptr;
        }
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
        set_st(fail_code(A770_LB_ERR_ENTRY_NOT_FOUND, "no kernel entry point name resolved"));
        return nullptr;
    }

    ze_kernel_desc_t kd = {};
    kd.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
    kd.pKernelName = chosen_name.c_str();
    ze_kernel_handle_t hk = nullptr;
    rc = zeKernelCreate(mod, &kd, &hk);
    if (rc != ZE_RESULT_SUCCESS || !hk) {
        set_st(fail_l0("zeKernelCreate", rc));
        return nullptr;
    }
    k->hk = hk;

    ze_kernel_properties_t props = {};
    props.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    rc = zeKernelGetProperties(hk, &props);
    if (rc != ZE_RESULT_SUCCESS) {
        set_st(fail_l0("zeKernelGetProperties", rc));
        return nullptr;
    }
    if (props.numKernelArgs != num_args) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), "kernel '%s' numKernelArgs=%u != expected %u (ABI mismatch refused)",
                      chosen_name.c_str(), props.numKernelArgs, num_args);
        set_st(fail_code(A770_LB_ERR_ARG_COUNT_MISMATCH, buf));
        return nullptr;
    }
    rc = zeKernelSetGroupSize(hk, group_size_x, 1, 1);
    if (rc != ZE_RESULT_SUCCESS) {
        set_st(fail_l0("zeKernelSetGroupSize", rc));
        return nullptr;
    }

    k->ze_ctx = ze_ctx;
    k->ze_dev = ze_dev;
    k->num_args = num_args;
    k->bx = group_size_x;
    k->local_mem = props.localMemSize;
    k->private_mem = props.privateMemSize;
    k->spill_mem = props.spillMemSize;

    size_t cur_off = 0;
    for (uint32_t i = 0; i < num_args; ++i) {
        uint32_t sz = arg_sizes[i];
        if (sz == 0 || sz > 256) {
            set_st(fail_code(A770_LB_ERR_LAYOUT, "invalid argument byte size in layout"));
            return nullptr;
        }
        size_t align = sz < 8 ? sz : 8;
        if ((align & (align - 1)) != 0) {
            align = 8;
        }
        cur_off = (cur_off + align - 1) & ~(align - 1);
        if (cur_off + sz > sizeof(k->arg_storage)) {
            set_st(fail_code(A770_LB_ERR_LAYOUT, "argument staging buffer overflow"));
            return nullptr;
        }
        k->sizes[i] = sz;
        k->offsets[i] = static_cast<uint32_t>(cur_off);
        k->arg_ptrs[i] = k->arg_storage + cur_off;
        cur_off += sz;
    }

    auto info = ze_info({static_cast<const char*>(module_bytes), module_size});
    if (int status = check_argument_widths(info, chosen_name, k->sizes, num_args)) {
        set_st(status);
        return nullptr;
    }

    std::lock_guard lock(g_calls);
    auto id = reinterpret_cast<a770_lb_kernel_t>(g_next_id += 16);
    g_kernels.emplace(id, std::move(k));
    ++g_stat_created;
    set_st(A770_LB_OK);
    g_err_msg[0] = '\0';
    return id;
} catch (const std::exception& e) {
    int status = fail_code(A770_LB_ERR_L0, e.what());
    if (out_status) *out_status = status;
    return nullptr;
}

A770_LB_API void a770_lb_destroy_kernel(a770_lb_kernel_t kernel) {
    if (!kernel) {
        return;
    }
    std::lock_guard lock(g_calls);
    auto* k = lookup(kernel);
    if (!k) return;
    for (auto imm : k->immediate_streams) {
        auto rc = zeCommandListHostSynchronize(imm, UINT64_MAX);
        if (rc != ZE_RESULT_SUCCESS) {
            fail_l0("zeCommandListHostSynchronize(kernel)", rc);
            return; // Leave the handle live for a safe retry.
        }
    }
    for (auto it = g_pools.begin(); it != g_pools.end();) {
        auto* p = *it;
        bool empty = true;
        for (size_t i = 0; i < kRingSlots; ++i) {
            if (p->owner[i] == kernel && p->retire(i)) return;
            if (p->owner[i]) empty = false;
        }
        if (empty) {
            delete p;
            it = g_pools.erase(it);
        } else {
            ++it;
        }
    }
    g_kernels.erase(kernel); // Recorded lists retain their own references.
    ++g_stat_destroyed;
}

A770_LB_API void* a770_lb_arg_storage(a770_lb_kernel_t kernel) {
    std::lock_guard lock(g_calls);
    auto* k = lookup(kernel);
    return k ? k->arg_storage : nullptr;
}

A770_LB_API int a770_lb_arg_offset(a770_lb_kernel_t kernel, uint32_t index, uint32_t* out_offset) {
    std::lock_guard lock(g_calls);
    auto* k = lookup(kernel);
    if (!k) return A770_LB_ERR_INVALID_ARG;
    if (!out_offset || index >= k->num_args)
        return fail_code(A770_LB_ERR_INVALID_ARG, "invalid argument index or null offset output");
    *out_offset = k->offsets[index];
    return A770_LB_OK;
}

A770_LB_API uint32_t a770_lb_num_args(a770_lb_kernel_t kernel) {
    std::lock_guard lock(g_calls);
    auto* k = lookup(kernel);
    return k ? k->num_args : 0;
}

A770_LB_API uint64_t a770_lb_kernel_properties(a770_lb_kernel_t kernel, uint32_t* local_mem, uint32_t* private_mem, uint32_t* spill_mem) {
    std::lock_guard lock(g_calls);
    auto* k = lookup(kernel);
    if (!k) return 0;
    if (local_mem) *local_mem = k->local_mem;
    if (private_mem) *private_mem = k->private_mem;
    if (spill_mem) *spill_mem = k->spill_mem;
    return k->num_args;
}

namespace {

constexpr uint32_t A770_LB_LAUNCH_SKIP_PROD = 2u;
constexpr int kQueueFallback = 1;

int bind_args(LBKernelData& k) {
    for (uint32_t i = 0; i < k.num_args; ++i) {
        auto rc = zeKernelSetArgumentValue(k.hk, i, k.sizes[i], k.arg_ptrs[i]);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeKernelSetArgumentValue", rc);
    }
    return 0;
}

int launch(void* qptr, a770_lb_kernel_t kernel, uint32_t gx, bool with_args, uint32_t flags) try {
    std::lock_guard lock(g_calls);
    if (!gx || (flags & ~A770_LB_LAUNCH_SKIP_PROD))
        return fail_code(A770_LB_ERR_INVALID_ARG, "zero group count or unknown launch flags");
    auto* k = lookup(kernel);
    if (!k) return A770_LB_ERR_INVALID_ARG;
    StreamHandleInfo si;
    if (int status = resolve_stream(qptr, si)) return status;
    if (si.ze_ctx != reinterpret_cast<uint64_t>(k->ze_ctx))
        return fail_code(A770_LB_ERR_CONTEXT_MISMATCH, "stream and kernel ze_ctx differ");

    if (!with_args) {
        if (int status = bind_args(*k)) return status;
    }
    if (!(flags & A770_LB_LAUNCH_SKIP_PROD)) g_sycl8.prod(qptr);
    const ze_group_count_t gc{gx, 1, 1};
    auto append = [&](ze_command_list_handle_t cl) {
        if (with_args) {
            return zeCommandListAppendLaunchKernelWithArguments(
                cl, k->hk, gc, {k->bx, 1, 1}, k->arg_ptrs, nullptr, nullptr, 0, nullptr);
        }
        return zeCommandListAppendLaunchKernel(cl, k->hk, &gc, nullptr, 0, nullptr);
    };

    if (si.is_imm) {
        auto imm = reinterpret_cast<ze_command_list_handle_t>(si.native_handle);
        auto& streams = k->immediate_streams;
        if (std::find(streams.begin(), streams.end(), imm) == streams.end()) streams.push_back(imm);
        auto rc = append(imm);
        if (rc != ZE_RESULT_SUCCESS)
            return fail_l0(with_args ? "zeCommandListAppendLaunchKernelWithArguments(immediate)"
                                     : "zeCommandListAppendLaunchKernel(immediate)", rc);
        ++g_stat_imm;
        return 0;
    }

    auto queue = reinterpret_cast<ze_command_queue_handle_t>(si.native_handle);
    auto* p = get_or_create_pool(k->ze_ctx, k->ze_dev, queue);
    if (!p) return A770_LB_ERR_L0;
    const size_t i = p->cur;
    if (int status = p->retire(i)) return status;
    p->owner[i] = kernel; // Even a failed append/close must be reset before reuse.
    auto& slot = p->slots[i];
    auto rc = append(slot.cl);
    if (rc != ZE_RESULT_SUCCESS)
        return fail_l0(with_args ? "zeCommandListAppendLaunchKernelWithArguments(ring)"
                                 : "zeCommandListAppendLaunchKernel(ring)", rc);
    rc = zeCommandListClose(slot.cl);
    if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListClose(ring)", rc);
    if (int status = slot.execute(queue)) return status;
    p->cur = (i + 1) % kRingSlots;
    ++g_stat_ring;
    return 0;
} catch (const std::exception& e) {
    return fail_code(A770_LB_ERR_L0, e.what());
}

struct Replay {
    enum class State { Recording, Closed, NeedsReset, Destroying };
    State state = State::Recording;
    ze_context_handle_t ctx = nullptr;
    ze_device_handle_t dev = nullptr;
    ze_command_list_handle_t imm = nullptr;    // borrowed
    ze_command_queue_handle_t queue = nullptr; // owned only on immediate fallback
    uint32_t ordinal = 0;
    bool imm_pending = false;
    std::vector<CommandSlot> slots;
    size_t cur = 0;
    std::vector<Kernel> kernels;
    uint64_t nodes = 0;
    uint64_t runs = 0;
    int last = 0;

    // Replicate only at record time. Each run submits exactly one list.
    explicit Replay(bool immediate) : slots(immediate ? 1 : kRingSlots) {}

    int init(const StreamHandleInfo& si, const LBKernelData& anchor) {
        ctx = anchor.ze_ctx;
        dev = anchor.ze_dev;
        if (si.ze_ctx != reinterpret_cast<uint64_t>(ctx))
            return fail_code(A770_LB_ERR_CONTEXT_MISMATCH, "replay anchor and stream ze_ctx differ");
        if (si.is_imm) {
            imm = reinterpret_cast<ze_command_list_handle_t>(si.native_handle);
            ze_device_handle_t stream_dev = nullptr;
            auto rc = zeCommandListGetDeviceHandle(imm, &stream_dev);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListGetDeviceHandle", rc);
            if (stream_dev != dev)
                return fail_code(A770_LB_ERR_CONTEXT_MISMATCH, "replay anchor and stream devices differ");
            rc = zeCommandListGetOrdinal(imm, &ordinal);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListGetOrdinal", rc);
        } else {
            queue = reinterpret_cast<ze_command_queue_handle_t>(si.native_handle);
            auto rc = zeCommandQueueGetOrdinal(queue, &ordinal);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandQueueGetOrdinal", rc);
        }
        for (auto& slot : slots) {
            if (int status = slot.create(ctx, dev, ordinal, queue)) return status;
        }
        return 0;
    }

    int append(a770_lb_kernel_t id, uint32_t gx) {
        if (state != State::Recording || !gx)
            return fail_code(A770_LB_ERR_INVALID_ARG, "replay is not recording or group count is zero");
        auto it = g_kernels.find(id);
        if (it == g_kernels.end()) return fail_code(A770_LB_ERR_INVALID_ARG, "invalid replay kernel");
        auto& k = *it->second;
        if (k.ze_ctx != ctx || k.ze_dev != dev)
            return fail_code(A770_LB_ERR_CONTEXT_MISMATCH, "replay kernel ze_ctx or device mismatch");
        if (int status = bind_args(k)) return status;
        kernels.push_back(it->second);
        // A partial append/close must never become runnable. Keep all native
        // references, including the partial node, until reset or destroy.
        state = State::NeedsReset;
        const ze_group_count_t gc{gx, 1, 1};
        for (auto& slot : slots) {
            auto rc = zeCommandListAppendLaunchKernel(slot.cl, k.hk, &gc, nullptr, 0, nullptr);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListAppendLaunchKernel(replay)", rc);
        }
        ++nodes;
        state = State::Recording;
        return 0;
    }

    int close() {
        if (state != State::Recording || !nodes)
            return fail_code(A770_LB_ERR_INVALID_ARG, "replay is not recording or empty");
        state = State::NeedsReset;
        for (auto& slot : slots) {
            auto rc = zeCommandListClose(slot.cl);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListClose(replay)", rc);
        }
        state = State::Closed;
        return 0;
    }

    int sync_immediate() {
        auto rc = zeCommandListHostSynchronize(imm, UINT64_MAX);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandListHostSynchronize(replay)", rc);
        imm_pending = false;
        return 0;
    }

    int submit_immediate() {
        auto& cl = slots.front().cl;
        if (!queue) {
            auto rc = zeCommandListImmediateAppendCommandListsWithParameters(
                imm, 1, &cl, nullptr, nullptr, 0, nullptr);
            if (rc == ZE_RESULT_SUCCESS) {
                imm_pending = true;
                return 0;
            }
            if (rc != ZE_RESULT_ERROR_UNSUPPORTED_FEATURE && rc != ZE_RESULT_ERROR_UNSUPPORTED_VERSION)
                return fail_l0("zeCommandListImmediateAppendCommandListsWithParameters", rc);

            // An immediate list has no public underlying queue handle. Match
            // its ordinal and bridge both directions by waiting for the
            // producer and using synchronous execution for the consumer.
            ze_command_queue_desc_t desc = {};
            desc.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
            desc.ordinal = ordinal;
            desc.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
            rc = zeCommandQueueCreate(ctx, dev, &desc, &queue);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandQueueCreate(fallback)", rc);
        }
        if (int status = sync_immediate()) return status;
        auto rc = zeCommandQueueExecuteCommandLists(queue, 1, &cl, nullptr);
        if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandQueueExecuteCommandLists(fallback)", rc);
        return kQueueFallback;
    }

    int run(void* qptr) {
        if (state != State::Closed)
            return fail_code(A770_LB_ERR_INVALID_ARG, "replay must be closed before execution");
        StreamHandleInfo si;
        if (int status = resolve_stream(qptr, si)) return status;
        if (si.ze_ctx != reinterpret_cast<uint64_t>(ctx))
            return fail_code(A770_LB_ERR_CONTEXT_MISMATCH, "stream and replay ze_ctx differ");
        if (si.is_imm != (imm != nullptr) ||
            si.native_handle != (imm ? reinterpret_cast<uint64_t>(imm) : reinterpret_cast<uint64_t>(queue)))
            return fail_code(A770_LB_ERR_INVALID_ARG, "replay belongs to another stream");
        g_sycl8.prod(qptr);
        int result = 0;
        if (imm) {
            result = submit_immediate();
        } else {
            auto& slot = slots[cur];
            if (int status = slot.wait()) return status;
            if (int status = slot.execute(queue)) return status;
            cur = (cur + 1) % slots.size();
        }
        if (result >= 0) ++runs;
        return result;
    }

    int reset() {
        if (state == State::Destroying)
            return fail_code(A770_LB_ERR_INVALID_ARG, "retry replay destruction");
        state = State::NeedsReset;
        if (imm_pending) {
            if (int status = sync_immediate()) return status;
        }
        for (auto& slot : slots) {
            if (int status = slot.reset()) return status;
        }
        kernels.clear();
        cur = nodes = 0;
        state = State::Recording;
        return 0;
    }

    int destroy() {
        state = State::Destroying;
        if (imm_pending) {
            if (int status = sync_immediate()) return status;
        }
        for (auto& slot : slots) {
            if (int status = slot.destroy()) return status;
        }
        if (imm && queue) {
            auto rc = zeCommandQueueDestroy(queue);
            if (rc != ZE_RESULT_SUCCESS) return fail_l0("zeCommandQueueDestroy(fallback)", rc);
            queue = nullptr;
        }
        return 0;
    }
};

std::unordered_map<void*, Replay> g_replays;

template<class Op>
int with_replay(void* id, Op op) {
    std::lock_guard lock(g_calls);
    auto it = g_replays.find(id);
    if (it == g_replays.end())
        return fail_code(A770_LB_ERR_INVALID_ARG, "invalid or destroyed replay handle");
    auto& r = it->second;
    try {
        return r.last = op(r);
    } catch (const std::exception& e) {
        return r.last = fail_code(A770_LB_ERR_L0, e.what());
    }
}

}  // namespace

A770_LB_API int a770_lb_launch(void* sycl_queue_ptr, a770_lb_kernel_t kernel, uint32_t gx) {
    return launch(sycl_queue_ptr, kernel, gx, false, 0);
}

extern "C" A770_LB_API int a770_lb_launch_ex2(void* qptr, a770_lb_kernel_t kernel, uint32_t gx, uint32_t flags) {
    return launch(qptr, kernel, gx, true, flags);
}

extern "C" A770_LB_API int a770_lb_replay_create(void* qptr, a770_lb_kernel_t anchor, void** out) try {
    if (!out) return fail_code(A770_LB_ERR_INVALID_ARG, "null replay output");
    *out = nullptr;
    std::lock_guard lock(g_calls);
    auto* k = lookup(anchor);
    if (!k) return A770_LB_ERR_INVALID_ARG;
    StreamHandleInfo si;
    if (int status = resolve_stream(qptr, si)) return status;
    auto id = reinterpret_cast<void*>(g_next_id += 16);
    auto it = g_replays.try_emplace(id, si.is_imm != 0).first;
    if (int status = it->second.init(si, *k)) {
        it->second.destroy();
        g_replays.erase(it);
        return status;
    }
    *out = id;
    return 0;
} catch (const std::exception& e) {
    return fail_code(A770_LB_ERR_L0, e.what());
}

extern "C" A770_LB_API int a770_lb_replay_append(void* id, a770_lb_kernel_t kernel, uint32_t gx) {
    return with_replay(id, [=](Replay& r) { return r.append(kernel, gx); });
}

extern "C" A770_LB_API int a770_lb_replay_close(void* id) {
    return with_replay(id, [](Replay& r) { return r.close(); });
}

extern "C" A770_LB_API int a770_lb_replay_run(void* id, void* qptr) {
    return with_replay(id, [=](Replay& r) { return r.run(qptr); });
}

extern "C" A770_LB_API int a770_lb_replay_reset(void* id) {
    return with_replay(id, [](Replay& r) { return r.reset(); });
}

extern "C" A770_LB_API int a770_lb_replay_stats(void* id, uint64_t* nodes, uint64_t* runs, int* last) {
    std::lock_guard lock(g_calls);
    auto it = g_replays.find(id);
    if (it == g_replays.end() || !nodes || !runs || !last)
        return fail_code(A770_LB_ERR_INVALID_ARG, "invalid replay or null stats output");
    auto& r = it->second;
    *nodes = r.nodes;
    *runs = r.runs;
    *last = r.last;
    return 0;
}

extern "C" A770_LB_API int a770_lb_replay_destroy(void* id) {
    std::lock_guard lock(g_calls);
    auto it = g_replays.find(id);
    if (it == g_replays.end())
        return fail_code(A770_LB_ERR_INVALID_ARG, "invalid or destroyed replay handle");
    auto& r = it->second;
    if (int status = r.destroy()) return r.last = status;
    g_replays.erase(it);
    return 0;
}

A770_LB_API void a770_lb_get_stats(a770_lb_stats_t* out_stats) {
    if (!out_stats) return;
    out_stats->launches_immediate = g_stat_imm.load(std::memory_order_relaxed);
    out_stats->launches_queue_ring = g_stat_ring.load(std::memory_order_relaxed);
    out_stats->errors_total = g_stat_err.load(std::memory_order_relaxed);
    out_stats->kernels_created = g_stat_created.load(std::memory_order_relaxed);
    out_stats->kernels_destroyed = g_stat_destroyed.load(std::memory_order_relaxed);
}
