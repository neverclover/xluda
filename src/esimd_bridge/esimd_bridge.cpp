#define A770_ESIMD_BRIDGE_EXPORTS

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_esimd_bridge.h"

#include <level_zero/ze_api.h>
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>

#include "aurex/context.hpp"
#include "aurex/types.hpp"
#include "aurex/ops_fp16.hpp"
#include "aurex/ops_norm_tensor.hpp"

#include <cstdint>
#include <mutex>
#include <new>
#include <string>
#include <vector>

namespace aurex {
namespace detail {
std::string append_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                   const TensorView& x, const TensorView& weight,
                                   const TensorView& out, float eps);
std::string append_fused_add_rmsnorm_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                             const TensorView& x, const TensorView& residual,
                                             const TensorView& weight, const TensorView& y_sum_out,
                                             const TensorView& norm_out, float eps);
std::string append_gemv_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                const TensorView& W_nk, const TensorView& x, const TensorView& y);
std::string append_sdpa_decode_bf16_l0(Context& ctx, ze_command_list_handle_t cmd_list,
                                       const TensorView& Q, const TensorView& K_cache,
                                       const TensorView& V_cache, const TensorView& Out,
                                       int num_heads, int num_kv_heads, int seq_len,
                                       int max_seq_len, float scale);
}  // namespace detail
}  // namespace aurex

namespace {

using aurex::BLayout;
using aurex::DType;
using aurex::EpilogueKind;
using aurex::TensorView;

std::mutex g_init_mu;
std::mutex g_bridge_mu;
bool g_ready = false;
int g_dev_index = 0;
aurex::Context* g_actx = nullptr;
sycl::queue* g_queue = nullptr;

void* scratch_alloc_cb(size_t bytes, void* user_data) {
    int dev_idx = user_data ? *static_cast<int*>(user_data) : 0;
    void* p = nullptr;
    if (a770_malloc_device(dev_idx, bytes, &p) != 0) return nullptr;
    return p;
}

void scratch_free_cb(void* ptr, void* /*user_data*/) {
    if (ptr) a770_free(ptr);
}

inline bool align_ok(const void* p) {
    return p && (reinterpret_cast<uintptr_t>(p) % 16u) == 0u;
}

enum class OpKind : int {
    RmsF16 = 0,
    RmsBf16,
    FusedAddRmsF16,
    FusedAddRmsBf16,
    LnF16,
    LnBf16,
    LnF32,
    SoftmaxF16,
    SoftmaxBf16,
    GemvF16,
    GemvBf16,
    RopeF16,
    SdpaF16,
    SdpaBf16,
};

struct CallCtx {
    OpKind op;
    TensorView a, b, c, d, e, f;
    bool has_w = false;
    bool has_b = false;
    float p0 = 0.0f;
    float p1 = 0.0f;
    float p2 = 0.0f;
    int i0 = 0, i1 = 0, i2 = 0, i3 = 0, i4 = 0, i5 = 0;
};

int record_cb(void* cl_void, void* user) {
    auto cl = reinterpret_cast<ze_command_list_handle_t>(cl_void);
    auto* c = static_cast<CallCtx*>(user);
    if (!cl || !c || !g_actx) return -1;
    auto& ctx = *g_actx;
    try {
        switch (c->op) {
            case OpKind::RmsF16:
                aurex::detail::append_rmsnorm_f16_l0(ctx, cl, c->a, c->b, c->c, c->p0);
                break;
            case OpKind::RmsBf16:
                aurex::detail::append_rmsnorm_bf16_l0(ctx, cl, c->a, c->b, c->c, c->p0);
                break;
            case OpKind::FusedAddRmsF16:
                aurex::detail::append_fused_add_rmsnorm_f16_l0(ctx, cl, c->a, c->b, c->c, c->d, c->e, c->p0);
                break;
            case OpKind::FusedAddRmsBf16:
                aurex::detail::append_fused_add_rmsnorm_bf16_l0(ctx, cl, c->a, c->b, c->c, c->d, c->e, c->p0);
                break;
            case OpKind::LnF16: {
                const TensorView* wp = c->has_w ? &c->b : nullptr;
                const TensorView* bp = c->has_b ? &c->c : nullptr;
                aurex::detail::append_layernorm_f16_l0(ctx, cl, c->a, wp, bp, c->d, c->p0);
                break;
            }
            case OpKind::LnBf16: {
                const TensorView* wp = c->has_w ? &c->b : nullptr;
                const TensorView* bp = c->has_b ? &c->c : nullptr;
                aurex::detail::append_layernorm_bf16_l0(ctx, cl, c->a, wp, bp, c->d, c->p0);
                break;
            }
            case OpKind::LnF32: {
                const TensorView* wp = c->has_w ? &c->b : nullptr;
                const TensorView* bp = c->has_b ? &c->c : nullptr;
                aurex::detail::append_layernorm_f32_l0(ctx, cl, c->a, wp, bp, c->d, c->p0);
                break;
            }
            case OpKind::SoftmaxF16:
                aurex::detail::append_softmax_f16_l0(ctx, cl, c->a, c->b);
                break;
            case OpKind::SoftmaxBf16:
                aurex::detail::append_softmax_bf16_l0(ctx, cl, c->a, c->b);
                break;
            case OpKind::GemvF16:
                aurex::detail::append_gemv_f16_l0(ctx, cl, c->a, c->b, c->c);
                break;
            case OpKind::GemvBf16:
                aurex::detail::append_gemv_bf16_l0(ctx, cl, c->a, c->b, c->c);
                break;
            case OpKind::RopeF16: {
                TensorView* kp = c->has_w ? &c->b : nullptr;
                aurex::detail::append_rope_f16_l0(ctx, cl, c->a, kp, c->i0, c->i1, c->i2, c->i3, c->i4, c->p0);
                break;
            }
            case OpKind::SdpaF16:
                aurex::detail::append_sdpa_decode_f16_l0(ctx, cl, c->a, c->b, c->c, c->d, c->i0, c->i1, c->i2, c->i3, c->p0);
                break;
            case OpKind::SdpaBf16:
                aurex::detail::append_sdpa_decode_bf16_l0(ctx, cl, c->a, c->b, c->c, c->d, c->i0, c->i1, c->i2, c->i3, c->p0);
                break;
            default:
                return -1;
        }
    } catch (...) {
        return -1;
    }
    return 1;
}

int submit_record(a770_stream_t stream, CallCtx& c) {
    if (!g_ready || !g_actx) return A770_ESIMD_ERR_NOT_INIT;
    std::lock_guard<std::mutex> lk(g_bridge_mu);
    int rc = a770_stream_record_on_ring(stream, 1, &record_cb, &c);
    return (rc == 0) ? A770_ESIMD_OK : A770_ESIMD_ERR_INTERNAL;
}

TensorView empty_view() {
    TensorView v;
    v.data = nullptr;
    return v;
}

bool warmup_ctx(aurex::Context* actx_ptr) {
    if (!actx_ptr) return false;
    auto& actx_ref = *actx_ptr;
    ze_context_handle_t zctx = actx_ptr->ze_context();
    ze_device_handle_t zdev = actx_ptr->ze_device();
    ze_command_list_desc_t cd{};
    cd.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
    cd.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
    ze_command_list_handle_t tmp_cl = nullptr;
    if (zeCommandListCreate(zctx, zdev, &cd, &tmp_cl) != ZE_RESULT_SUCCESS) return false;

    void* dummy = reinterpret_cast<void*>(0x100000);
    auto x = TensorView::make_2d(dummy, 16, 64, DType::F16);
    auto w = TensorView::make_1d(dummy, 64, DType::F16);
    auto o = TensorView::make_2d(dummy, 16, 64, DType::F16);

    bool ok = true;
    try {
        aurex::detail::append_rmsnorm_f16_l0(actx_ref, tmp_cl, x, w, o, 1e-6f);
        aurex::detail::append_fused_add_rmsnorm_f16_l0(actx_ref, tmp_cl, x, x, w, o, o, 1e-6f);
        aurex::detail::append_layernorm_f16_l0(actx_ref, tmp_cl, x, &w, nullptr, o, 1e-5f);
        aurex::detail::append_softmax_f16_l0(actx_ref, tmp_cl, x, o);
        aurex::detail::append_gemv_f16_l0(actx_ref, tmp_cl, TensorView::make_2d(dummy, 64, 64, DType::F16), TensorView::make_1d(dummy, 64, DType::F16), TensorView::make_1d(dummy, 64, DType::F16));

        auto xb = TensorView::make_2d(dummy, 16, 64, DType::BF16);
        auto wb = TensorView::make_1d(dummy, 64, DType::BF16);
        auto ob = TensorView::make_2d(dummy, 16, 64, DType::BF16);
        aurex::detail::append_rmsnorm_bf16_l0(actx_ref, tmp_cl, xb, wb, ob, 1e-6f);
        aurex::detail::append_fused_add_rmsnorm_bf16_l0(actx_ref, tmp_cl, xb, xb, wb, ob, ob, 1e-6f);
        aurex::detail::append_layernorm_bf16_l0(actx_ref, tmp_cl, xb, &wb, nullptr, ob, 1e-5f);
        aurex::detail::append_softmax_bf16_l0(actx_ref, tmp_cl, xb, ob);
        aurex::detail::append_gemv_bf16_l0(actx_ref, tmp_cl, TensorView::make_2d(dummy, 64, 64, DType::BF16), TensorView::make_1d(dummy, 64, DType::BF16), TensorView::make_1d(dummy, 64, DType::BF16));

        auto xf = TensorView::make_2d(dummy, 16, 64, DType::F32);
        auto wf = TensorView::make_1d(dummy, 64, DType::F32);
        aurex::detail::append_layernorm_f32_l0(actx_ref, tmp_cl, xf, &wf, nullptr, TensorView::make_2d(dummy, 16, 64, DType::F32), 1e-5f);

        aurex::detail::append_rope_f16_l0(actx_ref, tmp_cl, TensorView::make_2d(dummy, 4, 8 * 64, DType::F16), nullptr, 8, 8, 64, 64, 0, 1000000.0f);

        aurex::detail::append_sdpa_decode_f16_l0(actx_ref, tmp_cl,
            TensorView::make_3d(dummy, 2, 8, 128, DType::F16),
            TensorView::make_4d(dummy, 2, 8, 256, 128, DType::F16),
            TensorView::make_4d(dummy, 2, 8, 256, 128, DType::F16),
            TensorView::make_3d(dummy, 2, 8, 128, DType::F16), 8, 8, 256, 256, 0.0f);

        aurex::detail::append_sdpa_decode_bf16_l0(actx_ref, tmp_cl,
            TensorView::make_3d(dummy, 2, 8, 128, DType::BF16),
            TensorView::make_4d(dummy, 2, 8, 256, 128, DType::BF16),
            TensorView::make_4d(dummy, 2, 8, 256, 128, DType::BF16),
            TensorView::make_3d(dummy, 2, 8, 128, DType::BF16), 8, 8, 256, 256, 0.0f);
    } catch (...) {
        ok = false;
    }
    zeCommandListClose(tmp_cl);
    zeCommandListDestroy(tmp_cl);
    return ok;
}

}  // extern "C"
