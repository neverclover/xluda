#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <sycl/sycl.hpp>
#include <oneapi/mkl/dft.hpp>
#include <oneapi/mkl/exceptions.hpp>
#include <mkl_dfti.h>

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"
#include "cuda_a770/cuda_types.h"

#include <algorithm>
#include <atomic>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {

// =========================================================================
// cuFFT ABI types & constants (CUDA 12.x / cuFFT 11.x)
// =========================================================================

using cufftHandle = int;
using cufftResult = int;
using cufftType = int;
using cufftReal = float;
using cufftDoubleReal = double;
using cufftComplex = struct { float x; float y; };
using cufftDoubleComplex = struct { double x; double y; };
using libraryPropertyType = int;

enum : cufftResult {
    CUFFT_SUCCESS = 0,
    CUFFT_INVALID_PLAN = 1,
    CUFFT_ALLOC_FAILED = 2,
    CUFFT_INVALID_TYPE = 3,
    CUFFT_INVALID_VALUE = 4,
    CUFFT_INTERNAL_ERROR = 5,
    CUFFT_EXEC_FAILED = 6,
    CUFFT_SETUP_FAILED = 7,
    CUFFT_INVALID_SIZE = 8,
    CUFFT_UNALIGNED_DATA = 9,
    CUFFT_INCOMPLETE_PARAMETER_LIST = 10,
    CUFFT_INVALID_DEVICE = 11,
    CUFFT_PARSE_ERROR = 12,
    CUFFT_NO_WORKSPACE = 13,
    CUFFT_NOT_IMPLEMENTED = 14,
    CUFFT_LICENSE_ERROR = 15,
    CUFFT_NOT_SUPPORTED = 16
};

enum : cufftType {
    CUFFT_R2C = 0x2a,
    CUFFT_C2R = 0x2c,
    CUFFT_C2C = 0x29,
    CUFFT_D2Z = 0x6a,
    CUFFT_Z2D = 0x6c,
    CUFFT_Z2Z = 0x69
};

enum {
    CUFFT_FORWARD = -1,
    CUFFT_INVERSE = 1
};

enum {
    A770_LIB_MAJOR_VERSION = 0,
    A770_LIB_MINOR_VERSION = 1,
    A770_LIB_PATCH_LEVEL = 2
};

// CUDA library_types.h cudaDataType values
enum : int {
    A770_CUDA_R_32F  = 0,
    A770_CUDA_R_64F  = 1,
    A770_CUDA_R_16F  = 2,
    A770_CUDA_C_32F  = 4,
    A770_CUDA_C_64F  = 5,
    A770_CUDA_C_16F  = 6,
    A770_CUDA_R_16BF = 14,
    A770_CUDA_C_16BF = 15
};

enum class PrecisionMode {
    Native,
    HalfStaging,
    BFloat16Staging
};

inline float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round to nearest even
    uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding) >> 16);
}

constexpr int kCufftMajor = 11;
constexpr int kCufftMinor = 2;
constexpr int kCufftPatch = 1;
constexpr int kCufftVersion = 11201;

// CUDA cudalibxt.h multi-GPU descriptor ABI
constexpr int A770_MAX_CUDA_DESCRIPTOR_GPUS = 64;

struct cudaXtDesc_t {
    int version;
    int nGPUs;
    int GPUs[A770_MAX_CUDA_DESCRIPTOR_GPUS];
    void* data[A770_MAX_CUDA_DESCRIPTOR_GPUS];
    size_t size[A770_MAX_CUDA_DESCRIPTOR_GPUS];
    void* cudaXtState;
};

struct cudaLibXtDesc_t {
    int version;
    cudaXtDesc_t* descriptor;
    int library;
    int subFormat;
    void* libDescriptor;
};

enum : int {
    CUFFT_COPY_HOST_TO_DEVICE = 0x00,
    CUFFT_COPY_DEVICE_TO_HOST = 0x01,
    CUFFT_COPY_DEVICE_TO_DEVICE = 0x02
};

namespace dft = oneapi::mkl::dft;

using DescC2CF = dft::descriptor<dft::precision::SINGLE, dft::domain::COMPLEX>;
using DescR2CF = dft::descriptor<dft::precision::SINGLE, dft::domain::REAL>;
using DescC2CD = dft::descriptor<dft::precision::DOUBLE, dft::domain::COMPLEX>;
using DescR2CD = dft::descriptor<dft::precision::DOUBLE, dft::domain::REAL>;

bool is_valid_type(cufftType t) {
    return t == CUFFT_C2C || t == CUFFT_R2C || t == CUFFT_C2R ||
           t == CUFFT_Z2Z || t == CUFFT_D2Z || t == CUFFT_Z2D;
}

bool is_double_type(cufftType t) {
    return t == CUFFT_Z2Z || t == CUFFT_D2Z || t == CUFFT_Z2D;
}

bool is_real_domain_type(cufftType t) {
    return t == CUFFT_R2C || t == CUFFT_C2R || t == CUFFT_D2Z || t == CUFFT_Z2D;
}

size_t elem_size_complex(cufftType t) {
    return is_double_type(t) ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
}

size_t elem_size_real(cufftType t) {
    return is_double_type(t) ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
}

std::vector<int64_t> compute_row_major_strides(const std::vector<int64_t>& dims, int64_t inner_stride) {
    const size_t rank = dims.size();
    std::vector<int64_t> strides(rank + 1, 0);
    int64_t s = inner_stride;
    for (size_t i = rank; i-- > 0;) {
        strides[i + 1] = s;
        s *= dims[i];
    }
    return strides;
}

int64_t product_dims(const std::vector<int64_t>& dims) {
    int64_t p = 1;
    for (int64_t d : dims) {
        if (d <= 0) return 0;
        p *= d;
    }
    return p;
}

size_t estimate_work_bytes64(
    int rank, const long long int* n,
    const long long int* inembed, long long int istride, long long int idist,
    const long long int* onembed, long long int ostride, long long int odist,
    cufftType type, long long int batch) {
    (void)inembed; (void)istride; (void)onembed; (void)ostride;
    if (rank < 1 || rank > 3 || !n || batch <= 0 || !is_valid_type(type)) return 0;
    int64_t total_elems = 1;
    for (int i = 0; i < rank; ++i) {
        if (n[i] <= 0) return 0;
        total_elems *= n[i];
    }
    int64_t span = std::max<int64_t>(total_elems, std::max<int64_t>(idist, odist));
    size_t item_bytes = elem_size_complex(type);
    // Conservative estimate matching cuFFT order-of-magnitude scratch requirement.
    return static_cast<size_t>(span) * static_cast<size_t>(batch) * item_bytes;
}

size_t estimate_work_bytes(
    int rank, const int* n,
    const int* inembed, int istride, int idist,
    const int* onembed, int ostride, int odist,
    cufftType type, int batch) {
    if (rank < 1 || rank > 3 || !n || batch <= 0 || !is_valid_type(type)) return 0;
    long long int n64[3] = { 0, 0, 0 };
    long long int ie64[3] = { 0, 0, 0 };
    long long int oe64[3] = { 0, 0, 0 };
    for (int i = 0; i < rank; ++i) {
        n64[i] = n[i];
        if (inembed) ie64[i] = inembed[i];
        if (onembed) oe64[i] = onembed[i];
    }
    return estimate_work_bytes64(rank, n64, inembed ? ie64 : nullptr, istride, idist,
                                 onembed ? oe64 : nullptr, ostride, odist, type, batch);
}

struct CufftPlan {
    std::mutex mu;
    bool configured = false;
    cufftType type = CUFFT_C2C;
    int rank = 1;
    std::vector<int64_t> n;
    std::vector<int64_t> inembed;
    std::vector<int64_t> onembed;
    bool has_inembed = false;
    bool has_onembed = false;
    int64_t istride = 1;
    int64_t ostride = 1;
    int64_t idist = 0;
    int64_t odist = 0;
    int64_t batch = 1;
    bool custom_layout = false;

    cudaStream_t stream = nullptr;
    int auto_allocate = 1;
    int work_area_policy = 0;
    void* work_area = nullptr;
    size_t work_size = 0;
    PrecisionMode prec_mode = PrecisionMode::Native;
    float* stage_in = nullptr;
    size_t stage_in_cap = 0;
    float* stage_out = nullptr;
    size_t stage_out_cap = 0;
    sycl::queue* stage_queue = nullptr;

    // Cached committed SYCL DFT descriptors
    sycl::queue* cached_queue = nullptr;
    std::unique_ptr<DescC2CF> c2cf_ip;
    std::unique_ptr<DescC2CF> c2cf_oop;
    std::unique_ptr<DescC2CF> c2cf_oop_bwd; // used only if asymmetric C2C layout
    std::unique_ptr<DescR2CF> r2cf_ip;
    std::unique_ptr<DescR2CF> r2cf_oop;

    std::unique_ptr<DescC2CD> c2cd_ip;
    std::unique_ptr<DescC2CD> c2cd_oop;
    std::unique_ptr<DescC2CD> c2cd_oop_bwd;
    std::unique_ptr<DescR2CD> r2cd_ip;
    std::unique_ptr<DescR2CD> r2cd_oop;

    // Cached CPU DFTI fallback handles for FP64 on devices without aspect::fp64
    DFTI_DESCRIPTOR_HANDLE cpu_ip = nullptr;
    DFTI_DESCRIPTOR_HANDLE cpu_oop = nullptr;
    DFTI_DESCRIPTOR_HANDLE cpu_oop_bwd = nullptr;

    ~CufftPlan() {
        release_staging();
        release_cpu_handles();
    }

    void release_staging() {
        if (stage_queue) {
            if (stage_in) { sycl::free(stage_in, *stage_queue); stage_in = nullptr; stage_in_cap = 0; }
            if (stage_out) { sycl::free(stage_out, *stage_queue); stage_out = nullptr; stage_out_cap = 0; }
            stage_queue = nullptr;
        }
    }

    bool ensure_staging(sycl::queue& q, size_t in_floats, size_t out_floats) {
        if (stage_queue && stage_queue != &q) {
            release_staging();
        }
        stage_queue = &q;
        if (in_floats > stage_in_cap) {
            if (stage_in) sycl::free(stage_in, q);
            stage_in = sycl::malloc_device<float>(in_floats, q);
            stage_in_cap = stage_in ? in_floats : 0;
            if (!stage_in) return false;
        }
        if (out_floats > stage_out_cap) {
            if (stage_out) sycl::free(stage_out, q);
            stage_out = sycl::malloc_device<float>(out_floats, q);
            stage_out_cap = stage_out ? out_floats : 0;
            if (!stage_out) return false;
        }
        return true;
    }

    void release_cpu_handles() {
        if (cpu_ip) { DftiFreeDescriptor(&cpu_ip); cpu_ip = nullptr; }
        if (cpu_oop) { DftiFreeDescriptor(&cpu_oop); cpu_oop = nullptr; }
        if (cpu_oop_bwd) { DftiFreeDescriptor(&cpu_oop_bwd); cpu_oop_bwd = nullptr; }
    }

    void clear_descriptors() {
        c2cf_ip.reset();
        c2cf_oop.reset();
        c2cf_oop_bwd.reset();
        r2cf_ip.reset();
        r2cf_oop.reset();
        c2cd_ip.reset();
        c2cd_oop.reset();
        c2cd_oop_bwd.reset();
        r2cd_ip.reset();
        r2cd_oop.reset();
        release_cpu_handles();
        cached_queue = nullptr;
    }

    std::vector<int64_t> effective_real_dims(bool inplace) const {
        if (has_inembed && (type == CUFFT_R2C || type == CUFFT_D2Z)) return inembed;
        if (has_onembed && (type == CUFFT_C2R || type == CUFFT_Z2D)) return onembed;
        std::vector<int64_t> d = n;
        if (inplace && !d.empty()) {
            d.back() = 2 * (d.back() / 2 + 1);
        }
        return d;
    }

    std::vector<int64_t> effective_complex_dims() const {
        if (has_onembed && (type == CUFFT_R2C || type == CUFFT_D2Z)) return onembed;
        if (has_inembed && (type == CUFFT_C2R || type == CUFFT_Z2D)) return inembed;
        std::vector<int64_t> d = n;
        if (!d.empty()) {
            d.back() = d.back() / 2 + 1;
        }
        return d;
    }

    int64_t default_real_dist(bool inplace) const {
        return product_dims(effective_real_dims(inplace));
    }

    int64_t default_complex_dist() const {
        return product_dims(effective_complex_dims());
    }

    template <typename DescT>
    void configure_sycl_descriptor(DescT& desc, bool inplace, bool swap_c2c_dirs = false) const {
        desc.set_value(dft::config_param::PLACEMENT,
                       inplace ? dft::config_value::INPLACE : dft::config_value::NOT_INPLACE);
        if (batch > 1) {
            desc.set_value(dft::config_param::NUMBER_OF_TRANSFORMS, batch);
        }

        if (is_real_domain_type(type)) {
            const bool is_fwd_type = (type == CUFFT_R2C || type == CUFFT_D2Z);
            const auto real_dims = effective_real_dims(inplace);
            const auto cplx_dims = effective_complex_dims();

            const int64_t real_stride = is_fwd_type ? istride : ostride;
            const int64_t cplx_stride = is_fwd_type ? ostride : istride;
            const int64_t real_dist_cfg = is_fwd_type ? idist : odist;
            const int64_t cplx_dist_cfg = is_fwd_type ? odist : idist;

            const auto real_strides = compute_row_major_strides(real_dims, real_stride);
            const auto cplx_strides = compute_row_major_strides(cplx_dims, cplx_stride);

            const int64_t real_dist = (real_dist_cfg > 0) ? real_dist_cfg
                : (product_dims(real_dims) * real_stride);
            const int64_t cplx_dist = (cplx_dist_cfg > 0) ? cplx_dist_cfg
                : (product_dims(cplx_dims) * cplx_stride);

            desc.set_value(dft::config_param::COMPLEX_STORAGE,
                           dft::config_value::COMPLEX_COMPLEX);
            if (custom_layout || inplace || rank > 1) {
                desc.set_value(dft::config_param::FWD_STRIDES, real_strides);
                desc.set_value(dft::config_param::BWD_STRIDES, cplx_strides);
            }
            if (batch > 1) {
                desc.set_value(dft::config_param::FWD_DISTANCE, real_dist);
                desc.set_value(dft::config_param::BWD_DISTANCE, cplx_dist);
            }
        } else {
            // Complex-to-complex (C2C / Z2Z)
            const auto in_dims = has_inembed ? inembed : n;
            const auto out_dims = has_onembed ? onembed : n;

            const auto in_strides = compute_row_major_strides(in_dims, istride);
            const auto out_strides = compute_row_major_strides(out_dims, ostride);

            const int64_t in_dist = (idist > 0) ? idist : (product_dims(in_dims) * istride);
            const int64_t out_dist = (odist > 0) ? odist : (product_dims(out_dims) * ostride);

            if (custom_layout || istride != 1 || ostride != 1 || has_inembed || has_onembed) {
                if (swap_c2c_dirs) {
                    desc.set_value(dft::config_param::FWD_STRIDES, out_strides);
                    desc.set_value(dft::config_param::BWD_STRIDES, in_strides);
                } else {
                    desc.set_value(dft::config_param::FWD_STRIDES, in_strides);
                    desc.set_value(dft::config_param::BWD_STRIDES, out_strides);
                }
            }
            if (batch > 1) {
                if (swap_c2c_dirs) {
                    desc.set_value(dft::config_param::FWD_DISTANCE, out_dist);
                    desc.set_value(dft::config_param::BWD_DISTANCE, in_dist);
                } else {
                    desc.set_value(dft::config_param::FWD_DISTANCE, in_dist);
                    desc.set_value(dft::config_param::BWD_DISTANCE, out_dist);
                }
            }
        }
    }

    bool has_asymmetric_c2c() const {
        if (istride != ostride || idist != odist) return true;
        if (has_inembed != has_onembed) return true;
        if (has_inembed && inembed != onembed) return true;
        return false;
    }

    sycl::queue* resolve_queue() {
        a770_stream_t s = stream ? reinterpret_cast<a770_stream_t>(stream)
                                 : a770_get_default_stream(a770_get_current_device());
        void* qp = a770_get_sycl_queue(s);
        if (!qp) return nullptr;
        auto* q = reinterpret_cast<sycl::queue*>(qp);
        if (cached_queue != q) {
            c2cf_ip.reset();
            c2cf_oop.reset();
            c2cf_oop_bwd.reset();
            r2cf_ip.reset();
            r2cf_oop.reset();
            c2cd_ip.reset();
            c2cd_oop.reset();
            c2cd_oop_bwd.reset();
            r2cd_ip.reset();
            r2cd_oop.reset();
            cached_queue = q;
        }
        return q;
    }

    template <typename DescT>
    std::unique_ptr<DescT> make_committed_sycl_desc(sycl::queue& q, bool inplace, bool swap_c2c = false) const {
        std::unique_ptr<DescT> desc;
        if (rank == 1) {
            desc = std::make_unique<DescT>(n[0]);
        } else {
            desc = std::make_unique<DescT>(n);
        }
        configure_sycl_descriptor(*desc, inplace, swap_c2c);
        desc->commit(q);
        return desc;
    }

    DFTI_DESCRIPTOR_HANDLE get_or_create_cpu_dfti(bool inplace, bool swap_c2c_dirs = false) {
        DFTI_DESCRIPTOR_HANDLE& slot = inplace ? cpu_ip : (swap_c2c_dirs ? cpu_oop_bwd : cpu_oop);
        if (slot) return slot;

        const MKL_LONG dfti_rank = static_cast<MKL_LONG>(rank);
        const DFTI_CONFIG_VALUE dom = is_real_domain_type(type) ? DFTI_REAL : DFTI_COMPLEX;
        MKL_LONG status = 0;
        if (rank == 1) {
            status = DftiCreateDescriptor(&slot, DFTI_DOUBLE, dom, dfti_rank, static_cast<MKL_LONG>(n[0]));
        } else {
            std::vector<MKL_LONG> lens(n.begin(), n.end());
            status = DftiCreateDescriptor(&slot, DFTI_DOUBLE, dom, dfti_rank, lens.data());
        }
        if (status != 0 || !slot) {
            slot = nullptr;
            return nullptr;
        }

        DftiSetValue(slot, DFTI_PLACEMENT, inplace ? DFTI_INPLACE : DFTI_NOT_INPLACE);
        if (batch > 1) {
            DftiSetValue(slot, DFTI_NUMBER_OF_TRANSFORMS, static_cast<MKL_LONG>(batch));
        }

        if (is_real_domain_type(type)) {
            const bool is_fwd_type = (type == CUFFT_D2Z);
            const auto real_dims = effective_real_dims(inplace);
            const auto cplx_dims = effective_complex_dims();

            const int64_t real_stride = is_fwd_type ? istride : ostride;
            const int64_t cplx_stride = is_fwd_type ? ostride : istride;
            const int64_t real_dist_cfg = is_fwd_type ? idist : odist;
            const int64_t cplx_dist_cfg = is_fwd_type ? odist : idist;

            const auto r_s64 = compute_row_major_strides(real_dims, real_stride);
            const auto c_s64 = compute_row_major_strides(cplx_dims, cplx_stride);
            std::vector<MKL_LONG> r_str(r_s64.begin(), r_s64.end());
            std::vector<MKL_LONG> c_str(c_s64.begin(), c_s64.end());

            const int64_t r_dist = (real_dist_cfg > 0) ? real_dist_cfg
                : (product_dims(real_dims) * real_stride);
            const int64_t c_dist = (cplx_dist_cfg > 0) ? cplx_dist_cfg
                : (product_dims(cplx_dims) * cplx_stride);

            DftiSetValue(slot, DFTI_CONJUGATE_EVEN_STORAGE, DFTI_COMPLEX_COMPLEX);
            if (custom_layout || inplace || rank > 1) {
                DftiSetValue(slot, DFTI_INPUT_STRIDES, is_fwd_type ? r_str.data() : c_str.data());
                DftiSetValue(slot, DFTI_OUTPUT_STRIDES, is_fwd_type ? c_str.data() : r_str.data());
            }
            if (batch > 1) {
                DftiSetValue(slot, DFTI_INPUT_DISTANCE, static_cast<MKL_LONG>(is_fwd_type ? r_dist : c_dist));
                DftiSetValue(slot, DFTI_OUTPUT_DISTANCE, static_cast<MKL_LONG>(is_fwd_type ? c_dist : r_dist));
            }
        } else {
            const auto in_dims = has_inembed ? inembed : n;
            const auto out_dims = has_onembed ? onembed : n;
            const auto i_s64 = compute_row_major_strides(in_dims, istride);
            const auto o_s64 = compute_row_major_strides(out_dims, ostride);
            std::vector<MKL_LONG> i_str(i_s64.begin(), i_s64.end());
            std::vector<MKL_LONG> o_str(o_s64.begin(), o_s64.end());
            const int64_t i_dist = (idist > 0) ? idist : (product_dims(in_dims) * istride);
            const int64_t o_dist = (odist > 0) ? odist : (product_dims(out_dims) * ostride);

            if (custom_layout || istride != 1 || ostride != 1 || has_inembed || has_onembed) {
                DftiSetValue(slot, DFTI_INPUT_STRIDES, swap_c2c_dirs ? o_str.data() : i_str.data());
                DftiSetValue(slot, DFTI_OUTPUT_STRIDES, swap_c2c_dirs ? i_str.data() : o_str.data());
            }
            if (batch > 1) {
                DftiSetValue(slot, DFTI_INPUT_DISTANCE, static_cast<MKL_LONG>(swap_c2c_dirs ? o_dist : i_dist));
                DftiSetValue(slot, DFTI_OUTPUT_DISTANCE, static_cast<MKL_LONG>(swap_c2c_dirs ? i_dist : o_dist));
            }
        }

        status = DftiCommitDescriptor(slot);
        if (status != 0) {
            DftiFreeDescriptor(&slot);
            slot = nullptr;
            return nullptr;
        }
        return slot;
    }

    size_t compute_buffer_span_bytes(bool is_input, bool inplace) const {
        if (is_real_domain_type(type)) {
            const bool is_fwd_type = (type == CUFFT_R2C || type == CUFFT_D2Z);
            const bool is_real_side = (is_input == is_fwd_type);
            if (is_real_side) {
                const auto dims = effective_real_dims(inplace);
                const int64_t stride = is_input ? istride : ostride;
                const int64_t dist_cfg = is_input ? idist : odist;
                const int64_t dist = (dist_cfg > 0) ? dist_cfg : (product_dims(dims) * stride);
                return static_cast<size_t>(std::max<int64_t>(product_dims(dims) * stride, dist * batch)) * elem_size_real(type);
            } else {
                const auto dims = effective_complex_dims();
                const int64_t stride = is_input ? istride : ostride;
                const int64_t dist_cfg = is_input ? idist : odist;
                const int64_t dist = (dist_cfg > 0) ? dist_cfg : (product_dims(dims) * stride);
                return static_cast<size_t>(std::max<int64_t>(product_dims(dims) * stride, dist * batch)) * elem_size_complex(type);
            }
        } else {
            const auto dims = is_input ? (has_inembed ? inembed : n) : (has_onembed ? onembed : n);
            const int64_t stride = is_input ? istride : ostride;
            const int64_t dist_cfg = is_input ? idist : odist;
            const int64_t dist = (dist_cfg > 0) ? dist_cfg : (product_dims(dims) * stride);
            return static_cast<size_t>(std::max<int64_t>(product_dims(dims) * stride, dist * batch)) * elem_size_complex(type);
        }
    }
};

// Handle table
std::mutex g_plans_mu;
std::unordered_map<cufftHandle, std::shared_ptr<CufftPlan>> g_plans;
std::atomic<cufftHandle> g_next_handle{1};

std::shared_ptr<CufftPlan> get_plan(cufftHandle h) {
    std::lock_guard<std::mutex> lk(g_plans_mu);
    auto it = g_plans.find(h);
    return (it == g_plans.end()) ? nullptr : it->second;
}

void warn_fp64_fallback_once() {
    static std::atomic<bool> warned{false};
    bool expected = false;
    if (warned.compare_exchange_strong(expected, true)) {
        A770_WARN("cufft: device lacks native FP64; executing Z2Z/D2Z/Z2D via Intel MKL CPU DFTI fallback");
    }
}

cufftResult configure_plan_locked64(
    CufftPlan& p, int rank, const long long int* n,
    const long long int* inembed, long long int istride, long long int idist,
    const long long int* onembed, long long int ostride, long long int odist,
    cufftType type, long long int batch, bool custom_layout,
    PrecisionMode prec_mode = PrecisionMode::Native) {
    if (rank < 1 || rank > 3 || !n || batch <= 0) return CUFFT_INVALID_VALUE;
    if (!is_valid_type(type)) return CUFFT_INVALID_TYPE;
    if (custom_layout && (istride <= 0 || ostride <= 0)) return CUFFT_INVALID_VALUE;

    p.n.resize(rank);
    for (int i = 0; i < rank; ++i) {
        if (n[i] <= 0) return CUFFT_INVALID_SIZE;
        p.n[i] = static_cast<int64_t>(n[i]);
    }

    p.has_inembed = (inembed != nullptr);
    p.inembed.clear();
    if (p.has_inembed) {
        p.inembed.resize(rank);
        for (int i = 0; i < rank; ++i) {
            if (inembed[i] <= 0) return CUFFT_INVALID_SIZE;
            p.inembed[i] = static_cast<int64_t>(inembed[i]);
        }
    }

    p.has_onembed = (onembed != nullptr);
    p.onembed.clear();
    if (p.has_onembed) {
        p.onembed.resize(rank);
        for (int i = 0; i < rank; ++i) {
            if (onembed[i] <= 0) return CUFFT_INVALID_SIZE;
            p.onembed[i] = static_cast<int64_t>(onembed[i]);
        }
    }

    p.rank = rank;
    p.type = type;
    p.batch = static_cast<int64_t>(batch);
    p.custom_layout = custom_layout;
    p.prec_mode = prec_mode;
    p.istride = custom_layout ? static_cast<int64_t>(istride) : 1;
    p.ostride = custom_layout ? static_cast<int64_t>(ostride) : 1;
    p.idist = custom_layout ? static_cast<int64_t>(idist) : 0;
    p.odist = custom_layout ? static_cast<int64_t>(odist) : 0;
    p.work_size = estimate_work_bytes64(rank, n, inembed, p.istride, p.idist,
                                        onembed, p.ostride, p.odist, type, batch);
    p.configured = true;
    p.clear_descriptors();
    return CUFFT_SUCCESS;
}

cufftResult configure_plan_locked(
    CufftPlan& p, int rank, const int* n,
    const int* inembed, int istride, int idist,
    const int* onembed, int ostride, int odist,
    cufftType type, int batch, bool custom_layout) {
    if (rank < 1 || rank > 3 || !n || batch <= 0) return CUFFT_INVALID_VALUE;
    long long int n64[3] = { 0, 0, 0 };
    long long int ie64[3] = { 0, 0, 0 };
    long long int oe64[3] = { 0, 0, 0 };
    for (int i = 0; i < rank; ++i) {
        n64[i] = n[i];
        if (inembed) ie64[i] = inembed[i];
        if (onembed) oe64[i] = onembed[i];
    }
    return configure_plan_locked64(p, rank, n64,
                                   inembed ? ie64 : nullptr, istride, idist,
                                   onembed ? oe64 : nullptr, ostride, odist,
                                   type, batch, custom_layout, PrecisionMode::Native);
}

bool resolve_xt_types(int inputtype, int outputtype, int executiontype,
                      cufftType& out_type, PrecisionMode& out_mode) {
    // FP32 native
    if (inputtype == A770_CUDA_C_32F && outputtype == A770_CUDA_C_32F && executiontype == A770_CUDA_C_32F) {
        out_type = CUFFT_C2C; out_mode = PrecisionMode::Native; return true;
    }
    if (inputtype == A770_CUDA_R_32F && outputtype == A770_CUDA_C_32F &&
        (executiontype == A770_CUDA_C_32F || executiontype == A770_CUDA_R_32F)) {
        out_type = CUFFT_R2C; out_mode = PrecisionMode::Native; return true;
    }
    if (inputtype == A770_CUDA_C_32F && outputtype == A770_CUDA_R_32F &&
        (executiontype == A770_CUDA_C_32F || executiontype == A770_CUDA_R_32F)) {
        out_type = CUFFT_C2R; out_mode = PrecisionMode::Native; return true;
    }
    // FP64 native (with MKL CPU DFTI fallback on GPUs without FP64)
    if (inputtype == A770_CUDA_C_64F && outputtype == A770_CUDA_C_64F && executiontype == A770_CUDA_C_64F) {
        out_type = CUFFT_Z2Z; out_mode = PrecisionMode::Native; return true;
    }
    if (inputtype == A770_CUDA_R_64F && outputtype == A770_CUDA_C_64F &&
        (executiontype == A770_CUDA_C_64F || executiontype == A770_CUDA_R_64F)) {
        out_type = CUFFT_D2Z; out_mode = PrecisionMode::Native; return true;
    }
    if (inputtype == A770_CUDA_C_64F && outputtype == A770_CUDA_R_64F &&
        (executiontype == A770_CUDA_C_64F || executiontype == A770_CUDA_R_64F)) {
        out_type = CUFFT_Z2D; out_mode = PrecisionMode::Native; return true;
    }
    // FP16 via FP32 staging
    if (inputtype == A770_CUDA_C_16F && outputtype == A770_CUDA_C_16F &&
        (executiontype == A770_CUDA_C_16F || executiontype == A770_CUDA_C_32F)) {
        out_type = CUFFT_C2C; out_mode = PrecisionMode::HalfStaging; return true;
    }
    if (inputtype == A770_CUDA_R_16F && outputtype == A770_CUDA_C_16F &&
        (executiontype == A770_CUDA_C_16F || executiontype == A770_CUDA_R_16F ||
         executiontype == A770_CUDA_C_32F || executiontype == A770_CUDA_R_32F)) {
        out_type = CUFFT_R2C; out_mode = PrecisionMode::HalfStaging; return true;
    }
    if (inputtype == A770_CUDA_C_16F && outputtype == A770_CUDA_R_16F &&
        (executiontype == A770_CUDA_C_16F || executiontype == A770_CUDA_R_16F ||
         executiontype == A770_CUDA_C_32F || executiontype == A770_CUDA_R_32F)) {
        out_type = CUFFT_C2R; out_mode = PrecisionMode::HalfStaging; return true;
    }
    // BF16 via FP32 staging
    if (inputtype == A770_CUDA_C_16BF && outputtype == A770_CUDA_C_16BF &&
        (executiontype == A770_CUDA_C_16BF || executiontype == A770_CUDA_C_32F)) {
        out_type = CUFFT_C2C; out_mode = PrecisionMode::BFloat16Staging; return true;
    }
    if (inputtype == A770_CUDA_R_16BF && outputtype == A770_CUDA_C_16BF &&
        (executiontype == A770_CUDA_C_16BF || executiontype == A770_CUDA_R_16BF ||
         executiontype == A770_CUDA_C_32F || executiontype == A770_CUDA_R_32F)) {
        out_type = CUFFT_R2C; out_mode = PrecisionMode::BFloat16Staging; return true;
    }
    if (inputtype == A770_CUDA_C_16BF && outputtype == A770_CUDA_R_16BF &&
        (executiontype == A770_CUDA_C_16BF || executiontype == A770_CUDA_R_16BF ||
         executiontype == A770_CUDA_C_32F || executiontype == A770_CUDA_R_32F)) {
        out_type = CUFFT_C2R; out_mode = PrecisionMode::BFloat16Staging; return true;
    }
    return false;
}

cufftResult exec_staged_f32_locked(CufftPlan& p, sycl::queue& q, const void* input, void* output, int direction) {
    const bool inplace_orig = (input == output);
    const size_t in_floats = p.compute_buffer_span_bytes(true, inplace_orig) / sizeof(float);
    const size_t out_floats = p.compute_buffer_span_bytes(false, inplace_orig) / sizeof(float);
    if (!p.ensure_staging(q, in_floats, out_floats)) return CUFFT_ALLOC_FAILED;

    float* d_in = p.stage_in;
    float* d_out = p.stage_out;

    if (p.prec_mode == PrecisionMode::HalfStaging) {
        const auto* src = reinterpret_cast<const sycl::half*>(input);
        q.parallel_for(sycl::range<1>(in_floats), [=](sycl::id<1> i) {
            d_in[i] = static_cast<float>(src[i]);
        });
    } else {
        const auto* src = reinterpret_cast<const uint16_t*>(input);
        q.parallel_for(sycl::range<1>(in_floats), [=](sycl::id<1> i) {
            uint32_t u = static_cast<uint32_t>(src[i]) << 16;
            d_in[i] = sycl::bit_cast<float>(u);
        });
    }

    if (p.type == CUFFT_C2C) {
        auto* in_c = reinterpret_cast<std::complex<float>*>(d_in);
        auto* out_c = reinterpret_cast<std::complex<float>*>(d_out);
        if (direction == CUFFT_INVERSE && p.has_asymmetric_c2c()) {
            if (!p.c2cf_oop_bwd) p.c2cf_oop_bwd = p.make_committed_sycl_desc<DescC2CF>(q, false, true);
            dft::compute_backward(*p.c2cf_oop_bwd, in_c, out_c);
        } else {
            if (!p.c2cf_oop) p.c2cf_oop = p.make_committed_sycl_desc<DescC2CF>(q, false, false);
            if (direction == CUFFT_FORWARD) dft::compute_forward(*p.c2cf_oop, in_c, out_c);
            else dft::compute_backward(*p.c2cf_oop, in_c, out_c);
        }
    } else if (p.type == CUFFT_R2C) {
        if (!p.r2cf_oop) p.r2cf_oop = p.make_committed_sycl_desc<DescR2CF>(q, false);
        dft::compute_forward(*p.r2cf_oop, d_in, reinterpret_cast<std::complex<float>*>(d_out));
    } else if (p.type == CUFFT_C2R) {
        if (!p.r2cf_oop) p.r2cf_oop = p.make_committed_sycl_desc<DescR2CF>(q, false);
        dft::compute_backward(*p.r2cf_oop, reinterpret_cast<std::complex<float>*>(d_in), d_out);
    } else {
        return CUFFT_INVALID_TYPE;
    }

    if (p.prec_mode == PrecisionMode::HalfStaging) {
        auto* dst = reinterpret_cast<sycl::half*>(output);
        q.parallel_for(sycl::range<1>(out_floats), [=](sycl::id<1> i) {
            dst[i] = static_cast<sycl::half>(d_out[i]);
        });
    } else {
        auto* dst = reinterpret_cast<uint16_t*>(output);
        q.parallel_for(sycl::range<1>(out_floats), [=](sycl::id<1> i) {
            uint32_t u = sycl::bit_cast<uint32_t>(d_out[i]);
            uint32_t rounding = 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = static_cast<uint16_t>((u + rounding) >> 16);
        });
    }
    return CUFFT_SUCCESS;
}

cufftResult exec_fp64_cpu_fallback(
    CufftPlan& p, sycl::queue& q, const void* idata, void* odata, int direction) {
    warn_fp64_fallback_once();
    const bool inplace = (idata == odata);
    const bool is_complex = (p.type == CUFFT_Z2Z);
    const bool swap_c2c = is_complex && !inplace && direction == CUFFT_INVERSE && p.has_asymmetric_c2c();

    DFTI_DESCRIPTOR_HANDLE desc = p.get_or_create_cpu_dfti(inplace, swap_c2c);
    if (!desc) return CUFFT_INTERNAL_ERROR;

    const size_t in_bytes = p.compute_buffer_span_bytes(true, inplace);
    const size_t out_bytes = p.compute_buffer_span_bytes(false, inplace);
    const size_t buf_bytes = inplace ? std::max(in_bytes, out_bytes) : in_bytes;

    // Synchronize the GPU queue first so upstream device writes are visible.
    q.wait();

    std::vector<uint8_t> h_in(buf_bytes);
    q.memcpy(h_in.data(), idata, buf_bytes).wait();

    MKL_LONG status = 0;
    if (inplace) {
        if (direction == CUFFT_FORWARD || p.type == CUFFT_D2Z) {
            status = DftiComputeForward(desc, h_in.data());
        } else {
            status = DftiComputeBackward(desc, h_in.data());
        }
        if (status != 0) return CUFFT_EXEC_FAILED;
        q.memcpy(odata, h_in.data(), out_bytes).wait();
    } else {
        std::vector<uint8_t> h_out(out_bytes);
        if (direction == CUFFT_FORWARD || p.type == CUFFT_D2Z) {
            status = DftiComputeForward(desc, h_in.data(), h_out.data());
        } else {
            status = DftiComputeBackward(desc, h_in.data(), h_out.data());
        }
        if (status != 0) return CUFFT_EXEC_FAILED;
        q.memcpy(odata, h_out.data(), out_bytes).wait();
    }
    return CUFFT_SUCCESS;
}

} // namespace

// =========================================================================
// Exported cuFFT C API
// =========================================================================

extern "C" {

cufftResult cufftGetVersion(int* version) {
    if (!version) return CUFFT_INVALID_VALUE;
    *version = kCufftVersion;
    return CUFFT_SUCCESS;
}

cufftResult cufftGetProperty(libraryPropertyType type, int* value) {
    if (!value) return CUFFT_INVALID_VALUE;
    switch (type) {
        case A770_LIB_MAJOR_VERSION: *value = kCufftMajor; return CUFFT_SUCCESS;
        case A770_LIB_MINOR_VERSION: *value = kCufftMinor; return CUFFT_SUCCESS;
        case A770_LIB_PATCH_LEVEL:   *value = kCufftPatch; return CUFFT_SUCCESS;
        default: return CUFFT_INVALID_VALUE;
    }
}

cufftResult cufftCreate(cufftHandle* handle) {
    if (!handle) return CUFFT_INVALID_VALUE;
    try {
        if (a770_init() != 0) return CUFFT_SETUP_FAILED;
        auto plan = std::make_shared<CufftPlan>();
        cufftHandle h = g_next_handle.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(g_plans_mu);
        g_plans[h] = std::move(plan);
        *handle = h;
        A770_TRACE("cufftCreate -> handle=%d", h);
        return CUFFT_SUCCESS;
    } catch (...) {
        return CUFFT_ALLOC_FAILED;
    }
}

cufftResult cufftDestroy(cufftHandle plan) {
    try {
        std::lock_guard<std::mutex> lk(g_plans_mu);
        auto it = g_plans.find(plan);
        if (it == g_plans.end()) return CUFFT_INVALID_PLAN;
        g_plans.erase(it);
        A770_TRACE("cufftDestroy handle=%d", plan);
        return CUFFT_SUCCESS;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftSetStream(cufftHandle plan, cudaStream_t stream) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (p->stream != stream) {
            p->stream = stream;
            p->clear_descriptors();
        }
        return CUFFT_SUCCESS;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftSetAutoAllocation(cufftHandle plan, int autoAllocate) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        p->auto_allocate = autoAllocate ? 1 : 0;
        return CUFFT_SUCCESS;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftSetWorkArea(cufftHandle plan, void* workArea) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        p->work_area = workArea;
        return CUFFT_SUCCESS;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftEstimate1d(int nx, cufftType type, int batch, size_t* workSize) {
    if (!workSize) return CUFFT_INVALID_VALUE;
    if (nx <= 0 || batch <= 0) return CUFFT_INVALID_SIZE;
    if (!is_valid_type(type)) return CUFFT_INVALID_TYPE;
    int n[1] = { nx };
    *workSize = estimate_work_bytes(1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch);
    return CUFFT_SUCCESS;
}

cufftResult cufftEstimate2d(int nx, int ny, cufftType type, size_t* workSize) {
    if (!workSize) return CUFFT_INVALID_VALUE;
    if (nx <= 0 || ny <= 0) return CUFFT_INVALID_SIZE;
    if (!is_valid_type(type)) return CUFFT_INVALID_TYPE;
    int n[2] = { nx, ny };
    *workSize = estimate_work_bytes(2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1);
    return CUFFT_SUCCESS;
}

cufftResult cufftEstimate3d(int nx, int ny, int nz, cufftType type, size_t* workSize) {
    if (!workSize) return CUFFT_INVALID_VALUE;
    if (nx <= 0 || ny <= 0 || nz <= 0) return CUFFT_INVALID_SIZE;
    if (!is_valid_type(type)) return CUFFT_INVALID_TYPE;
    int n[3] = { nx, ny, nz };
    *workSize = estimate_work_bytes(3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1);
    return CUFFT_SUCCESS;
}

cufftResult cufftEstimateMany(
    int rank, int* n,
    int* inembed, int istride, int idist,
    int* onembed, int ostride, int odist,
    cufftType type, int batch, size_t* workSize) {
    if (!workSize || !n || rank < 1 || rank > 3 || batch <= 0) return CUFFT_INVALID_VALUE;
    if (!is_valid_type(type)) return CUFFT_INVALID_TYPE;
    *workSize = estimate_work_bytes(rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch);
    return CUFFT_SUCCESS;
}

cufftResult cufftGetSize(cufftHandle handle, size_t* workSize) {
    if (!workSize) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(handle);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (!p->configured) return CUFFT_INVALID_PLAN;
        *workSize = p->work_size;
        return CUFFT_SUCCESS;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftGetSize1d(cufftHandle handle, int nx, cufftType type, int batch, size_t* workSize) {
    if (!get_plan(handle)) return CUFFT_INVALID_PLAN;
    return cufftEstimate1d(nx, type, batch, workSize);
}

cufftResult cufftGetSize2d(cufftHandle handle, int nx, int ny, cufftType type, size_t* workSize) {
    if (!get_plan(handle)) return CUFFT_INVALID_PLAN;
    return cufftEstimate2d(nx, ny, type, workSize);
}

cufftResult cufftGetSize3d(cufftHandle handle, int nx, int ny, int nz, cufftType type, size_t* workSize) {
    if (!get_plan(handle)) return CUFFT_INVALID_PLAN;
    return cufftEstimate3d(nx, ny, nz, type, workSize);
}

cufftResult cufftGetSizeMany(
    cufftHandle handle, int rank, int* n,
    int* inembed, int istride, int idist,
    int* onembed, int ostride, int odist,
    cufftType type, int batch, size_t* workSize) {
    if (!get_plan(handle)) return CUFFT_INVALID_PLAN;
    return cufftEstimateMany(rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch, workSize);
}

cufftResult cufftGetSizeMany64(
    cufftHandle handle, int rank, long long int* n,
    long long int* inembed, long long int istride, long long int idist,
    long long int* onembed, long long int ostride, long long int odist,
    cufftType type, long long int batch, size_t* workSize) {
    if (!get_plan(handle)) return CUFFT_INVALID_PLAN;
    if (!workSize || !n || rank < 1 || rank > 3 || batch <= 0) return CUFFT_INVALID_VALUE;
    if (!is_valid_type(type)) return CUFFT_INVALID_TYPE;
    *workSize = estimate_work_bytes64(rank, n, inembed, istride, idist, onembed, ostride, odist, type, batch);
    return CUFFT_SUCCESS;
}

cufftResult cufftMakePlanMany64(
    cufftHandle plan, int rank, long long int* n,
    long long int* inembed, long long int istride, long long int idist,
    long long int* onembed, long long int ostride, long long int odist,
    cufftType type, long long int batch, size_t* workSize) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        cufftResult r = configure_plan_locked64(*p, rank, n, inembed, istride, idist,
                                                onembed, ostride, odist, type, batch, true, PrecisionMode::Native);
        if (r == CUFFT_SUCCESS && workSize) *workSize = p->work_size;
        return r;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftXtGetSizeMany(
    cufftHandle plan, int rank, long long int* n,
    long long int* inembed, long long int istride, long long int idist, int inputtype,
    long long int* onembed, long long int ostride, long long int odist, int outputtype,
    long long int batch, size_t* workSize, int executiontype) {
    if (!get_plan(plan)) return CUFFT_INVALID_PLAN;
    if (!workSize || !n || rank < 1 || rank > 3 || batch <= 0) return CUFFT_INVALID_VALUE;
    cufftType mapped = CUFFT_C2C;
    PrecisionMode mode = PrecisionMode::Native;
    if (!resolve_xt_types(inputtype, outputtype, executiontype, mapped, mode)) return CUFFT_NOT_SUPPORTED;
    *workSize = estimate_work_bytes64(rank, n, inembed, istride, idist, onembed, ostride, odist, mapped, batch);
    return CUFFT_SUCCESS;
}

cufftResult cufftXtMakePlanMany(
    cufftHandle plan, int rank, long long int* n,
    long long int* inembed, long long int istride, long long int idist, int inputtype,
    long long int* onembed, long long int ostride, long long int odist, int outputtype,
    long long int batch, size_t* workSize, int executiontype) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        cufftType mapped = CUFFT_C2C;
        PrecisionMode mode = PrecisionMode::Native;
        if (!resolve_xt_types(inputtype, outputtype, executiontype, mapped, mode)) return CUFFT_NOT_SUPPORTED;
        std::lock_guard<std::mutex> lk(p->mu);
        cufftResult r = configure_plan_locked64(*p, rank, n, inembed, istride, idist,
                                                onembed, ostride, odist, mapped, batch, true, mode);
        if (r == CUFFT_SUCCESS && workSize) *workSize = p->work_size;
        return r;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftXtSetWorkArea(cufftHandle plan, void* workArea) {
    return cufftSetWorkArea(plan, workArea);
}

cufftResult cufftXtSetWorkAreaPolicy(cufftHandle plan, int policy, size_t* workSize) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        p->work_area_policy = policy;
        if (workSize) *workSize = p->configured ? p->work_size : 0;
        return CUFFT_SUCCESS;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftExecC2C(cufftHandle plan, cufftComplex* idata, cufftComplex* odata, int direction);
cufftResult cufftExecR2C(cufftHandle plan, cufftReal* idata, cufftComplex* odata);
cufftResult cufftExecC2R(cufftHandle plan, cufftComplex* idata, cufftReal* odata);
cufftResult cufftExecZ2Z(cufftHandle plan, cufftDoubleComplex* idata, cufftDoubleComplex* odata, int direction);
cufftResult cufftExecD2Z(cufftHandle plan, cufftDoubleReal* idata, cufftDoubleComplex* odata);
cufftResult cufftExecZ2D(cufftHandle plan, cufftDoubleComplex* idata, cufftDoubleReal* odata);

cufftResult cufftXtExec(cufftHandle plan, void* input, void* output, int direction) {
    if (!input || !output) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        cufftType t;
        PrecisionMode mode;
        {
            std::lock_guard<std::mutex> lk(p->mu);
            if (!p->configured) return CUFFT_INVALID_PLAN;
            t = p->type;
            mode = p->prec_mode;
            if (mode != PrecisionMode::Native) {
                sycl::queue* q = p->resolve_queue();
                if (!q) return CUFFT_SETUP_FAILED;
                return exec_staged_f32_locked(*p, *q, input, output, direction);
            }
        }
        switch (t) {
            case CUFFT_C2C:
                return cufftExecC2C(plan, reinterpret_cast<cufftComplex*>(input),
                                    reinterpret_cast<cufftComplex*>(output), direction);
            case CUFFT_R2C:
                return cufftExecR2C(plan, reinterpret_cast<cufftReal*>(input),
                                    reinterpret_cast<cufftComplex*>(output));
            case CUFFT_C2R:
                return cufftExecC2R(plan, reinterpret_cast<cufftComplex*>(input),
                                    reinterpret_cast<cufftReal*>(output));
            case CUFFT_Z2Z:
                return cufftExecZ2Z(plan, reinterpret_cast<cufftDoubleComplex*>(input),
                                    reinterpret_cast<cufftDoubleComplex*>(output), direction);
            case CUFFT_D2Z:
                return cufftExecD2Z(plan, reinterpret_cast<cufftDoubleReal*>(input),
                                    reinterpret_cast<cufftDoubleComplex*>(output));
            case CUFFT_Z2D:
                return cufftExecZ2D(plan, reinterpret_cast<cufftDoubleComplex*>(input),
                                    reinterpret_cast<cufftDoubleReal*>(output));
            default:
                return CUFFT_INVALID_TYPE;
        }
    } catch (const std::exception& e) {
        A770_WARN("cufftXtExec failed: %s", e.what());
        return CUFFT_EXEC_FAILED;
    } catch (...) {
        return CUFFT_EXEC_FAILED;
    }
}

cufftResult cufftXtSetGPUs(cufftHandle handle, int nGPUs, int* whichGPUs) {
    (void)whichGPUs;
    auto p = get_plan(handle);
    if (!p) return CUFFT_INVALID_PLAN;
    if (nGPUs <= 0) return CUFFT_INVALID_VALUE;
    if (nGPUs > 1) return CUFFT_NOT_SUPPORTED;
    return CUFFT_SUCCESS;
}

cufftResult cufftXtMemcpy(cufftHandle plan, void* dstPointer, void* srcPointer, int type) {
    if (!get_plan(plan)) return CUFFT_INVALID_PLAN;
    if (!dstPointer || !srcPointer) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        std::lock_guard<std::mutex> lk(p->mu);
        sycl::queue* q = p->resolve_queue();
        if (!q) return CUFFT_SETUP_FAILED;
        if (type == CUFFT_COPY_HOST_TO_DEVICE) {
            auto* dst = reinterpret_cast<cudaLibXtDesc_t*>(dstPointer);
            if (!dst->descriptor || dst->descriptor->nGPUs != 1 || !dst->descriptor->data[0]) return CUFFT_INVALID_VALUE;
            q->memcpy(dst->descriptor->data[0], srcPointer, dst->descriptor->size[0]).wait();
            return CUFFT_SUCCESS;
        } else if (type == CUFFT_COPY_DEVICE_TO_HOST) {
            auto* src = reinterpret_cast<cudaLibXtDesc_t*>(srcPointer);
            if (!src->descriptor || src->descriptor->nGPUs != 1 || !src->descriptor->data[0]) return CUFFT_INVALID_VALUE;
            q->memcpy(dstPointer, src->descriptor->data[0], src->descriptor->size[0]).wait();
            return CUFFT_SUCCESS;
        } else if (type == CUFFT_COPY_DEVICE_TO_DEVICE) {
            auto* dst = reinterpret_cast<cudaLibXtDesc_t*>(dstPointer);
            auto* src = reinterpret_cast<cudaLibXtDesc_t*>(srcPointer);
            if (!dst->descriptor || !src->descriptor ||
                dst->descriptor->nGPUs != 1 || src->descriptor->nGPUs != 1 ||
                !dst->descriptor->data[0] || !src->descriptor->data[0]) return CUFFT_INVALID_VALUE;
            size_t nbytes = std::min(dst->descriptor->size[0], src->descriptor->size[0]);
            q->memcpy(dst->descriptor->data[0], src->descriptor->data[0], nbytes).wait();
            return CUFFT_SUCCESS;
        }
        return CUFFT_INVALID_VALUE;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftXtExecDescriptorC2C(cufftHandle plan, cudaLibXtDesc_t* input, cudaLibXtDesc_t* output, int direction) {
    if (!input || !output || !input->descriptor || !output->descriptor) return CUFFT_INVALID_VALUE;
    if (input->descriptor->nGPUs != 1 || output->descriptor->nGPUs != 1) return CUFFT_NOT_SUPPORTED;
    return cufftExecC2C(plan,
                        reinterpret_cast<cufftComplex*>(input->descriptor->data[0]),
                        reinterpret_cast<cufftComplex*>(output->descriptor->data[0]),
                        direction);
}

cufftResult cufftXtExecDescriptorZ2Z(cufftHandle plan, cudaLibXtDesc_t* input, cudaLibXtDesc_t* output, int direction) {
    if (!input || !output || !input->descriptor || !output->descriptor) return CUFFT_INVALID_VALUE;
    if (input->descriptor->nGPUs != 1 || output->descriptor->nGPUs != 1) return CUFFT_NOT_SUPPORTED;
    return cufftExecZ2Z(plan,
                        reinterpret_cast<cufftDoubleComplex*>(input->descriptor->data[0]),
                        reinterpret_cast<cufftDoubleComplex*>(output->descriptor->data[0]),
                        direction);
}

cufftResult cufftMakePlan1d(cufftHandle plan, int nx, cufftType type, int batch, size_t* workSize) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        int n[1] = { nx };
        std::lock_guard<std::mutex> lk(p->mu);
        cufftResult r = configure_plan_locked(*p, 1, n, nullptr, 1, 0, nullptr, 1, 0, type, batch, false);
        if (r == CUFFT_SUCCESS && workSize) *workSize = p->work_size;
        return r;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftMakePlan2d(cufftHandle plan, int nx, int ny, cufftType type, size_t* workSize) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        int n[2] = { nx, ny };
        std::lock_guard<std::mutex> lk(p->mu);
        cufftResult r = configure_plan_locked(*p, 2, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, false);
        if (r == CUFFT_SUCCESS && workSize) *workSize = p->work_size;
        return r;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftMakePlan3d(cufftHandle plan, int nx, int ny, int nz, cufftType type, size_t* workSize) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        int n[3] = { nx, ny, nz };
        std::lock_guard<std::mutex> lk(p->mu);
        cufftResult r = configure_plan_locked(*p, 3, n, nullptr, 1, 0, nullptr, 1, 0, type, 1, false);
        if (r == CUFFT_SUCCESS && workSize) *workSize = p->work_size;
        return r;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftMakePlanMany(
    cufftHandle plan, int rank, int* n,
    int* inembed, int istride, int idist,
    int* onembed, int ostride, int odist,
    cufftType type, int batch, size_t* workSize) {
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        cufftResult r = configure_plan_locked(*p, rank, n, inembed, istride, idist,
                                              onembed, ostride, odist, type, batch, true);
        if (r == CUFFT_SUCCESS && workSize) *workSize = p->work_size;
        return r;
    } catch (...) {
        return CUFFT_INTERNAL_ERROR;
    }
}

cufftResult cufftPlan1d(cufftHandle* plan, int nx, cufftType type, int batch) {
    if (!plan) return CUFFT_INVALID_VALUE;
    cufftHandle h = 0;
    cufftResult r = cufftCreate(&h);
    if (r != CUFFT_SUCCESS) return r;
    r = cufftMakePlan1d(h, nx, type, batch, nullptr);
    if (r != CUFFT_SUCCESS) {
        cufftDestroy(h);
        return r;
    }
    *plan = h;
    return CUFFT_SUCCESS;
}

cufftResult cufftPlan2d(cufftHandle* plan, int nx, int ny, cufftType type) {
    if (!plan) return CUFFT_INVALID_VALUE;
    cufftHandle h = 0;
    cufftResult r = cufftCreate(&h);
    if (r != CUFFT_SUCCESS) return r;
    r = cufftMakePlan2d(h, nx, ny, type, nullptr);
    if (r != CUFFT_SUCCESS) {
        cufftDestroy(h);
        return r;
    }
    *plan = h;
    return CUFFT_SUCCESS;
}

cufftResult cufftPlan3d(cufftHandle* plan, int nx, int ny, int nz, cufftType type) {
    if (!plan) return CUFFT_INVALID_VALUE;
    cufftHandle h = 0;
    cufftResult r = cufftCreate(&h);
    if (r != CUFFT_SUCCESS) return r;
    r = cufftMakePlan3d(h, nx, ny, nz, type, nullptr);
    if (r != CUFFT_SUCCESS) {
        cufftDestroy(h);
        return r;
    }
    *plan = h;
    return CUFFT_SUCCESS;
}

cufftResult cufftPlanMany(
    cufftHandle* plan, int rank, int* n,
    int* inembed, int istride, int idist,
    int* onembed, int ostride, int odist,
    cufftType type, int batch) {
    if (!plan) return CUFFT_INVALID_VALUE;
    cufftHandle h = 0;
    cufftResult r = cufftCreate(&h);
    if (r != CUFFT_SUCCESS) return r;
    r = cufftMakePlanMany(h, rank, n, inembed, istride, idist,
                          onembed, ostride, odist, type, batch, nullptr);
    if (r != CUFFT_SUCCESS) {
        cufftDestroy(h);
        return r;
    }
    *plan = h;
    return CUFFT_SUCCESS;
}

cufftResult cufftExecC2C(cufftHandle plan, cufftComplex* idata, cufftComplex* odata, int direction) {
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    if (direction != CUFFT_FORWARD && direction != CUFFT_INVERSE) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (!p->configured || p->type != CUFFT_C2C) return CUFFT_INVALID_TYPE;
        sycl::queue* q = p->resolve_queue();
        if (!q) return CUFFT_SETUP_FAILED;

        auto* in_ptr = reinterpret_cast<std::complex<float>*>(idata);
        auto* out_ptr = reinterpret_cast<std::complex<float>*>(odata);
        const bool inplace = (idata == odata);

        if (inplace) {
            if (!p->c2cf_ip) p->c2cf_ip = p->make_committed_sycl_desc<DescC2CF>(*q, true);
            if (direction == CUFFT_FORWARD) {
                dft::compute_forward(*p->c2cf_ip, in_ptr);
            } else {
                dft::compute_backward(*p->c2cf_ip, in_ptr);
            }
        } else {
            if (direction == CUFFT_INVERSE && p->has_asymmetric_c2c()) {
                if (!p->c2cf_oop_bwd) p->c2cf_oop_bwd = p->make_committed_sycl_desc<DescC2CF>(*q, false, true);
                dft::compute_backward(*p->c2cf_oop_bwd, in_ptr, out_ptr);
            } else {
                if (!p->c2cf_oop) p->c2cf_oop = p->make_committed_sycl_desc<DescC2CF>(*q, false, false);
                if (direction == CUFFT_FORWARD) {
                    dft::compute_forward(*p->c2cf_oop, in_ptr, out_ptr);
                } else {
                    dft::compute_backward(*p->c2cf_oop, in_ptr, out_ptr);
                }
            }
        }
        return CUFFT_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("cufftExecC2C failed: %s", e.what());
        return CUFFT_EXEC_FAILED;
    } catch (...) {
        return CUFFT_EXEC_FAILED;
    }
}

cufftResult cufftExecR2C(cufftHandle plan, cufftReal* idata, cufftComplex* odata) {
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (!p->configured || p->type != CUFFT_R2C) return CUFFT_INVALID_TYPE;
        sycl::queue* q = p->resolve_queue();
        if (!q) return CUFFT_SETUP_FAILED;

        const bool inplace = (reinterpret_cast<void*>(idata) == reinterpret_cast<void*>(odata));
        if (inplace) {
            if (!p->r2cf_ip) p->r2cf_ip = p->make_committed_sycl_desc<DescR2CF>(*q, true);
            dft::compute_forward(*p->r2cf_ip, idata);
        } else {
            if (!p->r2cf_oop) p->r2cf_oop = p->make_committed_sycl_desc<DescR2CF>(*q, false);
            dft::compute_forward(*p->r2cf_oop, idata, reinterpret_cast<std::complex<float>*>(odata));
        }
        return CUFFT_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("cufftExecR2C failed: %s", e.what());
        return CUFFT_EXEC_FAILED;
    } catch (...) {
        return CUFFT_EXEC_FAILED;
    }
}

cufftResult cufftExecC2R(cufftHandle plan, cufftComplex* idata, cufftReal* odata) {
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (!p->configured || p->type != CUFFT_C2R) return CUFFT_INVALID_TYPE;
        sycl::queue* q = p->resolve_queue();
        if (!q) return CUFFT_SETUP_FAILED;

        const bool inplace = (reinterpret_cast<void*>(idata) == reinterpret_cast<void*>(odata));
        if (inplace) {
            if (!p->r2cf_ip) p->r2cf_ip = p->make_committed_sycl_desc<DescR2CF>(*q, true);
            dft::compute_backward(*p->r2cf_ip, odata);
        } else {
            if (!p->r2cf_oop) p->r2cf_oop = p->make_committed_sycl_desc<DescR2CF>(*q, false);
            dft::compute_backward(*p->r2cf_oop, reinterpret_cast<std::complex<float>*>(idata), odata);
        }
        return CUFFT_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("cufftExecC2R failed: %s", e.what());
        return CUFFT_EXEC_FAILED;
    } catch (...) {
        return CUFFT_EXEC_FAILED;
    }
}

cufftResult cufftExecZ2Z(cufftHandle plan, cufftDoubleComplex* idata, cufftDoubleComplex* odata, int direction) {
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    if (direction != CUFFT_FORWARD && direction != CUFFT_INVERSE) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (!p->configured || p->type != CUFFT_Z2Z) return CUFFT_INVALID_TYPE;
        sycl::queue* q = p->resolve_queue();
        if (!q) return CUFFT_SETUP_FAILED;

        if (!q->get_device().has(sycl::aspect::fp64)) {
            return exec_fp64_cpu_fallback(*p, *q, idata, odata, direction);
        }

        auto* in_ptr = reinterpret_cast<std::complex<double>*>(idata);
        auto* out_ptr = reinterpret_cast<std::complex<double>*>(odata);
        const bool inplace = (idata == odata);
        if (inplace) {
            if (!p->c2cd_ip) p->c2cd_ip = p->make_committed_sycl_desc<DescC2CD>(*q, true);
            if (direction == CUFFT_FORWARD) {
                dft::compute_forward(*p->c2cd_ip, in_ptr);
            } else {
                dft::compute_backward(*p->c2cd_ip, in_ptr);
            }
        } else {
            if (direction == CUFFT_INVERSE && p->has_asymmetric_c2c()) {
                if (!p->c2cd_oop_bwd) p->c2cd_oop_bwd = p->make_committed_sycl_desc<DescC2CD>(*q, false, true);
                dft::compute_backward(*p->c2cd_oop_bwd, in_ptr, out_ptr);
            } else {
                if (!p->c2cd_oop) p->c2cd_oop = p->make_committed_sycl_desc<DescC2CD>(*q, false, false);
                if (direction == CUFFT_FORWARD) {
                    dft::compute_forward(*p->c2cd_oop, in_ptr, out_ptr);
                } else {
                    dft::compute_backward(*p->c2cd_oop, in_ptr, out_ptr);
                }
            }
        }
        return CUFFT_SUCCESS;
    } catch (const oneapi::mkl::unimplemented&) {
        try {
            auto p = get_plan(plan);
            if (!p) return CUFFT_INVALID_PLAN;
            std::lock_guard<std::mutex> lk(p->mu);
            sycl::queue* q = p->resolve_queue();
            if (!q) return CUFFT_SETUP_FAILED;
            return exec_fp64_cpu_fallback(*p, *q, idata, odata, direction);
        } catch (...) {
            return CUFFT_EXEC_FAILED;
        }
    } catch (const std::exception& e) {
        A770_WARN("cufftExecZ2Z failed: %s", e.what());
        return CUFFT_EXEC_FAILED;
    } catch (...) {
        return CUFFT_EXEC_FAILED;
    }
}

cufftResult cufftExecD2Z(cufftHandle plan, cufftDoubleReal* idata, cufftDoubleComplex* odata) {
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (!p->configured || p->type != CUFFT_D2Z) return CUFFT_INVALID_TYPE;
        sycl::queue* q = p->resolve_queue();
        if (!q) return CUFFT_SETUP_FAILED;

        if (!q->get_device().has(sycl::aspect::fp64)) {
            return exec_fp64_cpu_fallback(*p, *q, idata, odata, CUFFT_FORWARD);
        }

        const bool inplace = (reinterpret_cast<void*>(idata) == reinterpret_cast<void*>(odata));
        if (inplace) {
            if (!p->r2cd_ip) p->r2cd_ip = p->make_committed_sycl_desc<DescR2CD>(*q, true);
            dft::compute_forward(*p->r2cd_ip, idata);
        } else {
            if (!p->r2cd_oop) p->r2cd_oop = p->make_committed_sycl_desc<DescR2CD>(*q, false);
            dft::compute_forward(*p->r2cd_oop, idata, reinterpret_cast<std::complex<double>*>(odata));
        }
        return CUFFT_SUCCESS;
    } catch (const oneapi::mkl::unimplemented&) {
        try {
            auto p = get_plan(plan);
            if (!p) return CUFFT_INVALID_PLAN;
            std::lock_guard<std::mutex> lk(p->mu);
            sycl::queue* q = p->resolve_queue();
            if (!q) return CUFFT_SETUP_FAILED;
            return exec_fp64_cpu_fallback(*p, *q, idata, odata, CUFFT_FORWARD);
        } catch (...) {
            return CUFFT_EXEC_FAILED;
        }
    } catch (const std::exception& e) {
        A770_WARN("cufftExecD2Z failed: %s", e.what());
        return CUFFT_EXEC_FAILED;
    } catch (...) {
        return CUFFT_EXEC_FAILED;
    }
}

cufftResult cufftExecZ2D(cufftHandle plan, cufftDoubleComplex* idata, cufftDoubleReal* odata) {
    if (!idata || !odata) return CUFFT_INVALID_VALUE;
    try {
        auto p = get_plan(plan);
        if (!p) return CUFFT_INVALID_PLAN;
        std::lock_guard<std::mutex> lk(p->mu);
        if (!p->configured || p->type != CUFFT_Z2D) return CUFFT_INVALID_TYPE;
        sycl::queue* q = p->resolve_queue();
        if (!q) return CUFFT_SETUP_FAILED;

        if (!q->get_device().has(sycl::aspect::fp64)) {
            return exec_fp64_cpu_fallback(*p, *q, idata, odata, CUFFT_INVERSE);
        }

        const bool inplace = (reinterpret_cast<void*>(idata) == reinterpret_cast<void*>(odata));
        if (inplace) {
            if (!p->r2cd_ip) p->r2cd_ip = p->make_committed_sycl_desc<DescR2CD>(*q, true);
            dft::compute_backward(*p->r2cd_ip, odata);
        } else {
            if (!p->r2cd_oop) p->r2cd_oop = p->make_committed_sycl_desc<DescR2CD>(*q, false);
            dft::compute_backward(*p->r2cd_oop, reinterpret_cast<std::complex<double>*>(idata), odata);
        }
        return CUFFT_SUCCESS;
    } catch (const oneapi::mkl::unimplemented&) {
        try {
            auto p = get_plan(plan);
            if (!p) return CUFFT_INVALID_PLAN;
            std::lock_guard<std::mutex> lk(p->mu);
            sycl::queue* q = p->resolve_queue();
            if (!q) return CUFFT_SETUP_FAILED;
            return exec_fp64_cpu_fallback(*p, *q, idata, odata, CUFFT_INVERSE);
        } catch (...) {
            return CUFFT_EXEC_FAILED;
        }
    } catch (const std::exception& e) {
        A770_WARN("cufftExecZ2D failed: %s", e.what());
        return CUFFT_EXEC_FAILED;
    } catch (...) {
        return CUFFT_EXEC_FAILED;
    }
}

} // extern "C"
