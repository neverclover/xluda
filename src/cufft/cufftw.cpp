#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <malloc.h>
#include <mutex>
#include <vector>

#include "cuda_a770/a770_log.h"

// =========================================================================
// Minimal cuFFT + CUDA Runtime imports (linked via cufft64_11.lib / cudart64_12.lib)
// =========================================================================

extern "C" {

using cufftHandle = int;
using cufftResult = int;
using cufftType = int;
struct cufftComplex { float x, y; };
struct cufftDoubleComplex { double x, y; };

static constexpr cufftResult CUFFT_SUCCESS = 0;
static constexpr cufftType CUFFT_R2C = 0x2a;
static constexpr cufftType CUFFT_C2R = 0x2c;
static constexpr cufftType CUFFT_C2C = 0x29;
static constexpr cufftType CUFFT_D2Z = 0x6a;
static constexpr cufftType CUFFT_Z2D = 0x6c;
static constexpr cufftType CUFFT_Z2Z = 0x69;
static constexpr int CUFFT_FORWARD = -1;
static constexpr int CUFFT_INVERSE = 1;

cufftResult cufftCreate(cufftHandle* handle);
cufftResult cufftDestroy(cufftHandle plan);
cufftResult cufftMakePlanMany64(
    cufftHandle plan, int rank, long long int* n,
    long long int* inembed, long long int istride, long long int idist,
    long long int* onembed, long long int ostride, long long int odist,
    cufftType type, long long int batch, size_t* workSize);
cufftResult cufftXtExec(cufftHandle plan, void* input, void* output, int direction);

// CUDA Runtime
using cudaError_t = int;
static constexpr cudaError_t cudaSuccess = 0;
static constexpr int cudaMemcpyHostToDevice = 1;
static constexpr int cudaMemcpyDeviceToHost = 2;

struct cudaPointerAttributes {
    int type;       // 0=unregistered, 1=host, 2=device, 3=managed
    int device;
    void* devicePointer;
    void* hostPointer;
};

cudaError_t cudaMalloc(void** devPtr, size_t size);
cudaError_t cudaFree(void* devPtr);
cudaError_t cudaMemcpy(void* dst, const void* src, size_t count, int kind);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaPointerGetAttributes(cudaPointerAttributes* attributes, const void* ptr);
cudaError_t cudaGetLastError(void);

// FFTW types
using fftw_complex = double[2];
using fftwf_complex = float[2];

struct fftw_iodim {
    int n;
    int is;
    int os;
};

struct fftw_iodim64 {
    ptrdiff_t n;
    ptrdiff_t is;
    ptrdiff_t os;
};

} // extern "C"

namespace {

struct CufftwPlan {
    std::mutex mu;
    cufftHandle handle = 0;
    cufftType type = CUFFT_C2C;
    int sign = CUFFT_FORWARD;
    int rank = 1;
    bool is_double = false;
    bool inplace = false;
    void* default_in = nullptr;
    void* default_out = nullptr;
    size_t in_bytes = 0;
    size_t out_bytes = 0;
    int64_t total_elems = 1;
    int64_t batch = 1;

    // Reusable device scratch buffers for host-pointer calls
    void* d_in = nullptr;
    size_t d_in_cap = 0;
    void* d_out = nullptr;
    size_t d_out_cap = 0;

    ~CufftwPlan() {
        if (d_in) { cudaFree(d_in); d_in = nullptr; }
        if (d_out) { cudaFree(d_out); d_out = nullptr; }
        if (handle) { cufftDestroy(handle); handle = 0; }
    }

    bool ensure_device_buf(void*& ptr, size_t& cap, size_t needed) {
        if (needed == 0) return false;
        if (ptr && cap >= needed) return true;
        if (ptr) { cudaFree(ptr); ptr = nullptr; cap = 0; }
        if (cudaMalloc(&ptr, needed) != cudaSuccess || !ptr) {
            ptr = nullptr;
            cap = 0;
            return false;
        }
        cap = needed;
        return true;
    }
};

double g_timelimit_d = -1.0;
double g_timelimit_f = -1.0;

bool is_device_ptr(const void* ptr) {
    if (!ptr) return false;
    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.type == 2 || attr.type == 3;
}

int64_t prod_dims(const long long int* d, int rank) {
    int64_t p = 1;
    for (int i = 0; i < rank; ++i) {
        if (d[i] <= 0) return 0;
        p *= d[i];
    }
    return p;
}

void compute_io_bytes(
    cufftType type, bool is_double, int rank, const long long int* n,
    const long long int* inembed, long long int istride, long long int idist,
    const long long int* onembed, long long int ostride, long long int odist,
    long long int batch, bool inplace, size_t& in_bytes, size_t& out_bytes) {
    const size_t real_sz = is_double ? sizeof(double) : sizeof(float);
    const size_t cplx_sz = is_double ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);

    long long int ie[3] = { 0, 0, 0 }, oe[3] = { 0, 0, 0 };
    for (int i = 0; i < rank; ++i) {
        ie[i] = inembed ? inembed[i] : n[i];
        oe[i] = onembed ? onembed[i] : n[i];
    }

    if (type == CUFFT_R2C || type == CUFFT_D2Z) {
        if (!inembed && inplace) ie[rank - 1] = 2 * (n[rank - 1] / 2 + 1);
        if (!onembed) oe[rank - 1] = n[rank - 1] / 2 + 1;
        int64_t id = idist > 0 ? idist : prod_dims(ie, rank) * istride;
        int64_t od = odist > 0 ? odist : prod_dims(oe, rank) * ostride;
        in_bytes = static_cast<size_t>(std::max<int64_t>(prod_dims(ie, rank) * istride, id * batch)) * real_sz;
        out_bytes = static_cast<size_t>(std::max<int64_t>(prod_dims(oe, rank) * ostride, od * batch)) * cplx_sz;
    } else if (type == CUFFT_C2R || type == CUFFT_Z2D) {
        if (!inembed) ie[rank - 1] = n[rank - 1] / 2 + 1;
        if (!onembed && inplace) oe[rank - 1] = 2 * (n[rank - 1] / 2 + 1);
        int64_t id = idist > 0 ? idist : prod_dims(ie, rank) * istride;
        int64_t od = odist > 0 ? odist : prod_dims(oe, rank) * ostride;
        in_bytes = static_cast<size_t>(std::max<int64_t>(prod_dims(ie, rank) * istride, id * batch)) * cplx_sz;
        out_bytes = static_cast<size_t>(std::max<int64_t>(prod_dims(oe, rank) * ostride, od * batch)) * real_sz;
    } else {
        int64_t id = idist > 0 ? idist : prod_dims(ie, rank) * istride;
        int64_t od = odist > 0 ? odist : prod_dims(oe, rank) * ostride;
        in_bytes = static_cast<size_t>(std::max<int64_t>(prod_dims(ie, rank) * istride, id * batch)) * cplx_sz;
        out_bytes = static_cast<size_t>(std::max<int64_t>(prod_dims(oe, rank) * ostride, od * batch)) * cplx_sz;
    }
}

void* make_plan_impl(
    int rank, const long long int* n,
    const long long int* inembed, long long int istride, long long int idist,
    const long long int* onembed, long long int ostride, long long int odist,
    long long int batch, cufftType type, bool is_double,
    void* in_ptr, void* out_ptr, int sign) {
    if (rank < 1 || rank > 3 || !n || batch <= 0) return nullptr;
    if (istride <= 0) istride = 1;
    if (ostride <= 0) ostride = 1;
    long long int total = prod_dims(n, rank);
    if (total <= 0) return nullptr;

    cufftHandle h = 0;
    if (cufftCreate(&h) != CUFFT_SUCCESS || !h) return nullptr;

    long long int n_mut[3] = { 0, 0, 0 };
    long long int ie_mut[3] = { 0, 0, 0 };
    long long int oe_mut[3] = { 0, 0, 0 };
    for (int i = 0; i < rank; ++i) {
        n_mut[i] = n[i];
        if (inembed) ie_mut[i] = inembed[i];
        if (onembed) oe_mut[i] = onembed[i];
    }

    size_t work = 0;
    cufftResult r = cufftMakePlanMany64(
        h, rank, n_mut,
        inembed ? ie_mut : nullptr, istride, idist,
        onembed ? oe_mut : nullptr, ostride, odist,
        type, batch, &work);
    if (r != CUFFT_SUCCESS) {
        cufftDestroy(h);
        return nullptr;
    }

    auto* p = new (std::nothrow) CufftwPlan();
    if (!p) {
        cufftDestroy(h);
        return nullptr;
    }
    p->handle = h;
    p->type = type;
    p->sign = (sign == CUFFT_INVERSE) ? CUFFT_INVERSE : CUFFT_FORWARD;
    p->rank = rank;
    p->is_double = is_double;
    p->inplace = (in_ptr != nullptr && in_ptr == out_ptr);
    p->default_in = in_ptr;
    p->default_out = out_ptr;
    p->total_elems = total;
    p->batch = batch;
    compute_io_bytes(type, is_double, rank, n, inembed, istride, idist,
                     onembed, ostride, odist, batch, p->inplace,
                     p->in_bytes, p->out_bytes);
    return p;
}

void* make_plan_int(
    int rank, const int* n,
    const int* inembed, int istride, int idist,
    const int* onembed, int ostride, int odist,
    int batch, cufftType type, bool is_double,
    void* in_ptr, void* out_ptr, int sign) {
    if (rank < 1 || rank > 3 || !n || batch <= 0) return nullptr;
    long long int n64[3] = { 0, 0, 0 };
    long long int ie64[3] = { 0, 0, 0 };
    long long int oe64[3] = { 0, 0, 0 };
    for (int i = 0; i < rank; ++i) {
        n64[i] = n[i];
        if (inembed) ie64[i] = inembed[i];
        if (onembed) oe64[i] = onembed[i];
    }
    return make_plan_impl(
        rank, n64,
        inembed ? ie64 : nullptr, istride, idist,
        onembed ? oe64 : nullptr, ostride, odist,
        batch, type, is_double, in_ptr, out_ptr, sign);
}

void* make_plan_guru64_impl(
    int rank, const fftw_iodim64* dims,
    int howmany_rank, const fftw_iodim64* howmany_dims,
    cufftType type, bool is_double, void* in_ptr, void* out_ptr, int sign) {
    if (rank < 1 || rank > 3 || !dims) return nullptr;
    if (howmany_rank < 0 || (howmany_rank > 0 && !howmany_dims)) return nullptr;
    if (howmany_rank > 1) {
        A770_WARN("cufftw: howmany_rank=%d > 1 not supported", howmany_rank);
        return nullptr;
    }
    long long int n64[3] = { 0, 0, 0 };
    for (int i = 0; i < rank; ++i) n64[i] = static_cast<long long int>(dims[i].n);
    long long int istride = static_cast<long long int>(dims[rank - 1].is);
    long long int ostride = static_cast<long long int>(dims[rank - 1].os);
    long long int batch = (howmany_rank == 1) ? static_cast<long long int>(howmany_dims[0].n) : 1;
    long long int idist = (howmany_rank == 1) ? static_cast<long long int>(howmany_dims[0].is) : 0;
    long long int odist = (howmany_rank == 1) ? static_cast<long long int>(howmany_dims[0].os) : 0;

    // Derive inembed/onembed from stride ratios when rank > 1
    long long int ie[3] = { 0, 0, 0 }, oe[3] = { 0, 0, 0 };
    bool use_ie = false, use_oe = false;
    if (rank > 1 && istride > 0 && ostride > 0) {
        ie[0] = n64[0]; oe[0] = n64[0];
        use_ie = true; use_oe = true;
        for (int i = rank - 1; i > 0; --i) {
            if (dims[i].is > 0 && dims[i - 1].is % dims[i].is == 0) ie[i] = dims[i - 1].is / dims[i].is;
            else { use_ie = false; break; }
            if (dims[i].os > 0 && dims[i - 1].os % dims[i].os == 0) oe[i] = dims[i - 1].os / dims[i].os;
            else { use_oe = false; break; }
        }
    }
    return make_plan_impl(
        rank, n64,
        use_ie ? ie : nullptr, istride, idist,
        use_oe ? oe : nullptr, ostride, odist,
        batch, type, is_double, in_ptr, out_ptr, sign);
}

void* make_plan_guru_impl(
    int rank, const fftw_iodim* dims,
    int howmany_rank, const fftw_iodim* howmany_dims,
    cufftType type, bool is_double, void* in_ptr, void* out_ptr, int sign) {
    if (rank < 1 || rank > 3 || !dims) return nullptr;
    if (howmany_rank < 0 || (howmany_rank > 0 && !howmany_dims)) return nullptr;
    fftw_iodim64 d64[3]{}, hm64[4]{};
    for (int i = 0; i < rank; ++i) {
        d64[i] = { dims[i].n, dims[i].is, dims[i].os };
    }
    if (howmany_rank > 4) return nullptr;
    for (int i = 0; i < howmany_rank; ++i) {
        hm64[i] = { howmany_dims[i].n, howmany_dims[i].is, howmany_dims[i].os };
    }
    return make_plan_guru64_impl(
        rank, d64, howmany_rank, howmany_rank ? hm64 : nullptr,
        type, is_double, in_ptr, out_ptr, sign);
}

void exec_plan_impl(void* plan_ptr, void* in_ptr, void* out_ptr) {
    if (!plan_ptr) return;
    auto* p = reinterpret_cast<CufftwPlan*>(plan_ptr);
    std::lock_guard<std::mutex> lk(p->mu);
    void* src = in_ptr ? in_ptr : p->default_in;
    void* dst = out_ptr ? out_ptr : p->default_out;
    if (!src || !dst) return;

    const bool src_dev = is_device_ptr(src);
    const bool dst_dev = is_device_ptr(dst);
    const bool inplace = (src == dst);

    if (src_dev && dst_dev) {
        cufftXtExec(p->handle, src, dst, p->sign);
        return;
    }

    const size_t ip_bytes = std::max(p->in_bytes, p->out_bytes);
    void* exec_in = src;
    void* exec_out = dst;
    bool copy_in = !src_dev;
    bool copy_out = !dst_dev;

    if (inplace && !src_dev) {
        if (!p->ensure_device_buf(p->d_in, p->d_in_cap, ip_bytes)) return;
        exec_in = p->d_in;
        exec_out = p->d_in;
    } else {
        if (copy_in) {
            if (!p->ensure_device_buf(p->d_in, p->d_in_cap, p->in_bytes)) return;
            exec_in = p->d_in;
        }
        if (copy_out) {
            if (!p->ensure_device_buf(p->d_out, p->d_out_cap, p->out_bytes)) return;
            exec_out = p->d_out;
        }
    }

    if (copy_in) {
        if (cudaMemcpy(exec_in, src, p->in_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return;
    }
    cufftResult r = cufftXtExec(p->handle, exec_in, exec_out, p->sign);
    if (r != CUFFT_SUCCESS) return;
    if (copy_out) {
        cudaMemcpy(dst, exec_out, p->out_bytes, cudaMemcpyDeviceToHost);
    }
}

void compute_flops_impl(void* plan_ptr, double* add, double* mul, double* fma) {
    if (add) *add = 0.0;
    if (mul) *mul = 0.0;
    if (fma) *fma = 0.0;
    if (!plan_ptr) return;
    auto* p = reinterpret_cast<CufftwPlan*>(plan_ptr);
    double n = static_cast<double>(p->total_elems);
    double b = static_cast<double>(p->batch);
    double log2n = (n > 1.0) ? std::log2(n) : 1.0;
    bool is_real = (p->type == CUFFT_R2C || p->type == CUFFT_C2R ||
                    p->type == CUFFT_D2Z || p->type == CUFFT_Z2D);
    double ops = (is_real ? 2.5 : 5.0) * n * log2n * b;
    if (add) *add = 0.5 * ops;
    if (mul) *mul = 0.5 * ops;
}

double compute_cost_impl(void* plan_ptr) {
    double a = 0, m = 0, f = 0;
    compute_flops_impl(plan_ptr, &a, &m, &f);
    return a + m + f;
}

} // namespace

// =========================================================================
// Exported FFTW3 (double) and FFTW3F (float) C API (70/70 cufftw64_11 exports)
// =========================================================================

extern "C" {

// --- Memory & utility (double) ---
void* fftw_malloc(size_t n) { return _aligned_malloc(n ? n : 1, 64); }
void fftw_free(void* p) { if (p) _aligned_free(p); }
void fftw_cleanup(void) {}
void fftw_destroy_plan(void* plan) { delete reinterpret_cast<CufftwPlan*>(plan); }
void fftw_set_timelimit(double seconds) { g_timelimit_d = seconds; }
void fftw_print_plan(const void* plan) { (void)plan; }
int fftw_export_wisdom_to_file(FILE* output_file) { return output_file ? 1 : 0; }
int fftw_import_wisdom_from_file(FILE* input_file) { return input_file ? 1 : 0; }
void fftw_flops(const void* plan, double* add, double* mul, double* fma) {
    compute_flops_impl(const_cast<void*>(plan), add, mul, fma);
}
double fftw_cost(const void* plan) { return compute_cost_impl(const_cast<void*>(plan)); }

// --- Memory & utility (float) ---
void* fftwf_malloc(size_t n) { return _aligned_malloc(n ? n : 1, 64); }
void fftwf_free(void* p) { if (p) _aligned_free(p); }
void fftwf_cleanup(void) {}
void fftwf_destroy_plan(void* plan) { delete reinterpret_cast<CufftwPlan*>(plan); }
void fftwf_set_timelimit(double seconds) { g_timelimit_f = seconds; }
void fftwf_print_plan(const void* plan) { (void)plan; }
int fftwf_export_wisdom_to_file(FILE* output_file) { return output_file ? 1 : 0; }
int fftwf_import_wisdom_from_file(FILE* input_file) { return input_file ? 1 : 0; }
void fftwf_flops(const void* plan, double* add, double* mul, double* fma) {
    compute_flops_impl(const_cast<void*>(plan), add, mul, fma);
}
double fftwf_cost(const void* plan) { return compute_cost_impl(const_cast<void*>(plan)); }

// --- Execute (double) ---
void fftw_execute(const void* plan) { exec_plan_impl(const_cast<void*>(plan), nullptr, nullptr); }
void fftw_execute_dft(const void* plan, fftw_complex* in, fftw_complex* out) {
    exec_plan_impl(const_cast<void*>(plan), in, out);
}
void fftw_execute_dft_r2c(const void* plan, double* in, fftw_complex* out) {
    exec_plan_impl(const_cast<void*>(plan), in, out);
}
void fftw_execute_dft_c2r(const void* plan, fftw_complex* in, double* out) {
    exec_plan_impl(const_cast<void*>(plan), in, out);
}

// --- Execute (float) ---
void fftwf_execute(const void* plan) { exec_plan_impl(const_cast<void*>(plan), nullptr, nullptr); }
void fftwf_execute_dft(const void* plan, fftwf_complex* in, fftwf_complex* out) {
    exec_plan_impl(const_cast<void*>(plan), in, out);
}
void fftwf_execute_dft_r2c(const void* plan, float* in, fftwf_complex* out) {
    exec_plan_impl(const_cast<void*>(plan), in, out);
}
void fftwf_execute_dft_c2r(const void* plan, fftwf_complex* in, float* out) {
    exec_plan_impl(const_cast<void*>(plan), in, out);
}

// --- Plan C2C (double) ---
void* fftw_plan_dft_1d(int n, fftw_complex* in, fftw_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_int(1, &n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2Z, true, in, out, sign);
}
void* fftw_plan_dft_2d(int n0, int n1, fftw_complex* in, fftw_complex* out, int sign, unsigned flags) {
    (void)flags;
    int n[2] = { n0, n1 };
    return make_plan_int(2, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2Z, true, in, out, sign);
}
void* fftw_plan_dft_3d(int n0, int n1, int n2, fftw_complex* in, fftw_complex* out, int sign, unsigned flags) {
    (void)flags;
    int n[3] = { n0, n1, n2 };
    return make_plan_int(3, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2Z, true, in, out, sign);
}
void* fftw_plan_dft(int rank, const int* n, fftw_complex* in, fftw_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2Z, true, in, out, sign);
}
void* fftw_plan_many_dft(int rank, const int* n, int howmany,
                         fftw_complex* in, const int* inembed, int istride, int idist,
                         fftw_complex* out, const int* onembed, int ostride, int odist,
                         int sign, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, inembed, istride, idist, onembed, ostride, odist, howmany,
                         CUFFT_Z2Z, true, in, out, sign);
}
void* fftw_plan_guru_dft(int rank, const fftw_iodim* dims, int howmany_rank, const fftw_iodim* howmany_dims,
                         fftw_complex* in, fftw_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_guru_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_Z2Z, true, in, out, sign);
}
void* fftw_plan_guru64_dft(int rank, const fftw_iodim64* dims, int howmany_rank, const fftw_iodim64* howmany_dims,
                           fftw_complex* in, fftw_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_guru64_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_Z2Z, true, in, out, sign);
}

// --- Plan R2C (double) ---
void* fftw_plan_dft_r2c_1d(int n, double* in, fftw_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_int(1, &n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_D2Z, true, in, out, CUFFT_FORWARD);
}
void* fftw_plan_dft_r2c_2d(int n0, int n1, double* in, fftw_complex* out, unsigned flags) {
    (void)flags;
    int n[2] = { n0, n1 };
    return make_plan_int(2, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_D2Z, true, in, out, CUFFT_FORWARD);
}
void* fftw_plan_dft_r2c_3d(int n0, int n1, int n2, double* in, fftw_complex* out, unsigned flags) {
    (void)flags;
    int n[3] = { n0, n1, n2 };
    return make_plan_int(3, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_D2Z, true, in, out, CUFFT_FORWARD);
}
void* fftw_plan_dft_r2c(int rank, const int* n, double* in, fftw_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_D2Z, true, in, out, CUFFT_FORWARD);
}
void* fftw_plan_many_dft_r2c(int rank, const int* n, int howmany,
                             double* in, const int* inembed, int istride, int idist,
                             fftw_complex* out, const int* onembed, int ostride, int odist,
                             unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, inembed, istride, idist, onembed, ostride, odist, howmany,
                         CUFFT_D2Z, true, in, out, CUFFT_FORWARD);
}
void* fftw_plan_guru_dft_r2c(int rank, const fftw_iodim* dims, int howmany_rank, const fftw_iodim* howmany_dims,
                             double* in, fftw_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_guru_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_D2Z, true, in, out, CUFFT_FORWARD);
}
void* fftw_plan_guru64_dft_r2c(int rank, const fftw_iodim64* dims, int howmany_rank, const fftw_iodim64* howmany_dims,
                               double* in, fftw_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_guru64_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_D2Z, true, in, out, CUFFT_FORWARD);
}

// --- Plan C2R (double) ---
void* fftw_plan_dft_c2r_1d(int n, fftw_complex* in, double* out, unsigned flags) {
    (void)flags;
    return make_plan_int(1, &n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2D, true, in, out, CUFFT_INVERSE);
}
void* fftw_plan_dft_c2r_2d(int n0, int n1, fftw_complex* in, double* out, unsigned flags) {
    (void)flags;
    int n[2] = { n0, n1 };
    return make_plan_int(2, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2D, true, in, out, CUFFT_INVERSE);
}
void* fftw_plan_dft_c2r_3d(int n0, int n1, int n2, fftw_complex* in, double* out, unsigned flags) {
    (void)flags;
    int n[3] = { n0, n1, n2 };
    return make_plan_int(3, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2D, true, in, out, CUFFT_INVERSE);
}
void* fftw_plan_dft_c2r(int rank, const int* n, fftw_complex* in, double* out, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_Z2D, true, in, out, CUFFT_INVERSE);
}
void* fftw_plan_many_dft_c2r(int rank, const int* n, int howmany,
                             fftw_complex* in, const int* inembed, int istride, int idist,
                             double* out, const int* onembed, int ostride, int odist,
                             unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, inembed, istride, idist, onembed, ostride, odist, howmany,
                         CUFFT_Z2D, true, in, out, CUFFT_INVERSE);
}
void* fftw_plan_guru_dft_c2r(int rank, const fftw_iodim* dims, int howmany_rank, const fftw_iodim* howmany_dims,
                             fftw_complex* in, double* out, unsigned flags) {
    (void)flags;
    return make_plan_guru_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_Z2D, true, in, out, CUFFT_INVERSE);
}
void* fftw_plan_guru64_dft_c2r(int rank, const fftw_iodim64* dims, int howmany_rank, const fftw_iodim64* howmany_dims,
                               fftw_complex* in, double* out, unsigned flags) {
    (void)flags;
    return make_plan_guru64_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_Z2D, true, in, out, CUFFT_INVERSE);
}

// --- Plan C2C (float) ---
void* fftwf_plan_dft_1d(int n, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_int(1, &n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2C, false, in, out, sign);
}
void* fftwf_plan_dft_2d(int n0, int n1, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags) {
    (void)flags;
    int n[2] = { n0, n1 };
    return make_plan_int(2, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2C, false, in, out, sign);
}
void* fftwf_plan_dft_3d(int n0, int n1, int n2, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags) {
    (void)flags;
    int n[3] = { n0, n1, n2 };
    return make_plan_int(3, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2C, false, in, out, sign);
}
void* fftwf_plan_dft(int rank, const int* n, fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2C, false, in, out, sign);
}
void* fftwf_plan_many_dft(int rank, const int* n, int howmany,
                          fftwf_complex* in, const int* inembed, int istride, int idist,
                          fftwf_complex* out, const int* onembed, int ostride, int odist,
                          int sign, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, inembed, istride, idist, onembed, ostride, odist, howmany,
                         CUFFT_C2C, false, in, out, sign);
}
void* fftwf_plan_guru_dft(int rank, const fftw_iodim* dims, int howmany_rank, const fftw_iodim* howmany_dims,
                          fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_guru_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_C2C, false, in, out, sign);
}
void* fftwf_plan_guru64_dft(int rank, const fftw_iodim64* dims, int howmany_rank, const fftw_iodim64* howmany_dims,
                            fftwf_complex* in, fftwf_complex* out, int sign, unsigned flags) {
    (void)flags;
    return make_plan_guru64_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_C2C, false, in, out, sign);
}

// --- Plan R2C (float) ---
void* fftwf_plan_dft_r2c_1d(int n, float* in, fftwf_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_int(1, &n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_R2C, false, in, out, CUFFT_FORWARD);
}
void* fftwf_plan_dft_r2c_2d(int n0, int n1, float* in, fftwf_complex* out, unsigned flags) {
    (void)flags;
    int n[2] = { n0, n1 };
    return make_plan_int(2, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_R2C, false, in, out, CUFFT_FORWARD);
}
void* fftwf_plan_dft_r2c_3d(int n0, int n1, int n2, float* in, fftwf_complex* out, unsigned flags) {
    (void)flags;
    int n[3] = { n0, n1, n2 };
    return make_plan_int(3, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_R2C, false, in, out, CUFFT_FORWARD);
}
void* fftwf_plan_dft_r2c(int rank, const int* n, float* in, fftwf_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_R2C, false, in, out, CUFFT_FORWARD);
}
void* fftwf_plan_many_dft_r2c(int rank, const int* n, int howmany,
                              float* in, const int* inembed, int istride, int idist,
                              fftwf_complex* out, const int* onembed, int ostride, int odist,
                              unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, inembed, istride, idist, onembed, ostride, odist, howmany,
                         CUFFT_R2C, false, in, out, CUFFT_FORWARD);
}
void* fftwf_plan_guru_dft_r2c(int rank, const fftw_iodim* dims, int howmany_rank, const fftw_iodim* howmany_dims,
                              float* in, fftwf_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_guru_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_R2C, false, in, out, CUFFT_FORWARD);
}
void* fftwf_plan_guru64_dft_r2c(int rank, const fftw_iodim64* dims, int howmany_rank, const fftw_iodim64* howmany_dims,
                                float* in, fftwf_complex* out, unsigned flags) {
    (void)flags;
    return make_plan_guru64_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_R2C, false, in, out, CUFFT_FORWARD);
}

// --- Plan C2R (float) ---
void* fftwf_plan_dft_c2r_1d(int n, fftwf_complex* in, float* out, unsigned flags) {
    (void)flags;
    return make_plan_int(1, &n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2R, false, in, out, CUFFT_INVERSE);
}
void* fftwf_plan_dft_c2r_2d(int n0, int n1, fftwf_complex* in, float* out, unsigned flags) {
    (void)flags;
    int n[2] = { n0, n1 };
    return make_plan_int(2, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2R, false, in, out, CUFFT_INVERSE);
}
void* fftwf_plan_dft_c2r_3d(int n0, int n1, int n2, fftwf_complex* in, float* out, unsigned flags) {
    (void)flags;
    int n[3] = { n0, n1, n2 };
    return make_plan_int(3, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2R, false, in, out, CUFFT_INVERSE);
}
void* fftwf_plan_dft_c2r(int rank, const int* n, fftwf_complex* in, float* out, unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, nullptr, 1, 0, nullptr, 1, 0, 1, CUFFT_C2R, false, in, out, CUFFT_INVERSE);
}
void* fftwf_plan_many_dft_c2r(int rank, const int* n, int howmany,
                              fftwf_complex* in, const int* inembed, int istride, int idist,
                              float* out, const int* onembed, int ostride, int odist,
                              unsigned flags) {
    (void)flags;
    return make_plan_int(rank, n, inembed, istride, idist, onembed, ostride, odist, howmany,
                         CUFFT_C2R, false, in, out, CUFFT_INVERSE);
}
void* fftwf_plan_guru_dft_c2r(int rank, const fftw_iodim* dims, int howmany_rank, const fftw_iodim* howmany_dims,
                              fftwf_complex* in, float* out, unsigned flags) {
    (void)flags;
    return make_plan_guru_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_C2R, false, in, out, CUFFT_INVERSE);
}
void* fftwf_plan_guru64_dft_c2r(int rank, const fftw_iodim64* dims, int howmany_rank, const fftw_iodim64* howmany_dims,
                                fftwf_complex* in, float* out, unsigned flags) {
    (void)flags;
    return make_plan_guru64_impl(rank, dims, howmany_rank, howmany_dims, CUFFT_C2R, false, in, out, CUFFT_INVERSE);
}

} // extern "C"
