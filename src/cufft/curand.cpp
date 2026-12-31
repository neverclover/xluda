#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <sycl/sycl.hpp>
#include <oneapi/mkl/rng.hpp>
#include <oneapi/mkl/exceptions.hpp>

#include "cuda_a770/a770_core_abi.h"
#include "cuda_a770/a770_log.h"
#include "cuda_a770/cuda_types.h"
#include "cu_shared_uvm_compat.h"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <vector>

namespace {

// =========================================================================
// cuRAND ABI types & constants (CUDA 12.x / cuRAND 10.3)
// =========================================================================

using curandStatus_t = int;
using curandRngType_t = int;
using curandOrdering_t = int;
using libraryPropertyType = int;

struct curandGenerator_st;
using curandGenerator_t = curandGenerator_st*;

enum : curandStatus_t {
    CURAND_STATUS_SUCCESS = 0,
    CURAND_STATUS_VERSION_MISMATCH = 100,
    CURAND_STATUS_NOT_INITIALIZED = 101,
    CURAND_STATUS_ALLOCATION_FAILED = 102,
    CURAND_STATUS_TYPE_ERROR = 103,
    CURAND_STATUS_OUT_OF_RANGE = 104,
    CURAND_STATUS_LENGTH_NOT_MULTIPLE = 105,
    CURAND_STATUS_DOUBLE_PRECISION_REQUIRED = 106,
    CURAND_STATUS_LAUNCH_FAILURE = 201,
    CURAND_STATUS_PREEXISTING_FAILURE = 202,
    CURAND_STATUS_INITIALIZATION_FAILED = 203,
    CURAND_STATUS_ARCH_MISMATCH = 204,
    CURAND_STATUS_INTERNAL_ERROR = 999
};

enum {
    A770_LIB_MAJOR_VERSION = 0,
    A770_LIB_MINOR_VERSION = 1,
    A770_LIB_PATCH_LEVEL = 2
};

constexpr int kCurandMajor = 10;
constexpr int kCurandMinor = 3;
constexpr int kCurandPatch = 5;
constexpr int kCurandVersion = 10305;

namespace rng = oneapi::mkl::rng;

struct curandGenerator_st {
    std::mutex mu;
    curandRngType_t rng_type = 0;
    bool is_host = false;
    cudaStream_t stream = nullptr;
    uint64_t seed = 0;
    uint64_t offset = 0;
    curandOrdering_t ordering = 0;

    sycl::queue* cached_queue = nullptr;
    std::unique_ptr<rng::philox4x32x10> engine;
    uint64_t drawn_count = 0;

    // Fallback host PRNG for FP64 distributions when hardware lacks aspect::fp64
    std::mt19937_64 host_rng;

    curandGenerator_st(curandRngType_t type, bool host)
        : rng_type(type), is_host(host), host_rng(0) {}

    sycl::queue* resolve_queue() {
        a770_stream_t s = stream ? reinterpret_cast<a770_stream_t>(stream)
                                 : a770_get_default_stream(a770_get_current_device());
        void* qp = a770_get_sycl_queue(s);
        if (!qp) return nullptr;
        auto* q = reinterpret_cast<sycl::queue*>(qp);
        if (cached_queue != q || !engine) {
            cached_queue = q;
            rebuild_engine_locked(*q);
        }
        return q;
    }

    void rebuild_engine_locked(sycl::queue& q) {
        engine = std::make_unique<rng::philox4x32x10>(q, seed);
        const uint64_t skip = offset + drawn_count;
        if (skip > 0) {
            rng::skip_ahead(*engine, skip);
        }
        host_rng.seed(seed ^ (offset * 0x9E3779B97F4A7C15ULL));
        if (drawn_count > 0) {
            host_rng.discard(drawn_count);
        }
    }

    void reset_stream_state() {
        drawn_count = 0;
        engine.reset();
        host_rng.seed(seed ^ (offset * 0x9E3779B97F4A7C15ULL));
    }
};

void warn_fp64_fallback_once() {
    static std::atomic<bool> warned{false};
    bool expected = false;
    if (warned.compare_exchange_strong(expected, true)) {
        A770_WARN("curand: device lacks native FP64; executing Double RNG via CPU fallback");
    }
}

void write_host_to_output(sycl::queue& q, bool is_host_gen, void* out_ptr, const void* src, size_t bytes) {
    if (is_host_gen) {
        std::memcpy(out_ptr, src, bytes);
        return;
    }
    a770_ptr_info_t info{};
    if (a770_query_pointer(out_ptr, &info) == 0 && info.kind == A770_MEM_HOST) {
        q.wait();
        std::memcpy(out_ptr, src, bytes);
        return;
    }
    q.memcpy(out_ptr, src, bytes).wait();
}

// Map oneMKL uniform [0, 1) -> CUDA curand (0, 1] strictly so log(u) never hits -inf.
void map_unit_interval_open_zero(sycl::queue& q, float* ptr, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        float v = 1.0f - ptr[i];
        ptr[i] = (v <= 0.0f) ? 1.0f : v;
    });
}

void map_unit_interval_open_zero_double(sycl::queue& q, double* ptr, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        double v = 1.0 - ptr[i];
        ptr[i] = (v <= 0.0) ? 1.0 : v;
    });
}

template <typename T>
void fill_constant(sycl::queue& q, bool is_host, T* out, size_t n, T value) {
    if (is_host) {
        std::fill_n(out, n, value);
        return;
    }
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        out[i] = value;
    });
}

} // namespace

// =========================================================================
// Exported cuRAND C API
// =========================================================================

extern "C" {

curandStatus_t curandGetVersion(int* version) {
    if (!version) return CURAND_STATUS_OUT_OF_RANGE;
    *version = kCurandVersion;
    return CURAND_STATUS_SUCCESS;
}

curandStatus_t curandGetProperty(libraryPropertyType type, int* value) {
    if (!value) return CURAND_STATUS_OUT_OF_RANGE;
    switch (type) {
        case A770_LIB_MAJOR_VERSION: *value = kCurandMajor; return CURAND_STATUS_SUCCESS;
        case A770_LIB_MINOR_VERSION: *value = kCurandMinor; return CURAND_STATUS_SUCCESS;
        case A770_LIB_PATCH_LEVEL:   *value = kCurandPatch; return CURAND_STATUS_SUCCESS;
        default: return CURAND_STATUS_OUT_OF_RANGE;
    }
}

curandStatus_t curandCreateGenerator(curandGenerator_t* generator, curandRngType_t rng_type) {
    a770_cu_uvm_compat::ensure_cupy_runtime_uvm_compat();
    if (!generator) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        if (a770_init() != 0) return CURAND_STATUS_INITIALIZATION_FAILED;
        auto* gen = new curandGenerator_st(rng_type, false);
        *generator = gen;
        A770_TRACE("curandCreateGenerator type=%d -> %p", rng_type, static_cast<void*>(gen));
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_ALLOCATION_FAILED;
    }
}

curandStatus_t curandCreateGeneratorHost(curandGenerator_t* generator, curandRngType_t rng_type) {
    a770_cu_uvm_compat::ensure_cupy_runtime_uvm_compat();
    if (!generator) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        if (a770_init() != 0) return CURAND_STATUS_INITIALIZATION_FAILED;
        auto* gen = new curandGenerator_st(rng_type, true);
        *generator = gen;
        A770_TRACE("curandCreateGeneratorHost type=%d -> %p", rng_type, static_cast<void*>(gen));
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_ALLOCATION_FAILED;
    }
}

curandStatus_t curandDestroyGenerator(curandGenerator_t generator) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    try {
        delete generator;
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_INTERNAL_ERROR;
    }
}

curandStatus_t curandSetStream(curandGenerator_t generator, cudaStream_t stream) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        if (generator->stream != stream) {
            generator->stream = stream;
            generator->engine.reset();
            generator->cached_queue = nullptr;
        }
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_INTERNAL_ERROR;
    }
}

curandStatus_t curandSetPseudoRandomGeneratorSeed(curandGenerator_t generator, unsigned long long seed) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        generator->seed = static_cast<uint64_t>(seed);
        generator->reset_stream_state();
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_INTERNAL_ERROR;
    }
}

curandStatus_t curandSetGeneratorOffset(curandGenerator_t generator, unsigned long long offset) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        generator->offset = static_cast<uint64_t>(offset);
        generator->reset_stream_state();
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_INTERNAL_ERROR;
    }
}

curandStatus_t curandSetGeneratorOrdering(curandGenerator_t generator, curandOrdering_t order) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        generator->ordering = order;
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_INTERNAL_ERROR;
    }
}

curandStatus_t curandGenerateSeeds(curandGenerator_t generator) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;
        return CURAND_STATUS_SUCCESS;
    } catch (...) {
        return CURAND_STATUS_INITIALIZATION_FAILED;
    }
}

curandStatus_t curandGenerate(curandGenerator_t generator, unsigned int* outputPtr, size_t num) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (num == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        rng::uniform_bits<std::uint32_t> dist;
        if (generator->is_host) {
            std::uint32_t* dev_tmp = sycl::malloc_device<std::uint32_t>(num, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num), dev_tmp).wait();
            q->memcpy(outputPtr, dev_tmp, num * sizeof(std::uint32_t)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num),
                          reinterpret_cast<std::uint32_t*>(outputPtr));
        }
        generator->drawn_count += num;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerate failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGenerateLongLong(curandGenerator_t generator, unsigned long long* outputPtr, size_t num) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (num == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        rng::uniform_bits<std::uint64_t> dist;
        if (generator->is_host) {
            std::uint64_t* dev_tmp = sycl::malloc_device<std::uint64_t>(num, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num), dev_tmp).wait();
            q->memcpy(outputPtr, dev_tmp, num * sizeof(std::uint64_t)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num),
                          reinterpret_cast<std::uint64_t*>(outputPtr));
        }
        generator->drawn_count += num * 2;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerateLongLong failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGenerateUniform(curandGenerator_t generator, float* outputPtr, size_t num) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (num == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        rng::uniform<float> dist(0.0f, 1.0f);
        if (generator->is_host) {
            float* dev_tmp = sycl::malloc_device<float>(num, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num), dev_tmp);
            map_unit_interval_open_zero(*q, dev_tmp, num);
            q->memcpy(outputPtr, dev_tmp, num * sizeof(float)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num), outputPtr);
            map_unit_interval_open_zero(*q, outputPtr, num);
        }
        generator->drawn_count += num;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerateUniform failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGenerateUniformDouble(curandGenerator_t generator, double* outputPtr, size_t num) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (num == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        if (!q->get_device().has(sycl::aspect::fp64)) {
            warn_fp64_fallback_once();
            std::uniform_real_distribution<double> dist(0.0, 1.0);
            std::vector<double> buf(num);
            for (size_t i = 0; i < num; ++i) {
                double v = 1.0 - dist(generator->host_rng);
                buf[i] = (v <= 0.0) ? 1.0 : v;
            }
            write_host_to_output(*q, generator->is_host, outputPtr, buf.data(), num * sizeof(double));
            generator->drawn_count += num;
            return CURAND_STATUS_SUCCESS;
        }

        rng::uniform<double> dist(0.0, 1.0);
        if (generator->is_host) {
            double* dev_tmp = sycl::malloc_device<double>(num, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num), dev_tmp);
            map_unit_interval_open_zero_double(*q, dev_tmp, num);
            q->memcpy(outputPtr, dev_tmp, num * sizeof(double)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(num), outputPtr);
            map_unit_interval_open_zero_double(*q, outputPtr, num);
        }
        generator->drawn_count += num;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerateUniformDouble failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGenerateNormal(
    curandGenerator_t generator, float* outputPtr, size_t n, float mean, float stddev) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (n == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr || stddev < 0.0f) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        if (stddev == 0.0f) {
            fill_constant(*q, generator->is_host, outputPtr, n, mean);
            return CURAND_STATUS_SUCCESS;
        }

        rng::gaussian<float, rng::gaussian_method::box_muller2> dist(mean, stddev);
        if (generator->is_host) {
            float* dev_tmp = sycl::malloc_device<float>(n, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), dev_tmp).wait();
            q->memcpy(outputPtr, dev_tmp, n * sizeof(float)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), outputPtr);
        }
        generator->drawn_count += n;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerateNormal failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGenerateNormalDouble(
    curandGenerator_t generator, double* outputPtr, size_t n, double mean, double stddev) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (n == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr || stddev < 0.0) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        if (stddev == 0.0) {
            std::vector<double> buf(n, mean);
            write_host_to_output(*q, generator->is_host, outputPtr, buf.data(), n * sizeof(double));
            return CURAND_STATUS_SUCCESS;
        }

        if (!q->get_device().has(sycl::aspect::fp64)) {
            warn_fp64_fallback_once();
            std::normal_distribution<double> dist(mean, stddev);
            std::vector<double> buf(n);
            for (size_t i = 0; i < n; ++i) buf[i] = dist(generator->host_rng);
            write_host_to_output(*q, generator->is_host, outputPtr, buf.data(), n * sizeof(double));
            generator->drawn_count += n;
            return CURAND_STATUS_SUCCESS;
        }

        rng::gaussian<double, rng::gaussian_method::box_muller2> dist(mean, stddev);
        if (generator->is_host) {
            double* dev_tmp = sycl::malloc_device<double>(n, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), dev_tmp).wait();
            q->memcpy(outputPtr, dev_tmp, n * sizeof(double)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), outputPtr);
        }
        generator->drawn_count += n;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerateNormalDouble failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGenerateLogNormal(
    curandGenerator_t generator, float* outputPtr, size_t n, float mean, float stddev) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (n == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr || stddev < 0.0f) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        if (stddev == 0.0f) {
            fill_constant(*q, generator->is_host, outputPtr, n, std::exp(mean));
            return CURAND_STATUS_SUCCESS;
        }

        rng::lognormal<float, rng::lognormal_method::box_muller2> dist(mean, stddev, 0.0f, 1.0f);
        if (generator->is_host) {
            float* dev_tmp = sycl::malloc_device<float>(n, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), dev_tmp).wait();
            q->memcpy(outputPtr, dev_tmp, n * sizeof(float)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), outputPtr);
        }
        generator->drawn_count += n;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerateLogNormal failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGenerateLogNormalDouble(
    curandGenerator_t generator, double* outputPtr, size_t n, double mean, double stddev) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (n == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr || stddev < 0.0) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        if (stddev == 0.0) {
            std::vector<double> buf(n, std::exp(mean));
            write_host_to_output(*q, generator->is_host, outputPtr, buf.data(), n * sizeof(double));
            return CURAND_STATUS_SUCCESS;
        }

        if (!q->get_device().has(sycl::aspect::fp64)) {
            warn_fp64_fallback_once();
            std::lognormal_distribution<double> dist(mean, stddev);
            std::vector<double> buf(n);
            for (size_t i = 0; i < n; ++i) buf[i] = dist(generator->host_rng);
            write_host_to_output(*q, generator->is_host, outputPtr, buf.data(), n * sizeof(double));
            generator->drawn_count += n;
            return CURAND_STATUS_SUCCESS;
        }

        rng::lognormal<double, rng::lognormal_method::box_muller2> dist(mean, stddev, 0.0, 1.0);
        if (generator->is_host) {
            double* dev_tmp = sycl::malloc_device<double>(n, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), dev_tmp).wait();
            q->memcpy(outputPtr, dev_tmp, n * sizeof(double)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), outputPtr);
        }
        generator->drawn_count += n;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGenerateLogNormalDouble failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

curandStatus_t curandGeneratePoisson(
    curandGenerator_t generator, unsigned int* outputPtr, size_t n, double lambda) {
    if (!generator) return CURAND_STATUS_NOT_INITIALIZED;
    if (n == 0) return CURAND_STATUS_SUCCESS;
    if (!outputPtr || lambda <= 0.0) return CURAND_STATUS_OUT_OF_RANGE;
    try {
        std::lock_guard<std::mutex> lk(generator->mu);
        sycl::queue* q = generator->resolve_queue();
        if (!q) return CURAND_STATUS_INITIALIZATION_FAILED;

        rng::poisson<std::uint32_t> dist(lambda);
        if (generator->is_host) {
            std::uint32_t* dev_tmp = sycl::malloc_device<std::uint32_t>(n, *q);
            if (!dev_tmp) return CURAND_STATUS_ALLOCATION_FAILED;
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n), dev_tmp).wait();
            q->memcpy(outputPtr, dev_tmp, n * sizeof(std::uint32_t)).wait();
            sycl::free(dev_tmp, *q);
        } else {
            rng::generate(dist, *generator->engine, static_cast<std::int64_t>(n),
                          reinterpret_cast<std::uint32_t*>(outputPtr));
        }
        generator->drawn_count += n;
        return CURAND_STATUS_SUCCESS;
    } catch (const std::exception& e) {
        A770_WARN("curandGeneratePoisson failed: %s", e.what());
        return CURAND_STATUS_LAUNCH_FAILURE;
    } catch (...) {
        return CURAND_STATUS_LAUNCH_FAILURE;
    }
}

} // extern "C"
