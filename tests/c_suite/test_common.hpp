#pragma once

#include <windows.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "cuda_a770/cuda_types.h"

namespace a770_test {

/* =========================================================================
 * Lightweight test result tracking
 * ========================================================================= */
struct TestStats {
    int passed = 0;
    int failed = 0;
    int skipped = 0;

    void pass(const char* name, const char* detail = "") {
        ++passed;
        if (detail && detail[0]) {
            std::printf("  [PASS] %-42s %s\n", name, detail);
        } else {
            std::printf("  [PASS] %s\n", name);
        }
    }

    void fail(const char* name, const char* detail = "") {
        ++failed;
        if (detail && detail[0]) {
            std::printf("  [FAIL] %-42s %s\n", name, detail);
        } else {
            std::printf("  [FAIL] %s\n", name);
        }
    }

    void skip(const char* name, const char* detail = "") {
        ++skipped;
        if (detail && detail[0]) {
            std::printf("  [SKIP] %-42s %s\n", name, detail);
        } else {
            std::printf("  [SKIP] %s\n", name);
        }
    }

    int summary(const char* suite_name) const {
        std::printf("\n=== %s Summary: %d passed, %d failed, %d skipped ===\n",
                    suite_name, passed, failed, skipped);
        return failed == 0 ? 0 : 1;
    }
};

/* =========================================================================
 * Dynamic DLL Loader (zero CUDA SDK headers / import libs required)
 * ========================================================================= */
inline std::string get_bin_dir_from_args(int argc, char** argv) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--bin-dir") == 0) {
            return std::string(argv[i + 1]);
        }
    }
    const char* env = std::getenv("CUDA_A770_BIN_DIR");
    if (env && env[0]) {
        return std::string(env);
    }
    return {};
}

class DynLib {
public:
    DynLib() = default;
    ~DynLib() {
        if (h_) {
            FreeLibrary(h_);
            h_ = nullptr;
        }
    }
    DynLib(const DynLib&) = delete;
    DynLib& operator=(const DynLib&) = delete;
    DynLib(DynLib&& other) noexcept : h_(other.h_), name_(std::move(other.name_)), path_(std::move(other.path_)) {
        other.h_ = nullptr;
    }

    bool load(const char* dll_name, const std::string& bin_dir = {}) {
        name_ = dll_name;
        if (!bin_dir.empty()) {
            SetDllDirectoryA(bin_dir.c_str());
            std::string full = bin_dir;
            if (full.back() != '\\' && full.back() != '/') full.push_back('\\');
            full += dll_name;
            h_ = LoadLibraryExA(full.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (h_) {
                path_ = full;
                return true;
            }
        }
        h_ = LoadLibraryA(dll_name);
        if (h_) {
            char buf[MAX_PATH] = {};
            if (GetModuleFileNameA(h_, buf, MAX_PATH)) {
                path_ = buf;
            } else {
                path_ = dll_name;
            }
            return true;
        }
        return false;
    }

    bool loaded() const { return h_ != nullptr; }
    const std::string& path() const { return path_; }
    const std::string& name() const { return name_; }

    template <typename Fn>
    Fn sym(const char* fn_name) const {
        if (!h_) return nullptr;
        return reinterpret_cast<Fn>(GetProcAddress(h_, fn_name));
    }

    template <typename Fn>
    Fn sym_any(const char* name1, const char* name2) const {
        Fn f = sym<Fn>(name1);
        return f ? f : sym<Fn>(name2);
    }

private:
    HMODULE h_ = nullptr;
    std::string name_;
    std::string path_;
};

#define A770_LOAD_REQ(lib, var, name)                                     \
    auto var = (lib).sym<decltype(var)>(name);                            \
    if (!(var)) {                                                         \
        std::printf("  [FAIL] Missing symbol %s in %s\n", name, (lib).name().c_str()); \
        return 2;                                                         \
    }

/* =========================================================================
 * Timing Helper
 * ========================================================================= */
class Timer {
public:
    Timer() : t0_(std::chrono::steady_clock::now()) {}
    void reset() { t0_ = std::chrono::steady_clock::now(); }
    double elapsed_ms() const {
        auto dt = std::chrono::steady_clock::now() - t0_;
        return std::chrono::duration<double, std::milli>(dt).count();
    }
    double elapsed_us() const {
        auto dt = std::chrono::steady_clock::now() - t0_;
        return std::chrono::duration<double, std::micro>(dt).count();
    }
    double elapsed_sec() const {
        auto dt = std::chrono::steady_clock::now() - t0_;
        return std::chrono::duration<double>(dt).count();
    }
private:
    std::chrono::steady_clock::time_point t0_;
};

/* =========================================================================
 * Software FP16 / BF16 conversions (IEEE-754 compliant)
 * ========================================================================= */
inline uint16_t f32_to_f16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        uint32_t half_mant = mant >> shift;
        uint32_t round_bit = (mant >> (shift - 1)) & 1u;
        return static_cast<uint16_t>(sign | (half_mant + round_bit));
    } else if (exp >= 31) {
        if ((x & 0x7FFFFFFFu) == 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | (mant ? 1u : 0u));
    }
    uint32_t half = sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    if ((mant & 0x1FFFu) > 0x1000u || ((mant & 0x1FFFu) == 0x1000u && (half & 1u))) {
        half += 1u;
    }
    return static_cast<uint16_t>(half);
}

inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;

    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

inline uint16_t f32_to_bf16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, 4);
    if ((x & 0x7F800000u) == 0x7F800000u && (x & 0x007FFFFFu) != 0) {
        return static_cast<uint16_t>((x >> 16) | 0x0040u);
    }
    uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return static_cast<uint16_t>(x >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t x = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &x, 4);
    return f;
}

/* =========================================================================
 * Numeric error helpers
 * ========================================================================= */
inline double max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
        if (d > mx || std::isnan(d)) mx = d;
    }
    return mx;
}

inline double max_rel_diff(const std::vector<float>& actual, const std::vector<float>& ref) {
    const size_t n = std::min(actual.size(), ref.size());
    double mx = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double r = static_cast<double>(ref[i]);
        double a = static_cast<double>(actual[i]);
        double d = std::fabs(a - r) / std::max(1.0, std::fabs(r));
        if (d > mx || std::isnan(d)) mx = d;
    }
    return mx;
}

inline void fill_uniform(std::vector<float>& v, float lo, float hi, uint32_t seed = 42u) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

/* =========================================================================
 * Minimal NVIDIA Fatbin (0xBA55ED50) wrapper builder for raw PTX text
 * Matches fatBinaryHeader + fatBinaryDataHeader layout
 * ========================================================================= */
#pragma pack(push, 1)
struct FatbinHeader {
    uint32_t magic;       /* 0xBA55ED50 */
    uint16_t version;     /* 1 */
    uint16_t headerSize;  /* 16 */
    uint64_t fatSize;     /* total bytes following header */
};
struct FatbinDataHeader {
    uint16_t kind;        /* 1 = PTX, 2 = ELF */
    uint16_t version;     /* 0x0101 */
    uint32_t headerSize;  /* 64 */
    uint64_t paddedPayloadSize;
    uint32_t unknown0;
    uint32_t ptxasVersion;
    uint32_t arch;        /* e.g. 86 for sm_86 */
    uint32_t flags;
    uint64_t unknown1;
    uint64_t uncompressedSize;
    uint64_t unknown2;
    uint64_t unknown3;
};
#pragma pack(pop)

inline std::vector<uint8_t> wrap_ptx_in_fatbin(const char* ptx, uint32_t sm_arch = 86) {
    const size_t ptx_len = std::strlen(ptx) + 1; /* include NUL terminator */
    const size_t padded_len = (ptx_len + 7u) & ~size_t(7u);

    FatbinHeader fh{};
    fh.magic = 0xBA55ED50u;
    fh.version = 1;
    fh.headerSize = sizeof(FatbinHeader);
    fh.fatSize = sizeof(FatbinDataHeader) + padded_len;

    FatbinDataHeader dh{};
    dh.kind = 1; /* PTX */
    dh.version = 0x0101;
    dh.headerSize = sizeof(FatbinDataHeader);
    dh.paddedPayloadSize = padded_len;
    dh.arch = sm_arch;
    dh.uncompressedSize = ptx_len;

    std::vector<uint8_t> buf(sizeof(fh) + sizeof(dh) + padded_len, 0);
    std::memcpy(buf.data(), &fh, sizeof(fh));
    std::memcpy(buf.data() + sizeof(fh), &dh, sizeof(dh));
    std::memcpy(buf.data() + sizeof(fh) + sizeof(dh), ptx, ptx_len);
    return buf;
}

} // namespace a770_test
