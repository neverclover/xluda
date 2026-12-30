#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace a770 {

inline int env_int(const char* name, int default_val) {
    char buf[64];
    DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return default_val;
    return std::atoi(buf);
}

inline const char* env_str(const char* name, const char* default_val) {
    thread_local char buf[512];
    DWORD n = GetEnvironmentVariableA(name, buf, sizeof(buf));
    if (n == 0 || n >= sizeof(buf)) return default_val;
    return buf;
}

inline bool trace_enabled() {
    static int cached = -1;
    if (cached < 0) cached = env_int("CUDA_A770_TRACE", 0);
    return cached != 0;
}

inline bool dump_kernels_enabled() {
    static int cached = -1;
    if (cached < 0) cached = env_int("CUDA_A770_DUMP_KERNELS", 0);
    return cached != 0;
}

inline bool fp64_fast_mode() {
    static int cached = -1;
    if (cached < 0) {
        const char* s = env_str("CUDA_A770_FP64_MODE", "emulate");
        cached = (_stricmp(s, "fp32") == 0 || _stricmp(s, "fast") == 0) ? 1 : 0;
    }
    return cached != 0;
}

} // namespace a770

#define A770_TRACE(fmt, ...) do { \
    if (::a770::trace_enabled()) { \
        std::fprintf(stderr, "[cuda-a770] " fmt "\n", ##__VA_ARGS__); \
        std::fflush(stderr); \
    } \
} while (0)

#define A770_WARN(fmt, ...) do { \
    std::fprintf(stderr, "[cuda-a770][WARN] " fmt "\n", ##__VA_ARGS__); \
    std::fflush(stderr); \
} while (0)
