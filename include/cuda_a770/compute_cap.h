#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef _INC_WINDOWS
#include <windows.h>
#endif

#include <cctype>
#include <string>
#include <utility>

namespace a770 {

inline constexpr int kDefaultComputeCapSm = 86;

inline bool parse_sm_string(const std::string& raw, int& out_sm) {
    size_t b = 0;
    size_t e = raw.size();
    while (b < e && std::isspace(static_cast<unsigned char>(raw[b]))) ++b;
    while (e > b && std::isspace(static_cast<unsigned char>(raw[e - 1]))) --e;
    std::string s = raw.substr(b, e - b);
    if (s.size() >= 3 && (s[0] == 's' || s[0] == 'S') && (s[1] == 'm' || s[1] == 'M') && s[2] == '_') {
        s = s.substr(3);
    }
    if (s.empty()) return false;

    size_t sep = s.find_first_of(".,");
    if (sep != std::string::npos) {
        if (s.find_first_of(".,", sep + 1) != std::string::npos) return false;
        std::string maj_s = s.substr(0, sep);
        std::string min_s = s.substr(sep + 1);
        if (maj_s.empty() || maj_s.size() > 2 || min_s.size() != 1) return false;
        for (char c : maj_s) if (c < '0' || c > '9') return false;
        if (min_s[0] < '0' || min_s[0] > '9') return false;
        int maj = std::atoi(maj_s.c_str());
        int min_v = min_s[0] - '0';
        if (maj < 1 || maj > 99) return false;
        out_sm = maj * 10 + min_v;
        return true;
    }

    if (s.size() > 3) return false;
    for (char c : s) if (c < '0' || c > '9') return false;
    int val = std::atoi(s.c_str());
    int sm = 0;
    if (val >= 1 && val < 10) sm = val * 10;
    else if (val >= 10 && val <= 999) sm = val;
    else return false;
    if (sm / 10 < 1 || sm / 10 > 99) return false;
    out_sm = sm;
    return true;
}

inline std::string read_process_env(const char* name) {
    char buf[256] = {};
    DWORD n = GetEnvironmentVariableA(name, buf, static_cast<DWORD>(sizeof(buf)));
    if (n == 0 || n >= sizeof(buf)) return std::string();
    return std::string(buf, n);
}

inline int explicit_cc_env_sm() {
    std::string raw = read_process_env("CUDA_A770_COMPUTE_CAP");
    if (raw.empty()) return -1;
    int sm = 0;
    return parse_sm_string(raw, sm) ? sm : -1;
}

inline bool is_unified_cc_profile() {
    std::string p = read_process_env("CUDA_A770_CC_PROFILE");
    for (char& c : p) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (p == "unified") return true;
    return read_process_env("CUDA_A770_DISABLE_PROCESS_CC_PROFILE") == "1";
}

inline int process_auto_profile_sm() {
    wchar_t wpath[MAX_PATH] = {};
    DWORD n = GetModuleFileNameW(nullptr, wpath, MAX_PATH - 1);
    if (n == 0) return -1;
    const wchar_t* base = wpath;
    for (DWORD i = 0; i < n; ++i) {
        if (wpath[i] == L'\\' || wpath[i] == L'/') base = &wpath[i + 1];
    }
    std::string lower;
    for (const wchar_t* p = base; *p != L'\0'; ++p) {
        wchar_t wc = *p;
        if (wc >= L'A' && wc <= L'Z') lower.push_back(static_cast<char>('a' + (wc - L'A')));
        else if (wc < 128) lower.push_back(static_cast<char>(wc));
        else lower.push_back('?');
    }
    if (lower.rfind("blender", 0) == 0) return 87;
    if (lower.rfind("llama-", 0) == 0 || lower.rfind("ggml-", 0) == 0) return 61;
    return -1;
}

inline int effective_compute_cap_sm() {
    int env_sm = explicit_cc_env_sm();
    if (env_sm > 0) return env_sm;
    if (is_unified_cc_profile()) return kDefaultComputeCapSm;
    int prof = process_auto_profile_sm();
    if (prof > 0) return prof;
    return kDefaultComputeCapSm;
}

inline std::pair<int, int> effective_compute_cap() {
    int sm = effective_compute_cap_sm();
    return {sm / 10, sm % 10};
}

inline int effective_ptx_target_sm() {
    std::string override_sm = read_process_env("CUDA_A770_PTX_TARGET_SM");
    if (!override_sm.empty()) {
        int sm = 0;
        if (parse_sm_string(override_sm, sm)) return sm;
    }
    return effective_compute_cap_sm();
}

} // namespace a770
