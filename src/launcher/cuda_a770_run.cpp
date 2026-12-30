#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct CiLess {
    bool operator()(const std::wstring& a, const std::wstring& b) const {
        return _wcsicmp(a.c_str(), b.c_str()) < 0;
    }
};

static std::wstring get_self_dir() {
    wchar_t buf[MAX_PATH * 4] = {};
    DWORD n = GetModuleFileNameW(nullptr, buf, static_cast<DWORD>(sizeof(buf) / sizeof(buf[0])));
    if (n == 0 || n >= sizeof(buf) / sizeof(buf[0])) return L".";
    std::wstring path(buf, n);
    size_t pos = path.find_last_of(L"\\/");
    return (pos == std::wstring::npos) ? L"." : path.substr(0, pos);
}

static bool dir_exists(const std::wstring& p) {
    DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) != 0;
}

static bool file_exists(const std::wstring& p) {
    DWORD attr = GetFileAttributesW(p.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

static std::wstring join_path(const std::wstring& a, const std::wstring& b) {
    if (a.empty()) return b;
    if (a.back() == L'\\' || a.back() == L'/') return a + b;
    return a + L'\\' + b;
}

static std::wstring quote_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos) {
        return arg;
    }
    std::wstring out;
    out.push_back(L'"');
    for (auto it = arg.begin(); ; ++it) {
        size_t num_bs = 0;
        while (it != arg.end() && *it == L'\\') {
            ++it;
            ++num_bs;
        }
        if (it == arg.end()) {
            out.append(num_bs * 2, L'\\');
            break;
        } else if (*it == L'"') {
            out.append(num_bs * 2 + 1, L'\\');
            out.push_back(L'"');
        } else {
            out.append(num_bs, L'\\');
            out.push_back(*it);
        }
    }
    out.push_back(L'"');
    return out;
}

static std::map<std::wstring, std::wstring, CiLess> snapshot_env() {
    std::map<std::wstring, std::wstring, CiLess> env;
    LPWCH block = GetEnvironmentStringsW();
    if (!block) return env;
    const wchar_t* p = block;
    while (*p) {
        std::wstring entry(p);
        p += entry.size() + 1;
        size_t eq = entry.find(L'=');
        if (eq != std::wstring::npos && eq > 0) {
            env[entry.substr(0, eq)] = entry.substr(eq + 1);
        }
    }
    FreeEnvironmentStringsW(block);
    return env;
}

static std::vector<wchar_t> build_env_block(const std::map<std::wstring, std::wstring, CiLess>& env) {
    std::vector<wchar_t> block;
    for (const auto& kv : env) {
        std::wstring line = kv.first + L"=" + kv.second;
        block.insert(block.end(), line.begin(), line.end());
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}

static void print_usage() {
    std::fwprintf(stderr,
        L"cuda-a770-run - Non-invasive Windows launcher for Intel Arc A770 CUDA shim\n\n"
        L"Usage:\n"
        L"  cuda-a770-run.exe [options] [--] <target.exe> [args...]\n\n"
        L"Options:\n"
        L"  --spoof-name <name>       Set CUDA_A770_SPOOF_NAME\n"
        L"  --fp64-mode <emulate|fp32> Set CUDA_A770_FP64_MODE\n"
        L"  --trace                   Set CUDA_A770_TRACE=1\n"
        L"  --dump-kernels            Set CUDA_A770_DUMP_KERNELS=1\n"
        L"  --cache-dir <dir>         Set CUDA_A770_CACHE_DIR (default: %%LOCALAPPDATA%%\\cuda-a770\\cache\\ptx)\n"
        L"  --bin-dir <dir>           Override cuda-a770 DLL directory (default: launcher dir)\n"
        L"  --with-cudart-aliases     Enable cudart alias path hint (CUDA_A770_CUDART_ALIASES=1)\n"
        L"  --copy-shims <dir>        Non-destructive check/list of shim DLLs for target dir\n"
        L"  -v, --verbose             Print configured environment overrides before launch\n"
        L"  -h, --help                Show this help text\n"
    );
}

int wmain(int argc, wchar_t** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::wstring bin_dir = get_self_dir();
    std::wstring spoof_name;
    std::wstring fp64_mode;
    std::wstring cache_dir;
    std::wstring copy_shims_dir;
    bool opt_trace = false;
    bool opt_dump_kernels = false;
    bool opt_cudart_aliases = false;
    bool opt_verbose = false;

    int cmd_start = -1;
    for (int i = 1; i < argc; ++i) {
        std::wstring arg = argv[i];
        if (arg == L"--") {
            cmd_start = i + 1;
            break;
        }
        if (arg == L"-h" || arg == L"--help") {
            print_usage();
            return 0;
        } else if (arg == L"-v" || arg == L"--verbose") {
            opt_verbose = true;
        } else if (arg == L"--trace") {
            opt_trace = true;
        } else if (arg == L"--dump-kernels") {
            opt_dump_kernels = true;
        } else if (arg == L"--with-cudart-aliases") {
            opt_cudart_aliases = true;
        } else if (arg == L"--spoof-name" && i + 1 < argc) {
            spoof_name = argv[++i];
        } else if (arg == L"--fp64-mode" && i + 1 < argc) {
            fp64_mode = argv[++i];
            if (_wcsicmp(fp64_mode.c_str(), L"emulate") != 0 &&
                _wcsicmp(fp64_mode.c_str(), L"fp32") != 0) {
                std::fwprintf(stderr, L"cuda-a770-run: invalid --fp64-mode '%s' (expected 'emulate' or 'fp32')\n",
                              fp64_mode.c_str());
                return 1;
            }
        } else if (arg == L"--cache-dir" && i + 1 < argc) {
            cache_dir = argv[++i];
        } else if (arg == L"--bin-dir" && i + 1 < argc) {
            bin_dir = argv[++i];
        } else if (arg == L"--copy-shims" && i + 1 < argc) {
            copy_shims_dir = argv[++i];
        } else if (!arg.empty() && arg[0] == L'-') {
            std::fwprintf(stderr, L"cuda-a770-run: unknown option '%s'\n", arg.c_str());
            return 1;
        } else {
            cmd_start = i;
            break;
        }
    }

    if (!copy_shims_dir.empty()) {
        std::fwprintf(stderr,
            L"[cuda-a770-run] Note: --copy-shims is non-destructive; no files were modified in '%s'.\n"
            L"[cuda-a770-run] Launch via PATH injection instead, or inspect shim DLLs in '%s'.\n",
            copy_shims_dir.c_str(), bin_dir.c_str());
    }

    if (cmd_start < 0 || cmd_start >= argc) {
        std::fwprintf(stderr, L"cuda-a770-run: missing target executable\n");
        print_usage();
        return 1;
    }

    auto env = snapshot_env();

    /* Determine oneAPI root */
    std::wstring oneapi_root = L"C:\\Program Files (x86)\\Intel\\oneAPI";
    auto it_oneapi = env.find(L"ONEAPI_ROOT");
    if (it_oneapi != env.end() && !it_oneapi->second.empty()) {
        oneapi_root = it_oneapi->second;
    }

    std::vector<std::wstring> prepend_dirs;
    prepend_dirs.push_back(bin_dir);
    if (opt_cudart_aliases) {
        std::wstring alias_dir = join_path(bin_dir, L"aliases");
        if (dir_exists(alias_dir)) prepend_dirs.push_back(alias_dir);
    }

    const wchar_t* oneapi_subdirs[] = {
        L"compiler\\latest\\bin",
        L"umf\\latest\\bin",
        L"tcm\\latest\\bin",
        L"mkl\\latest\\bin",
        L"dnnl\\latest\\bin",
        L"tbb\\latest\\bin",
        L"ocloc\\latest\\bin"
    };
    for (const wchar_t* sub : oneapi_subdirs) {
        prepend_dirs.push_back(join_path(oneapi_root, sub));
    }

    std::wstring new_path;
    for (const auto& d : prepend_dirs) {
        if (!new_path.empty()) new_path.push_back(L';');
        new_path += d;
    }
    auto it_path = env.find(L"PATH");
    if (it_path != env.end() && !it_path->second.empty()) {
        new_path.push_back(L';');
        new_path += it_path->second;
    }
    env[L"PATH"] = new_path;

    /* Core runtime defaults */
    env[L"ZES_ENABLE_SYSMAN"] = L"1";
    env[L"UR_L0_USE_IMMEDIATE_COMMANDLISTS"] = L"1";

    if (!cache_dir.empty()) {
        env[L"CUDA_A770_CACHE_DIR"] = cache_dir;
    } else if (env.find(L"CUDA_A770_CACHE_DIR") == env.end() || env[L"CUDA_A770_CACHE_DIR"].empty()) {
        wchar_t local_app[MAX_PATH] = {};
        DWORD n = GetEnvironmentVariableW(L"LOCALAPPDATA", local_app, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            env[L"CUDA_A770_CACHE_DIR"] = std::wstring(local_app) + L"\\cuda-a770\\cache\\ptx";
        } else {
            env[L"CUDA_A770_CACHE_DIR"] = L".\\.cuda_a770_cache\\ptx";
        }
    }

    if (!spoof_name.empty()) env[L"CUDA_A770_SPOOF_NAME"] = spoof_name;
    if (!fp64_mode.empty()) env[L"CUDA_A770_FP64_MODE"] = fp64_mode;
    if (opt_trace) env[L"CUDA_A770_TRACE"] = L"1";
    if (opt_dump_kernels) env[L"CUDA_A770_DUMP_KERNELS"] = L"1";
    if (opt_cudart_aliases) env[L"CUDA_A770_CUDART_ALIASES"] = L"1";

    if (opt_verbose) {
        std::fwprintf(stderr, L"[cuda-a770-run] bin_dir=%s\n", bin_dir.c_str());
        std::fwprintf(stderr, L"[cuda-a770-run] ZES_ENABLE_SYSMAN=%s\n", env[L"ZES_ENABLE_SYSMAN"].c_str());
        std::fwprintf(stderr, L"[cuda-a770-run] UR_L0_USE_IMMEDIATE_COMMANDLISTS=%s\n", env[L"UR_L0_USE_IMMEDIATE_COMMANDLISTS"].c_str());
        std::fwprintf(stderr, L"[cuda-a770-run] CUDA_A770_CACHE_DIR=%s\n", env[L"CUDA_A770_CACHE_DIR"].c_str());
        if (env.count(L"CUDA_A770_SPOOF_NAME"))
            std::fwprintf(stderr, L"[cuda-a770-run] CUDA_A770_SPOOF_NAME=%s\n", env[L"CUDA_A770_SPOOF_NAME"].c_str());
        if (env.count(L"CUDA_A770_FP64_MODE"))
            std::fwprintf(stderr, L"[cuda-a770-run] CUDA_A770_FP64_MODE=%s\n", env[L"CUDA_A770_FP64_MODE"].c_str());
    }

    /* If target is a bare executable name present in bin_dir (e.g. nvidia-smi.exe), resolve it */
    std::wstring target = argv[cmd_start];
    if (target.find_first_of(L"\\/") == std::wstring::npos) {
        std::wstring cand = join_path(bin_dir, target);
        if (file_exists(cand)) {
            target = cand;
        } else if (target.find(L'.') == std::wstring::npos && file_exists(cand + L".exe")) {
            target = cand + L".exe";
        }
    }

    std::wstring cmdline = quote_arg(target);
    for (int i = cmd_start + 1; i < argc; ++i) {
        cmdline.push_back(L' ');
        cmdline += quote_arg(argv[i]);
    }

    std::vector<wchar_t> cmd_buf(cmdline.begin(), cmdline.end());
    cmd_buf.push_back(L'\0');
    auto env_block = build_env_block(env);

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};

    BOOL ok = CreateProcessW(
        nullptr,
        cmd_buf.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_UNICODE_ENVIRONMENT,
        env_block.data(),
        nullptr,
        &si,
        &pi);

    if (!ok) {
        DWORD err = GetLastError();
        std::fwprintf(stderr, L"cuda-a770-run: CreateProcessW failed for '%s' (error %lu)\n",
                      target.c_str(), err);
        return static_cast<int>(err ? err : 1);
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exit_code = 1;
    GetExitCodeProcess(pi.hProcess, &exit_code);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return static_cast<int>(exit_code);
}
