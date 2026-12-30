#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <sstream>
#include <string>
#include <vector>

/* Minimal clean-room NVML types matching nvml.dll ABI */
typedef struct nvmlDevice_st* nvmlDevice_t;
typedef int nvmlReturn_t;
enum { NVML_SUCCESS = 0 };

typedef struct nvmlMemory_st {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
} nvmlMemory_t;

typedef struct nvmlPciInfo_st {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
} nvmlPciInfo_t;

typedef struct nvmlUtilization_st {
    unsigned int gpu;
    unsigned int memory;
} nvmlUtilization_t;

struct NvmlApi {
    HMODULE lib = nullptr;
    nvmlReturn_t (*init_v2)() = nullptr;
    nvmlReturn_t (*shutdown)() = nullptr;
    const char* (*error_string)(nvmlReturn_t) = nullptr;
    nvmlReturn_t (*sys_driver_version)(char*, unsigned int) = nullptr;
    nvmlReturn_t (*sys_cuda_driver_version_v2)(int*) = nullptr;
    nvmlReturn_t (*sys_nvml_version)(char*, unsigned int) = nullptr;
    nvmlReturn_t (*dev_count_v2)(unsigned int*) = nullptr;
    nvmlReturn_t (*dev_handle_by_index_v2)(unsigned int, nvmlDevice_t*) = nullptr;
    nvmlReturn_t (*dev_name)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*dev_uuid)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*dev_serial)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*dev_vbios)(nvmlDevice_t, char*, unsigned int) = nullptr;
    nvmlReturn_t (*dev_pci_info_v3)(nvmlDevice_t, nvmlPciInfo_t*) = nullptr;
    nvmlReturn_t (*dev_mem_info)(nvmlDevice_t, nvmlMemory_t*) = nullptr;
    nvmlReturn_t (*dev_temp)(nvmlDevice_t, int, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_power_usage)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_power_limit)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_power_default_limit)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_util_rates)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
    nvmlReturn_t (*dev_clock_info)(nvmlDevice_t, int, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_max_clock_info)(nvmlDevice_t, int, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_pstate)(nvmlDevice_t, int*) = nullptr;
    nvmlReturn_t (*dev_fan_speed)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_compute_cap)(nvmlDevice_t, int*, int*) = nullptr;
    nvmlReturn_t (*dev_compute_mode)(nvmlDevice_t, int*) = nullptr;
    nvmlReturn_t (*dev_persistence_mode)(nvmlDevice_t, int*) = nullptr;
    nvmlReturn_t (*dev_display_active)(nvmlDevice_t, int*) = nullptr;
    nvmlReturn_t (*dev_ecc_mode)(nvmlDevice_t, int*, int*) = nullptr;
    nvmlReturn_t (*dev_curr_pcie_gen)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_max_pcie_gen)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_curr_pcie_width)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_max_pcie_width)(nvmlDevice_t, unsigned int*) = nullptr;
    nvmlReturn_t (*dev_mig_mode)(nvmlDevice_t, unsigned int*, unsigned int*) = nullptr;

    template <typename T>
    void load(T& fn, const char* name) {
        fn = reinterpret_cast<T>(GetProcAddress(lib, name));
    }

    bool init() {
        char exe_path[MAX_PATH] = {};
        DWORD n = GetModuleFileNameA(nullptr, exe_path, MAX_PATH);
        if (n > 0 && n < MAX_PATH) {
            std::string dir(exe_path, n);
            size_t slash = dir.find_last_of("\\/");
            if (slash != std::string::npos) {
                std::string local_nvml = dir.substr(0, slash + 1) + "nvml.dll";
                lib = LoadLibraryA(local_nvml.c_str());
            }
        }
        if (!lib) {
            lib = LoadLibraryA("nvml.dll");
        }
        if (!lib) {
            std::fprintf(stderr, "Failed to load nvml.dll (error %lu)\n", GetLastError());
            return false;
        }
        load(init_v2, "nvmlInit_v2");
        if (!init_v2) load(init_v2, "nvmlInit");
        load(shutdown, "nvmlShutdown");
        load(error_string, "nvmlErrorString");
        load(sys_driver_version, "nvmlSystemGetDriverVersion");
        load(sys_cuda_driver_version_v2, "nvmlSystemGetCudaDriverVersion_v2");
        if (!sys_cuda_driver_version_v2) load(sys_cuda_driver_version_v2, "nvmlSystemGetCudaDriverVersion");
        load(sys_nvml_version, "nvmlSystemGetNVMLVersion");
        load(dev_count_v2, "nvmlDeviceGetCount_v2");
        if (!dev_count_v2) load(dev_count_v2, "nvmlDeviceGetCount");
        load(dev_handle_by_index_v2, "nvmlDeviceGetHandleByIndex_v2");
        if (!dev_handle_by_index_v2) load(dev_handle_by_index_v2, "nvmlDeviceGetHandleByIndex");
        load(dev_name, "nvmlDeviceGetName");
        load(dev_uuid, "nvmlDeviceGetUUID");
        load(dev_serial, "nvmlDeviceGetSerial");
        load(dev_vbios, "nvmlDeviceGetVbiosVersion");
        load(dev_pci_info_v3, "nvmlDeviceGetPciInfo_v3");
        if (!dev_pci_info_v3) load(dev_pci_info_v3, "nvmlDeviceGetPciInfo");
        load(dev_mem_info, "nvmlDeviceGetMemoryInfo");
        load(dev_temp, "nvmlDeviceGetTemperature");
        load(dev_power_usage, "nvmlDeviceGetPowerUsage");
        load(dev_power_limit, "nvmlDeviceGetPowerManagementLimit");
        load(dev_power_default_limit, "nvmlDeviceGetPowerManagementDefaultLimit");
        load(dev_util_rates, "nvmlDeviceGetUtilizationRates");
        load(dev_clock_info, "nvmlDeviceGetClockInfo");
        load(dev_max_clock_info, "nvmlDeviceGetMaxClockInfo");
        load(dev_pstate, "nvmlDeviceGetPerformanceState");
        load(dev_fan_speed, "nvmlDeviceGetFanSpeed");
        load(dev_compute_cap, "nvmlDeviceGetCudaComputeCapability");
        load(dev_compute_mode, "nvmlDeviceGetComputeMode");
        load(dev_persistence_mode, "nvmlDeviceGetPersistenceMode");
        load(dev_display_active, "nvmlDeviceGetDisplayActive");
        load(dev_ecc_mode, "nvmlDeviceGetEccMode");
        load(dev_curr_pcie_gen, "nvmlDeviceGetCurrPcieLinkGeneration");
        load(dev_max_pcie_gen, "nvmlDeviceGetMaxPcieLinkGeneration");
        load(dev_curr_pcie_width, "nvmlDeviceGetCurrPcieLinkWidth");
        load(dev_max_pcie_width, "nvmlDeviceGetMaxPcieLinkWidth");
        load(dev_mig_mode, "nvmlDeviceGetMigMode");
        return init_v2 && dev_count_v2 && dev_handle_by_index_v2;
    }

    ~NvmlApi() {
        if (lib) FreeLibrary(lib);
    }
};

static std::string trim(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        std::string t = trim(tok);
        if (!t.empty()) out.push_back(t);
    }
    return out;
}

static const char* compute_mode_str(int m) {
    switch (m) {
        case 0: return "Default";
        case 1: return "Exclusive_Thread";
        case 2: return "Prohibited";
        case 3: return "Exclusive_Process";
        default: return "Unknown";
    }
}

static std::string pstate_str(int p) {
    if (p >= 0 && p <= 15) return "P" + std::to_string(p);
    return "[N/A]";
}

static std::string query_header_name(const std::string& field, bool nounits) {
    if (field == "memory.total" || field == "memory.used" || field == "memory.free") {
        return nounits ? field : (field + " [MiB]");
    }
    if (field == "power.draw" || field == "power.limit" || field == "power.default_limit") {
        return nounits ? field : (field + " [W]");
    }
    if (field == "utilization.gpu" || field == "utilization.memory" || field == "fan.speed") {
        return nounits ? field : (field + " [%]");
    }
    if (field == "clocks.gr" || field == "clocks.current.graphics" ||
        field == "clocks.sm" || field == "clocks.current.sm" ||
        field == "clocks.mem" || field == "clocks.current.memory" ||
        field == "clocks.max.gr" || field == "clocks.max.graphics" ||
        field == "clocks.max.sm" ||
        field == "clocks.max.mem" || field == "clocks.max.memory") {
        return nounits ? field : (field + " [MHz]");
    }
    return field;
}

static std::string query_field_value(NvmlApi& nv, nvmlDevice_t dev, unsigned int idx,
                                     const std::string& field, const std::string& driver_ver,
                                     int cuda_ver, bool nounits) {
    char buf[128] = {};
    if (field == "index") {
        return std::to_string(idx);
    }
    if (field == "name") {
        if (nv.dev_name && nv.dev_name(dev, buf, sizeof(buf)) == NVML_SUCCESS) return buf;
        return "Unknown GPU";
    }
    if (field == "uuid") {
        if (nv.dev_uuid && nv.dev_uuid(dev, buf, sizeof(buf)) == NVML_SUCCESS) return buf;
        return "[N/A]";
    }
    if (field == "serial") {
        if (nv.dev_serial && nv.dev_serial(dev, buf, sizeof(buf)) == NVML_SUCCESS) return buf;
        return "[N/A]";
    }
    if (field == "vbios_version") {
        if (nv.dev_vbios && nv.dev_vbios(dev, buf, sizeof(buf)) == NVML_SUCCESS) return buf;
        return "[N/A]";
    }
    if (field == "driver_version") {
        return driver_ver;
    }
    if (field == "cuda_version") {
        std::snprintf(buf, sizeof(buf), "%d.%d", cuda_ver / 1000, (cuda_ver % 1000) / 10);
        return buf;
    }
    if (field == "pci.bus_id" || field == "pci.bus" || field == "pci.domain" ||
        field == "pci.device" || field == "pci.device_id") {
        nvmlPciInfo_t pci{};
        if (nv.dev_pci_info_v3 && nv.dev_pci_info_v3(dev, &pci) == NVML_SUCCESS) {
            if (field == "pci.bus_id") return pci.busId;
            if (field == "pci.bus") { std::snprintf(buf, sizeof(buf), "0x%02X", pci.bus); return buf; }
            if (field == "pci.domain") { std::snprintf(buf, sizeof(buf), "0x%08X", pci.domain); return buf; }
            if (field == "pci.device") { std::snprintf(buf, sizeof(buf), "0x%02X", pci.device); return buf; }
            if (field == "pci.device_id") { std::snprintf(buf, sizeof(buf), "0x%08X", pci.pciDeviceId); return buf; }
        }
        return "[N/A]";
    }
    if (field == "memory.total" || field == "memory.used" || field == "memory.free") {
        nvmlMemory_t mem{};
        if (nv.dev_mem_info && nv.dev_mem_info(dev, &mem) == NVML_SUCCESS) {
            unsigned long long bytes = (field == "memory.total") ? mem.total :
                                       (field == "memory.used")  ? mem.used  : mem.free;
            unsigned long long mib = bytes / (1024ULL * 1024ULL);
            return nounits ? std::to_string(mib) : (std::to_string(mib) + " MiB");
        }
        return "[N/A]";
    }
    if (field == "temperature.gpu") {
        unsigned int t = 0;
        if (nv.dev_temp && nv.dev_temp(dev, 0, &t) == NVML_SUCCESS) return std::to_string(t);
        return "[N/A]";
    }
    if (field == "power.draw" || field == "power.limit" || field == "power.default_limit") {
        unsigned int mw = 0;
        nvmlReturn_t rc = 1;
        if (field == "power.draw" && nv.dev_power_usage) rc = nv.dev_power_usage(dev, &mw);
        else if (field == "power.limit" && nv.dev_power_limit) rc = nv.dev_power_limit(dev, &mw);
        else if (field == "power.default_limit" && nv.dev_power_default_limit) rc = nv.dev_power_default_limit(dev, &mw);
        if (rc == NVML_SUCCESS) {
            std::snprintf(buf, sizeof(buf), nounits ? "%.2f" : "%.2f W", static_cast<double>(mw) / 1000.0);
            return buf;
        }
        return "[N/A]";
    }
    if (field == "utilization.gpu" || field == "utilization.memory") {
        nvmlUtilization_t util{};
        if (nv.dev_util_rates && nv.dev_util_rates(dev, &util) == NVML_SUCCESS) {
            unsigned int u = (field == "utilization.gpu") ? util.gpu : util.memory;
            return nounits ? std::to_string(u) : (std::to_string(u) + " %");
        }
        return "[N/A]";
    }
    if (field == "clocks.gr" || field == "clocks.current.graphics" ||
        field == "clocks.sm" || field == "clocks.current.sm" ||
        field == "clocks.mem" || field == "clocks.current.memory") {
        int ctype = (field == "clocks.mem" || field == "clocks.current.memory") ? 2 :
                    (field == "clocks.sm" || field == "clocks.current.sm") ? 1 : 0;
        unsigned int clk = 0;
        if (nv.dev_clock_info && nv.dev_clock_info(dev, ctype, &clk) == NVML_SUCCESS) {
            return nounits ? std::to_string(clk) : (std::to_string(clk) + " MHz");
        }
        return "[N/A]";
    }
    if (field == "clocks.max.gr" || field == "clocks.max.graphics" ||
        field == "clocks.max.sm" ||
        field == "clocks.max.mem" || field == "clocks.max.memory") {
        int ctype = (field == "clocks.max.mem" || field == "clocks.max.memory") ? 2 :
                    (field == "clocks.max.sm") ? 1 : 0;
        unsigned int clk = 0;
        if (nv.dev_max_clock_info && nv.dev_max_clock_info(dev, ctype, &clk) == NVML_SUCCESS) {
            return nounits ? std::to_string(clk) : (std::to_string(clk) + " MHz");
        }
        return "[N/A]";
    }
    if (field == "compute_cap") {
        int maj = 0, min = 0;
        if (nv.dev_compute_cap && nv.dev_compute_cap(dev, &maj, &min) == NVML_SUCCESS) {
            std::snprintf(buf, sizeof(buf), "%d.%d", maj, min);
            return buf;
        }
        return "[N/A]";
    }
    if (field == "pstate") {
        int ps = 32;
        if (nv.dev_pstate && nv.dev_pstate(dev, &ps) == NVML_SUCCESS) return pstate_str(ps);
        return "[N/A]";
    }
    if (field == "fan.speed") {
        unsigned int fan = 0;
        if (nv.dev_fan_speed && nv.dev_fan_speed(dev, &fan) == NVML_SUCCESS) {
            return nounits ? std::to_string(fan) : (std::to_string(fan) + " %");
        }
        return "[N/A]";
    }
    if (field == "compute_mode") {
        int cm = 0;
        if (nv.dev_compute_mode && nv.dev_compute_mode(dev, &cm) == NVML_SUCCESS) return compute_mode_str(cm);
        return "Default";
    }
    if (field == "pcie.link.gen.current") {
        unsigned int v = 0;
        if (nv.dev_curr_pcie_gen && nv.dev_curr_pcie_gen(dev, &v) == NVML_SUCCESS) return std::to_string(v);
        return "[N/A]";
    }
    if (field == "pcie.link.gen.max") {
        unsigned int v = 0;
        if (nv.dev_max_pcie_gen && nv.dev_max_pcie_gen(dev, &v) == NVML_SUCCESS) return std::to_string(v);
        return "[N/A]";
    }
    if (field == "pcie.link.width.current") {
        unsigned int v = 0;
        if (nv.dev_curr_pcie_width && nv.dev_curr_pcie_width(dev, &v) == NVML_SUCCESS) return std::to_string(v);
        return "[N/A]";
    }
    if (field == "pcie.link.width.max") {
        unsigned int v = 0;
        if (nv.dev_max_pcie_width && nv.dev_max_pcie_width(dev, &v) == NVML_SUCCESS) return std::to_string(v);
        return "[N/A]";
    }
    return "[N/A]";
}

static void print_usage() {
    std::printf(
        "NVIDIA System Management Interface (cuda-a770 NVML shim)\n"
        "Usage: nvidia-smi [options]\n\n"
        "Options:\n"
        "  -h, --help                 Print help information\n"
        "      --version              Print version information\n"
        "  -L, --list-gpus            Display a list of GPUs connected to the system\n"
        "  -i, --id=N                 Target a specific GPU index\n"
        "      --query-gpu=FIELDS     Comma-separated GPU query fields\n"
        "      --format=OPTS          Output format options: csv,noheader,nounits\n"
    );
}

static std::string now_timestamp() {
    std::time_t t = std::time(nullptr);
    std::tm tm_buf{};
    localtime_s(&tm_buf, &t);
    char buf[64];
    std::strftime(buf, sizeof(buf), "%a %b %d %H:%M:%S %Y", &tm_buf);
    return buf;
}

static std::string ellipsize(const std::string& s, size_t max_len) {
    if (s.size() <= max_len) return s;
    if (max_len <= 3) return s.substr(0, max_len);
    return s.substr(0, max_len - 3) + "...";
}

int main(int argc, char** argv) {
    bool opt_list = false;
    bool opt_version = false;
    bool has_id = false;
    unsigned int target_id = 0;
    std::string query_fields_str;
    std::string format_str;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "--version" || arg == "-v") {
            opt_version = true;
        } else if (arg == "-L" || arg == "--list-gpus") {
            opt_list = true;
        } else if (arg.rfind("--id=", 0) == 0) {
            target_id = static_cast<unsigned int>(std::strtoul(arg.c_str() + 5, nullptr, 10));
            has_id = true;
        } else if ((arg == "-i" || arg == "--id") && i + 1 < argc) {
            target_id = static_cast<unsigned int>(std::strtoul(argv[++i], nullptr, 10));
            has_id = true;
        } else if (arg.rfind("--query-gpu=", 0) == 0) {
            query_fields_str = arg.substr(12);
        } else if (arg == "--query-gpu" && i + 1 < argc) {
            query_fields_str = argv[++i];
        } else if (arg.rfind("--format=", 0) == 0) {
            format_str = arg.substr(9);
        } else if (arg == "--format" && i + 1 < argc) {
            format_str = argv[++i];
        } else {
            std::fprintf(stderr, "nvidia-smi: unrecognized option '%s'\n", arg.c_str());
            return 1;
        }
    }

    NvmlApi nv;
    if (!nv.init()) return 1;

    nvmlReturn_t rc = nv.init_v2();
    if (rc != NVML_SUCCESS) {
        const char* msg = nv.error_string ? nv.error_string(rc) : "NVML init failed";
        std::fprintf(stderr, "NVIDIA-SMI has failed: %s\n", msg);
        return 1;
    }

    char driver_buf[80] = "551.61";
    if (nv.sys_driver_version) nv.sys_driver_version(driver_buf, sizeof(driver_buf));
    char nvml_buf[80] = "12.551.61";
    if (nv.sys_nvml_version) nv.sys_nvml_version(nvml_buf, sizeof(nvml_buf));
    int cuda_ver = 12040;
    if (nv.sys_cuda_driver_version_v2) nv.sys_cuda_driver_version_v2(&cuda_ver);

    if (opt_version) {
        std::printf("NVIDIA-SMI version  : %s (cuda-a770)\n", driver_buf);
        std::printf("NVML version        : %s\n", nvml_buf);
        std::printf("DRIVER version      : %s\n", driver_buf);
        std::printf("CUDA Version        : %d.%d\n", cuda_ver / 1000, (cuda_ver % 1000) / 10);
        if (nv.shutdown) nv.shutdown();
        return 0;
    }

    unsigned int count = 0;
    rc = nv.dev_count_v2(&count);
    if (rc != NVML_SUCCESS) {
        std::fprintf(stderr, "Failed to query GPU count\n");
        if (nv.shutdown) nv.shutdown();
        return 1;
    }

    unsigned int start_idx = has_id ? target_id : 0;
    unsigned int end_idx = has_id ? (target_id + 1) : count;
    if (has_id && target_id >= count) {
        std::fprintf(stderr, "No devices found for index %u (count=%u)\n", target_id, count);
        if (nv.shutdown) nv.shutdown();
        return 1;
    }

    if (opt_list) {
        for (unsigned int i = start_idx; i < end_idx; ++i) {
            nvmlDevice_t dev = nullptr;
            if (nv.dev_handle_by_index_v2(i, &dev) != NVML_SUCCESS) continue;
            char name[96] = "Unknown";
            char uuid[96] = "";
            if (nv.dev_name) nv.dev_name(dev, name, sizeof(name));
            if (nv.dev_uuid) nv.dev_uuid(dev, uuid, sizeof(uuid));
            std::printf("GPU %u: %s (UUID: %s)\n", i, name, uuid);
        }
        if (nv.shutdown) nv.shutdown();
        return 0;
    }

    if (!query_fields_str.empty()) {
        std::vector<std::string> fields = split_csv(query_fields_str);
        std::vector<std::string> fmt_opts = split_csv(format_str);
        bool noheader = false;
        bool nounits = false;
        for (const auto& o : fmt_opts) {
            if (o == "noheader") noheader = true;
            else if (o == "nounits") nounits = true;
        }
        if (!noheader) {
            for (size_t f = 0; f < fields.size(); ++f) {
                if (f) std::printf(", ");
                std::printf("%s", query_header_name(fields[f], nounits).c_str());
            }
            std::printf("\n");
        }
        for (unsigned int i = start_idx; i < end_idx; ++i) {
            nvmlDevice_t dev = nullptr;
            if (nv.dev_handle_by_index_v2(i, &dev) != NVML_SUCCESS) continue;
            for (size_t f = 0; f < fields.size(); ++f) {
                if (f) std::printf(", ");
                std::string val = query_field_value(nv, dev, i, fields[f], driver_buf, cuda_ver, nounits);
                std::printf("%s", val.c_str());
            }
            std::printf("\n");
        }
        if (nv.shutdown) nv.shutdown();
        return 0;
    }

    /* Classic NVIDIA-SMI ASCII table output */
    std::string ts = now_timestamp();
    std::printf("%s\n", ts.c_str());
    std::printf("+-----------------------------------------------------------------------------------------+\n");
    std::printf("| NVIDIA-SMI %-10s            Driver Version: %-10s     CUDA Version: %2d.%-2d     |\n",
                driver_buf, driver_buf, cuda_ver / 1000, (cuda_ver % 1000) / 10);
    std::printf("|-----------------------------------------+------------------------+----------------------+\n");
    std::printf("| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |\n");
    std::printf("| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |\n");
    std::printf("|                                         |                        |               MIG M. |\n");
    std::printf("|=========================================+========================+======================|\n");

    for (unsigned int i = start_idx; i < end_idx; ++i) {
        nvmlDevice_t dev = nullptr;
        if (nv.dev_handle_by_index_v2(i, &dev) != NVML_SUCCESS) continue;

        char name[96] = "Intel(R) Arc(TM) A770 Graphics";
        if (nv.dev_name) nv.dev_name(dev, name, sizeof(name));

        nvmlPciInfo_t pci{};
        if (nv.dev_pci_info_v3) nv.dev_pci_info_v3(dev, &pci);

        int disp = 0;
        if (nv.dev_display_active) nv.dev_display_active(dev, &disp);

        int ecc_curr = 0, ecc_pend = 0;
        bool has_ecc = (nv.dev_ecc_mode && nv.dev_ecc_mode(dev, &ecc_curr, &ecc_pend) == NVML_SUCCESS && ecc_curr);

        unsigned int fan = 0;
        if (nv.dev_fan_speed) nv.dev_fan_speed(dev, &fan);

        unsigned int temp = 0;
        if (nv.dev_temp) nv.dev_temp(dev, 0, &temp);

        int ps = 0;
        if (nv.dev_pstate) nv.dev_pstate(dev, &ps);

        unsigned int pwr_mw = 0, pwr_lim_mw = 0;
        if (nv.dev_power_usage) nv.dev_power_usage(dev, &pwr_mw);
        if (nv.dev_power_limit) nv.dev_power_limit(dev, &pwr_lim_mw);

        nvmlMemory_t mem{};
        if (nv.dev_mem_info) nv.dev_mem_info(dev, &mem);
        unsigned long long used_mib = mem.used / (1024ULL * 1024ULL);
        unsigned long long total_mib = mem.total / (1024ULL * 1024ULL);

        nvmlUtilization_t util{};
        if (nv.dev_util_rates) nv.dev_util_rates(dev, &util);

        int cm = 0;
        if (nv.dev_compute_mode) nv.dev_compute_mode(dev, &cm);

        unsigned int mig_curr = 0, mig_pend = 0;
        if (nv.dev_mig_mode) nv.dev_mig_mode(dev, &mig_curr, &mig_pend);

        std::string disp_name = ellipsize(name, 26);
        char pwr_buf[32];
        std::snprintf(pwr_buf, sizeof(pwr_buf), "%3uW / %3uW", (pwr_mw + 500u) / 1000u, (pwr_lim_mw + 500u) / 1000u);
        char mem_buf[32];
        std::snprintf(mem_buf, sizeof(mem_buf), "%6lluMiB / %6lluMiB", used_mib, total_mib);

        std::printf("| %3u  %-26s   WDDM  | %16s   %-3s | %20s |\n",
                    i, disp_name.c_str(), pci.busId, disp ? "On" : "Off", has_ecc ? "0" : "N/A");
        std::printf("| %2u%%   %2uC    %-2s            %-11s  |  %-21s | %3u%%      %-10s |\n",
                    fan, temp, pstate_str(ps).c_str(), pwr_buf, mem_buf, util.gpu, compute_mode_str(cm));
        std::printf("|                                         |                        |               %-6s |\n",
                    mig_curr ? "On" : "N/A");
        std::printf("+-----------------------------------------+------------------------+----------------------+\n");
    }

    std::printf("\n+-----------------------------------------------------------------------------------------+\n");
    std::printf("| Processes:                                                                              |\n");
    std::printf("|  GPU   GI   CI        PID   Type   Process name                              GPU Memory |\n");
    std::printf("|        ID   ID                                                               Usage      |\n");
    std::printf("|=========================================================================================|\n");
    std::printf("|  No running processes found                                                             |\n");
    std::printf("+-----------------------------------------------------------------------------------------+\n");

    if (nv.shutdown) nv.shutdown();
    return 0;
}
