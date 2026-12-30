#include "test_common.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

/* Minimal clean-room NVML ABI declarations (zero NVIDIA SDK headers) */
typedef int nvmlReturn_t;
typedef void* nvmlDevice_t;

static constexpr nvmlReturn_t NVML_SUCCESS = 0;
static constexpr nvmlReturn_t NVML_ERROR_INSUFFICIENT_SIZE = 7;

static constexpr int NVML_TEMPERATURE_GPU = 0;
static constexpr int NVML_CLOCK_GRAPHICS = 0;
static constexpr int NVML_CLOCK_SM = 1;
static constexpr int NVML_CLOCK_MEM = 2;

struct nvmlMemory_t {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

struct nvmlUtilization_t {
    unsigned int gpu;
    unsigned int memory;
};

struct nvmlPciInfo_t {
    char busIdLegacy[16];
    unsigned int domain;
    unsigned int bus;
    unsigned int device;
    unsigned int pciDeviceId;
    unsigned int pciSubSystemId;
    char busId[32];
};

struct nvmlProcessInfo_t {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};

int main(int argc, char** argv) {
    a770_test::TestStats stats;
    const std::string bin_dir = a770_test::get_bin_dir_from_args(argc, argv);

    std::printf("=== cuda-a770 NVML Telemetry Suite ===\n");
    a770_test::DynLib nvml;
    if (!nvml.load("nvml.dll", bin_dir)) {
        stats.fail("LoadLibrary(nvml.dll)", "not found");
        return stats.summary("test_nvml");
    }
    std::printf("Loaded: %s\n\n", nvml.path().c_str());

    auto nvmlInit_v2 = nvml.sym_any<nvmlReturn_t(*)()>("nvmlInit_v2", "nvmlInit");
    auto nvmlShutdown = nvml.sym<nvmlReturn_t(*)()>("nvmlShutdown");
    auto nvmlErrorString = nvml.sym<const char*(*)(nvmlReturn_t)>("nvmlErrorString");
    auto nvmlSystemGetDriverVersion = nvml.sym<nvmlReturn_t(*)(char*, unsigned int)>("nvmlSystemGetDriverVersion");
    auto nvmlSystemGetNVMLVersion = nvml.sym<nvmlReturn_t(*)(char*, unsigned int)>("nvmlSystemGetNVMLVersion");
    auto nvmlSystemGetCudaDriverVersion = nvml.sym_any<nvmlReturn_t(*)(int*)>(
        "nvmlSystemGetCudaDriverVersion_v2", "nvmlSystemGetCudaDriverVersion");
    auto nvmlDeviceGetCount = nvml.sym_any<nvmlReturn_t(*)(unsigned int*)>(
        "nvmlDeviceGetCount_v2", "nvmlDeviceGetCount");
    auto nvmlDeviceGetHandleByIndex = nvml.sym_any<nvmlReturn_t(*)(unsigned int, nvmlDevice_t*)>(
        "nvmlDeviceGetHandleByIndex_v2", "nvmlDeviceGetHandleByIndex");
    auto nvmlDeviceGetName = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, char*, unsigned int)>("nvmlDeviceGetName");
    auto nvmlDeviceGetUUID = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, char*, unsigned int)>("nvmlDeviceGetUUID");
    auto nvmlDeviceGetPciInfo = nvml.sym_any<nvmlReturn_t(*)(nvmlDevice_t, nvmlPciInfo_t*)>(
        "nvmlDeviceGetPciInfo_v3", "nvmlDeviceGetPciInfo_v2");
    auto nvmlDeviceGetMemoryInfo = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, nvmlMemory_t*)>("nvmlDeviceGetMemoryInfo");
    auto nvmlDeviceGetCudaComputeCapability = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, int*, int*)>(
        "nvmlDeviceGetCudaComputeCapability");
    auto nvmlDeviceGetTemperature = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, int, unsigned int*)>(
        "nvmlDeviceGetTemperature");
    auto nvmlDeviceGetPowerUsage = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, unsigned int*)>("nvmlDeviceGetPowerUsage");
    auto nvmlDeviceGetPowerManagementLimit = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, unsigned int*)>(
        "nvmlDeviceGetPowerManagementLimit");
    auto nvmlDeviceGetClockInfo = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, int, unsigned int*)>(
        "nvmlDeviceGetClockInfo");
    auto nvmlDeviceGetUtilizationRates = nvml.sym<nvmlReturn_t(*)(nvmlDevice_t, nvmlUtilization_t*)>(
        "nvmlDeviceGetUtilizationRates");
    auto nvmlDeviceGetComputeRunningProcesses = nvml.sym_any<nvmlReturn_t(*)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_t*)>(
        "nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses");
    auto nvmlDeviceGetGraphicsRunningProcesses = nvml.sym_any<nvmlReturn_t(*)(nvmlDevice_t, unsigned int*, nvmlProcessInfo_t*)>(
        "nvmlDeviceGetGraphicsRunningProcesses_v3", "nvmlDeviceGetGraphicsRunningProcesses");

    auto err_str = [&](nvmlReturn_t r) -> const char* {
        return nvmlErrorString ? nvmlErrorString(r) : "unknown";
    };

    if (!nvmlInit_v2) {
        stats.fail("nvmlInit_v2 symbol");
        return stats.summary("test_nvml");
    }
    nvmlReturn_t r = nvmlInit_v2();
    if (r == NVML_SUCCESS) stats.pass("nvmlInit_v2");
    else {
        stats.fail("nvmlInit_v2", err_str(r));
        return stats.summary("test_nvml");
    }

    char buf[256] = {};
    if (nvmlSystemGetDriverVersion && nvmlSystemGetDriverVersion(buf, sizeof(buf)) == NVML_SUCCESS) {
        stats.pass("nvmlSystemGetDriverVersion", buf);
    } else {
        stats.fail("nvmlSystemGetDriverVersion");
    }

    if (nvmlSystemGetNVMLVersion && nvmlSystemGetNVMLVersion(buf, sizeof(buf)) == NVML_SUCCESS) {
        stats.pass("nvmlSystemGetNVMLVersion", buf);
    } else {
        stats.skip("nvmlSystemGetNVMLVersion", "symbol missing or unsupported");
    }

    int cuda_ver = 0;
    if (nvmlSystemGetCudaDriverVersion && nvmlSystemGetCudaDriverVersion(&cuda_ver) == NVML_SUCCESS) {
        std::snprintf(buf, sizeof(buf), "CUDA %d.%d (%d)", cuda_ver / 1000, (cuda_ver % 1000) / 10, cuda_ver);
        stats.pass("nvmlSystemGetCudaDriverVersion", buf);
    } else {
        stats.fail("nvmlSystemGetCudaDriverVersion");
    }

    unsigned int count = 0;
    if (!nvmlDeviceGetCount || nvmlDeviceGetCount(&count) != NVML_SUCCESS || count == 0) {
        stats.fail("nvmlDeviceGetCount", "0 devices");
        if (nvmlShutdown) nvmlShutdown();
        return stats.summary("test_nvml");
    }
    std::snprintf(buf, sizeof(buf), "count=%u", count);
    stats.pass("nvmlDeviceGetCount", buf);

    nvmlDevice_t dev = nullptr;
    if (!nvmlDeviceGetHandleByIndex || nvmlDeviceGetHandleByIndex(0, &dev) != NVML_SUCCESS || !dev) {
        stats.fail("nvmlDeviceGetHandleByIndex(0)");
        if (nvmlShutdown) nvmlShutdown();
        return stats.summary("test_nvml");
    }
    stats.pass("nvmlDeviceGetHandleByIndex(0)");

    if (nvmlDeviceGetName && nvmlDeviceGetName(dev, buf, sizeof(buf)) == NVML_SUCCESS) {
        stats.pass("nvmlDeviceGetName", buf);
    } else {
        stats.fail("nvmlDeviceGetName");
    }

    if (nvmlDeviceGetUUID && nvmlDeviceGetUUID(dev, buf, sizeof(buf)) == NVML_SUCCESS) {
        stats.pass("nvmlDeviceGetUUID", buf);
    } else {
        stats.skip("nvmlDeviceGetUUID", "unavailable");
    }

    if (nvmlDeviceGetMemoryInfo) {
        nvmlMemory_t mem{};
        r = nvmlDeviceGetMemoryInfo(dev, &mem);
        if (r == NVML_SUCCESS) {
            double total_gb = static_cast<double>(mem.total) / (1024.0 * 1024.0 * 1024.0);
            double used_gb = static_cast<double>(mem.used) / (1024.0 * 1024.0 * 1024.0);
            double free_gb = static_cast<double>(mem.free) / (1024.0 * 1024.0 * 1024.0);
            std::snprintf(buf, sizeof(buf), "total=%.2f GB, used=%.2f GB, free=%.2f GB",
                          total_gb, used_gb, free_gb);
            if (total_gb > 14.0) stats.pass("nvmlDeviceGetMemoryInfo (>14GB)", buf);
            else stats.fail("nvmlDeviceGetMemoryInfo (>14GB)", buf);
        } else {
            stats.fail("nvmlDeviceGetMemoryInfo", err_str(r));
        }
    } else {
        stats.fail("nvmlDeviceGetMemoryInfo symbol");
    }

    if (nvmlDeviceGetCudaComputeCapability) {
        int maj = 0, min = 0;
        r = nvmlDeviceGetCudaComputeCapability(dev, &maj, &min);
        if (r == NVML_SUCCESS) {
            std::snprintf(buf, sizeof(buf), "sm_%d%d (%d.%d)", maj, min, maj, min);
            if (maj == 8 && min == 6) stats.pass("nvmlDeviceGetCudaComputeCapability (8.6)", buf);
            else stats.fail("nvmlDeviceGetCudaComputeCapability (8.6)", buf);
        } else {
            stats.fail("nvmlDeviceGetCudaComputeCapability", err_str(r));
        }
    } else {
        stats.fail("nvmlDeviceGetCudaComputeCapability symbol");
    }

    if (nvmlDeviceGetTemperature) {
        unsigned int temp = 0;
        r = nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp);
        if (r == NVML_SUCCESS) {
            std::snprintf(buf, sizeof(buf), "%u C", temp);
            stats.pass("nvmlDeviceGetTemperature", buf);
        } else {
            stats.skip("nvmlDeviceGetTemperature", err_str(r));
        }
    } else {
        stats.skip("nvmlDeviceGetTemperature", "symbol missing");
    }

    if (nvmlDeviceGetPowerUsage) {
        unsigned int mw = 0;
        r = nvmlDeviceGetPowerUsage(dev, &mw);
        if (r == NVML_SUCCESS) {
            unsigned int limit_mw = 0;
            if (nvmlDeviceGetPowerManagementLimit) {
                nvmlDeviceGetPowerManagementLimit(dev, &limit_mw);
            }
            std::snprintf(buf, sizeof(buf), "%.2f W (limit %.2f W)", mw / 1000.0, limit_mw / 1000.0);
            stats.pass("nvmlDeviceGetPowerUsage", buf);
        } else {
            stats.skip("nvmlDeviceGetPowerUsage", err_str(r));
        }
    } else {
        stats.skip("nvmlDeviceGetPowerUsage", "symbol missing");
    }

    if (nvmlDeviceGetClockInfo) {
        unsigned int gfx = 0, sm = 0, mem = 0;
        nvmlReturn_t rg = nvmlDeviceGetClockInfo(dev, NVML_CLOCK_GRAPHICS, &gfx);
        nvmlReturn_t rs = nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &sm);
        nvmlReturn_t rm = nvmlDeviceGetClockInfo(dev, NVML_CLOCK_MEM, &mem);
        if (rg == NVML_SUCCESS || rs == NVML_SUCCESS || rm == NVML_SUCCESS) {
            std::snprintf(buf, sizeof(buf), "gfx=%u MHz, sm=%u MHz, mem=%u MHz", gfx, sm, mem);
            stats.pass("nvmlDeviceGetClockInfo", buf);
        } else {
            stats.skip("nvmlDeviceGetClockInfo", err_str(rg));
        }
    } else {
        stats.skip("nvmlDeviceGetClockInfo", "symbol missing");
    }

    if (nvmlDeviceGetUtilizationRates) {
        nvmlUtilization_t util{};
        r = nvmlDeviceGetUtilizationRates(dev, &util);
        if (r == NVML_SUCCESS) {
            std::snprintf(buf, sizeof(buf), "gpu=%u%%, mem=%u%%", util.gpu, util.memory);
            stats.pass("nvmlDeviceGetUtilizationRates", buf);
        } else {
            stats.skip("nvmlDeviceGetUtilizationRates", err_str(r));
        }
    }

    if (nvmlDeviceGetPciInfo) {
        nvmlPciInfo_t pci{};
        r = nvmlDeviceGetPciInfo(dev, &pci);
        if (r == NVML_SUCCESS) {
            std::snprintf(buf, sizeof(buf), "busId=%s dom=%u bus=%u dev=%u pciDevId=0x%08x",
                          pci.busId, pci.domain, pci.bus, pci.device, pci.pciDeviceId);
            stats.pass("nvmlDeviceGetPciInfo", buf);
        } else {
            stats.fail("nvmlDeviceGetPciInfo", err_str(r));
        }
    } else {
        stats.fail("nvmlDeviceGetPciInfo symbol");
    }

    if (nvmlDeviceGetComputeRunningProcesses) {
        unsigned int pcount = 32;
        std::vector<nvmlProcessInfo_t> procs(pcount);
        r = nvmlDeviceGetComputeRunningProcesses(dev, &pcount, procs.data());
        if (r == NVML_SUCCESS || r == NVML_ERROR_INSUFFICIENT_SIZE) {
            std::snprintf(buf, sizeof(buf), "compute_procs=%u", pcount);
            stats.pass("nvmlDeviceGetComputeRunningProcesses", buf);
        } else {
            stats.skip("nvmlDeviceGetComputeRunningProcesses", err_str(r));
        }
    }

    if (nvmlDeviceGetGraphicsRunningProcesses) {
        unsigned int pcount = 32;
        std::vector<nvmlProcessInfo_t> procs(pcount);
        r = nvmlDeviceGetGraphicsRunningProcesses(dev, &pcount, procs.data());
        if (r == NVML_SUCCESS || r == NVML_ERROR_INSUFFICIENT_SIZE) {
            std::snprintf(buf, sizeof(buf), "graphics_procs=%u", pcount);
            stats.pass("nvmlDeviceGetGraphicsRunningProcesses", buf);
        } else {
            stats.skip("nvmlDeviceGetGraphicsRunningProcesses", err_str(r));
        }
    }

    if (nvmlShutdown) {
        r = nvmlShutdown();
        if (r == NVML_SUCCESS) stats.pass("nvmlShutdown");
        else stats.fail("nvmlShutdown", err_str(r));
    }

    return stats.summary("test_nvml");
}
