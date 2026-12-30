# EXT-02 SLM 与函数属性修复说明

基线：`38832ee`，分支：`ext/slm-attr`。硬件每组 SLM 上限取自 `zeDeviceGetComputeProperties().maxSharedLocalMemory`（缓存于 `a770_device_info_t.local_mem_size`，A770 实测 = 65536 B）。

## 最终语义规则

- `cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES=8, value)`：
  - `value < 0` 立即返回 `CUDA_ERROR_INVALID_VALUE`（=1），不编译、不改值。
  - `value >= 0` 时确保 kernel 已编译并读到真实静态 SLM（`local_mem_bytes`，来自 `zeKernelGetProperties().localMemSize`）；若 `uint64_t(value) + local_mem_bytes > hw_slm_bytes`（A770 为 65536）返回 `CUDA_ERROR_INVALID_VALUE`（=1），原属性值保持不变。
  - 合法则原子保存 `max_dynamic_smem`，`cuFuncGetAttribute` 原样读回。`max_dynamic_smem` 默认初值为 `hw_slm_bytes - static_slm`（如 0 静态 SLM 为 65536，16 KiB 静态 SLM 为 49152），`init_function_properties` 仅在首次编译初始化时设置一次，后续 `SetAttribute` 的值不会被覆盖。
- Lazy PTX 函数属性查询：属性 0/1/3/8（`MAX_THREADS_PER_BLOCK`、`SHARED_SIZE_BYTES`、`LOCAL_SIZE_BYTES`、`MAX_DYNAMIC_SHARED_SIZE_BYTES`）通过 `ensure_lazy_func_compiled` 触发**单 entry** 按需编译（结果缓存，后续 launch 复用同一 `core_kernel`），因此未 launch 前 `SHARED_SIZE_BYTES` 也报告真实静态 SLM（16 KiB 测试实测 16384 B 而非假 0）。`LOCAL_SIZE_BYTES` 保持基线 `private + spill` 口径。`NUM_REGS/PTX_VERSION/BINARY_VERSION` 因 L0/元数据无对应真实来源维持基线回退值（32/80/86）。
- `cuLaunchKernel`（`cuLaunchCooperativeKernel`/`cuLaunchKernelEx` 复用同一入口）：
  - 在 lazy 编译之后、图捕获记录及调用 L0 之前检查 `sharedMemBytes > max_dynamic_smem` 或 `uint64_t(sharedMemBytes) + local_mem_bytes > hw_slm_bytes`，命中返回 `CUDA_ERROR_INVALID_VALUE`（=1），不发给 L0、不写入图节点。
  - `a770_kernel_launch` 失败改为 `return map_core_err(rc)`（原来一律返回 719 `CUDA_ERROR_LAUNCH_FAILED`）。
- `map_core_err`：0→`CUDA_SUCCESS`，`-1`→`CUDA_ERROR_INVALID_VALUE`，`-2`→`CUDA_ERROR_OUT_OF_MEMORY`；1~999 区间已知 `CUDA_ERROR_*` 原样返回；其余未知值映射 `CUDA_ERROR_UNKNOWN`（999）。修复了 `l0_runtime` 直接返回正数 CUDA 错误码（1/2/101/400/600/719/801 等）被错映射为 999 的问题。
- `src/common/l0_runtime.cpp` `ze_to_status`：仅新增 3 个 L0 参数校验枚举（`ZE_RESULT_ERROR_INVALID_GROUP_SIZE_DIMENSION`、`ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_INDEX`、`ZE_RESULT_ERROR_INVALID_KERNEL_ARGUMENT_SIZE`）到既有 `CUDA_ERROR_INVALID_VALUE` 分支，使 `blockDim` 超上限等 launch 配置错误透传为 1 而非 999。
- `cudart`：
  - `cudaFuncSetAttribute` 经 `map_cu(cuFuncSetAttribute(...))` 返回 `cudaErrorInvalidValue`（1）并写入线程本地 `tl_last_error`；`cudaGetLastError()` 返回一次 1 后清零为 `cudaSuccess`（0），不粘滞。
  - `cudaFuncGetAttributes` 统一查询 driver 属性 0..9，任一失败经 `map_cu` 返回并记录 `tl_last_error`（成功调用不清除已有 last error，符合 CUDA 语义），字段与 driver 一致。
  - `cudaDeviceProp.sharedMemPerBlock` / `sharedMemPerBlockOptin` 使用 `info.local_mem_size`；driver 侧 `cuDeviceGetAttribute(8/97)`、`cuDeviceGetProperties.sharedMemPerBlock` 同步使用 `info.local_mem_size`。
- Occupancy：
  - `cuOccupancyAvailableDynamicSMemPerBlock` 在确保 lazy 编译后返回当前配置的 `max_dynamic_smem`（非硬编码 49152）。
  - `cuOccupancyMaxActiveBlocksPerMultiprocessor(WithFlags)`：`blockSize <= 0` 返回 `CUDA_ERROR_INVALID_VALUE`（1）；`blockSize > max_wg_size`、`dynamicSMemSize > max_dynamic_smem` 或 `local + dynamic > hw_slm` 时返回 `CUDA_SUCCESS` 且 `*numBlocks = 0`（去掉 `std::max(blocks, 1)` 假下限）；合法配置按线程/SLM/16 上限估算（SLM 聚合预算 131072 与 device attr 81 一致）。
- `CUkernel`（`cuKernelGet/SetAttribute`）转发到 `cuFuncGet/SetAttribute` 并校验句柄存活与设备匹配：非法句柄 `CUDA_ERROR_INVALID_HANDLE`（400）、设备不匹配 `CUDA_ERROR_INVALID_DEVICE`（101）。

## 修改文件与行号

- `src/nvcuda/nvcuda.cpp`：
  - `359-361`：`NvcudaFunction` 的 `hw_slm_bytes`、`dynamic_smem_capacity`、`std::atomic<uint32_t> max_dynamic_smem`。
  - `857-893`：`map_core_err`。
  - `1889`、`1979`、`2020`：device SLM 属性/`CUdevprop` 取 `info.local_mem_size`。
  - `3505-3519`：`init_function_properties`；`3521-3613`：`cuModuleGetFunction` 属性初始化与并发去重插入（避免重复 `NvcudaFunction` 泄漏/覆盖）。
  - `3818-3835`：`validate_kernel_device` 与 `cuKernelGet/SetAttribute`。
  - `3838-3884`：`cuFuncGetAttribute` / `cuFuncSetAttribute`。
  - `3957-3963`：`ensure_lazy_func_compiled` 属性初始化与失败清理。
  - `3995-3998`、`4046-4049`：`cuLaunchKernel` SLM 预检与 `map_core_err` 透传。
  - `4073-4094`：`cuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags`；`4354-4363`：`cuOccupancyAvailableDynamicSMemPerBlock`。
- `src/cudart/cudart.cpp`：`496`、`570`（`sharedMemPerBlock`/`Optin`）；`1398-1421`（`cudaFuncGetAttributes`）。`cudaFuncSetAttribute` 原有 `map_cu` 路径（1423-1428）配合 driver 返回值已满足要求。
- `src/common/l0_runtime.cpp`：`102-104`（`ze_to_status` 新增 3 个参数校验错误码到 `INVALID_VALUE`）。`a770_core_abi.h` 未改。

## 编译与测试（实卡 A770 实测结果）

- 一键构建+测试：`local_tests\run_slm_attr.bat`
  - `local_tests\build_slm_attr.bat`（在 GPU 锁外运行）：vcvars64 + oneAPI setvars，`icpx -fsycl` 编译 `cuda_a770_core.dll`，`cl` 编译 `nvcuda.dll`、`cudart64_12.dll`，全部输出到本 worktree `build\bin\Release\`（中间文件在 `build\obj\`、临时目录 `build\tmp`）；仅从 `G:\cuda-a770-testbed\build` **复制**未修改的 `cuda_a770_ptx.dll` / `cuda_a770_ptx.lib` 到本地。不触碰公共 build、`%LOCALAPPDATA%\cuda-a770`、安装目录。
  - 测试阶段通过 `python G:\xluda-esimd\gpu_lock.py --wait-timeout 1800 --cmd-timeout 300 -- ...` 串行执行；子进程使用干净环境（本地 `BIN` 置顶 `PATH` + oneAPI 各 bin，无 testbed 路径），`LOCALAPPDATA/TEMP/CUDA_A770_CACHE_DIR` 等均指向本 worktree `build\`。
- `local_tests\test_slm_attr.py`：12 个用例 **12 PASS / 0 FAIL**（进程退出码 0），关键实测值：
  - L0 `maxSharedLocalMemory` = 65536；driver/cudart per-block SLM 属性均为 65536。
  - 纯动态 kernel（eager 与 lazy）：65536→0；65537/69632/-1/INT_MIN/INT_MAX→1 且回读不变；8192 保存后遇失败请求仍为 8192；0→0 合法。
  - 16 KiB `.shared` kernel（eager 与 lazy 未 launch 前）：`SHARED_SIZE_BYTES` = 16384（与独立 L0 属性查询一致），默认动态容量 49152；49152→0，49153/65536/69632/-1→1 且回读保持 49152。
  - 静态 16 KiB + 动态组合 kernel：16K 静态 + 4K 动态在 GPU 实跑跨线程交换结果全部正确；launch 超过配置属性（8193）或超过硬件总和（49153/65536/65537/69632/UINT_MAX）均返回 1 且 GPU 输出缓冲区保持 sentinel 未被执行。
  - `cudart` `cudaFuncSetAttribute`/`cudaFuncGetAttributes` 与 driver 字段逐项一致，失败返回 `cudaErrorInvalidValue`（1），`cudaGetLastError` 依次为 1、0、0；`cudaLaunchKernel` 4096 B GPU 结果正确，超限返回 1 且 last error 不粘滞。
  - Occupancy：默认可用动态 SLM 65536、16K 静态 49152、lazy 65536；4096 B 合法配置返回 >0（实测 12）个 blocks，超上限/SIZE_MAX 返回 0，`blockSize<=0` 返回 1。
  - Launch 错误透传与 `map_core_err`：`blockDim=2048` 返回 1（非 719/999），1 TiB `cuMemAlloc` 返回正数已知错误码 1（非 999），正常分配/释放 1024 B 返回 0。
  - 图捕获：超限 65537 B 捕获请求返回 1 且不记节点；图含 1 个 `KERNEL` 节点（type=0），捕获后未实例化前缓冲区未变，`cuGraphLaunch` 连续重放两次动态 SLM 结果均正确。

## 既有回归冒烟（复制预编译 exe 到本地 `build\`，加载本地新 DLL）

- `test_driver_runtime.exe`：21 passed, 0 failed（打印确认加载本 worktree `nvcuda.dll` 与 `cudart64_12.dll`）。
- `test_graph_replay.exe`：2 passed, 0 failed（64 节点图输出 10240/10240 数值误差 <1e-4）。
