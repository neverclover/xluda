# Project State Snapshot (Long-Term Continuity Reference)

> **Purpose:** Persist the exact state of XLUDA at the end of the `sm_86` ESIMD / Layer-B native-L0 / runtime-reliability push so any future session (human or AI agent) can resume without relying on chat history. Pair this file with `ROADMAP.md` and `README.md`. A machine-local snapshot containing absolute local paths, process/service details, and worktree locations is also kept outside the repository by the maintainer.

---

## 1. Verified Code Anchor & Branches

- **Binary-verified code commit:** `14d531578798e639256851ee18f4d74b9ca02a35` (short `14d5315`). Every binary SHA-256 and score in Section 3 was produced by this exact code.
- **Baseline before this push:** `4bc58396e2f8b19042b8da6070721b56c060fe8b` (`4bc5839`).
- **Pinned tag for binary-verified code:** `v0.1.0` (annotated tag on `14d5315`). Checking out `v0.1.0` reproduces the exact C++/Python sources that built the verified binaries; later commits on `main` add documentation, standalone regression tests, and **purely additive opt-in modules/tools** (as of the 2027-01-01 foundation tooling drop: `python/cuda_a770/ops.py` [opt-in `import cuda_a770.ops`], `python/cuda_a770/_workarounds.py` and `python/cuda_a770/_dynamo_helpers.py` [neither imported by `cuda_a770/__init__.py` nor by default shims], plus `scripts/package_release.py`, `scripts/audit_esimd_manifest.py`, `scripts/audit_semantic_tiers.py`, `tools/ptx_gap_report.py`, `tools/tune_policy.py` and their unit tests). **C++ DLL sources and default shim behavior remain unchanged from `14d5315`** unless explicitly stated in release notes.
- **Branches on GitHub (`neverclover/xluda`):**
  - `main`, `dev/arch-opt`, `dev/esimd-l0` fast-forwarded from `4bc5839` to `14d5315` and kept in sync with subsequent docs/test-only commits.
  - `dev/perf-commercial` created from the integration line (this branch is where integration commits were assembled; local `INTEG` worktree tracks `origin/dev/perf-commercial`).
- **Deployed & synchronized on the reference machine:**
  - `%LOCALAPPDATA%\cuda-a770` (`bin` + mirrored `python/`/`tests/`/`include/` + `cli` wrappers), installed via `scripts/deploy-terminal.ps1`.
  - `G:\cuda-a770-testbed\build\bin\Release` (testbed runtime/test binary directory used by `tests/compat_suite/paths.py`).
  - The scratch checkout on `dev/arch-opt` (which is the `xpu-daily` venv's editable `.pth` Python package source and default `cuda_a770.enable()` autoload source).
  - Backups of the pre-deploy testbed and install `bin` directories (43 files each) were taken before overwriting.

## 2. Environment & Toolchain Matrix (Verified)

| Component | Version / Configuration |
| :--- | :--- |
| OS / Shell | Windows 11 x64 (build `10.0.26200`), cmd.exe / PowerShell / Git Bash |
| GPU | Intel(R) Arc(TM) A770 Graphics, 16 GB VRAM (`15,917.2 MiB` NVML-reported total = `15.54 GB` L0 total); XLUDA `sm_86` profile reports CC `8.6` and `multiProcessorCount = 64` (`SMs=64` in `test_driver_runtime`); SLM limit `65,536` B (64 KiB) per workgroup |
| Actual Intel Graphics Driver (Windows PnP) | `32.0.101.9150` |
| NVML reported driver / CUDA version | `NVML_DRIVER_VERSION_STR = "551.61"`, `NVML_CUDA_DRIVER_VERSION_INT = 12040` (CUDA 12.4) — **intentional CUDA-runtime compatibility version numbers**, not the raw Windows PnP driver string. Live temperature, power, power cap, memory usage/total and clocks are real IGCL/Sysman readings |
| Host CPU / RAM | Intel Xeon D-1581 @ 1.80 GHz (low-clock many-core CPU — host-side Python launch and serial compiler invocations are disproportionately expensive), ~64 GB RAM (`63.9 GB`) |
| C++ Compilers | MSVC Visual Studio 2022 BuildTools (`17.14.38`, `14.44.35207`); Intel oneAPI DPC++/C++ Compiler **`2026.1.0` (`2026.1.0.20260617`)** (`icpx`, `clang++` NVPTX, `sycl-post-link`, `llvm-spirv`, `llvm-link`, `ocloc`) |
| Level Zero SDK | `1.33.1` (`C:\Program Files\LevelZeroSDK\1.33.1`) |
| `xpu-daily` venv | Python (64-bit), `torch 2.8.0+xpu`, `triton 3.4.0` (`torch.version.cuda = 12.4`) |
| `cupy-numba-probe` venv | `numpy 2.2.6`, `scipy 1.18.1`, `cupy 13.4.1`, `numba 0.68.1`, `numba_cuda 0.30.4` |
| ONNX Runtime probe | unmodified `onnxruntime-gpu 1.26.0` (CUDA 12 provider; `174/174` PE imports) |
| `torch_cu124_native` probe | unmodified `torch 2.5.1+cu124` Windows wheel (`0/411` PTX fatbins — SASS-only boundary) |

## 3. Verified Official Scores & Measured Benchmarks

All scores below were obtained through `%LOCALAPPDATA%\cuda-a770\cli\cuda-a770-test.cmd` in a **clean environment with zero preset `CUDA_A770_*` variables** (`python_ai_ecosystem` additionally received `CUDA_A770_COMFY_DIR` pointing to the real local ComfyUI parent directory and `PYTHONDONTWRITEBYTECODE=1`), serialized via `gpu_lock.py`. **No test thresholds, timeouts, rubric weights, or scoring formulas were relaxed or changed.** Changes to test checkers were strictly *tightening* (rejecting `[SKIP]`/`[BOUNDARY]`/missing `[PASS]` markers) and fixing a wrong test call signature (`test_local_int4_fast.py` scalar vs per-row scale arguments).

| Gate | Verified Result | Canonical Output / Location | Notes & Metrics |
| :--- | :--- | :--- | :--- |
| `--quick` | **140.00 / 140.00 PASS** (exit 0, ~37 s) | testbed `results/compat_scorecard.json` | `COMPAT 60/60`, `USABILITY 80/80`, 8 non-skipped categories full marks |
| `--ai-ops` | **100.00 / 100.00 PASS** (exit 0, `61/61` checks, ~118 s) | testbed `results/ai_ops_scorecard.json` | `fi_paged_decode_b8_s1024_ms = 0.263 ms`; `fi_paged_prefill_b2_q256_kv512_ms = 3.804 ms` (was `8.75–10.46 ms`); `fa_kvcache_paged_decode_b8_s1024_ms = 0.491 ms` (was `6.605 ms` → **~13.5× faster**). SageAttention `triton_int8` metrics reflect real Triton INT8 execution (slower than SDPA on DG2 due to register pressure, already opt-in only) |
| `--frontier` | **96.00 / 100.00 PASS** (`gate_status: PASS`, exit 0, ~122 s) | testbed `results/frontier_scorecard.json` | `cupy_numba` **`15.00/15.00` PASS (`12/12` subtests)** — up from `12/15` (`4/12`). Remaining PARTIAL is only `torch_cu124_native` `6.00/10.00` (SASS-only ATen `stage2`/`stage5`). Other tracks: `new_math_dlls` 20, `onnxruntime_cuda` 20 (`174/174` PE imports, `47/47` CUDA nodes), `3dgs_hashgrid` 20, `faiss_colmap` 15 (FAISS Recall@10 `100%` at ~10.45k QPS; COLMAP ~5.96 Gpairs/s, 100% overlap) |
| `--production --only blender_studio,native_cuda_apps` | **30.00 / 30.00 PASS** (exit 0, ~35 s) | testbed `results/production_scorecard.json` | Blender `9/9` checks in `9.5 s` with warm `.a770bin` cache (`MAE=0.001/255`, `PSNR=71.60 dB`, GPU render `6.96 s`); native CUDA apps `5/5` in `24.9 s` (FFT SNR `147.65 dB`, Monte Carlo `10,106 Mp/s`, MHA `2.70 ms`, CNN `9,535 img/s`, N-Body `320.8 GI/s`) |
| `python_ai_ecosystem` (`--only` with explicit `--json`/`--md`) | **15.00 / 15.00 PASS** (exit 0, `6/6` checks, ~110 s) with `CUDA_A770_COMFY_DIR` set; **12.50 / 15.00 PARTIAL** when unset | private subset reports (kept separate from `compat_scorecard.json`) | 6/6 scripts pass genuinely (`test_local_int4_fast.py` compiles and runs 3 Triton INT4 kernels on XPU with strict asserts and 0 `[BOUNDARY]`). Without `CUDA_A770_COMFY_DIR`, that script prints `[SKIP] Target file not found` and honestly scores `0` on that one check instead of the baseline's fake pass |
| `performance_parity` (`--only` with explicit `--json`/`--md`) | **PASS** (exit 0, rubric `12.00/12.00`, ~5 s) | private subset report | FP16 GEMM `93.16 TFLOPS` @4096³, `72.65` @2048³; FP32 `18.95` @4096³; D2D R+W `394.88 GB/s` (`197.44 GB/s` payload) |

**Additional suites verified on deployed binaries:**
- Python PTX unit tests (`python -m unittest discover -s tests/ptx_unit_tests -t .`): **368 / 368 OK**.
- Layer B native L0 tests (`tests/esimd_bridge/test_layerb_native_l0.py`): **7 / 7 OK** (3 pure unit tests run without torch, 4 on-device tests).
- Native C++ suites: `test_driver_runtime` **21/21**, `test_graph_replay` **2/2**, `test_cublas` **8/8**, `test_cusparse` **17/17**, `test_cusolver` **15/15**, `test_nvml` **18/18** (via `--quick` `nvml_telemetry`).
- Runtime reliability regression tests (`tests/runtime_reliability/test_memory_and_events.py`): **3/3 OK** with low-VA VMM enabled, **3/3 OK (1 skip)** with `CUDA_A770_LOW_VA_DEVICE_ALLOC=0` (~2.4 s per run). `test_driver_runtime` measured L0 ring-batch enqueue `~2.58 µs/launch`, D2D `~197 GB/s` payload / `~395 GB/s` R+W, `VMM reserve/create/map/RW/unmap` `io_ok=1`.

## 4. Architecture & File Ownership Map (Current State)

### 4.1 Layer A — Native C++ Runtime & DLLs

Deployed runtime DLLs = **32** (`15` Layer A distinct images + `15` version aliases = `30` Layer A DLLs, plus `cuda_a770_layerb_l0.dll` and `cuda_a770_esimd.dll`). Launcher EXEs deployed by script: `nvidia-smi.exe`, `cuda-a770-run.exe` (install `bin` also contains native test EXEs from earlier test runs; `deploy-terminal.ps1` never copies `test_*.exe` itself).

| Module | Key Source Files | Current Verified Behavior |
| :--- | :--- | :--- |
| Core L0 runtime (`cuda_a770_core.dll`) | `src/common/l0_runtime.cpp` (`~4,130` lines) | 8-slot in-order ring-batch stream engine (`2.58 µs` enqueue) + immediate command lists; **monotonic generation events** (`EventGenState` list per `a770_event_s`, `g_ev_gen_mu` recursive mutex, deferred-generation pool retirement only after non-blocking `zeEventQueryStatus` success on signal + tracker events and `refs==0`; timing events use separate timing pool + `zeEventQueryKernelTimestamp`); pre-recorded L0 command-list graph replay with module/kernel refcounts; **canonical low-VA VMM device allocator** (`low_va_device_alloc` / `low_va_free_chunk` / `low_va_is_tracked` / `low_va_reset_device` hooked into `a770_malloc_device`, `a770_free`, `a770_free_async` before pool recycling, `reset_device` and `shutdown`); **physical `cuMemGetInfo`** via Sysman memory modules (`zesDeviceEnumMemoryModules`/`zesMemoryGetState` cached handles independent of `dev->sysman` so NVML unaffected) with PDH `\GPU Adapter Memory(*)\Dedicated Usage` and tracked-bytes fallbacks; strict stream handle resolution returning `nullptr`/`400` for bogus or destroyed handles (`0/1/2` map to default stream) |
| Driver API (`nvcuda.dll`) | `src/nvcuda/nvcuda.cpp` (+ `.def`, `cuDeviceGetPrimaryCtxReset` etc.) | `resolve_core_stream` null checks across all 27 call sites; `cuDevicePrimaryCtxReset_v2` / `cuDevicePrimaryCtxRelease_v2` cleanup of non-default stream wrappers, aliases, and user-pool wrapper caches + `g_current_pools` sync after core reset, real release when ref reaches 0; `cuMemCreate`/`cuMemMap`/`cuMemUnmap`/`cuMemRelease`/`cuMemGetAllocationGranularity` wired to `a770_vmm_*`; VMM attribute `CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` intentionally `0` (see Section 5.3) |
| Runtime API (`cudart64_12.dll` + aliases `110`/`120`/`13`) | `src/cudart/cudart.cpp` | `cudaMalloc`→`cuMemAlloc_v2`→low-VA VMM device allocator; `cudaFree`/`cudaFreeAsync` route through `cuMemFree_v2`/`cuMemFreeAsync`→`a770_free`/`a770_free_async` |
| PTX JIT translator (`cuda_a770_ptx.dll`) | `src/ptx/fatbin_parser.cpp`, `src/ptx/ptx_to_ocl.cpp`, `src/ptx/ocloc_compiler.cpp` | PTX→OpenCL C→`ocloc64.dll` (`-device dg2`), SHA-256 `.a770bin` disk cache (key includes `build_fp` from prelude + mini-probe translation and `target_sm`); `CACHE_SALT` TLS isolation for tests; strict opcode diagnostics with explicit error on unknown/dangerous/miscompile-prone instructions so callers can fall back. **`mma.sync` shapes are software-emulated in OpenCL loops (not XMX `dpas`)** — major remaining performance ceiling on PTX LLM kernels |
| NVRTC & linker (`nvrtc64_120_0.dll`, `nvJitLink_120_0.dll`) | `src/nvrtc/nvrtc.cpp`, `src/nvrtc/clang_cuda_headers_embed.h` (+ `.def`) | **Default NVRTC frontend**: offline oneAPI `clang++.exe` → NVPTX `sm_86` PTX (embedded LLVM/Clang CUDA headers with licenses preserved, libdevice bitcode linking, virtual header support, 256-entry memory cache, automatic fallback to legacy OpenCL rewriter on failure). Env overrides: `CUDA_A770_NVRTC_CLANGXX`, `CUDA_A770_NVRTC_CUDA_INCLUDE`, `CUDA_A770_NVRTC_LIBDEVICE`; `CUDA_A770_NVRTC_BACKEND=legacy` forces legacy. **`nvJitLink` (`80` `.def` entries) concatenates PTX text rather than producing a linked binary cubin** (known limitation) |
| Math libraries | `src/cublas/cublas.cpp`/`.def` (`147` exports), `cublasLt.cpp`/`.def`, `src/cusparse/cusparse.cpp`/`.def` (`263` exports), `src/cusolver/cusolver.cpp`/`.def` (`248` exports), `src/cufft/curand.cpp` (`curand` `.def` `19` entries, all 16 CuPy curand imports present), `cufft.cpp` (`41`), `cufftw.cpp` (`70`), `src/cudnn/cudnn.cpp` | Primary compute via oneMKL SYCL BLAS/RNG/DFT/Lapack/SpBLAS, `oneDNN` for cuDNN, selected CPU fallbacks. CuPy 13.4 static import sets fully satisfied (`cublas.pyd` 100/100, `cusparse.pyd` 197/197, `cusolver.pyd` 223/223, `curand.pyd` 16/16); `onnxruntime_providers_cuda.dll` 174/174. Newly added cuBLAS routines (32: `dgmm`/`ger`/`scal` complex/`syrk` complex/`asum`/`nrm2`/`amin`/`sbmv`/`tpttr`/`trttp`/`getriBatched` variants) are real template/oneMKL implementations verified to `~1e-7` (FP32) and `~1e-15` (FP64). Unimplemented legacy routines exported only for PE import binding honestly return `CUSPARSE_STATUS_NOT_SUPPORTED (10)` (`128` routines) or `CUSOLVER_STATUS_NOT_SUPPORTED (9)` (`80` routines). cuDNN Backend Graph API supports conv `FPROP`/`BWD_DATA`/`BWD_FILTER` only (pointwise/matmul/reduction graph fusion unimplemented). `cusolverMg64_11.dll` not shipped |
| NVML / IGCL telemetry (`nvml.dll`, `nvidia-smi.exe`) | `src/nvml/nvml.cpp` | Live temperature, power, power cap, VRAM used/total, and clocks via Intel IGCL (`ControlLib.dll`) / Sysman (`test_nvml` 18/18, live T/P match `nvidia-smi`). Driver version string and CUDA driver number intentionally report `551.61`/`12040` for CUDA app compatibility checks (see Section 5.4) |

### 4.2 Layer B — Python Hooks, Shims & Self-Written ESIMD / L0 Kernels

- **Hook core**: `python/cuda_a770/hook.py` (`torch.cuda`→`torch.xpu` redirection, `22` top-level roots / `74` dotted paths in `_INTERCEPT_MAP`, `triton` wrapping, `pynvml`, `CUDA_A770_COMPUTE_CAP` default `8.6`, `get_arch_list()` `['sm_86']`, per-process `CC_PROFILE=auto` defaults `blender*`→`8.7` and `llama-*`/`ggml-*`→`6.1` — set `CUDA_A770_CC_PROFILE=unified` or `CUDA_A770_DISABLE_PROCESS_CC_PROFILE=1` to disable). `cuda_a770.enable()`/`disable()` verified clean rollback.
- **Triton environment** (`python/cuda_a770/shims/triton_shim.py`): on the `intel-sycl-rt` branch it now adds `LevelZeroSDK` `include` and `lib` to `INCLUDE`/`LIB` (supports `LEVEL_ZERO_SDK_ROOT` override and glob-verified fallback under `C:\Program Files\LevelZeroSDK\*`) and restores original env byte-for-byte in `restore_triton_env()`. Fixed Triton compilation failing on `ze_api.h`/`ze_loader.lib` after stripping `oneapi\compiler` include paths.
- **Layer B ESIMD L0 dispatcher** (`python/cuda_a770/shims/esimd_l0.py`):
  - `_KERNEL_SPECS` has **12 stems** wired to the native C++ launcher (`bx` all `<=128`, flat `'p'/'i'/'f'` args):
    `rmsnorm_f16`, `rmsnorm_bf16`, `fused_add_rmsnorm_f16`, `fused_add_rmsnorm_bf16`, `seq_lens_from_csr`, `paged_decode_f16_d128`, `paged_decode_f16_d64`, `silu_and_mul_f16`, `gelu_and_mul_f16`, `rope_packed_f16` (16 args), `sdpa_decode_f16_o1_d128_s4_aligned` (128 lanes), `kv_append_paged_f16` (21 args).
  - `kernels_dg2/` contains **35 `.zebin`** files, all 35 SHA-256 recorded in `manifest.json`. The other **23 `.zebin`** are Aurex kernels (`gemv_*` 8, `layernorm_*` 5, `softmax_*` 5, `rope_f16_q`/`rope_f16_qk` 2, remaining `sdpa_decode_*` 3) that are currently launched via the `esimd_bridge` C++ bridge (`src/esimd_bridge/esimd_bridge.cpp` → `cuda_a770_esimd.dll`, 37/37 bridge tests pass) with their own parameter layouts — they do **not** yet have declarative `p/i/f` entries in `_KERNEL_SPECS` (adding them requires verifying each kernel's exact arg layout / packed struct args and `entry_name`, not guessing).
  - Native fast path (`cuda_a770_layerb_l0.dll`, `src/layerb_launcher/layerb_l0.cpp`): pure MSVC + `ze_loader.lib`, loads 4 `sycl8.dll` native-handle exports via `GetProcAddress`, validates `numKernelArgs` and `spill==0`, checks stream `ze_ctx == kernel ze_ctx`, flushes `ext_oneapi_prod`, appends to torch's current L0 stream (immediate CL or 32-slot `IN_ORDER` CL/fence ring). Falls back transparently to pure-Python ctypes L0 `_Runtime` (16-slot ring or immediate CL).
  - Switches: `CUDA_A770_ESIMD_L0=0` (master off), `CUDA_A770_ESIMD_NATIVE_LAUNCH=0` (native DLL off, Python L0 still active), `CUDA_A770_ESIMD_KERNEL_DIR` (custom `.zebin` dir). Observability via `esimd_l0.get_stats()` / `reset_stats()`. Imports cleanly without importing `torch`.
- **Hooks wired and measured**:
  - `flashinfer_shim.py`: paged decode wrapper (`BatchDecodeWithPagedKVCacheWrapper`) → ESIMD paged decode + optional fused `ROPE_LLAMA` via `rope_packed_f16` (`offsets_mode=3`); `rmsnorm` / `fused_add_rmsnorm` → ESIMD/Aurex norm kernels; `plan()`/`run()` metadata caching (`_cached_paged_meta` keyed on `data_ptr`/`_version`/shape/stride, disabled for `use_cuda_graph=True`) eliminates `.item()`/`.tolist()` syncs in `run()`; uniform-`q_len` prefill with ragged `kv_lens` runs one batched masked SDPA (exact bottom-right causal/window/`col<kv_len` mask); batched `ROPE_LLAMA` Q/K RoPE; `plan(custom_mask=...)` now honored (sliced per row in fallback) and `packed_custom_mask` raises an explicit `ValueError` rather than silently ignoring it.
  - `flash_attn_shim.py`: `apply_rope` / `apply_llama31_rope` → ESIMD `rope_packed_f16` (measured ~`4.79 ms` → ~`161 µs` on `[1024,32,128]` Q/K pair); `flash_attn_with_kvcache` paged `sq=1` decode → single-launch `try_kv_append_paged` (`kv_append_paged_f16` writes K/V via `block_table` and emits `seq_after` int32 GPU tensor, idempotent writes so fallback is safe) + single-launch `try_flash_attn_kvcache_paged` (strict whitelist: FP16, `D∈{64,128}`, NHD contiguous, no leftpad/alibi/softcap/LSE, `window_left<0`).
  - `esimd_l0.py` `try_silu_and_mul` / `try_gelu_and_mul` hooks for SwiGLU/GeGLU (`[1024,11008]` ~`106–129 µs` vs `1540–1620 µs` fallback, ≤1 ULP difference).

### 4.3 Integration, Autoload & Cache State Audit (Verified on Code `14d5315` / Docs `58818a5`, Audited 2026-12-31)

These facts were verified by reading/grepping the current source and installed files — they record *how* XLUDA is wired today (including sharp edges tracked for fix in `ROADMAP.md`):

- **Layer B interception mechanisms (`python/cuda_a770`):** `grep` confirms **0** occurrences of `torch.library`, `Library(`, `TorchFunctionMode`, `__torch_function__`, or `__torch_dispatch__`. Interception consists of (a) `_CudaA770MetaPathFinder` inserted at `sys.meta_path[0]` on `enable()` (`hook.py:2472`, `_INTERCEPT_MAP` for 22 top-level roots / 74 dotted paths, saving replaced entries in `_STATE.replaced_modules` and restoring them in `disable()` at `hook.py:2548`), and (b) `_patch_torch(sys.modules["torch"])` attribute monkeypatching (plus `safetensors`/`triton`/`pynvml` hooks). Consequently, our self-written ESIMD kernels are currently only reachable via these shims/`esimd_l0.try_*` calls — there is no standalone `torch.ops.*` registration for native `torch.xpu` users or `torch.compile` graphs yet (planned in `ROADMAP.md` Track 2.0).
- **Auto-enable entry points & `.pth` conflict (verified):**
  - `python/cuda_a770/__init__.py` calls `enable()` on import only when `os.environ.get("CUDA_A770_AUTO_ENABLE") == "1"`.
  - `sitecustomize_installer.py` generates a `cuda_a770_autoload.pth` in site-packages; the file installed in `xpu-daily` contains the literal line `import os; os.environ.get('CUDA_A770_DISABLE') != '1' and __import__('cuda_a770').enable()`. Because `.pth` files execute during interpreter site initialization and this line calls `enable()` directly without checking `CUDA_A770_AUTO_ENABLE`, **every Python process started in that venv runs `enable()`** unless `CUDA_A770_DISABLE == '1'`.
  - Installed `profile.ps1` (generated by `deploy-terminal.ps1`) provides session-scoped `cuda-a770-on` / `cuda-a770-off`: `cuda-a770-on` saves process env/PATH/prompt, prepends venv `Scripts` and install `bin` to `PATH`, and sets process `CUDA_A770_AUTO_ENABLE='1'` (plus `UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`, `ZES_ENABLE_SYSMAN=1`, `PYTHONUTF8=1`, etc.); `cuda-a770-off` restores saved env/PATH and prompt. **Sharp edge:** because `cuda-a770-off` restores `CUDA_A770_AUTO_ENABLE` but does not set `CUDA_A770_DISABLE='1'` and does not remove `.pth`, child Python processes of an autoload-enabled venv **still execute `enable()` from `.pth`** after `cuda-a770-off` reports "Session deactivated". Fix is specified in `ROADMAP.md` Phase 0 P0.7 (single canonical env switch `CUDA_A770_AUTO_ENABLE`, `.pth` opt-in and respecting `AUTO_ENABLE`, `cuda-a770-off` setting `CUDA_A770_DISABLE='1'` in process when needed, updated together with `sitecustomize_installer` and usability tests).
  - Current `cuda-a770-status` (`profile.ps1:143–156`) prints only `Session Active` (`$global:_CUDA_A770_SAVED` bool), `BinDir`/`CliDir` existence, `xpu-daily` Python path existence, `System32\nvcuda.dll` presence, and non-empty `CUDA_A770_*` process env vars — not which backend kernels are actually executing on. Upgrade to a routing + workaround dashboard is tracked in `ROADMAP.md` P0.5.
- **Cache formats, key ingredients & eviction (source-verified in `ocloc_compiler.cpp` and `nvrtc.cpp`):**
  - *Layer A `.a770bin` disk cache (`src/ptx/ocloc_compiler.cpp`)*:
    - Stores `oclocInvoke` output (`ocloc compile -file kernel.cl -device <dev> -options <full_options>`), preferring `.bin` (native compiled binary) over `.gen` over `.spv` (`run_ocloc_once` lines 495–542), so cache hits generally load **native compiled machine code** (with `mod.is_spirv` flag recorded if SPIR-V fallback was produced).
    - File header: `kCacheMagic = 0x31435450` (`"PTC1"`), `kCacheVersion = 1`, `kernel_count`, `binary_size`, `ocl_len`, `is_spirv` (plus `a770_kernel_meta_t` array). `load_cache_entry` (lines 216–226) rejects files with wrong magic, wrong `version`, `kernel_count > 65536`, or total byte size != `sizeof(hdr) + kernel_count*sizeof(meta) + binary_size + ocl_len`. (Header/length checks only; no separate payload CRC beyond file structure.)
    - Disk key (`a770_ptx_compile_image` lines 1460–1477, SHA-256 hex filename `<key>.a770bin`): tag `"a770_ptx_v3"` + `build_fp` + optional `CUDA_A770_CACHE_SALT` + `is_opencl_source` + `fp64_mode` + `target_sm` + `device_name` + `extra_options` + raw `image[0..hash_size)`. `build_fp` (`compute_build_translator_fingerprint`, lines 1376–1407) = SHA-256 of schema tag `"ocloc_translator_schema:v4"` plus a canonical mini-PTX probe translation's OpenCL output (both FNV-1a mix and raw text) — deliberately independent of `__DATE__`/`__TIME__`/PE timestamps so relinking unchanged translator code preserves warm caches.
    - **Audit caveat for cross-driver cache distribution:** `build_fp` fingerprints *translator output* and `target_sm`, **not the Intel graphics driver / IGC / `ocloc` compiler version**. On a user driver upgrade, old native `.bin` cache entries still match their hash keys. Whether `zeModuleCreate` rejects stale native code and triggers automatic recompile is not guaranteed by the cache layer (`load_cache_entry` returns immediately on header match at line 1480). Therefore, do **not** publish prebuilt `.a770bin` cache packs to users on other driver versions until Phase 0 P0.8 (driver/compiler fingerprint in key + `kCacheVersion` bump + module-create-failure recompile fallback) lands. Local warm-cache hits on an unchanged driver remain valid and tested (Blender 9/9 in 9.5 s).
  - *NVRTC Clang PTX cache (`src/nvrtc/nvrtc.cpp`)*:
    - `static std::unordered_map<std::string, std::string> ptx_cache` guarded by `cache_mtx` (lines 1676–1687), **process-local memory only** (no cross-process NVRTC PTX disk cache today — cross-process caching happens downstream in `.a770bin` once PTX is produced).
    - Key (`key_hex`, lines 1651–1674): concatenation of source + NUL + sorted virtual `headers` (`name` + NUL + `content` + NUL) + NUL-separated `options`, hashed with **two different-seed FNV-1a 64-bit functions** formatted as a 32-hex-char string.
    - Eviction (line 1828): `if (ptx_cache.size() >= 256) ptx_cache.clear();` — **clears all 256 entries at once**, not LRU. Safe across compiler upgrades because it is process memory (a new compiler process restarts it), but causes recompile bursts when a process uses >256 unique NVRTC kernels, and every new process pays the ~`2.4–5.2 s` cold Clang subprocess compile again. Planned fixes (`ROADMAP.md` P0.8): bounded LRU eviction and optional SHA-256-keyed disk PTX cache including compiler/libdevice/header fingerprints.
  - *ESIMD `.zebin` integrity:* `python/cuda_a770/kernels_dg2/manifest.json` has 35 entries keyed `<stem>.zebin`, all containing `sha256` and `bytes` (our custom stems also carry `entry_name` and `num_args` written by `scripts/build_esimd_kernels.py`; Aurex entries carry `sha256`/`bytes`). `_manifest_blob_sha_ok()` in `esimd_l0.py` validates `sha256` for every listed `.zebin` at load (mismatch disables that stem on the native path and logs fallback reason `sha256_mismatch:<stem>`).

- **Roadmap revision pointer:** Priority adjustments inspired by Moore Threads MUSA / `torchada` (`torch.library` custom-op exposure, prebuilt release zip moved into Phase 0, workaround/probe registry and status panel, CC vs `target_sm` decoupling, `torch.compile` eager-first boundary, `.pth` session conflict fix, cache fingerprints, and the Never-Silent-Wrong three-tier semantic contract) are documented in `ROADMAP.md` Section 1 (Principle 5) and Section 1.1, and woven into Phases 0, 1, 2, 5 and Sections 5–6.

---

## 5. Honest Boundaries, Known Debt & Audited Non-Bugs

### 5.1 Hard Capability Boundaries (Do Not Fake)
- **SASS-only CUBINs**: XLUDA executes PTX→OpenCL→native DG2 code, not NVIDIA SASS machine code. Unmodified `torch 2.5.1+cu124` (`stage2`/`stage5` ATen fill/elementwise SASS kernels) remains the cause of `torch_cu124_native` `6/10`. `torch 2.8.0+xpu` native XPU and PTX-bearing `onnxruntime-gpu 1.26.0` (`47/47` CUDA nodes) work.
- **CC profile bypasses still present by default**: `CC_PROFILE=auto` routes `blender*` to `8.7` and `llama-*`/`ggml-*` to `6.1` to avoid specific PTX paths that stall or miscompile on DG2. The viewer's advice is to eliminate these one-by-one and converge on uniform `sm_86` — this is a tracked roadmap milestone (`ROADMAP.md` Phase 1), not yet complete. Do not remove the profiles before unified-CC Blender and llama.cpp pass end-to-end.
- **Shared local memory**: DG2 max SLM per workgroup is 64 KiB vs RTX 3090 `sm_86` opt-in ~99 KiB (`sm_86` `mmq` kernels requesting e.g. 68 KiB dynamic SLM cannot run).
- **CUDA Graphs**: pure GPU kernel/copy/memset graphs replay via pre-recorded L0 command lists (`~209 µs` vs `~311 µs` eager per round on micro-benchmark). Graphs with host callbacks (including oneMKL/oneDNN library-internal callbacks unless captured explicitly), pageable H2D/D2H copies, event waits, or non-batch-ring streams fall back to ordered per-node execution.
- **Uncovered subsystems**: NVENC/NVDEC, OptiX, NCCL, CUDA–OpenGL/DirectX/Vulkan interop. `cuMemPrefetchAsync`/`cuMemAdvise` are compatibility no-op stubs (managed USM prefetch semantics not implemented).
- **Heavy scenario inputs**: full `--full` and all-7 `--production` are not claimed on this machine — no small `.gguf` model is available locally (only a ~32 GB `Qwen4-35B-A3B-GGUF` sharded GGUF too large for naive 16 GB loading), and AIGC `CUDA_A770_COMFY_MODELS_DIR` inputs are not configured. `concurrency_soak` llama cases report missing GGUF input rather than code failure.

### 5.2 Deliberately Untouched Test Benchmark Quirks
- `test_training_workloads.py` reported `+17%`/`+74%` hook overheads in some earlier probes were traced to asymmetric `torch.amp.GradScaler` usage in the benchmark script rather than shim overhead (steady-state hook overhead ≈ 0%).
- `performance_parity` scoring penalizes results with `abs(v) <= 5` (so being >5× *faster* than the XPU reference or exceeding a numeric band can reduce scores), and `--only performance_parity` reports `12.00/12.00` rubric points out of a category max of `20` because applicable max in `--only` mode scales to 12. **We left all of these scoring formulas and thresholds untouched.** Do not "fix" scores by editing test formulas; improve real code or report honest numbers.

### 5.3 Why `VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED` Is Still Reported as `0` (`nvcuda.cpp:1985`)
Although basic VMM (`cuMemCreate`/`cuMemMap`/`cuMemUnmap`/`cuMemRelease`/`cuMemGetAllocationGranularity` and `cuMemAddressReserve`) works and `test_driver_runtime` passes `io_ok=1`, `cuMemSetAccess` is currently a no-op returning success (`a770_vmm_map` already maps `READWRITE`), and Win32/FD VMM handle export/import for cross-process VMM is not closed-loop tested. Reporting `1` would tell PyTorch `expandable_segments` it can use advanced VMM features it expects to work. The roadmap item is to implement `cuMemSetAccess` via `zeVirtualMemSetAccessAttribute` (`READWRITE`/`READONLY`/`NONE`) and test `expandable_segments:True` end-to-end *before* flipping the attribute to `1`.

### 5.4 Why NVML Driver Version Is `551.61` While Host Driver Is `32.0.101.9150`
CUDA applications commonly check `nvmlSystemGetDriverVersion >= 525.60` / `nvmlSystemGetCudaDriverVersion >= 12040` before enabling CUDA 12.4 features. Reporting the Windows PnP string `32.0.101.9150` as a CUDA driver version would cause false `CUDA driver too old` failures. Keep the compatibility version in NVML and expose the real Intel graphics driver version via a separate diagnostic tool / trace header (see `ROADMAP.md` Phase 5).

### 5.5 Low-VA VMM Allocator Design Invariants (Must Not Regress)
- `cuMemAlloc`/`cudaMalloc` low-VA pointers live in `rt.allocs` via `record_alloc` (kind `A770_MEM_DEVICE`) **and** `dev->low_va_chunks`. They must **never** be passed to `zeMemFree` or pushed into `pool->free_buckets` (`a770_free`, `a770_free_async`, `reset_device`, and the `a770_free` untracked fallback all intercept via `low_va_is_tracked` before calling `zeMemFree`).
- Lock ordering: `low_va_mu` and `alloc_mu` are **never** held simultaneously (`record_alloc` is called after releasing `low_va_mu`; `low_va_is_tracked`/`low_va_free_chunk` are called after `erase_alloc` releases `alloc_mu`).
- VA reuse safety: `a770_free` syncs `default_stream` and `a770_free_async` syncs the target stream (`sync_full()`) before returning a sub-chunk to `free_blocks`, matching legacy default-stream implicit synchronization semantics so a recycled VA range cannot be overwritten while a prior kernel still reads it.
- Physical release: slabs are unmapped/destroyed/VA-freed as soon as completely free, so physical VRAM (`cuMemGetInfo` Sysman free) returns to baseline after frees. Do not replace this with `zeMemAllocShared` for general allocations: on WDDM dGPU shared USM sits in host DDR (PCIe bandwidth), whereas VMM `ALLOCATE_ON_DEVICE` pages are device-local VRAM and are addressable by both L0 copy engines and ESIMD compute kernels (verified on hardware).

## 6. Reproducibility, Deployment & Rollback Recipes

### Build & Deploy
```bat
REM Build (requires VS2022 vcvars64 + oneAPI setvars as ordered in scripts/build_all.bat)
scripts\build_all.bat
scripts\build_tests.bat
python scripts\build_esimd_kernels.py            REM optional: --only kv_append_f16,paged_d128 for targeted rebuild

REM Deploy to %LOCALAPPDATA%\cuda-a770 (also sync testbed build/bin/Release first if running testbed-based suites)
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\deploy-terminal.ps1 ^
  -SourceBinDir <repo>\build\bin\Release ^
  -RepoRoot <repo> ^
  -TestbedRoot <testbed> ^
  -VenvPython <testbed>\venvs\xpu-daily\Scripts\python.exe
```
Note `deploy-terminal.ps1` mirrors `tests/`, `python/`, `include/` and deploys `cuda_a770_layerb_l0.dll` (required) and `cuda_a770_esimd.dll` (optional), plus all version aliases. It does **not** sync `testbed\build\bin\Release` binaries — testbed `bin` must be synced separately when running testbed `paths.py`-based suites. `deploy-terminal.ps1` also never updates `test_*.exe`; rebuild with `scripts/build_tests.bat` and copy rebuilt `test_*.exe` into testbed `bin` when C test sources change.

### Verification Commands (Run GPU tests serialized via `gpu_lock.py` on a shared host)
```bat
cuda-a770-test --quick
cuda-a770-test --ai-ops
cuda-a770-test --frontier
cuda-a770-test --production --only blender_studio,native_cuda_apps
REM For subsets, always pass explicit private --json and --md so canonical scorecards are not overwritten:
REM set CUDA_A770_COMFY_DIR=<parent of ComfyUI\custom_nodes\ComfyUI-INT4-Fast-main>
REM set PYTHONDONTWRITEBYTECODE=1
cuda-a770-test --only python_ai_ecosystem --json out_pae.json --md out_pae.md
python -m unittest tests.esimd_bridge.test_layerb_native_l0 -v
python -m unittest tests.runtime_reliability.test_memory_and_events -v
python -m unittest discover -s tests/ptx_unit_tests -t .
```

### Feature Rollback Switches (All Verified Safe)
- `CUDA_A770_LOW_VA_DEVICE_ALLOC=0` — revert `cuMemAlloc`/`cudaMalloc` to raw `zeMemAllocDevice`.
- `CUDA_A770_ESIMD_L0=0` — disable all Layer B ESIMD L0 hooks (pure PyTorch paths).
- `CUDA_A770_ESIMD_NATIVE_LAUNCH=0` — keep ESIMD kernels on the Python L0 launcher only.
- `CUDA_A770_NVRTC_BACKEND=legacy` — revert NVRTC to legacy OpenCL rewriter (with failure fallback already built in).
- `CUDA_A770_CC_PROFILE=auto` (default) or `CUDA_A770_CC_PROFILE=unified` — CC profile selection.
- `CUDA_A770_SAGE_BACKEND=auto` (default) — SageAttention on native XPU SDPA.
- Full binary rollback: restore the backed-up pre-deploy `bin` folders (or run `git checkout <previous-good-tag>` + rebuild + `deploy-terminal.ps1`), then run `cuda-a770-uninstall` if complete removal is desired (never touches `System32`, removes only the `cli` PATH entry and PowerShell profile block).

## 7. Operational Discipline for Future Agents Working on This Repo

1. **Never relax test thresholds** or alter scoring formulas to obtain points; report partial/unsupported boundaries honestly (`NOT_SUPPORTED` error codes are correct where real implementation is absent).
2. **Never put API keys, tokens, or credentials** in repository files, logs, commit messages, or prompts sent to external agent pools.
3. **Serialize GPU access** when multiple agents/jobs run concurrently (`gpu_lock.py`), and never kill a lock-holder process to "unstick" a queue.
4. **No parallel edit-then-build of the same file** in one tool batch: apply source patches atomically first (with uniqueness/brace-balance assertions), then compile, then run tests.
5. **Git pushes**: non-force only (`git push` without `--force`, or refspecs where server enforces fast-forward); verify remote branch SHAs after pushing. Keep machine proxy settings command-local (`-c http.proxy=...`) rather than mutating global config.
