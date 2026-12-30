# XLUDA

*Formerly `cuda-a770` — a **dual-layer Windows CUDA compatibility & high-frequency AI acceleration stack** for the **Intel Arc A770 (DG2 / Xe-HPG)**.*

**XLUDA** brings unmodified PTX-bearing CUDA applications, math/ML runtimes, and modern PyTorch CUDA-only ecosystems onto Intel Arc GPUs **without touching `C:\Windows\System32`** and with full one-command reversibility.

> **Naming note:** The project and repository have been renamed to **XLUDA** (`neverclover/xluda`). To preserve compatibility with existing builds, tests, and local deployments, internal CLI commands (`cuda-a770-*`), the Python package (`cuda_a770`), environment variables (`CUDA_A770_*`), and the default install path (`%LOCALAPPDATA%\cuda-a770`) currently retain the `cuda-a770` identifier.

---

## Architecture

| Layer | Purpose | Implementation |
| :--- | :--- | :--- |
| **Layer A (Native C++ DLLs)** | Drop-in Windows CUDA 11/12/13 runtime & math DLLs (`13` public CUDA/NVML DLLs + `2` internal core DLLs = `15` distinct DLL images, plus `15` version aliases = `30` DLLs and `2` EXEs deployed) | Level Zero (8-slot in-order ring-batch stream engine, 512 KB pinned staging, pre-recorded command-list replay for pure GPU CUDA Graphs with module/kernel lifetime retention) + Intel oneAPI SYCL (`oneMKL`, `oneDNN`) + PTX→OpenCL→`ocloc64.dll` JIT with SHA-256 `.a770bin` disk caching + live Intel IGCL (`ControlLib.dll`) `nvml.dll`/`nvidia-smi.exe` telemetry |
| **Layer B (Python Hook & Shims)** | Transparent `torch.cuda` → `torch.xpu` redirection + API-subset shims for CUDA-only AI libraries (`22` top-level package roots / `74` intercepted dotted module paths in `_INTERCEPT_MAP`, plus `triton` wrapping and `pynvml`; clean `disable()` rollback) | `cuda_a770.hook` + GPU-resident XPU / Triton-XPU shims (`sageattention`, `spas_sage_attn`, `flash_attn` 2/3, `flashinfer`, `xformers`, `torch._scaled_mm` FP8, `transformer_engine`, `bitsandbytes`, `awq_ext`, `gptq_marlin`, `nunchaku`, `causal_conv1d`, `mamba_ssm`, `fla`, `liger_kernel`, `apex`, `nvdiffrast`, `gsplat`, `MultiScaleDeformableAttention`, `torch_scatter`, `triton`, `pynvml`) |

---

## Verified Hardware Scorecard (Intel Arc A770, 16 GB, Windows)

Scores below reflect live runs on Intel Arc A770 (`branch dev/arch-opt` work; note `main` at `007db1e` had two packaging regressions in `run_production_suite.py` (`REPO_ROOT` `NameError`) and `checks_usability.py` (`os` `NameError`) that are fixed on this branch).

| Suite Command | Score (Honest Rubric) | Status & Key Highlights |
| :--- | ---: | :--- |
| `cuda-a770-test --quick` | **`140.00 / 140.00`** | **Re-verified `PASS` (exit 0)** in a fresh terminal with zero preset `CUDA_A770_*` env vars (self-contained installed test bundle): 7/7 non-skipped categories full marks, including real `isolation_reversibility` (System32 absence, User PATH clean, ASCII DLL-free CLI, real Layer B `enable()`/`disable()` rollback probe, matching uninstall/profile AST) |
| `cuda-a770-test --ai-ops` | **`100.00 / 100.00`** | **Re-verified `PASS` (exit 0, `61/61` checks across 6 tracks, ~120 s)**: FP8 `_scaled_mm` BF16 XMX emulation, Liger FLCE `-63.5%` peak VRAM, SageAttention (`auto` XPU SDPA default, opt-in `triton_int8` kernel passes accuracy), FlashAttn/FlashInfer/xformers, AWQ/GPTQ/Nunchaku, Mamba/FLA, 3D/scatter ops |
| `cuda-a770-test --frontier` | **`93.00 / 100.00` measured** | **`gate_status: PASS` (exit 0)** in a fresh terminal with zero preset `CUDA_A770_*` env vars (default scorecard paths written): `new_math_dlls` `20/20`, `onnxruntime_cuda` `20/20` (unmodified ORT `1.26.0`, `174/174` PE imports, `47/47` CUDA nodes), `3dgs_hashgrid` `20/20`, `faiss_colmap` `15/15` (`faiss_vector_search` PASS: Recall@10 `100.0%`, `~10.46k QPS`; COLMAP `7/7`, `~6.09 Gpairs/s`, `100%` overlap — fixed by fusing FP16 matmul immediately widened by `.float()` into exact FP32 GEMM so FAISS recall no longer drops below the `>=99.5%` gate), Numba `@cuda.jit` `3/3` + `cupy.RawKernel` pass (`cupy_numba` `12/15`, `0/8` other CuPy subtests), `torch_cu124_native` `6/10` (`stage1/3/4` pass, `stage2/5` fail on SASS-only ATen kernels) |
| `cuda-a770-test --production --only blender_studio,native_cuda_apps` | **`30.00 / 30.00` measured** | **Re-verified `PASS` (exit 0, 50.7 s)** in a fresh terminal with zero preset `CUDA_A770_*` env vars: `blender_studio` **`15/15`** (`9/9` checks in `9.2 s`, `MAE=0.001/255`, `PSNR=71.60 dB`, GPU render `6.25 s`) with warm `.a770bin` PTX cache, `native_cuda_apps` **`15/15`** (`5/5` MSVC-compiled CUDA apps incl. host-callback MHA graph). **Cold-cache note**: serial in-process `ocloc` compilation of Cycles' giant OpenCL kernels (`shade_surface` 10.4 MB OCL, `shade_shadow` 8.6 MB, `shade_background` 5.7 MB, `shade_light_forward` 5.1 MB) takes ~15–20 min and exceeds the default `420 s` timeout on a cold cache; run `python scripts/prewarm_blender_cycles_cache.py` once to compile all 15 studio kernels across parallel worker processes (measured **~4.5 min cold** on 8 workers, ~6 s warm) so subsequent default-timeout runs hit warm cache and pass. Full `cuda-a770-test --production` (all 7 scenarios, rubric max `100.00`) not re-run end-to-end; remaining scenarios require model/env inputs (`--model` / `CUDA_A770_GGUF_MODEL`, `CUDA_A770_COMFY_MODELS_DIR`) |
| `cuda-a770-test --full` | Not re-run on this branch | Historical pre-packaging record was `200.00/200.00`; includes all heavy llama/Blender/HF/benchmark categories and requires `--model` (`CUDA_A770_GGUF_MODEL`), Blender, and populated probe venvs. `--quick` is the verified fast regression gate |

### CUDA Graph Pre-recorded Replay Benchmark (`test_graph_replay.exe`)
- Built by `scripts\build_tests.bat` into `build/bin/Release/test_graph_replay.exe` (standalone, does not alter compat rubric weights).
- **Pure GPU graph (64 kernel nodes, pre-recorded L0 command list replay vs eager ring launches)**: outputs exact (`10240/10240` checks pass over 10 rounds of fresh device inputs; capture phase verified side-effect-free); **per-round launch + stream sync `357.4 µs → 206.6 µs` (`1.73×` lower wall time)** on 256-float micro-kernels; pipelined submit throughput ~`123 µs/graph` (CPU submit bound below GPU execution once 8 rotating slots fill). When batch ring is disabled, graph launch safely falls back to sequential per-node execution (`graph ≈ eager` confirmed by A/B).
- Graphs containing host callbacks (e.g. library GEMM callbacks in `app_mha_graph_pipeline`), pageable host transfers, event waits, or non-batch-ring streams fall back to ordered per-node execution with error propagation (MHA native app `15/15` verified).
- Module/kernel reference counting added in `cuda_a770_core.dll` so `cuModuleUnload` releases creator references only: child kernels and modules stay alive until all Graph Exec / kernel references are released (L0 child-before-parent destruction order respected).

### Selected Layer A Benchmarks
- **8-slot Level Zero Ring-Batch launch latency**: `43.52 µs` → **`2.67 µs`** (`16.3×` speedup)
- **PE static export parity (verified by frontier suite)**: `onnxruntime_providers_cuda.dll` (`1.26.0`) **`174/174`** static imports resolved; C-suite symbol subsets check 114 cuSOLVER and 98 cuSPARSE imports used by `torch_cuda.dll` (`cusolverMg64_11.dll` is **not** shipped).
- **Layer A 15 distinct DLL images (`30` DLLs with version aliases) + `2` EXEs**: `nvcuda`, `cudart64_12` (+`110`/`120`/`13`), `cublas64_12` (+`11`/`13`), `cublasLt64_12` (+`11`/`13`), `cudnn64_9` (+`8`, cuDNN Backend Graph API supports conv `FPROP`/`BWD_DATA`/`BWD_FILTER` descriptor nodes translated to legacy conv calls; pointwise/matmul/reduction graph fusion is not implemented), `cufft64_11` (+`10`/`12`), `cufftw64_11` (`70` exports), `curand64_10`, `cusparse64_12` (+`11`, `120` exports), `cusolver64_11` (+`10`, `164` dense-only exports; no `cusolverSp*`/`cusolverRf*`), `nvrtc64_120_0` (+`112_0`/`120`, token/regex CUDA→OpenCL rewriter), `nvJitLink_120_0` (`80` `.def` entries; concatenates PTX text rather than producing a binary cubin), `nvml`, plus internal `cuda_a770_core` / `cuda_a770_ptx`.

### Layer B Self-Written & ESIMD Kernels via Pure Level Zero (`esimd_l0.py`)
- **Launch mechanism (zero host sync, in-order on torch stream)**: precompiled DG2 native `.zebin` binaries in `python/cuda_a770/kernels_dg2/` (all `spill=0` and `private/scratch=0`, manifest SHA-256 recorded) are loaded with pure Level Zero (`zeModuleCreate` with `ZE_MODULE_FORMAT_NATIVE`) into **PyTorch XPU's own `ze_context`** (obtained via `sycl8.dll` native handle exports), and appended onto PyTorch's current L0 stream — directly to the immediate command list when `is_imm=1` (`UR_L0_USE_IMMEDIATE_COMMANDLISTS=1`), or via a 16-slot `ZE_COMMAND_LIST_FLAG_IN_ORDER` ring + fence tracking on torch's native queue when `is_imm=0`. `queue.ext_oneapi_prod` is flushed before every L0 append so preceding torch SYCL work stays ordered. Never touches `sycl9.dll` objects. Kill switch: `CUDA_A770_ESIMD_L0=0`. All hooks are strict-whitelist (FP16/dtype/shape/contiguity/layout/`requires_grad` checks) and return `None`/`False` on mismatch so the original PyTorch fallback runs unchanged.
- **Zero-sync Paged Decode SDPA (self-written ESIMD, `src/esimd_kernels/paged_decode_kernels.hpp`)**: reads GPU `seq_lens`/`indptr`/`indices` directly on device with **no `.item()` host readback and no KV gather** (`seq_lens` produced on device by companion `seq_lens_from_csr` micro-kernel from `indptr`/`last_page_len`). Supports NHD/HND layouts, GQA/MHA/MQA (`Hq % Hkv == 0`), non-uniform ragged lengths, zero-length sequences (`sk <= 0` writes 0 safely before any barrier), arbitrary page permutation/holes, dynamic `page_size` (verified 1/4/16/32), and in-place GPU updates of `last_page_len` without re-planning.
  - Wired into `flashinfer_shim.BatchDecodeWithPagedKVCacheWrapper.run` for FP16 `D=64`/`D=128`, `window_left < 0`, no RoPE / `logits_soft_cap` / `return_lse`. **Official `cuda-a770-test --ai-ops` benchmark metric `fi_paged_decode_b8_s1024_ms`: ~6.8–7.3 ms → `0.305 ms` (~22× lower latency)**, while `cuda-a770-test --ai-ops` stays **`100.00 / 100.00 PASS` (`61/61`)** and `--quick` stays **`140.00 / 140.00 PASS`**. Independent 25-case matrix (ragged, shuffled pages, CPU/GPU metadata, both immediate and regular-queue modes) passed 25/25 with `max_abs_err <= 0.00097` and `cos >= 0.999999`.
- **Packed SwiGLU / GeGLU fused activations (self-written ESIMD, `silu_and_mul_f16.cpp` / `gelu_and_mul_f16.cpp`)**: single fused kernel for packed `[..., 2*cols]` FP16 input, FP32 internal math, overflow-safe tanh GELU; output differs from the FP16 torch fallback by **at most 1 ULP** (28/28 shapes pass in both stream modes, including odd `cols` like `4103` and 10× magnitude inputs, with `out=` and non-overwrite guard checks verified). On immediate mode: `silu_and_mul` `[1024, 11008]` **1620 µs → 129 µs (~12.5×)**, `gelu_and_mul` `[1024, 11008]` **1540 µs → 125 µs (~12.3×)**; small/mid shapes **3.3–4.7×**.
- **Normalization kernels (Aurex MIT, Copyright (c) 2026 Blackwood416)**: `rmsnorm` (~1492 µs → ~128 µs, **~11.6×**) and `fused_add_rmsnorm` (~1316–2542 µs → ~113 µs, **11–23×**) in FP16/BF16, plus a native L0 bridge DLL (`src/esimd_bridge/esimd_bridge.cpp`, `cuda_a770_esimd.dll`) that records Aurex L0 kernels into XLUDA's ring stream via `a770_stream_record_on_ring` (37/37 bridge tests pass, 29 kernels `spill=0`). Aurex is vendored with license at `third_party/aurex/` and `licenses/Aurex-MIT.txt`.
- **Rebuild self-written kernels**: `python scripts/build_esimd_kernels.py` (oneAPI 2026.1 AOT `spir64_gen` → `sycl-post-link` → `llvm-spirv` with `+SPV_INTEL_vector_compute` → `ocloc -device dg2`, updates `.zebin` files and `manifest.json` hashes).

---

## Honest Architectural Boundaries

1. **SASS-only Windows binaries (no PTX)**: XLUDA translates PTX (not proprietary NVIDIA SASS). For example, the official Windows `torch 2.5.1+cu124` wheel ships `0/411` PTX fatbins (`3,041` SASS-only CUBINs): device discovery (`stage1`), `cuBLAS` (`stage3`), and `cuDNN` (`stage4`) pass (`3/5` stages); raw H2D→D2H copy inside `stage2` is exact (`0.0` diff) but `stage2` then fails on `torch.zeros` and `stage5` fails on `relu`/`add`/`softmax` because those ATen fill/elementwise kernels are SASS-only. By contrast, `onnxruntime-gpu==1.26.0` fatbins with `sm_90` PTX run `47/47` nodes on `CUDAExecutionProvider`. Note `ptx_to_ocl.cpp` now fails translation with explicit kernel/line/opcode diagnostics on unknown, dangerous, or silently miscompiled instructions (e.g. TF32/unsupported `mma` layouts, `cp.async.bulk`/`mbarrier` forms, unsupported FP8 conversions) so callers can fall back safely instead of running miscompiled code, while benign hints/`prefetch`/`nop`/`membar` remain compatible; supported `mma.sync` shapes are still software-emulated in OpenCL loops rather than mapped to hardware XMX `dpas`.
2. **Compute capability & SLM target (`sm_86`)**: Default reported compute capability is `8.6` and `get_arch_list()` returns only `['sm_86']` (no `sm_89`/`sm_90` advertised). By default `CUDA_A770_CC_PROFILE=auto` keeps two per-process compatibility profiles because they avoid specific PTX paths that do not yet translate cleanly on DG2: `llama-*`/`ggml-*` → `6.1` (scalar PTX; avoids `flash_attn_ext` PTX compilation stalls) and `blender*` → `8.7` (Cycles `sm_87` PTX selection). Set `CUDA_A770_CC_PROFILE=unified` (or `CUDA_A770_DISABLE_PROCESS_CC_PROFILE=1`) to force a single uniform CC (`CUDA_A770_COMPUTE_CAP` or `8.6`) and matching PTX target across all processes. Note A770's max shared local memory per workgroup is **64 KiB**, whereas RTX 3090 (`sm_86`) allows opt-in up to ~99 KiB: some `sm_86` `mmq` kernels request e.g. `68 KiB` dynamic SLM and cannot execute on DG2 even under unified CC. CUDA Graphs composed purely of kernels, D2D copies, and device memsets replay via pre-recorded L0 command lists; graphs containing host callbacks (such as library-internal callbacks) or host transfers fall back to ordered per-node execution.
3. **CuPy `13.4.1`**: `cupy.RawKernel` passes (`297–334 GB/s`), while `ElementwiseKernel`/`fft2` (`cupy/complex.cuh` CCCL C++ headers), `ReductionKernel`, legacy Cython `cublas`/`cusolver`/`cusparse` symbol sets, and signed `ssize_t` handling of Intel L0 canonical high GPU VAs (`0xffff...`) in `curand.pyx`/`cuda.core` remain open.
4. **DG2 hardware differences**: Intel Arc A770 lacks native hardware FP8 Tensor Cores (FP8 `_scaled_mm` runs overflow-safe BF16 XMX with FP32 epilogue). Generic Triton-XPU `32×32` INT8 SageAttention loops spill registers on DG2 and are slower than native oneDNN/Xe XMX SDPA, so `CUDA_A770_SAGE_BACKEND=auto` defaults to fast XPU SDPA while keeping `triton_int8` opt-in.
5. **Uncovered NVIDIA subsystems**: NVENC/NVDEC (use Intel QSV), OptiX ray tracing, NCCL multi-GPU comms, and CUDA–OpenGL/DirectX/Vulkan interop.

---

## Prerequisites

- Windows 10/11 x64 + **Intel Arc A770** (or compatible DG2 GPU) with current Intel Graphics driver
- **Visual Studio 2022 Build Tools** (MSVC x64)
- **Intel oneAPI Base Toolkit** (`icpx -fsycl`, oneMKL, oneDNN, `ocloc`)
- **Level Zero SDK** (`C:\Program Files\LevelZeroSDK\1.33.1\`)
- **Python 3.12** with `torch` XPU (`+xpu`) and optional `triton` XPU for Layer B

---

## Build & Isolated Deployment

```powershell
# Optional: override build output directory (defaults to .\build)
$env:CUDA_A770_BUILD_ROOT = "C:\path\to\cuda-a770-build"

# Build Layer A DLLs & launchers (15 distinct DLL images + version aliases + 2 EXEs)
.\scripts\build_all.bat

# Build native C/C++ verification suites
.\scripts\build_tests.bat

# Deploy cleanly into %LOCALAPPDATA%\cuda-a770 (NEVER touches System32)
$env:CUDA_A770_PYTHON = "C:\path\to\xpu-venv\Scripts\python.exe"
.\scripts\deploy-terminal.ps1
```

`deploy-terminal.ps1` adds **only** `%LOCALAPPDATA%\cuda-a770\cli` (pure-ASCII `.cmd` wrappers, zero DLLs) to User `PATH`, and can be completely removed with `cuda-a770-uninstall`. It also mirrors the `tests/`, `python/`, `include/`, and deployment PowerShell scripts into the install root, records `-TestbedRoot` (auto-derived from `-SourceBinDir` / `CUDA_A770_TESTBED`), and points `cuda-a770-test.cmd` at that installed bundle so the test CLI keeps working even if the source checkout is moved.

### Environment Variables

| Variable | Description |
| :--- | :--- |
| `CUDA_A770_TESTBED` | Optional root containing testbed `build/`, `venvs/`, `results/`, `cache/`, `hf_cache/` |
| `CUDA_A770_BUILD_ROOT` | Override build directory for `build_all.bat` / `build_tests.bat` / `deploy-terminal.ps1` |
| `CUDA_A770_CACHE_DIR` | PTX / `.a770bin` disk cache directory (default: `%LOCALAPPDATA%\cuda-a770\cache\ptx`) |
| `CUDA_A770_TRACE=1` | Print Driver / PTX API traces to stderr |
| `CUDA_A770_COMPUTE_CAP` | Explicit compute capability override for both Layer A and Layer B (`8.6`, `86`, `sm_86`, etc.); also drives default PTX `target_sm` when `CUDA_A770_PTX_TARGET_SM` is unset |
| `CUDA_A770_CC_PROFILE` | `auto` (default: `blender*` → `8.7`, `llama-*`/`ggml-*` → `6.1`, others `8.6`) \| `unified` (force single CC for every process) |
| `CUDA_A770_DISABLE_PROCESS_CC_PROFILE` | Set to `1` for the same effect as `CUDA_A770_CC_PROFILE=unified` |
| `CUDA_A770_PTX_TARGET_SM` | Optional explicit PTX `target_sm` override for fatbin entry selection/cache key (defaults to effective CC) |
| `CUDA_A770_SAGE_BACKEND` | `auto` (default, fast XPU SDPA) \| `triton_int8` (opt-in Triton-XPU INT8 XMX) \| `sdpa` |
| `CUDA_A770_GGUF_MODEL` | Path to a local `.gguf` model for `llama.cpp` benchmarks/tests |
| `CUDA_A770_COMFY_MODELS_DIR` | Read-only ComfyUI `models/` directory for AIGC/QLoRA tests |
| `CUDA_A770_PROTECTED_DIRS` | Semicolon-separated directories guarded by `sitecustomize_installer` & usability tests |

---

## Quick Verification

```powershell
nvidia-smi                                  # Live Intel IGCL telemetry
cuda-a770-test --quick                      # Verified 140/140 (exit 0), self-contained install works in new terminals
cuda-a770-test --ai-ops                     # Verified 100/100 (exit 0, 61/61 checks)
cuda-a770-test --frontier                   # Verified 93/100 (exit 0, gate PASS; FAISS+COLMAP 15/15)
cuda-a770-test --production --only blender_studio,native_cuda_apps  # Verified 30/30 (prewarm Blender PTX cache once via scripts/prewarm_blender_cycles_cache.py)
# Pass --model <file.gguf> for llama scenarios, or set CUDA_A770_COMFY_MODELS_DIR for AIGC/QLoRA scenarios

# Standalone CUDA Graph pre-recorded replay correctness & timing probe (built by build_tests.bat)
& ".\build\bin\Release\test_graph_replay.exe" --bin-dir ".\build\bin\Release"
```

---

## License

[MIT](LICENSE)
