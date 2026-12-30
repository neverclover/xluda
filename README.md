# XLUDA

*Formerly `cuda-a770` — a **dual-layer Windows CUDA compatibility & high-frequency AI acceleration stack** for the **Intel Arc A770 (DG2 / Xe-HPG)**.*

**XLUDA** brings unmodified PTX-bearing CUDA applications, math/ML runtimes, and modern PyTorch CUDA-only ecosystems onto Intel Arc GPUs **without touching `C:\Windows\System32`** and with full one-command reversibility.

> **Naming note:** The project and repository have been renamed to **XLUDA** (`neverclover/xluda`). To preserve compatibility with existing builds, tests, and local deployments, internal CLI commands (`cuda-a770-*`), the Python package (`cuda_a770`), environment variables (`CUDA_A770_*`), and the default install path (`%LOCALAPPDATA%\cuda-a770`) currently retain the `cuda-a770` identifier.

---

## Architecture

| Layer | Purpose | Implementation |
| :--- | :--- | :--- |
| **Layer A (Native C++ DLLs)** | Drop-in Windows CUDA 11/12/13 runtime & math DLLs (`14` core DLLs + version aliases) | Level Zero (8-slot in-order ring-batch stream engine, 512 KB pinned staging) + Intel oneAPI SYCL (`oneMKL`, `oneDNN`) + PTX→OpenCL→`ocloc64.dll` JIT with SHA-256 `.a770bin` disk caching + live Intel IGCL (`ControlLib.dll`) `nvml.dll`/`nvidia-smi.exe` telemetry |
| **Layer B (Python Hook & Shims)** | Transparent `torch.cuda` → `torch.xpu` redirection + drop-in shims for CUDA-only AI libraries (`45` modules, clean `disable()` rollback) | `cuda_a770.hook` + GPU-resident XPU / Triton-XPU shims (`sageattention`, `spas_sage_attn`, `flash_attn` 2/3, `flashinfer`, `xformers`, `torch._scaled_mm` FP8, `transformer_engine`, `bitsandbytes`, `awq_ext`, `gptq_marlin`, `nunchaku`, `causal_conv1d`, `mamba_ssm`, `fla`, `liger_kernel`, `apex`, `nvdiffrast`, `gsplat`, `MultiScaleDeformableAttention`, `torch_scatter`, `triton`, `pynvml`) |

---

## Verified Hardware Scorecard (Intel Arc A770, 16 GB, Windows)

| Suite Command | Score (Honest Rubric) | Key Highlights |
| :--- | ---: | :--- |
| `cuda-a770-test --full` | **`200.00 / 200.00`** | Compat `100/100` + Usability `100/100` across 12 categories (`llama.cpp`, Blender 5.1 Cycles, PyTorch ecosystem, terminal UX, isolation & rollback) |
| `cuda-a770-test --production` | **`100.00 / 100.00`** | 7/7 production scenarios: zero-config `llama-server.exe` (`26–29 tok/s`, `PPL=7.94`), Blender 5.1 Cycles textured studio (`8.6s` warm, `71.61 dB`), ComfyUI AIGC + 512px VAE (`52.12 dB`), 4-bit NF4 QLoRA (`acc=97.5%`), FasterRCNN/Kornia/Whisper (`83 tok/s`), 5 native C++ CUDA apps, 3-process concurrency + 500-cycle zero-leak soak |
| `cuda-a770-test --frontier` | **`93.00 / 100.00`** | `cusparse` 17/17, `cusolver` 15/15, `cufftw`/`nvJitLink` 13/13; unmodified PyPI **`onnxruntime-gpu==1.26.0`** (`174/174` imports, `47/47` CUDA nodes, `0` CPU fallback); **Numba `@cuda.jit`** 3/3 (`1,330.6 GFLOPS`); **`cupy.RawKernel`** (`297–334 GB/s`); Native 3DGS (`756 FPS` E2E / `2,271 FPS` rasterizer) + Diff 3DGS (`35.46 dB`) + Instant-NGP (`48.52 dB`); FAISS 500K (`10,447 QPS`, `100%` Recall@10) + COLMAP 16K (`5.79 Gpairs/s`); official unmodified NVIDIA **`torch 2.5.1+cu124`** `3/5` PASS |
| `cuda-a770-test --ai-ops` | **`100.00 / 100.00`** | `61/61` checks across 10 high-frequency AI scenarios: `torch._scaled_mm` FP8 (**`50.9×–75.1×`** vs stock CPU fallback, `0` warnings), `LigerFusedLinearCrossEntropyLoss` (**`-63.5%` peak VRAM**, `dx_err=2.33e-10`), `LigerRMSNorm` (`triton_xpu`), `SageAttention` (opt-in Triton-XPU INT8 XMX `dpas` `cos=0.99993`, default fast XPU SDPA `1.21 ms` @ `S=2048` / `3.72 ms` @ `S=4096`), `SpargeAttn`, `FlashAttn-2/3` KV-cache/Paged, `FlashInfer`, `AWQ`/`GPTQ`/`Nunchaku SVDQuant`, `causal_conv1d`, `Mamba-1/2 SSD`, `FLA` (WY parallel **`5.99×`** vs recurrent), `nvdiffrast`, `gsplat`, `MSDeformAttn`, `torch_scatter` |

### Selected Layer A Benchmarks
- **8-slot Level Zero Ring-Batch launch latency**: `43.52 µs` → **`2.67 µs`** (`16.3×` speedup)
- **PE static import parity**: `torch_cuda.dll` **`404/404`** (math/FFT/linker), `cusolverMg64_11.dll` **`6/6`**, `onnxruntime_providers_cuda.dll` (`1.26.0`) **`174/174`**
- **Layer A 14 core DLLs**: `nvcuda`, `cudart64_12` (+`110`/`120`/`13`), `cublas64_12` (+`11`/`13`), `cublasLt64_12` (+`11`/`13`), `cudnn64_9` (+`8`, full Backend Graph API for `CONV_FPROP`/`BWD_DATA`/`BWD_FILTER`), `cufft64_11` (+`10`/`12`), `cufftw64_11` (`70/70`), `curand64_10`, `cusparse64_12` (+`11`, `120` exports), `cusolver64_11` (+`10`, `164` exports), `nvrtc64_120_0` (+`112_0`/`120`), `nvJitLink_120_0` (`80/80`), `nvml`, plus `cuda_a770_core` / `cuda_a770_ptx`.

---

## Honest Architectural Boundaries

1. **SASS-only Windows binaries (no PTX)**: XLUDA translates PTX (not proprietary NVIDIA SASS). For example, the official Windows `torch 2.5.1+cu124` wheel ships `0/411` PTX fatbins (`3,041` SASS-only CUBINs): device discovery, raw H2D/D2H (`0.0` error), `cuBLAS`, and `cuDNN` work natively (`3/5` stages), while ATen CUDA elementwise/fill kernels require Layer B (`torch.xpu`). By contrast, `onnxruntime-gpu==1.26.0` ships `230/230` fatbins with `sm_90` PTX and runs `47/47` nodes on `CUDAExecutionProvider`.
2. **CuPy `13.4.1`**: `cupy.RawKernel` passes (`297–334 GB/s`), while `ElementwiseKernel`/`fft2` (`cupy/complex.cuh` CCCL C++ headers), `ReductionKernel`, legacy Cython `cublas`/`cusolver`/`cusparse` symbol sets, and signed `ssize_t` handling of Intel L0 canonical high GPU VAs (`0xffff...`) in `curand.pyx`/`cuda.core` remain open.
3. **DG2 hardware differences**: Intel Arc A770 lacks native hardware FP8 Tensor Cores (FP8 `_scaled_mm` runs overflow-safe BF16 XMX with FP32 epilogue). Generic Triton-XPU `32×32` INT8 SageAttention loops spill registers on DG2 and are slower than native oneDNN/Xe XMX SDPA, so `CUDA_A770_SAGE_BACKEND=auto` defaults to fast XPU SDPA while keeping `triton_int8` opt-in.
4. **Uncovered NVIDIA subsystems**: NVENC/NVDEC (use Intel QSV), OptiX ray tracing, NCCL multi-GPU comms, and CUDA–OpenGL/DirectX/Vulkan interop.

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

# Build Layer A DLLs & launchers (14 core DLLs + aliases)
.\scripts\build_all.bat

# Build native C/C++ verification suites
.\scripts\build_tests.bat

# Deploy cleanly into %LOCALAPPDATA%\cuda-a770 (NEVER touches System32)
$env:CUDA_A770_PYTHON = "C:\path\to\xpu-venv\Scripts\python.exe"
.\scripts\deploy-terminal.ps1
```

`deploy-terminal.ps1` adds **only** `%LOCALAPPDATA%\cuda-a770\cli` (pure-ASCII `.cmd` wrappers, zero DLLs) to User `PATH`, and can be completely removed with `cuda-a770-uninstall`.

### Environment Variables

| Variable | Description |
| :--- | :--- |
| `CUDA_A770_TESTBED` | Optional root containing testbed `build/`, `venvs/`, `results/`, `cache/`, `hf_cache/` |
| `CUDA_A770_BUILD_ROOT` | Override build directory for `build_all.bat` / `build_tests.bat` / `deploy-terminal.ps1` |
| `CUDA_A770_CACHE_DIR` | PTX / `.a770bin` disk cache directory (default: `%LOCALAPPDATA%\cuda-a770\cache\ptx`) |
| `CUDA_A770_TRACE=1` | Print Driver / PTX API traces to stderr |
| `CUDA_A770_COMPUTE_CAP` | Override auto-detected compute capability (`blender*` → `8.7`, `llama-*` → `6.1`, default `8.6`) |
| `CUDA_A770_SAGE_BACKEND` | `auto` (default, fast XPU SDPA) \| `triton_int8` (opt-in Triton-XPU INT8 XMX) \| `sdpa` |
| `CUDA_A770_GGUF_MODEL` | Path to a local `.gguf` model for `llama.cpp` benchmarks/tests |
| `CUDA_A770_COMFY_MODELS_DIR` | Read-only ComfyUI `models/` directory for AIGC/QLoRA tests |
| `CUDA_A770_PROTECTED_DIRS` | Semicolon-separated directories guarded by `sitecustomize_installer` & usability tests |

---

## Quick Verification

```powershell
nvidia-smi                                  # Live Intel IGCL telemetry
cuda-a770-test --quick                      # Fast regression & isolation audit (140/140)
cuda-a770-test --ai-ops                     # High-frequency AI ops suite (100/100)
cuda-a770-test --frontier                   # Frontier CUDA ecosystem suite (93/100)
cuda-a770-test --production                 # 7 real-world production scenarios (100/100)
cuda-a770-test --full --timeout-scale 2.5   # Full 12-category compat + usability (200/200)
```

---

## License

[MIT](LICENSE)
