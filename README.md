# XLUDA

*Formerly `cuda-a770` — a **dual-layer Windows CUDA compatibility & high-frequency AI acceleration stack** for the **Intel Arc A770 (DG2 / Xe-HPG)**.*

**XLUDA** brings unmodified PTX-bearing CUDA applications, math/ML runtimes, and modern PyTorch CUDA-only ecosystems onto Intel Arc GPUs **without touching `C:\Windows\System32`** and with full one-command reversibility.

> **Naming note:** The project and repository have been renamed to **XLUDA** (`neverclover/xluda`). To preserve compatibility with existing builds, tests, and local deployments, internal CLI commands (`cuda-a770-*`), the Python package (`cuda_a770`), environment variables (`CUDA_A770_*`), and the default install path (`%LOCALAPPDATA%\cuda-a770`) currently retain the `cuda-a770` identifier.

---

## Architecture

| Layer | Purpose | Implementation |
| :--- | :--- | :--- |
| **Layer A (Native C++ DLLs)** | Drop-in Windows CUDA 11/12/13 runtime & math DLLs (`15` Layer A distinct DLL images + `15` version aliases = `30` Layer A DLLs, plus `cuda_a770_layerb_l0.dll` and `cuda_a770_esimd.dll` = `32` runtime DLLs; `nvidia-smi.exe` / `cuda-a770-run.exe` launchers deployed) | Level Zero (8-slot in-order ring-batch stream engine, 512 KB pinned staging, pre-recorded command-list replay for pure GPU CUDA Graphs with module/kernel lifetime retention, **monotonic generation events** for cross-stream/cross-process event safety, **canonical low-VA VMM device allocator** for `cuMemAlloc`/`cudaMalloc`, strict handle & primary-context reset/release semantics, physical-memory `cuMemGetInfo`) + Intel oneAPI SYCL (`oneMKL`, `oneDNN`) + PTX→OpenCL→`ocloc64.dll` JIT with SHA-256 `.a770bin` disk caching + **offline Clang CUDA C++→NVPTX frontend in `nvrtc64_120_0.dll`** + live Intel IGCL (`ControlLib.dll`) `nvml.dll`/`nvidia-smi.exe` telemetry |
| **Layer B (Python Hook & Shims + Native L0 Launcher)** | Transparent `torch.cuda` → `torch.xpu` redirection + API-subset shims for CUDA-only AI libraries (`22` top-level package roots / `74` intercepted dotted module paths in `_INTERCEPT_MAP`, plus `triton` wrapping and `pynvml`; clean `disable()` rollback) | `cuda_a770.hook` + GPU-resident XPU / Triton-XPU shims + **self-written DG2 ESIMD / Aurex kernels dispatched through `cuda_a770_layerb_l0.dll`** (pure MSVC Level Zero launcher appended directly to PyTorch XPU's current stream, with automatic pure-Python ctypes L0 fallback). Hooks cover `sageattention`, `spas_sage_attn`, `flash_attn` 2/3, `flashinfer`, `xformers`, `torch._scaled_mm` FP8, `transformer_engine`, `bitsandbytes`, `awq_ext`, `gptq_marlin`, `nunchaku`, `causal_conv1d`, `mamba_ssm`, `fla`, `liger_kernel`, `apex`, `nvdiffrast`, `gsplat`, `MultiScaleDeformableAttention`, `torch_scatter`, `triton`, `pynvml` |

---

## Verified Hardware Scorecard (Intel Arc A770, 16 GB, Windows)

Scores below are from **live runs on Intel Arc A770 on branch `dev/perf-commercial`** deployed via `scripts/deploy-terminal.ps1` and run through `%LOCALAPPDATA%\cuda-a770\cli\cuda-a770-test.cmd` in a clean environment with **zero preset `CUDA_A770_*` env vars** (except `CUDA_A770_COMFY_DIR` noted for `python_ai_ecosystem`). No test thresholds or rubric weights were changed; the `python_ai_ecosystem` checker was tightened so silent skips/boundaries no longer receive full marks.

| Suite Command | Score (Honest Rubric) | Status & Key Highlights |
| :--- | ---: | :--- |
| `cuda-a770-test --quick` | **`140.00 / 140.00`** | **PASS (exit 0, ~37 s)**. 8/8 non-skipped categories full marks (`COMPAT 60.00/60.00`, `USABILITY 80.00/80.00`: `driver_runtime` 15, `ptx_nvrtc` 15, `math_libs` 20, `nvml_telemetry` 10, `terminal_ux` 25, `startup_cache` 20, `diagnostics_safety` 20, `isolation_reversibility` 15; the other 4 heavy categories N/A in `--quick`), self-contained installed bundle, canonical `compat_scorecard.json` refreshed |
| `cuda-a770-test --ai-ops` | **`100.00 / 100.00`** | **PASS (exit 0, `61/61` checks across 6 tracks, ~118 s)**. Official benchmark metrics on this run: `fi_paged_decode_b8_s1024_ms` **`0.263 ms`**, `fi_paged_prefill_b2_q256_kv512_ms` **`3.804 ms`** (previously `8.75–10.46 ms`, ~2.4× faster), `fa_kvcache_paged_decode_b8_s1024_ms` **`0.491 ms`** (previously `~6.605 ms`, **~13.5× faster**) |
| `cuda-a770-test --frontier` | **`96.00 / 100.00` measured** | **`gate_status: PASS` (exit 0, ~122 s)** with default scorecard paths written: `new_math_dlls` `20/20`, `onnxruntime_cuda` `20/20` (`174/174` PE imports, `47/47` CUDA nodes), `cupy_numba` **`15.00/15.00 PASS`** (**`12/12` subtests pass**: Numba `@cuda.jit` `3/3`, `cupy.RawKernel` `317.1 GB/s`, `ElementwiseKernel` `max_err=2.38e-7`, `ReductionKernel` `rel_err=9.55e-9`, FP32 matmul `1.85 ms` (`9.30 TFLOPS`, `max_err=2.48e-5`), FP16 matmul `0.33 ms` (`51.55 TFLOPS`), `fft2+ifft2` `0.92 ms` (`rt_err=1.40e-6`), cuRAND normal 4M `0.12 ms` (`34,529 Melem/s`), CSR SpMV `max_err=2.38e-6`, `solve`/`chol`/`svd` all pass with `solve_err=1.40e-9`), `3dgs_hashgrid` `20/20`, `faiss_colmap` `15/15` (Recall@10 `100.0%` at `10,446 QPS`; COLMAP `5.96 Gpairs/s` `100%` overlap), `torch_cu124_native` `6/10` (`stage1/3/4` pass, `stage2/5` fail only on SASS-only ATen kernels — see Boundaries) |
| `cuda-a770-test --production --only blender_studio,native_cuda_apps` | **`30.00 / 30.00` measured** | **PASS (exit 0, ~35 s)** in a fresh terminal with zero preset `CUDA_A770_*` env vars: `blender_studio` **`15/15`** (`9/9` checks in `9.5 s`, `MAE=0.001/255`, `PSNR=71.60 dB`, GPU render `6.96 s`) with warm `.a770bin` PTX cache, `native_cuda_apps` **`15/15`** (`5/5` MSVC-compiled CUDA apps in `24.9 s` incl. host-callback MHA graph). **Cold-cache note**: serial `ocloc` compilation of Cycles' giant OpenCL kernels on a cold cache exceeds the default `420 s` timeout; run `python scripts/prewarm_blender_cycles_cache.py` once to compile all 15 studio kernels across parallel worker processes (~4.5 min cold on 8 workers, ~6 s warm) |
| `cuda-a770-test --only python_ai_ecosystem` (with `--json`/`--md` explicit paths) | **`15.00 / 15.00`** (with `CUDA_A770_COMFY_DIR` set) | **PASS (exit 0, `6/6` checks, ~110 s)** when `CUDA_A770_COMFY_DIR` points to a parent directory containing `ComfyUI/custom_nodes/ComfyUI-INT4-Fast-main/int8_fused_kernel.py`. All 6 scripts (`unmodified_cuda_core`, `training_workloads`, `ai_ecosystem_shims`, `hf_transformers_llm`, `diffusers_timm_comfy_models`, `local_int4_fast`) genuinely pass, including real Triton INT4 compilation on XPU with strict accuracy asserts and zero `[BOUNDARY]`/`[SKIP]` credit. If `CUDA_A770_COMFY_DIR` is unset, the strict checker honestly reports `12.50 / 15.00` instead of fake-passing the skip |
| `cuda-a770-test --only performance_parity` (with explicit `--json`/`--md`) | **`12.00 / 12.00`** | **PASS (exit 0, ~5 s)**. FP16 GEMM `93.16 TFLOPS` at 4096³ (`72.65` at 2048³), FP32 GEMM `18.95 TFLOPS` at 4096³, D2D bandwidth `394.88 GB/s` read+write (`197.44 GB/s` payload) |
| `cuda-a770-test --full` / full `--production` (all 7 scenarios) | Not claimed end-to-end on this build | Full llama/QLoRA scenarios require a small local `.gguf` (`--model` / `CUDA_A770_GGUF_MODEL`) and `CUDA_A770_COMFY_MODELS_DIR` not present in the verification environment. Always pass explicit `--json`/`--md` for `--only` subset runs so a partial report never overwrites a canonical full scorecard |

### CUDA Graph Pre-recorded Replay Benchmark (`test_graph_replay.exe`)
- Built by `scripts\build_tests.bat` into `build/bin/Release/test_graph_replay.exe` (standalone, does not alter compat rubric weights).
- **Pure GPU graph (64 kernel nodes, pre-recorded L0 command list replay vs eager ring launches)**: outputs exact (`10240/10240` checks pass over 10 rounds of fresh device inputs; capture phase verified side-effect-free); **per-round launch + stream sync `~310.9 µs → ~209.4 µs`** on 256-float micro-kernels; pipelined submit throughput ~`124.8 µs/graph` (CPU submit bound below GPU execution once rotating slots fill). When batch ring is disabled, graph launch safely falls back to sequential per-node execution.
- Graphs containing host callbacks (e.g. library GEMM callbacks in `app_mha_graph_pipeline`), pageable host transfers, event waits, or non-batch-ring streams fall back to ordered per-node execution with error propagation (MHA native app `15/15` verified).
- Module/kernel reference counting in `cuda_a770_core.dll` keeps child kernels and modules alive until all Graph Exec / kernel references are released (L0 child-before-parent destruction order respected).

### Runtime Reliability, Memory & ABI Correctness (Core Layer)
- **Monotonic generation events (cross-stream / cross-process `cuEventRecord` ↔ `cuStreamWaitEvent` deadlock fix)**: every `cuEventRecord` acquires a fresh L0 event slot for that generation and appends signal/barrier work before publishing it, flushing the command list without a host sync; `cuStreamWaitEvent` appends `WaitOnEvents` plus a tracked non-timing signal and flushes. Retired generation slots are returned to the L0 event pool **only** after non-blocking `zeEventQueryStatus` confirms the signal event and all waiter tracker events succeeded and handle `refs == 0`. In an A/B reproducer, the previous implementation deadlocked two multi-process workers inside `cuEventRecord`; the new core runs both immediate and non-immediate multi-stream loops to clean completion (`done_clean`, `rc=0`, zero data mismatches), and `cuEventElapsedTime` still uses the timing-event pool (`test_driver_runtime` elapsed-time match `PASS`).
- **Canonical low-VA device memory allocation (`cuMemAlloc` / `cudaMalloc` via Level Zero VMM)**: on Windows WDDM, raw `zeMemAllocDevice` returns GPU virtual addresses with bit 63 set (`0xffff...`), which libraries using signed `intptr_t` pointers (such as CuPy's `BaseMemory.ptr` and `cublas.pyx`/`curand.pyx` Python wrappers) turn into **negative Python integers** that fail Cython `size_t` conversion with `OverflowError` before any library C function is called. XLUDA now allocates synchronous device memory through Level Zero VMM: `zeVirtualMemReserve` low canonical VA (bit 63 clear) mapped to `zePhysicalMemCreate` physical pages with `ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE` (**device-local VRAM, not host shared memory**). Sub-allocation uses 8 MiB slabs (dedicated slabs for requests ≥ 4 MiB) with 256-byte alignment and a coalesced free-interval map, and releases a slab (`zeVirtualMemUnmap` → `zePhysicalMemDestroy` → `zeVirtualMemFree`) as soon as its last chunk is freed so physical VRAM is not retained idle. This keeps CuPy's native `MemoryPool` and other allocators fully functional without binary patching or `set_allocator(None)`. Set `CUDA_A770_LOW_VA_DEVICE_ALLOC=0` to revert to raw `zeMemAllocDevice`; any VMM setup failure also falls back automatically. Verified by a 1500-step mixed-size allocation/free stress test (non-overlap and tail-content checks before every free, physical free memory restored within ~2.3 MiB after all frees).
- **Accurate physical `cuMemGetInfo` / `cudaMemGetInfo`**: queries Level Zero Sysman memory modules (`zesDeviceEnumMemoryModules` + `zesMemoryGetState`, handles cached per device) for real physical VRAM used/free (independent of XLUDA's own allocation bookkeeping, so allocations by native PyTorch XPU or other processes are reflected), with PDH dedicated-GPU-usage and tracked-bytes fallbacks.
- **Strict stream handles & context lifecycle**: invalid or already-destroyed stream handles return `CUDA_ERROR_INVALID_HANDLE` (`400`) across all stream query/work/capture APIs (default handles `0/1/2` still map to the default stream). `cuDevicePrimaryCtxReset_v2` and `cuDevicePrimaryCtxRelease_v2` clean up Driver-API wrapper caches (streams, aliases, user-pool handles) after core reset/release; releasing the last primary-context reference performs a real release (subsequent `cuMemGetAddressRange` on stale pointers returns `500`).
- **Native C++ regression suites verified on this build** (with low-VA VMM allocation enabled): `test_driver_runtime` **21/21**, `test_graph_replay` **2/2**, `test_cublas` **8/8**, `test_cusparse` **17/17**, `test_cusolver` **15/15**, plus **368/368** Python PTX unit tests and `tests/esimd_bridge/test_layerb_native_l0.py` **7/7** (pure unit + on-device native L0 checks).

### Selected Layer A Benchmarks & Math Library Exports
- **8-slot Level Zero Ring-Batch launch latency**: `43.52 µs` → **`~2.58–2.70 µs`** (`test_driver_runtime` measured enqueue `2.58 µs`, total `2.70 µs`).
- **Layer A 15 distinct DLL images (`30` DLLs with version aliases) + `2` EXEs**: `nvcuda`, `cudart64_12` (+`110`/`120`/`13`), `cublas64_12` (`147` `.def` exports, +`11`/`13`), `cublasLt64_12` (+`11`/`13`), `cudnn64_9` (+`8`, cuDNN Backend Graph API supports conv `FPROP`/`BWD_DATA`/`BWD_FILTER` descriptor nodes translated to legacy conv calls; pointwise/matmul/reduction graph fusion is not implemented), `cufft64_11` (+`10`/`12`), `cufftw64_11` (`70` exports), `curand64_10`, `cusparse64_12` (`263` `.def` exports, +`11`), `cusolver64_11` (`248` `.def` exports, +`10`), `nvrtc64_120_0` (+`112_0`/`120`), `nvJitLink_120_0` (`80` `.def` entries; concatenates PTX text rather than producing a binary cubin), `nvml`, plus internal `cuda_a770_core` / `cuda_a770_ptx` and Layer B's `cuda_a770_layerb_l0` (optional `cuda_a770_esimd`).
- **CuPy 13.4 static PE import closure**: CuPy's Cython extension modules statically import large symbol tables — `cublas.pyd` (`100/100` satisfied), `cusparse.pyd` (`197/197` satisfied), `cusolver.pyd` (`223/223` satisfied), `curand.pyd` (`16/16` satisfied), and `onnxruntime_providers_cuda.dll` (`174/174` satisfied). Missing exports were added with **real template/oneMKL implementations** where supported (e.g. 32 new cuBLAS routines such as `dgmm`/`ger`/`scal` complex variants/`syrk`/`asum`/`nrm2`/`amin`/`sbmv`/`tpttr`/`trttp`/`getriBatched` verified against numerical references to `~1e-7` in FP32 and `~1e-15` in FP64; cuSPARSE descriptor/`SpVec` getters/setters; `cusolverSp` handle lifecycle). Unimplemented legacy routines added only for PE import closure **honestly return `CUSPARSE_STATUS_NOT_SUPPORTED` (`10`) or `CUSOLVER_STATUS_NOT_SUPPORTED` (`9`)** — they never fake success. (`cusolverMg64_11.dll` is still not shipped.)

### NVRTC Offline Clang CUDA C++ → NVPTX Frontend (`nvrtc64_120_0.dll`)
- Legacy NVRTC in XLUDA rewrote CUDA C++ strings into OpenCL C and invoked `ocloc`, which broke standard CUDA C++ headers (`namespace` inside `cupy/complex.cuh`) and CuPy `ElementwiseKernel`/`ReductionKernel`/complex `fft2` kernels.
- The new default frontend compiles CUDA C++ sources offline with oneAPI **`clang++.exe` targeting NVPTX `sm_86` PTX**, linking libdevice bitcode and embedding LLVM/Clang's CUDA builtin headers (`clang_cuda_headers_embed.h` with original license headers preserved) plus virtual in-memory headers. Output is genuine PTX fed into XLUDA's existing PTX→Level Zero pipeline and `.a770bin` cache, with a bounded in-memory compilation cache and **automatic fallback to the legacy OpenCL rewriter** if Clang compilation fails.
- Toolchain paths auto-resolve from the installed oneAPI toolkit and can be overridden via `CUDA_A770_NVRTC_CLANGXX`, `CUDA_A770_NVRTC_CUDA_INCLUDE`, and `CUDA_A770_NVRTC_LIBDEVICE`. Set `CUDA_A770_NVRTC_BACKEND=legacy` to force the legacy OpenCL rewriter. Cold Clang compilation of a unique kernel takes roughly `0.7–5 s` (cached thereafter); subsequent warm runs of `ElementwiseKernel`/`ReductionKernel` execute in ~`0.04–0.45 ms`.

### Layer B Self-Written & ESIMD Kernels with Native C++ L0 Launcher (`esimd_l0.py`)
- **Two-tier launch architecture (`src/layerb_launcher/layerb_l0.cpp`, `cuda_a770_layerb_l0.dll`)**:
  - *Tier 1 (default native fast path)*: pure MSVC DLL linked only against `ze_loader.lib` (calls the 4 required `sycl8.dll` native-handle exports via `GetProcAddress` pointers — zero SYCL link-time ABI coupling). Loads each `.zebin` once per `(stem, primary ze_context)`, verifies `zeKernelGetProperties.numKernelArgs` matches the declarative spec, verifies group size `bx` and `spill == 0`, stages arguments in C-owned storage, checks stream `ze_ctx` matches the kernel context on every launch, flushes `queue.ext_oneapi_prod`, and appends directly to torch's current L0 stream — to the immediate command list when immediate (`~25–35 µs` host launch overhead vs `~130 µs` for the Python path), or to a 32-slot `ZE_COMMAND_LIST_FLAG_IN_ORDER` command-list ring with fence tracking when non-immediate (`~56–64 µs` vs `~210 µs`).
  - *Tier 2 (automatic fallback)*: pure-Python ctypes L0 `_Runtime` (loaded into PyTorch XPU's own `ze_context`, `16`-slot in-order CL ring or immediate CL) runs whenever the native DLL is absent, fails context/arg checks, or `CUDA_A770_ESIMD_NATIVE_LAUNCH=0` is set. Master kill switch `CUDA_A770_ESIMD_L0=0` disables all Layer B ESIMD hooks so the original PyTorch path runs unchanged.
  - *Integrity & observability*: `.zebin` files are checked against `manifest.json` SHA-256 hashes at load (mismatch disables that stem on the native path), all `try_*` hooks enforce strict whitelists (dtype/shape/contiguity/alignment/layout/`requires_grad`/window/softcap options) and return `None`/`False` on mismatch, and `get_stats()` / `reset_stats()` expose native vs Python launch counts, per-stem counts, loaded kernel count, internal exceptions, and fallback reasons. Importing `esimd_l0` does not import `torch`.
- **Zero-sync Paged Decode SDPA (`src/esimd_kernels/paged_decode_kernels.hpp`)**: reads GPU `seq_lens`/`indptr`/`indices` directly on device with **no `.item()` host readback and no KV gather** (companion `seq_lens_from_csr` micro-kernel derives `seq_lens` on device). Supports NHD/HND, GQA/MHA/MQA, ragged lengths, zero-length sequences, arbitrary page permutation, dynamic `page_size`, and `ROPE_LLAMA` position encoding fused inline via `rope_packed_f16` (`offsets_mode=3`, still zero host sync). Official `--ai-ops` metric **`fi_paged_decode_b8_s1024_ms` `0.263 ms`** (vs ~`6.8–7.3 ms` unaccelerated). Independent matrices pass in immediate native, non-immediate native, and Python-L0 fallback modes; in the ROPE decode probe `ROPE_LLAMA` dropped from `10.79 ms` (immediate) / `35.98 ms` (non-immediate) down to ~`0.49–0.52 ms` with `8/8` accuracy checks passing in both modes.
- **Fused single-launch paged KV append (`kv_append_paged_f16.cpp`) + FA `flash_attn_with_kvcache` decode**: replaces FlashAttention's paged KV append chain (`gather`, `div`/`mod`, `index_put_` ×2 and int64 casts — ~7–9 small torch kernels plus `.item()` host syncs) with **one ESIMD kernel launch** that writes K/V into `block_table` pages and produces `total_seqlens` on device, followed by the single-launch paged decode kernel (`window_left < 0`, no softcap/alibi/LSE/leftpad, NHD `D ∈ {64, 128}`). Official `--ai-ops` metric **`fa_kvcache_paged_decode_b8_s1024_ms`: `6.605 ms` → `0.491 ms` (~13.5× faster)**; independent FP32 reference comparisons pass at `max_abs_err <= 0.00024`.
- **FlashInfer `plan()` / `run()` separation & zero-sync prefill (`flashinfer_shim.py`)**: `BatchPrefillWithPagedKVCacheWrapper` and `BatchDecodeWithPagedKVCacheWrapper` cache host page metadata on `plan()` (keyed by `data_ptr`, `_version`, shape and strides; bypassed when `use_cuda_graph=True`) so `run()` performs **no `.item()` / `.tolist()` host-device syncs**. Uniform-`q_len` prefills run one batched SDPA call even when `kv_lens` are ragged (exact bottom-right causal/window/`col < kv_len` boolean mask built on GPU), support batched `ROPE_LLAMA` positions, and honor `plan(custom_mask=...)` (which was previously accepted and ignored — now sliced per row for the fallback path; `packed_custom_mask` raises an explicit `ValueError` rather than silently computing unmasked attention). Official metric **`fi_paged_prefill_b2_q256_kv512_ms`: `~8.75 ms` → `3.804 ms` (~2.3× faster)**.
- **Fused RoPE (`rope_packed_f16.cpp`)**: self-written ESIMD RoPE with `16` args and `spill=0` backing `flashinfer.apply_rope` / `apply_llama31_rope` (half-split and interleaved, partial rotary, cached constant `inv_freq`, packed/varlen `indptr` offsets). On a `[1024, 32, 128]` Q/K pair, measured latency drops from **`~4.79 ms` to `~161 µs` (~30×)** with `max_err <= 0.00195`.
- **Packed SwiGLU / GeGLU fused activations (`silu_and_mul_f16.cpp` / `gelu_and_mul_f16.cpp`)**: single fused kernel for packed `[..., 2*cols]` FP16 input, FP32 internal math; output differs from torch fallback by at most 1 ULP. On `[1024, 11008]`: `silu_and_mul` **`1620 µs` → `~106–129 µs` (~13–15×)** and `gelu_and_mul` **`1540 µs` → `~113–125 µs` (~12–14×)**.
- **Normalization kernels (Aurex MIT, Copyright (c) 2026 Blackwood416)**: `rmsnorm` and `fused_add_rmsnorm` in FP16/BF16 (~9–12× vs torch fallback), plus `cuda_a770_esimd.dll` bridge for XLUDA's ring stream. Aurex is vendored with license at `third_party/aurex/` and `licenses/Aurex-MIT.txt`.
- **Rebuild self-written kernels**: `python scripts/build_esimd_kernels.py` (AOT `icpx -fsycl-targets=spir64_gen -fsycl-device-only` → `sycl-post-link -split-esimd -lower-esimd` → `llvm-spirv` with `+SPV_INTEL_vector_compute` → `ocloc -device dg2`; rejects any kernel with register spill or unexpected arg count and updates `manifest.json` hashes). Use `--only <tag>` (e.g. `--only kv_append_f16`) to rebuild and re-hash just specific self-written kernels without touching other prebuilt `.zebin` files. `cuda_a770_layerb_l0.dll` itself is built by `scripts/build_layerb_launcher.bat` (invoked as step 14 of `scripts/build_all.bat`).

### Opt-in `torch.library` Custom Ops & Audit/Release Tooling (Additive Modules)

- **`torch.ops.xluda.*` custom ops (`python/cuda_a770/ops.py`, opt-in `import cuda_a770.ops`)**: registers `swiglu`, `rmsnorm`, `rope_packed`, and `kv_append_paged` for native XPU tensors and `torch.compile` graphs without requiring CUDA impersonation. Every op has a `register_fake` metadata implementation; `kv_append_paged` declares explicit `mutates_args` (`k_cache`, `v_cache` write aliases in schema) so `torch.compile` preserves in-place cache writes, and falls back to a PyTorch FP32/indexing reference when the ESIMD launcher declines. Tested on A770 XPU (13 PASS + 1 honest XPU Inductor probe skip; `torch.compile(backend="eager")` KV mutation survival passes). Importing `cuda_a770` alone does **not** register them, and eager shims keep calling `esimd_l0` directly.
- **Opt-in governance helpers (not wired into default shims)**:
  - `python/cuda_a770/_workarounds.py`: PEP-440-style version gate + conservative unknown-version policy, explicit `env_override`, single-flight probe execution and atomic disk `ProbeCache`. Foundation engine for P0.5 — `enable()` does not call it yet.
  - `python/cuda_a770/_dynamo_helpers.py`: pure non-mutating device-index/device-alias helpers (`normalize_device_index`, `make_get_device_index_fn`, `build_non_mutating_device_alias`) that never import `torch` or patch `Tensor.is_cuda`.
- **Audit, packaging & policy tools** (all pure-Python CLI tools with unit tests):
  - `python -B scripts/audit_esimd_manifest.py [--list-unregistered] [--json out.json]` — audits `kernels_dg2/*.zebin` vs `manifest.json` (SHA-256, size, ELF) and `_KERNEL_SPECS` via AST (no torch import). Verified baseline: `35` `.zebin`, `35` manifest entries, `12` registered, `23` unregistered, `0` issues (`exit 0`).
  - `python -B scripts/audit_semantic_tiers.py --src src --registry tiers.json [--check-missing] [--fail-on-unclassified]` — Never-Silent-Wrong Tier-1 unconditional-success-stub auditor (`exit 2` on failure).
  - `python -B tools/ptx_gap_report.py <ptx_path> [--json out.json] [--fail-on-dangerous]` — PTX opcode census into `supported_basic` / `emulated_or_partial` / `review_needed` / `unsupported_dangerous` buckets.
  - `python -B scripts/package_release.py build --repo-root <repo> --source-bin <bin> --out-dir <stage> --commit <sha> [--zip out.zip]` / `verify` / `verify-zip` — staged bundle + SHA-256 `release_manifest.json` + deterministic zip with zip-slip-safe verification.
  - `tools/tune_policy.py` — offline tuning policy schema validation and measured-only config merging helpers (`tune_policy.json` parity-checked before landing).
  - `scripts/worktree_diff_guard.py` — pre-merge branch diff auditor (allowed-file scope, sensitive filenames, token/PEM pattern rules with placeholder exemption, deleted-assert warning, trivial-assert/skip and force-push/process-kill red flags; `--patch-file` or read-only `git diff` mode).

---

## Honest Architectural Boundaries

1. **SASS-only Windows binaries (no PTX)**: XLUDA translates PTX (not proprietary NVIDIA SASS). For example, the official Windows `torch 2.5.1+cu124` wheel ships `0/411` PTX fatbins (`3,041` SASS-only CUBINs): device discovery (`stage1`), `cuBLAS` (`stage3`), and `cuDNN` (`stage4`) pass (`3/5` stages, contributing `6.00/10.00` on `torch_cu124_native`); `stage2` and `stage5` fail on `torch.zeros`/`relu`/`add`/`softmax` because those ATen fill/elementwise kernels are SASS-only. By contrast, `onnxruntime-gpu==1.26.0` fatbins with `sm_90` PTX run `47/47` nodes on `CUDAExecutionProvider`. `ptx_to_ocl.cpp` fails translation with explicit kernel/line/opcode diagnostics on unknown, dangerous, or silently miscompiled instructions so callers can fall back safely instead of running miscompiled code; supported `mma.sync` shapes are software-emulated in OpenCL loops rather than mapped to hardware XMX `dpas`.
2. **Compute capability & SLM target (`sm_86`)**: Default reported compute capability is `8.6` and `get_arch_list()` returns only `['sm_86']` (no `sm_89`/`sm_90` advertised). By default `CUDA_A770_CC_PROFILE=auto` keeps two per-process compatibility profiles because they avoid specific PTX paths that do not yet translate cleanly on DG2: `llama-*`/`ggml-*` → `6.1` and `blender*` → `8.7` (Cycles `sm_87` PTX selection). Set `CUDA_A770_CC_PROFILE=unified` (or `CUDA_A770_DISABLE_PROCESS_CC_PROFILE=1`) to force a single uniform CC (`CUDA_A770_COMPUTE_CAP` or `8.6`) and matching PTX target across all processes. A770's max shared local memory per workgroup is **64 KiB**, whereas RTX 3090 (`sm_86`) allows opt-in up to ~99 KiB (some `sm_86` `mmq` kernels requesting e.g. `68 KiB` dynamic SLM cannot execute on DG2 even under unified CC). CUDA Graphs composed purely of kernels, D2D copies, and device memsets replay via pre-recorded L0 command lists; graphs with host callbacks, host transfers, or event waits fall back to ordered per-node execution.
3. **CuPy / Numba scope**: CuPy `13.4.1` and Numba `0.68.1` pass all **`12/12`** frontier scenario subtests with native pooling enabled, but XLUDA does **not** claim full upstream CuPy test-suite coverage. Unimplemented legacy cuSPARSE (`128` routines, e.g. some `csric02`/`bsrilu02`/`gtsv*`/`nnz*` variants) and cuSOLVER (`80` routines, e.g. mixed-precision `gesv`/`gels` families and some Jacobi eigensolver helpers) exported symbols exist only to satisfy static `.pyd` linking and return explicit `NOT_SUPPORTED` status codes (`10`/`9`). NVRTC's Clang frontend targets `sm_86` NVPTX and caches compilation; first-use compilation of large C++ templates has a multi-second cold cost.
4. **DG2 hardware differences**: Intel Arc A770 lacks native hardware FP8 Tensor Cores (FP8 `_scaled_mm` runs overflow-safe BF16 XMX with FP32 epilogue). Generic Triton-XPU `32×32` INT8 SageAttention loops spill registers on DG2 and are slower than native oneDNN/Xe XMX SDPA, so `CUDA_A770_SAGE_BACKEND=auto` defaults to fast XPU SDPA while keeping the real `triton_int8` kernel opt-in (and its measured latency in `--ai-ops` reflects genuine Triton-XPU execution, not SDPA spoofing).
5. **Uncovered NVIDIA subsystems & heavy scenario inputs**: NVENC/NVDEC (use Intel QSV), OptiX ray tracing, NCCL multi-GPU comms, and CUDA–OpenGL/DirectX/Vulkan interop are not implemented. Heavy `llama.cpp` / QLoRA scenarios in `--production` / `--full` require local model files (`--model` / `CUDA_A770_GGUF_MODEL`, `CUDA_A770_COMFY_MODELS_DIR`) that were not present in the clean verification environment; multi-process `llama` concurrency scenarios that look for a small default GGUF likewise skip/report missing model input rather than a code failure.

---

## Prerequisites

- Windows 10/11 x64 + **Intel Arc A770** (or compatible DG2 GPU) with current Intel Graphics driver
- **Visual Studio 2022 Build Tools** (MSVC x64)
- **Intel oneAPI Base Toolkit** (`icpx -fsycl`, `clang++` NVPTX backend, oneMKL, oneDNN, `ocloc`, `sycl-post-link`, `llvm-spirv`, `llvm-link` — Clang NVPTX frontend requires the oneAPI compiler's LLVM tools)
- **Level Zero SDK** (`C:\Program Files\LevelZeroSDK\1.33.1\`)
- **Python 3.12** with `torch` XPU (`+xpu`) and optional `triton` XPU for Layer B (`triton` INT4 tests also require the Level Zero SDK's `include` and `lib` directories; `triton_shim` adds them automatically to `INCLUDE`/`LIB` for its Triton build environment and restores them cleanly on rollback)

---

## Build & Isolated Deployment

```powershell
# Optional: override build output directory (defaults to .\build)
$env:CUDA_A770_BUILD_ROOT = "C:\path\to\cuda-a770-build"

# Build Layer A DLLs & launchers + cuda_a770_layerb_l0.dll (step 14; 15 distinct CUDA/NVML DLL images + internal DLLs + aliases + 2 EXEs)
.\scripts\build_all.bat

# Build native C/C++ verification suites
.\scripts\build_tests.bat

# Optional: rebuild self-written DG2 ESIMD kernels (.zebin + manifest.json hashes)
python .\scripts\build_esimd_kernels.py            # or: --only kv_append_f16,paged_d128

# Deploy cleanly into %LOCALAPPDATA%\cuda-a770 (NEVER touches System32)
$env:CUDA_A770_PYTHON = "C:\path\to\xpu-venv\Scripts\python.exe"
.\scripts\deploy-terminal.ps1
```

`deploy-terminal.ps1` adds **only** `%LOCALAPPDATA%\cuda-a770\cli` (pure-ASCII `.cmd` wrappers, zero DLLs) to User `PATH`, and can be completely removed with `cuda-a770-uninstall`. It deploys all required runtime binaries including `cuda_a770_layerb_l0.dll` (and `cuda_a770_esimd.dll` when present) and all version aliases, mirrors `tests/`, `python/` (including `cuda_a770/kernels_dg2/*.zebin` and `manifest.json`), and `include/` into the install root, records `-TestbedRoot`, and points `cuda-a770-test.cmd` at that installed bundle so the test CLI keeps working even if the source checkout is moved. To rebuild all test native binaries after a clean checkout, run `scripts/build_tests.bat` before deploying test executables into a testbed `bin/Release`.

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
| `CUDA_A770_LOW_VA_DEVICE_ALLOC` | Default enabled: `cuMemAlloc`/`cudaMalloc` use canonical low-VA VMM device-local memory (bit 63 clear). Set `0` to revert to raw `zeMemAllocDevice` |
| `CUDA_A770_ESIMD_L0` | Default enabled: Layer B ESIMD L0 hooks active. Set `0` to disable all ESIMD hooks and run original PyTorch fallbacks |
| `CUDA_A770_ESIMD_NATIVE_LAUNCH` | Default enabled (`1`): use `cuda_a770_layerb_l0.dll` native fast launcher. Set `0` to force pure-Python ctypes L0 launches while keeping ESIMD kernels active |
| `CUDA_A770_ESIMD_KERNEL_DIR` | Optional override directory containing `.zebin` kernels and `manifest.json` |
| `CUDA_A770_NVRTC_BACKEND` | Default `clang` NVPTX offline frontend (with automatic fallback on compile failure); set `legacy` to force the old OpenCL rewriter |
| `CUDA_A770_NVRTC_CLANGXX` / `CUDA_A770_NVRTC_CUDA_INCLUDE` / `CUDA_A770_NVRTC_LIBDEVICE` | Optional overrides for Clang NVPTX frontend `clang++.exe` path, CUDA include path, and libdevice bitcode path |
| `CUDA_A770_SAGE_BACKEND` | `auto` (default, fast XPU SDPA) \| `triton_int8` (opt-in Triton-XPU INT8 XMX) \| `sdpa` |
| `CUDA_A770_GGUF_MODEL` | Path to a local `.gguf` model for `llama.cpp` benchmarks/tests |
| `CUDA_A770_COMFY_DIR` | Parent directory containing `ComfyUI/custom_nodes/ComfyUI-INT4-Fast-main/int8_fused_kernel.py` for `test_local_int4_fast.py` (imported read-only; set `PYTHONDONTWRITEBYTECODE=1` to avoid `.pyc` creation) |
| `CUDA_A770_COMFY_MODELS_DIR` | Read-only ComfyUI `models/` directory for AIGC/QLoRA tests |
| `CUDA_A770_PROTECTED_DIRS` | Semicolon-separated directories guarded by `sitecustomize_installer` & usability tests |

---

## Quick Verification

```powershell
nvidia-smi                                  # Live Intel IGCL telemetry
cuda-a770-test --quick                      # Verified 140/140 (exit 0), self-contained install works in new terminals
cuda-a770-test --ai-ops                     # Verified 100/100 (exit 0, 61/61 checks)
cuda-a770-test --frontier                   # Verified 96.00/100 (exit 0, gate PASS; cupy_numba 15/15, 12/12 subtests)
cuda-a770-test --production --only blender_studio,native_cuda_apps  # Verified 30/30 (prewarm Blender PTX cache once via scripts/prewarm_blender_cycles_cache.py)

# Category subsets: pass explicit --json / --md paths so canonical full scorecards are not overwritten by partial scores
$env:CUDA_A770_COMFY_DIR = "G:\path\to\comfy-parent"  # parent of ComfyUI/custom_nodes/ComfyUI-INT4-Fast-main
$env:PYTHONDONTWRITEBYTECODE = "1"
cuda-a770-test --only python_ai_ecosystem --json .\pae_score.json --md .\pae_score.md   # Verified 15/15 (6/6 real PASS)
Remove-Item Env:CUDA_A770_COMFY_DIR, Env:PYTHONDONTWRITEBYTECODE

# Standalone unit & native suites (run in an environment with torch XPU available)
python -m unittest tests.esimd_bridge.test_layerb_native_l0 -v     # 7/7 (3 pure unit + 4 on-device)
python -m unittest tests.runtime_reliability.test_memory_and_events -v  # 3/3 low-VA VMM & cross-process event no-deadlock

# New additive roadmap tooling unit tests (pure CPU, stdlib only)
python -B -m unittest discover -s tests/runtime_reliability -p "test_workarounds_registry.py" -v
python -B -m unittest discover -s tests/runtime_reliability -p "test_package_release.py" -v
python -B -m unittest discover -s tests/runtime_reliability -p "test_audit_esimd_manifest.py" -v
python -B -m unittest discover -s tests/runtime_reliability -p "test_audit_semantic_tiers.py" -v
python -B -m unittest discover -s tests/esimd_bridge -p "test_dynamo_helpers.py" -v
& ".\build\bin\Release\test_graph_replay.exe" --bin-dir ".\build\bin\Release"
```

---

## Project State & Roadmap

- **[`PROJECT_STATE.md`](PROJECT_STATE.md)** — full long-term context snapshot: verified code anchor and toolchain versions, official scorecards and measured metrics, module-to-file ownership map, current capability boundaries, audited non-bugs (e.g. `NVML` compatibility driver version and VMM attribute gating), and build/deploy/rollback recipes.
- **[`ROADMAP.md`](ROADMAP.md)** — phased development plan toward a commercial `sm_86` v1.0: `mma.sync`→XMX `dpas` and CC-bypass retirement, ESIMD GEMM/GDN/MoE/paged-prefill kernels with ISA-level tuning, Level Zero graph capture 2.0 and low-VA stream-ordered VMM, MoE expert streaming for running large quantized models on 16 GB VRAM, and packaging/ABI/CI release gates. Includes the **MUSA / `torchada` benchmarking revision** (Section 1 Principle 5 and Section 1.1): `torch.library` custom-op exposure of ESIMD kernels, prebuilt zero-compiler installation pulled into Phase 0, workaround/health-probe governance, device CC vs per-module `target_sm` decoupling, and the Never-Silent-Wrong three-tier semantic contract.

---

## License

[MIT](LICENSE)
