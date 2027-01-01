# XLUDA Quick Compatibility & Boundary Notice (Read Before Running a Downloaded CUDA Binary)

XLUDA has two separate layers that solve different problems. Read the row that matches what you downloaded.

## 1. Two layers, not one

| What you have | Supported path | What does NOT work |
| :--- | :--- | :--- |
| **PyTorch project or model** | Install **Intel XPU PyTorch (`torch+xpu`)** in an isolated environment and enable XLUDA Layer B (`cuda_a770` shims / `torch.ops.xluda.*`). All XLUDA PyTorch speedups (GDN, paged decode, SDPA, etc.) are measured on `torch+xpu`. | **Official Windows `torch+cu124` wheels are NOT supported by Layer A.** They ship SASS-only ATen kernels (`0` PTX fatbins in `torch 2.5.1+cu124`); `torch.zeros`, `relu`, `add`, `softmax` fail with `no kernel image is available`. |
| **llama.cpp official CUDA release zip** | Layer A with standard session activation (`cuda-a770-on` or `cuda-a770-run`). Official `b13791` zip verified byte-for-byte clean extraction on A770. First cold run compiles PTX kernels (tens of seconds plus first-call lazy compile); later warm starts take a few seconds. | Do not enable settings requiring OptiX/NCCL; SLM-limited `sm_86` `mmq` variants and software-emulated `mma.sync` paths can limit kernels. |
| **ONNX model + `onnxruntime-gpu`** | Layer A with official `onnxruntime-gpu` CUDA EP (verified on `1.26.0`: all tested vision/encoder/super-resolution nodes ran on CUDA EP). | "Runs on CUDA EP" does not guarantee faster than CPU — some small transformer blocks measured slower than CPU on A770. Unsupported custom ops fall back or fail per ONNX Runtime rules. |
| **CuPy / Numba (JIT)** | Layer A (`cupy-cuda12x` / `numba` + `numba-cuda` PTX JIT paths verified on selected workloads). | Full upstream CuPy test suite compatibility is not claimed. Some legacy cuSPARSE/cuSOLVER routines return explicit `NOT_SUPPORTED`. Cold NVRTC compilation takes seconds on first call. |
| **Blender Cycles CUDA** | Non-OptiX Cycles CUDA rendering (verified `9/9` studio checks with warm `.a770bin` cache). | **OptiX** ray tracing or OptiX denoiser is NOT implemented (use Cycles CUDA or CPU denoiser instead). |
| **TensorRT `.engine` / `.plan`, SASS-only proprietary binaries, mandatory OptiX / NCCL / NVENC / NVDEC / CUDA graphics interop** | **Not supported (~0% portability)** — these are NVIDIA-hardware-specific machine code or unimplemented subsystems. | TensorRT engines are not portable across GPU vendors; use ONNX models with `onnxruntime-gpu` instead. |

## 2. Run `xluda-doctor` before launching a downloaded folder

From this bundle's `tools` directory (requires Python 3 or a Python placed in `python_runtime`):

```bat
tools\xluda-doctor.cmd "C:\path\to\downloaded\app"
```

`xluda-doctor` is a **read-only static heuristic preflight**. It never executes or loads your downloaded binaries, checks PE import tables (normal and delay-load), compares imported symbols against this release's `doctor_exports.json`, and scans binary bytes for PTX/fatbin clues. It reports `likely_works`, `partial_or_risky`, or `unlikely_blocked` with explicit reasons and recommendations.

**It is a preflight estimate, not a guarantee.** Packed executables, runtime `LoadLibrary` calls, compressed fatbins and byte-budget limits can hide or mimic evidence. Budget-truncated scans are always reported conservatively.

## 3. Reversible activation

- Session-only PowerShell activation: `. <InstallRoot>\profile.ps1` then `cuda-a770-on` (turn off with `cuda-a770-off`, verify with `cuda-a770-status`).
- Standard prebuilt app launcher: `cuda-a770-run.exe <app.exe> [args]` (or `cuda-a770-run.cmd` wrapper).
- On a machine without Python installed, Layer A native `.exe` apps run through `cuda-a770-run`; `xluda-doctor.cmd` itself needs a Python 3 interpreter and prints clear instructions if none is present.
- First-run PTX JIT can compile for many seconds (or longer on slow CPUs). Watch stderr compile progress and let it finish; interrupting repeatedly prevents the `.a770bin` disk cache from warming up.
