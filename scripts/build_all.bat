@echo off
setlocal enabledelayedexpansion

for %%I in ("%~dp0..") do set "SRC=%%~fI"
if not defined CUDA_A770_BUILD_ROOT set "CUDA_A770_BUILD_ROOT=%SRC%\build"
set "OUT=%CUDA_A770_BUILD_ROOT%\bin\Release"
set "OBJ=%CUDA_A770_BUILD_ROOT%\obj"
set "INC=%SRC%\include"
set "L0_INC=C:\Program Files\LevelZeroSDK\1.33.1\include"
set "L0_LIB=C:\Program Files\LevelZeroSDK\1.33.1\lib\ze_loader.lib"

if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OBJ%" mkdir "%OBJ%"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 ( echo [FAIL] vcvars64 & exit /b 1 )
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 vs2022 --force >nul 2>&1
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin;C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\dnnl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tbb\latest\bin;C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"

set "SYCL_FLAGS=-fsycl -O2 -std=c++20 -Wno-ignored-attributes -DWIN32_LEAN_AND_MEAN -DNOMINMAX -I"%INC%" -I"%L0_INC%""
set "MSVC_FLAGS=/nologo /O2 /std:c++20 /EHsc /MD /DWIN32_LEAN_AND_MEAN /DNOMINMAX /I"%INC%" /I"%L0_INC%""

if not "%1"=="" goto step%1

:step1
echo === [1/10] cuda_a770_core.dll (icpx -fsycl) ===
icpx %SYCL_FLAGS% -DA770_CORE_EXPORTS -shared "%SRC%\src\common\l0_runtime.cpp" -o "%OUT%\cuda_a770_core.dll" -Xlinker /IMPLIB:"%OBJ%\cuda_a770_core.lib" "%L0_LIB%"
if errorlevel 1 ( echo [FAIL] cuda_a770_core.dll & exit /b 10 )

:step2
echo === [2/10] cuda_a770_ptx.dll (MSVC) ===
cl %MSVC_FLAGS% /DA770_PTX_EXPORTS /LD "%SRC%\src\ptx\fatbin_parser.cpp" "%SRC%\src\ptx\ptx_to_ocl.cpp" "%SRC%\src\ptx\ocloc_compiler.cpp" /Fo:"%OBJ%\\" /Fe:"%OUT%\cuda_a770_ptx.dll" /link /IMPLIB:"%OBJ%\cuda_a770_ptx.lib"
if errorlevel 1 ( echo [FAIL] cuda_a770_ptx.dll & exit /b 11 )

:step3
echo === [3/10] nvml.dll (MSVC) ===
cl %MSVC_FLAGS% /LD "%SRC%\src\nvml\nvml.cpp" /Fo:"%OBJ%\\nvml.obj" /Fe:"%OUT%\nvml.dll" /link /DEF:"%SRC%\src\nvml\nvml.def" /IMPLIB:"%OBJ%\nvml.lib" "%OBJ%\cuda_a770_core.lib"
if errorlevel 1 ( echo [FAIL] nvml.dll & exit /b 12 )

:step4
echo === [4/10] nvcuda.dll (MSVC) ===
cl %MSVC_FLAGS% /LD "%SRC%\src\nvcuda\nvcuda.cpp" /Fo:"%OBJ%\\nvcuda.obj" /Fe:"%OUT%\nvcuda.dll" /link /DEF:"%SRC%\src\nvcuda\nvcuda.def" /IMPLIB:"%OBJ%\nvcuda.lib" "%OBJ%\cuda_a770_core.lib" "%OBJ%\cuda_a770_ptx.lib"
if errorlevel 1 ( echo [FAIL] nvcuda.dll & exit /b 13 )

:step5
echo === [5/13] cudart64_12.dll (MSVC) ===
cl %MSVC_FLAGS% /LD "%SRC%\src\cudart\cudart.cpp" /Fo:"%OBJ%\\cudart.obj" /Fe:"%OUT%\cudart64_12.dll" /link /DEF:"%SRC%\src\cudart\cudart.def" /IMPLIB:"%OBJ%\cudart64_12.lib" "%OBJ%\cuda_a770_core.lib" "%OBJ%\nvcuda.lib" "%OBJ%\cuda_a770_ptx.lib"
if errorlevel 1 ( echo [FAIL] cudart64_12.dll & exit /b 14 )
copy /Y "%OUT%\cudart64_12.dll" "%OUT%\cudart64_110.dll" >nul
copy /Y "%OUT%\cudart64_12.dll" "%OUT%\cudart64_120.dll" >nul
copy /Y "%OUT%\cudart64_12.dll" "%OUT%\cudart64_13.dll" >nul

:step6
echo === [6/13] cublas64_12.dll + cublasLt64_12.dll (icpx -fsycl) ===
icpx %SYCL_FLAGS% -shared "%SRC%\src\cublas\cublas.cpp" -o "%OUT%\cublas64_12.dll" -Xlinker /DEF:"%SRC%\src\cublas\cublas.def" -Xlinker /IMPLIB:"%OBJ%\cublas64_12.lib" "%OBJ%\cuda_a770_core.lib" -lmkl_sycl_blas_dll -lmkl_intel_lp64_dll -lmkl_sequential_dll -lmkl_core_dll -ldnnl
if errorlevel 1 ( echo [FAIL] cublas64_12.dll & exit /b 15 )
icpx %SYCL_FLAGS% -shared "%SRC%\src\cublas\cublasLt.cpp" -o "%OUT%\cublasLt64_12.dll" -Xlinker /DEF:"%SRC%\src\cublas\cublasLt.def" -Xlinker /IMPLIB:"%OBJ%\cublasLt64_12.lib" "%OBJ%\cuda_a770_core.lib" -lmkl_sycl_blas_dll -lmkl_intel_lp64_dll -lmkl_sequential_dll -lmkl_core_dll -ldnnl
if errorlevel 1 ( echo [FAIL] cublasLt64_12.dll & exit /b 16 )
copy /Y "%OUT%\cublas64_12.dll" "%OUT%\cublas64_11.dll" >nul
copy /Y "%OUT%\cublas64_12.dll" "%OUT%\cublas64_13.dll" >nul
copy /Y "%OUT%\cublasLt64_12.dll" "%OUT%\cublasLt64_11.dll" >nul
copy /Y "%OUT%\cublasLt64_12.dll" "%OUT%\cublasLt64_13.dll" >nul

:step7
echo === [7/13] cudnn64_9.dll (icpx -fsycl) ===
icpx %SYCL_FLAGS% -shared "%SRC%\src\cudnn\cudnn.cpp" -o "%OUT%\cudnn64_9.dll" -Xlinker /DEF:"%SRC%\src\cudnn\cudnn.def" -Xlinker /IMPLIB:"%OBJ%\cudnn64_9.lib" "%OBJ%\cuda_a770_core.lib" -ldnnl
if errorlevel 1 ( echo [FAIL] cudnn64_9.dll & exit /b 17 )
copy /Y "%OUT%\cudnn64_9.dll" "%OUT%\cudnn64_8.dll" >nul

:step8
echo === [8/13] cufft64_11.dll + curand64_10.dll (icpx -fsycl) ===
icpx %SYCL_FLAGS% -shared "%SRC%\src\cufft\cufft.cpp" -o "%OUT%\cufft64_11.dll" -Xlinker /DEF:"%SRC%\src\cufft\cufft.def" -Xlinker /IMPLIB:"%OBJ%\cufft64_11.lib" "%OBJ%\cuda_a770_core.lib" -lmkl_sycl_dft_dll -lmkl_intel_lp64_dll -lmkl_sequential_dll -lmkl_core_dll
if errorlevel 1 ( echo [FAIL] cufft64_11.dll & exit /b 18 )
copy /Y "%OUT%\cufft64_11.dll" "%OUT%\cufft64_10.dll" >nul
copy /Y "%OUT%\cufft64_11.dll" "%OUT%\cufft64_12.dll" >nul
icpx %SYCL_FLAGS% -shared "%SRC%\src\cufft\curand.cpp" -o "%OUT%\curand64_10.dll" -Xlinker /DEF:"%SRC%\src\cufft\curand.def" -Xlinker /IMPLIB:"%OBJ%\curand64_10.lib" "%OBJ%\cuda_a770_core.lib" -lmkl_sycl_rng_dll -lmkl_intel_lp64_dll -lmkl_sequential_dll -lmkl_core_dll
if errorlevel 1 ( echo [FAIL] curand64_10.dll & exit /b 19 )

:step9
echo === [9/13] nvrtc64_120_0.dll (MSVC) ===
cl %MSVC_FLAGS% /LD "%SRC%\src\nvrtc\nvrtc.cpp" /Fo:"%OBJ%\\nvrtc.obj" /Fe:"%OUT%\nvrtc64_120_0.dll" /link /DEF:"%SRC%\src\nvrtc\nvrtc.def" /IMPLIB:"%OBJ%\nvrtc64_120_0.lib" "%OBJ%\cuda_a770_ptx.lib"
if errorlevel 1 ( echo [FAIL] nvrtc64_120_0.dll & exit /b 20 )
copy /Y "%OUT%\nvrtc64_120_0.dll" "%OUT%\nvrtc64_112_0.dll" >nul
copy /Y "%OUT%\nvrtc64_120_0.dll" "%OUT%\nvrtc64_120.dll" >nul

:step10
echo === [10/13] nvidia-smi.exe + cuda-a770-run.exe (MSVC) ===
cl %MSVC_FLAGS% "%SRC%\src\launcher\nvidia_smi.cpp" /Fo:"%OBJ%\\nvidia_smi.obj" /Fe:"%OUT%\nvidia-smi.exe"
if errorlevel 1 ( echo [FAIL] nvidia-smi.exe & exit /b 21 )
cl %MSVC_FLAGS% "%SRC%\src\launcher\cuda_a770_run.cpp" /Fo:"%OBJ%\\cuda_a770_run.obj" /Fe:"%OUT%\cuda-a770-run.exe"
if errorlevel 1 ( echo [FAIL] cuda-a770-run.exe & exit /b 22 )

:step11
echo === [11/13] cusparse64_12.dll (icpx -fsycl) ===
icpx %SYCL_FLAGS% -shared "%SRC%\src\cusparse\cusparse.cpp" -o "%OUT%\cusparse64_12.dll" -Xlinker /DEF:"%SRC%\src\cusparse\cusparse.def" -Xlinker /IMPLIB:"%OBJ%\cusparse64_12.lib" "%OBJ%\cuda_a770_core.lib" -lmkl_sycl_sparse_dll -lmkl_intel_lp64_dll -lmkl_sequential_dll -lmkl_core_dll
if errorlevel 1 ( echo [FAIL] cusparse64_12.dll & exit /b 23 )
copy /Y "%OUT%\cusparse64_12.dll" "%OUT%\cusparse64_11.dll" >nul

:step12
echo === [12/13] cusolver64_11.dll (icpx -fsycl) ===
icpx %SYCL_FLAGS% -shared "%SRC%\src\cusolver\cusolver.cpp" -o "%OUT%\cusolver64_11.dll" -Xlinker /DEF:"%SRC%\src\cusolver\cusolver.def" -Xlinker /IMPLIB:"%OBJ%\cusolver64_11.lib" "%OBJ%\cuda_a770_core.lib" -lmkl_sycl_lapack_dll -lmkl_sycl_blas_dll -lmkl_intel_lp64_dll -lmkl_sequential_dll -lmkl_core_dll
if errorlevel 1 ( echo [FAIL] cusolver64_11.dll & exit /b 24 )
copy /Y "%OUT%\cusolver64_11.dll" "%OUT%\cusolver64_10.dll" >nul

:step13
echo === [13/13] cufftw64_11.dll + nvJitLink_120_0.dll (MSVC) ===
cl %MSVC_FLAGS% /LD "%SRC%\src\cufft\cufftw.cpp" /Fo:"%OBJ%\\cufftw.obj" /Fe:"%OUT%\cufftw64_11.dll" /link /DEF:"%SRC%\src\cufft\cufftw.def" /IMPLIB:"%OBJ%\cufftw64_11.lib" "%OBJ%\cufft64_11.lib" "%OBJ%\cudart64_12.lib"
if errorlevel 1 ( echo [FAIL] cufftw64_11.dll & exit /b 25 )
cl %MSVC_FLAGS% /LD "%SRC%\src\nvjitlink\nvjitlink.cpp" /Fo:"%OBJ%\\nvjitlink.obj" /Fe:"%OUT%\nvJitLink_120_0.dll" /link /DEF:"%SRC%\src\nvjitlink\nvjitlink.def" /IMPLIB:"%OBJ%\nvJitLink_120_0.lib"
if errorlevel 1 ( echo [FAIL] nvJitLink_120_0.dll & exit /b 26 )
copy /Y "%OUT%\nvJitLink_120_0.dll" "%OUT%\nvJitLink_120.dll" >/dev/null

:step14
echo === [14/14] cuda_a770_layerb_l0.dll (MSVC native L0 fast launcher) ===
call "%SRC%\scripts\build_layerb_launcher.bat"
if errorlevel 1 ( echo [FAIL] cuda_a770_layerb_l0.dll & exit /b 26 )

echo === BUILD_ALL_OK ===
dir /B "%OUT%"
