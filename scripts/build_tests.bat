@echo off
setlocal enabledelayedexpansion

for %%I in ("%~dp0..") do set "REPO=%%~fI"
if not defined CUDA_A770_BUILD_ROOT if defined CUDA_A770_TESTBED set "CUDA_A770_BUILD_ROOT=%CUDA_A770_TESTBED%\build"
if not defined CUDA_A770_BUILD_ROOT set "CUDA_A770_BUILD_ROOT=%REPO%\build"
set "SRC=%REPO%\tests\c_suite"
set "OUT=%CUDA_A770_BUILD_ROOT%\bin\Release"
set "OBJ=%CUDA_A770_BUILD_ROOT%\obj_tests"
set "INC=%REPO%\include"

if not exist "%OBJ%" mkdir "%OBJ%"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 ( echo [FAIL] vcvars64 & exit /b 1 )

set "FLAGS=/nologo /O2 /std:c++20 /EHsc /MD /DWIN32_LEAN_AND_MEAN /DNOMINMAX /I"%INC%""

set "OBJLIB=%CUDA_A770_BUILD_ROOT%\obj"
for %%T in (test_nvml test_driver_runtime test_ptx_suite test_cublas test_cudnn test_cufft_curand_nvrtc test_graph_replay) do (
    if exist "%SRC%\%%T.cpp" (
        echo === Compiling %%T ===
        cl %FLAGS% "%SRC%\%%T.cpp" /Fo:"%OBJ%\%%T.obj" /Fe:"%OUT%\%%T.exe"
        if errorlevel 1 ( echo [FAIL] %%T & exit /b 1 )
    )
)
if exist "%SRC%\test_cusparse.cpp" (
    echo === Compiling test_cusparse ===
    cl %FLAGS% "%SRC%\test_cusparse.cpp" /Fo:"%OBJ%\test_cusparse.obj" /Fe:"%OUT%\test_cusparse.exe" /link "%OBJLIB%\cusparse64_12.lib" "%OBJLIB%\cudart64_12.lib" "%OBJLIB%\cuda_a770_core.lib"
    if errorlevel 1 ( echo [FAIL] test_cusparse & exit /b 1 )
)
if exist "%SRC%\test_cusolver.cpp" (
    echo === Compiling test_cusolver ===
    cl %FLAGS% "%SRC%\test_cusolver.cpp" /Fo:"%OBJ%\test_cusolver.obj" /Fe:"%OUT%\test_cusolver.exe" /link "%OBJLIB%\cusolver64_11.lib" "%OBJLIB%\cudart64_12.lib" "%OBJLIB%\cuda_a770_core.lib"
    if errorlevel 1 ( echo [FAIL] test_cusolver & exit /b 1 )
)
if exist "%SRC%\test_cufftw_jitlink.cpp" (
    echo === Compiling test_cufftw_jitlink ===
    cl %FLAGS% "%SRC%\test_cufftw_jitlink.cpp" /Fo:"%OBJ%\test_cufftw_jitlink.obj" /Fe:"%OUT%\test_cufftw_jitlink.exe" /link "%OBJLIB%\cufft64_11.lib" "%OBJLIB%\cufftw64_11.lib" "%OBJLIB%\nvJitLink_120_0.lib" "%OBJLIB%\cudart64_12.lib" "%OBJLIB%\nvcuda.lib" "%OBJLIB%\cuda_a770_core.lib"
    if errorlevel 1 ( echo [FAIL] test_cufftw_jitlink & exit /b 1 )
)
echo === BUILD_TESTS_OK ===
