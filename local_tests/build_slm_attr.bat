@echo off
setlocal
for %%I in ("%~dp0..") do set "SRC=%%~fI"
set "CUDA_A770_BUILD_ROOT=%SRC%\build"
set "OUT=%CUDA_A770_BUILD_ROOT%\bin\Release"
set "OBJ=%CUDA_A770_BUILD_ROOT%\obj"
set "TEMP=%CUDA_A770_BUILD_ROOT%\tmp"
set "TMP=%TEMP%"
if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OBJ%" mkdir "%OBJ%"
if not exist "%TEMP%" mkdir "%TEMP%"

call "%SRC%\scripts\with_oneapi.bat" rem
if errorlevel 1 exit /b 1
set "MSVC_FLAGS=/nologo /O2 /std:c++20 /EHsc /MD /DWIN32_LEAN_AND_MEAN /DNOMINMAX"
set "SYCL_FLAGS=-fsycl -O2 -std=c++20 -Wno-ignored-attributes -DWIN32_LEAN_AND_MEAN -DNOMINMAX"
for %%D in (cuda_a770_ptx.dll) do (
    copy /Y "G:\cuda-a770-testbed\build\bin\Release\%%D" "%OUT%\%%D" >nul
    if errorlevel 1 exit /b 1
)
copy /Y "G:\cuda-a770-testbed\build\obj\cuda_a770_ptx.lib" "%OBJ%\cuda_a770_ptx.lib" >nul
if errorlevel 1 exit /b 1

pushd "%OBJ%"
icpx %SYCL_FLAGS% -I"%SRC%\include" -I"%L0_INC%" -DA770_CORE_EXPORTS -shared "%SRC%\src\common\l0_runtime.cpp" -o "%OUT%\cuda_a770_core.dll" -Xlinker /IMPLIB:"%OBJ%\cuda_a770_core.lib" "%L0_LIB%"
if errorlevel 1 exit /b 10
cl %MSVC_FLAGS% /I"%SRC%\include" /I"%L0_INC%" /LD "%SRC%\src\nvcuda\nvcuda.cpp" /Fo:"%OBJ%\nvcuda.obj" /Fe:"%OUT%\nvcuda.dll" /link /DEF:"%SRC%\src\nvcuda\nvcuda.def" /IMPLIB:"%OBJ%\nvcuda.lib" "%OBJ%\cuda_a770_core.lib" "%OBJ%\cuda_a770_ptx.lib"
if errorlevel 1 exit /b 13
cl %MSVC_FLAGS% /I"%SRC%\include" /I"%L0_INC%" /LD "%SRC%\src\cudart\cudart.cpp" /Fo:"%OBJ%\cudart.obj" /Fe:"%OUT%\cudart64_12.dll" /link /DEF:"%SRC%\src\cudart\cudart.def" /IMPLIB:"%OBJ%\cudart64_12.lib" "%OBJ%\cuda_a770_core.lib" "%OBJ%\nvcuda.lib" "%OBJ%\cuda_a770_ptx.lib"
if errorlevel 1 exit /b 14
copy /Y "%OUT%\cudart64_12.dll" "%OUT%\cudart64_110.dll" >nul
copy /Y "%OUT%\cudart64_12.dll" "%OUT%\cudart64_120.dll" >nul
copy /Y "%OUT%\cudart64_12.dll" "%OUT%\cudart64_13.dll" >nul
popd
echo === SLM_ATTR_BUILD_OK ===
