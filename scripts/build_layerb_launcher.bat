@echo off
setlocal
for %%I in ("%~dp0..") do set "SRC=%%~fI"
if not defined CUDA_A770_BUILD_ROOT set "CUDA_A770_BUILD_ROOT=%SRC%\build"
set "OUT=%CUDA_A770_BUILD_ROOT%\bin\Release"
set "OBJ=%CUDA_A770_BUILD_ROOT%\obj_layerb"
set "L0_INC=C:\Program Files\LevelZeroSDK\1.33.1\include"
set "L0_LIB=C:\Program Files\LevelZeroSDK\1.33.1\lib\ze_loader.lib"

if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OBJ%" mkdir "%OBJ%"

call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 ( echo [FAIL] vcvars64 & exit /b 1 )

cl /nologo /LD /O2 /std:c++20 /EHsc /MD /DWIN32_LEAN_AND_MEAN /DNOMINMAX /DA770_LB_EXPORTS ^
   /I"%SRC%\include" /I"%L0_INC%" ^
   "%SRC%\src\layerb_launcher\layerb_l0.cpp" ^
   /Fo:"%OBJ%\layerb_l0.obj" /Fe:"%OUT%\cuda_a770_layerb_l0.dll" ^
   /link /IMPLIB:"%OBJ%\cuda_a770_layerb_l0.lib" "%L0_LIB%"
if errorlevel 1 ( echo [FAIL] cuda_a770_layerb_l0.dll & exit /b 2 )
echo [OK] cuda_a770_layerb_l0.dll built at %OUT%
exit /b 0
