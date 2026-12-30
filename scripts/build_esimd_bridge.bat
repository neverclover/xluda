@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 vs2022 --force >nul 2>&1
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\compiler;C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin;C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
set "TEMP=G:\xluda-esimd\tmp"
set "TMP=G:\xluda-esimd\tmp"


set "OUT=%ROOT%\build\bin\Release"
set "OBJ=%ROOT%\build\obj"
set "INC=%ROOT%\include"
set "L0_INC=C:\Program Files\LevelZeroSDK\1.33.1\include"
set "L0_LIB=C:\Program Files\LevelZeroSDK\1.33.1\lib\ze_loader.lib"
set "AUREX_INC=%ROOT%\third_party\aurex\include"
set "AUREX_LIB=%ROOT%\build\aurex\aurex.lib"

if not exist "%OUT%" mkdir "%OUT%"
if not exist "%OBJ%" mkdir "%OBJ%"

echo === [1/3] build cuda_a770_core.dll with new record_on_ring export ===
icpx -fsycl -O2 -std=c++20 -Wno-ignored-attributes -DWIN32_LEAN_AND_MEAN -DNOMINMAX -I"%INC%" -I"%L0_INC%" -DA770_CORE_EXPORTS -shared "%ROOT%\src\common\l0_runtime.cpp" -o "%OUT%\cuda_a770_core.dll" -Xlinker /IMPLIB:"%OBJ%\cuda_a770_core.lib" "%L0_LIB%"
if errorlevel 1 (
  echo [FAIL] cuda_a770_core.dll
  exit /b 11
)

echo === [2/3] copy unchanged dependency DLLs to local bin ===
copy /Y "G:\cuda-a770-testbed\build\bin\Release\cuda_a770_ptx.dll" "%OUT%\cuda_a770_ptx.dll" >nul

echo === [3/3] build cuda_a770_esimd.dll ===
icpx -fsycl -O2 -std=c++20 -Wno-ignored-attributes -DWIN32_LEAN_AND_MEAN -DNOMINMAX -DA770_ESIMD_BRIDGE_EXPORTS -I"%INC%" -I"%L0_INC%" -I"%AUREX_INC%" -shared "%ROOT%\src\esimd_bridge\esimd_bridge.cpp" -o "%OUT%\cuda_a770_esimd.dll" -Xlinker /IMPLIB:"%OBJ%\cuda_a770_esimd.lib" "%AUREX_LIB%" "%OBJ%\cuda_a770_core.lib" "%L0_LIB%"
if errorlevel 1 (
  echo [FAIL] cuda_a770_esimd.dll
  exit /b 12
)

echo BUILD_ESIMD_BRIDGE_OK
