@echo off
setlocal
for %%I in ("%~dp0..") do set "ROOT=%%~fI"
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 vs2022 --force >nul 2>&1
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\compiler;C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin;C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\dnnl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tbb\latest\bin;C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
set "TEMP=G:\xluda-esimd\tmp"
set "TMP=G:\xluda-esimd\tmp"


set "ABUILD=%ROOT%\build\aurex"
cmake -S "%ROOT%\third_party\aurex" -B "%ABUILD%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DCMAKE_CXX_COMPILER="C:/Program Files (x86)/Intel/oneAPI/compiler/latest/bin/icx-cl.exe" ^
  -DAUREX_BUILD_TESTS=OFF ^
  -DAUREX_BUILD_BENCH=OFF ^
  -DAUREX_BUILD_ONEDNN_BENCH=OFF ^
  -DAUREX_SYCL_AOT_DG2=ON ^
  -DAUREX_SYCL_NO_RDC=ON ^
  -DAUREX_SYCL_DEVICE_CODE_SPLIT=per_kernel ^
  -DAUREX_SYCL_MAX_PARALLEL_LINK_JOBS=6 ^
  -DAUREX_LEVEL_ZERO_ROOT="C:/Program Files/LevelZeroSDK/1.33.1"
if errorlevel 1 (
  echo [FAIL] aurex cmake configure
  exit /b 1
)
cmake --build "%ABUILD%" --target aurex --parallel 6
if errorlevel 1 (
  echo [FAIL] aurex build
  exit /b 2
)
echo AUREX_LIB_BUILD_OK
