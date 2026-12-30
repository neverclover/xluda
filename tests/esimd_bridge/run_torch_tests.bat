@echo off
setlocal
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not defined BRIDGE_BIN_DIR set "BRIDGE_BIN_DIR=%ROOT%\build\bin_aot\Release"
set "PATH=%BRIDGE_BIN_DIR%;G:\cuda-a770-testbed\venvs\xpu-daily\Lib\site-packages\torch\lib;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\compiler;C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin;C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\dnnl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tbb\latest\bin;C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
set "TEMP=G:\xluda-esimd\tmp"
set "TMP=G:\xluda-esimd\tmp"
set "CUDA_A770_DISABLE=1"
if not exist "G:\xluda-esimd\tmp" mkdir "G:\xluda-esimd\tmp"
"G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe" -B "%ROOT%\tests\esimd_bridge\test_torch_bridge.py"
exit /b %errorlevel%
