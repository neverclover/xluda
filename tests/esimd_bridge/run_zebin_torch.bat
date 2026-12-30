@echo off
setlocal
set "CUDA_A770_DISABLE=1"
set "TEMP=G:\xluda-esimd\tmp"
set "TMP=G:\xluda-esimd\tmp"
set "PATH=G:\cuda-a770-testbed\venvs\xpu-daily\Scripts;C:\ProgramData\miniconda3\envs\comfyui\Library\bin;C:\ProgramData\miniconda3\envs\comfyui\DLLs;G:\cuda-a770-testbed\venvs\xpu-daily\Lib\site-packages\torch\lib;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin;%PATH%"
if not exist "G:\xluda-esimd\tmp" mkdir "G:\xluda-esimd\tmp"
echo ================= MODE A: default (UR_L0_USE_IMMEDIATE_COMMANDLISTS unset) =================
set "UR_L0_USE_IMMEDIATE_COMMANDLISTS="
"G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe" -B "G:\xluda-esimd\worktrees\INTEG\tests\esimd_bridge\test_zebin_torch.py"
set "RC_A=%errorlevel%"
echo ================= MODE B: UR_L0_USE_IMMEDIATE_COMMANDLISTS=1 =================
set "UR_L0_USE_IMMEDIATE_COMMANDLISTS=1"
"G:\cuda-a770-testbed\venvs\xpu-daily\Scripts\python.exe" -B "G:\xluda-esimd\worktrees\INTEG\tests\esimd_bridge\test_zebin_torch.py"
set "RC_B=%errorlevel%"
echo MODE_A_RC=%RC_A% MODE_B_RC=%RC_B%
if "%RC_A%"=="0" if "%RC_B%"=="0" exit /b 0
exit /b 1
