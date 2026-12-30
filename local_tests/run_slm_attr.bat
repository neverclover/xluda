@echo off
setlocal
for %%I in ("%~dp0..") do set "SRC=%%~fI"
call "%~dp0build_slm_attr.bat"
if errorlevel 1 exit /b 1

set "GPU_LOCK=G:\xluda-esimd\gpu_lock.py"
if not exist "%GPU_LOCK%" (
    echo [FAIL] GPU lock script not found: %GPU_LOCK%
    exit /b 2
)
python "%GPU_LOCK%" --wait-timeout 1800 --cmd-timeout 300 -- python -u "%SRC%\local_tests\test_slm_attr.py"
exit /b %errorlevel%
