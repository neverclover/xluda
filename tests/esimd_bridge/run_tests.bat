@echo off
setlocal
for %%I in ("%~dp0..\..") do set "ROOT=%%~fI"
if not defined BRIDGE_BIN_DIR set "BRIDGE_BIN_DIR=%ROOT%\build\bin\Release"
set "PATH=%BRIDGE_BIN_DIR%;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin\compiler;C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin;C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
set "TEMP=G:\xluda-esimd\tmp"
set "TMP=G:\xluda-esimd\tmp"
if not exist "G:\xluda-esimd\tmp" mkdir "G:\xluda-esimd\tmp"
python -B "%ROOT%\tests\esimd_bridge\test_esimd_bridge.py"
exit /b %errorlevel%
