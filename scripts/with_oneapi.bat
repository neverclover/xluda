@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 (
    echo ERROR: vcvars64 failed
    exit /b 1
)
call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" intel64 vs2022 --force >nul 2>&1
set "PATH=C:\Program Files (x86)\Intel\oneAPI\compiler\latest\bin;C:\Program Files (x86)\Intel\oneAPI\umf\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tcm\latest\bin;C:\Program Files (x86)\Intel\oneAPI\mkl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\dnnl\latest\bin;C:\Program Files (x86)\Intel\oneAPI\tbb\latest\bin;C:\Program Files (x86)\Intel\oneAPI\ocloc\latest\bin;%PATH%"
set "L0_INC=C:\Program Files\LevelZeroSDK\1.33.1\include"
set "L0_LIB=C:\Program Files\LevelZeroSDK\1.33.1\lib\ze_loader.lib"
%*
