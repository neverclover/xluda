<#
.SYNOPSIS
    Activates Intel oneAPI runtime libraries and the cuda-a770 shim bin directory
    in the current PowerShell session.

.EXAMPLE
    . .\scripts\cuda-a770-env.ps1
    . .\scripts\cuda-a770-env.ps1 -Trace -Fp64Mode fp32
#>
param(
    [string]$BinDir = "",
    [string]$SpoofName = "",
    [ValidateSet("", "emulate", "fp32")]
    [string]$Fp64Mode = "",
    [string]$CacheDir = "",
    [switch]$Trace,
    [switch]$DumpKernels,
    [switch]$Quiet
)

$ErrorActionPreference = "Stop"

$scriptRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Split-Path -Parent $scriptRoot

if ([string]::IsNullOrWhiteSpace($BinDir)) {
    $candidates = @(
        (Join-Path $repoRoot "build\bin"),
        (Join-Path $repoRoot "build\Release"),
        (Join-Path $repoRoot "build\RelWithDebInfo"),
        (Join-Path $repoRoot "build")
    )
    foreach ($c in $candidates) {
        if (Test-Path (Join-Path $c "nvml.dll")) {
            $BinDir = $c
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($BinDir)) {
        $BinDir = Join-Path $repoRoot "build\bin"
    }
}

$oneApiRoot = if ($env:ONEAPI_ROOT) { $env:ONEAPI_ROOT } else { "C:\Program Files (x86)\Intel\oneAPI" }

$oneApiBinDirs = @(
    (Join-Path $oneApiRoot "compiler\latest\bin"),
    (Join-Path $oneApiRoot "umf\latest\bin"),
    (Join-Path $oneApiRoot "tcm\latest\bin"),
    (Join-Path $oneApiRoot "mkl\latest\bin"),
    (Join-Path $oneApiRoot "dnnl\latest\bin"),
    (Join-Path $oneApiRoot "tbb\latest\bin"),
    (Join-Path $oneApiRoot "ocloc\latest\bin")
)

$prepend = @($BinDir) + ($oneApiBinDirs | Where-Object { Test-Path $_ })
$existing = @($env:PATH -split ";" | Where-Object { $_ -and ($prepend -notcontains $_) })
$env:PATH = ($prepend + $existing) -join ";"

# Level Zero SDK convenience env vars
if (Test-Path "C:\Program Files\LevelZeroSDK\1.33.1\include") {
    $env:L0_INC = "C:\Program Files\LevelZeroSDK\1.33.1\include"
    $env:L0_LIB = "C:\Program Files\LevelZeroSDK\1.33.1\lib\ze_loader.lib"
}

# Runtime defaults for Intel Arc A770 + Level Zero
$env:ZES_ENABLE_SYSMAN = "1"
$env:UR_L0_USE_IMMEDIATE_COMMANDLISTS = "1"

if (-not [string]::IsNullOrWhiteSpace($CacheDir)) {
    $env:CUDA_A770_CACHE_DIR = $CacheDir
} elseif (-not $env:CUDA_A770_CACHE_DIR) {
    $env:CUDA_A770_CACHE_DIR = Join-Path $env:LOCALAPPDATA "cuda-a770\cache\ptx"
}

if (-not [string]::IsNullOrWhiteSpace($SpoofName)) {
    $env:CUDA_A770_SPOOF_NAME = $SpoofName
}
if (-not [string]::IsNullOrWhiteSpace($Fp64Mode)) {
    $env:CUDA_A770_FP64_MODE = $Fp64Mode
}
if ($Trace) {
    $env:CUDA_A770_TRACE = "1"
}
if ($DumpKernels) {
    $env:CUDA_A770_DUMP_KERNELS = "1"
}

if (-not $Quiet) {
    Write-Host "[cuda-a770] Activated environment" -ForegroundColor Cyan
    Write-Host "  BinDir               = $BinDir"
    Write-Host "  oneAPI Root          = $oneApiRoot"
    Write-Host "  ZES_ENABLE_SYSMAN    = $env:ZES_ENABLE_SYSMAN"
    Write-Host "  UR_L0_IMMED_CMDLIST  = $env:UR_L0_USE_IMMEDIATE_COMMANDLISTS"
    Write-Host "  CUDA_A770_CACHE_DIR  = $env:CUDA_A770_CACHE_DIR"
    if ($env:CUDA_A770_SPOOF_NAME) { Write-Host "  CUDA_A770_SPOOF_NAME = $env:CUDA_A770_SPOOF_NAME" }
    if ($env:CUDA_A770_FP64_MODE)  { Write-Host "  CUDA_A770_FP64_MODE  = $env:CUDA_A770_FP64_MODE" }
}
