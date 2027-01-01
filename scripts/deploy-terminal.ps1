<#
.SYNOPSIS
    Deploys cuda-a770 Layer A runtime binaries and zero-conflict CLI/PowerShell
    terminal integration into %LOCALAPPDATA%\cuda-a770.

.DESCRIPTION
    - Copies the 32 runtime DLLs/EXEs (no test_*.exe) into %LOCALAPPDATA%\cuda-a770\bin.
    - Mirrors test/python/include suite sources into the install root for self-contained tests.
    - Creates strictly ASCII-only .cmd wrappers in %LOCALAPPDATA%\cuda-a770\cli (zero DLLs).
    - Generates %LOCALAPPDATA%\cuda-a770\profile.ps1 for opt-in session activation
      (cuda-a770-on / cuda-a770-off / cuda-a770-status).
    - Adds ONLY %LOCALAPPDATA%\cuda-a770\cli to User PATH (never \bin).
    - Injects a cleanly delimited source block into PowerShell $PROFILE.
    - Never touches C:\Windows\System32 or existing ComfyUI/Conda environments.
#>
[CmdletBinding()]
param(
    [string]$SourceBinDir = "",
    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA "cuda-a770"),
    [string]$VenvPython = $(if ($env:CUDA_A770_PYTHON) { $env:CUDA_A770_PYTHON } else { "" }),
    [string]$CacheDir = $(if ($env:CUDA_A770_CACHE_DIR) { $env:CUDA_A770_CACHE_DIR } else { Join-Path $env:LOCALAPPDATA "cuda-a770\cache\ptx" }),
    [string]$HfHome = $(if ($env:HF_HOME) { $env:HF_HOME } else { Join-Path $env:LOCALAPPDATA "cuda-a770\hf_cache" }),
    [string]$OneApiRoot = "C:\Program Files (x86)\Intel\oneAPI",
    [string]$RepoRoot = "",
    [string]$TestbedRoot = $env:CUDA_A770_TESTBED,
    [switch]$VerifyReleaseManifest,
    [string]$ReleaseManifestPath = "",
    [switch]$NoUserEnvChanges
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $RepoRoot) { $RepoRoot = Split-Path -Parent $scriptDir }
if (-not $VenvPython) { $VenvPython = Join-Path $RepoRoot ".venv\Scripts\python.exe" }

if (-not $TestbedRoot) { $TestbedRoot = $env:CUDA_A770_TESTBED }
if (-not $SourceBinDir) {
    if ($env:CUDA_A770_BUILD_ROOT) {
        $SourceBinDir = Join-Path $env:CUDA_A770_BUILD_ROOT "bin\Release"
    } elseif ($TestbedRoot) {
        $SourceBinDir = Join-Path $TestbedRoot "build\bin\Release"
    } else {
        $SourceBinDir = Join-Path $RepoRoot "build\bin\Release"
    }
}
$SourceBinDir = [System.IO.Path]::GetFullPath($SourceBinDir).TrimEnd('\')
if (-not $TestbedRoot -and ($SourceBinDir -match '(?i)\\build\\bin\\Release$')) {
    $SourceDirObj = Get-Item -LiteralPath $SourceBinDir
    if ($SourceDirObj.Parent -and $SourceDirObj.Parent.Parent -and $SourceDirObj.Parent.Parent.Parent) {
        $TestbedRoot = $SourceDirObj.Parent.Parent.Parent.FullName
    }
}
if ($TestbedRoot) { $TestbedRoot = $TestbedRoot.TrimEnd('\') }

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$uninstallSource = Join-Path $scriptDir "uninstall-terminal.ps1"

$binDir = Join-Path $InstallRoot "bin"
$cliDir = Join-Path $InstallRoot "cli"
$profileSnippetPath = Join-Path $InstallRoot "profile.ps1"
$uninstallDest = Join-Path $InstallRoot "uninstall.ps1"

$runtimeFiles = @(
    "cuda_a770_core.dll",
    "cuda_a770_ptx.dll",
    "nvml.dll",
    "nvcuda.dll",
    "cudart64_12.dll",
    "cudart64_110.dll",
    "cudart64_120.dll",
    "cudart64_13.dll",
    "cublas64_12.dll",
    "cublas64_11.dll",
    "cublas64_13.dll",
    "cublasLt64_12.dll",
    "cublasLt64_11.dll",
    "cublasLt64_13.dll",
    "cudnn64_9.dll",
    "cudnn64_8.dll",
    "cufft64_11.dll",
    "cufft64_10.dll",
    "cufft64_12.dll",
    "cufftw64_11.dll",
    "curand64_10.dll",
    "cusparse64_12.dll",
    "cusparse64_11.dll",
    "cusolver64_11.dll",
    "cusolver64_10.dll",
    "nvrtc64_120_0.dll",
    "nvrtc64_112_0.dll",
    "nvrtc64_120.dll",
    "nvJitLink_120_0.dll",
    "nvJitLink_120.dll",
    "nvidia-smi.exe",
    "cuda-a770-run.exe",
    "cuda_a770_layerb_l0.dll"
)
$optionalRuntimeFiles = @(
    "cuda_a770_esimd.dll"
)

if (-not (Test-Path $SourceBinDir)) {
    throw "Source bin directory not found: $SourceBinDir"
}

if ($VerifyReleaseManifest) {
    $guardScript = Join-Path $scriptDir "release_manifest_guard.ps1"
    if (-not (Test-Path -LiteralPath $guardScript -PathType Leaf)) {
        throw "release_manifest_guard.ps1 not found next to deploy-terminal.ps1: $guardScript"
    }
    if ($ReleaseManifestPath) {
        $guardManifestDir = Split-Path -Parent ([System.IO.Path]::GetFullPath($ReleaseManifestPath))
    } elseif ([System.IO.Path]::GetFileName($SourceBinDir) -ieq 'bin') {
        $guardManifestDir = Split-Path -Parent $SourceBinDir
    } else {
        $guardManifestDir = $SourceBinDir
    }
    $guardOut = & powershell.exe -NoProfile -ExecutionPolicy Bypass -File $guardScript -BundleDir $guardManifestDir
    $guardRc = $LASTEXITCODE
    foreach ($line in $guardOut) { Write-Host "[deploy][manifest] $line" }
    if ($guardRc -ne 0) {
        throw "Release manifest verification failed (rc=$guardRc) for bundle $guardManifestDir. Refusing to write to $InstallRoot."
    }
}

New-Item -ItemType Directory -Force -Path $binDir | Out-Null
New-Item -ItemType Directory -Force -Path $cliDir | Out-Null

# 1. Copy runtime binaries (exclude test_*.exe)
$copiedCount = 0
foreach ($f in $runtimeFiles) {
    $src = Join-Path $SourceBinDir $f
    if (-not (Test-Path $src)) {
        throw "Required runtime binary missing: $src"
    }
    Copy-Item -Path $src -Destination (Join-Path $binDir $f) -Force
    $copiedCount++
}
foreach ($f in $optionalRuntimeFiles) {
    $src = Join-Path $SourceBinDir $f
    if (Test-Path -LiteralPath $src) {
        Copy-Item -LiteralPath $src -Destination (Join-Path $binDir $f) -Force
        $copiedCount++
    }
}
Write-Host "[deploy] Copied $copiedCount runtime binaries to $binDir" -ForegroundColor Cyan

$extraRedistCount = 0
foreach ($dll in Get-ChildItem -LiteralPath $SourceBinDir -Filter *.dll -File) {
    $n = $dll.Name
    if (($runtimeFiles -contains $n) -or ($optionalRuntimeFiles -contains $n) -or ($n -like 'test_*')) { continue }
    Copy-Item -LiteralPath $dll.FullName -Destination (Join-Path $binDir $n) -Force
    $extraRedistCount++
}
if ($extraRedistCount -gt 0) {
    Write-Host "[deploy] Copied $extraRedistCount bundled extra/redist DLLs to $binDir" -ForegroundColor Cyan
}

$bundleRootForTools = Split-Path -Parent $SourceBinDir
$doctorBundleDir = Join-Path $bundleRootForTools "tools"
if (Test-Path -LiteralPath (Join-Path $doctorBundleDir "xluda_doctor.py") -PathType Leaf) {
    $doctorDestDir = Join-Path $InstallRoot "tools"
    New-Item -ItemType Directory -Force -Path $doctorDestDir | Out-Null
    foreach ($df in @("xluda_doctor.py", "xluda-doctor.cmd", "doctor_exports.json")) {
        $ds = Join-Path $doctorBundleDir $df
        if (Test-Path -LiteralPath $ds -PathType Leaf) {
            Copy-Item -LiteralPath $ds -Destination (Join-Path $doctorDestDir $df) -Force
        }
    }
    $noticeSrc = Join-Path $bundleRootForTools "COMPATIBILITY_BOUNDARIES.md"
    if (Test-Path -LiteralPath $noticeSrc -PathType Leaf) {
        Copy-Item -LiteralPath $noticeSrc -Destination (Join-Path $InstallRoot "COMPATIBILITY_BOUNDARIES.md") -Force
    }
    Write-Host "[deploy] Installed bundled xluda-doctor and boundary notice into $InstallRoot" -ForegroundColor Cyan
}

$bundleRootForLic = Split-Path -Parent $SourceBinDir
$licBundleDir = Join-Path $bundleRootForLic "licenses"
if (Test-Path -LiteralPath $licBundleDir -PathType Container) {
    $licDest = Join-Path $InstallRoot "licenses"
    New-Item -ItemType Directory -Force -Path $licDest | Out-Null
    Copy-Item -Path (Join-Path $licBundleDir "*") -Destination $licDest -Recurse -Force
}
$rmanBundle = Join-Path $bundleRootForLic "redist_manifest.json"
if (Test-Path -LiteralPath $rmanBundle -PathType Leaf) {
    Copy-Item -LiteralPath $rmanBundle -Destination (Join-Path $InstallRoot "redist_manifest.json") -Force
}

# 1b. Mirror suite sources into InstallRoot so cuda-a770-test works even if source checkout moves
foreach ($sub in @("tests", "python", "include")) {
    $srcSub = Join-Path $RepoRoot $sub
    if (Test-Path -LiteralPath $srcSub) {
        $dstSub = Join-Path $InstallRoot $sub
        New-Item -ItemType Directory -Force -Path $dstSub | Out-Null
        $srcSubFull = [System.IO.Path]::GetFullPath($srcSub).TrimEnd('\')
        Get-ChildItem -LiteralPath $srcSub -Recurse -File | Where-Object {
            $_.FullName -notmatch '[\\/]__pycache__[\\/]' -and $_.Extension -ne '.pyc'
        } | ForEach-Object {
            $rel = $_.FullName.Substring($srcSubFull.Length).TrimStart('\')
            $destFile = Join-Path $dstSub $rel
            $destDir = Split-Path -Parent $destFile
            if (-not (Test-Path -LiteralPath $destDir)) {
                New-Item -ItemType Directory -Force -Path $destDir | Out-Null
            }
            Copy-Item -LiteralPath $_.FullName -Destination $destFile -Force
        }
    }
}
$installScriptsDir = Join-Path $InstallRoot "scripts"
New-Item -ItemType Directory -Force -Path $installScriptsDir | Out-Null
foreach ($sName in @("deploy-terminal.ps1", "uninstall-terminal.ps1", "build_layerb_launcher.bat", "build_esimd_kernels.py", "prewarm_blender_cycles_cache.py")) {
    $sPath = Join-Path $scriptDir $sName
    if (Test-Path -LiteralPath $sPath) {
        Copy-Item -LiteralPath $sPath -Destination (Join-Path $installScriptsDir $sName) -Force
    }
}
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
if ($TestbedRoot) {
    [System.IO.File]::WriteAllText((Join-Path $InstallRoot "testbed.txt"), $TestbedRoot, $utf8NoBom)
}

# Ensure no stray DLLs live in cliDir
Get-ChildItem -Path $cliDir -Filter "*.dll" -ErrorAction SilentlyContinue | Remove-Item -Force

# Prepare paths
$venvScripts = Split-Path -Parent $VenvPython
if ([string]::IsNullOrWhiteSpace($venvScripts)) { $venvScripts = $binDir }
$oneApiSubdirs = @(
    "compiler\latest\bin",
    "umf\latest\bin",
    "tcm\latest\bin",
    "mkl\latest\bin",
    "dnnl\latest\bin",
    "tbb\latest\bin",
    "ocloc\latest\bin"
)
$oneApiBinDirs = @()
foreach ($sub in $oneApiSubdirs) {
    $p = Join-Path $OneApiRoot $sub
    if (Test-Path $p) {
        $oneApiBinDirs += $p
    }
}
$oneApiPathTail = $oneApiBinDirs -join ";"

# 2. Generate strictly ASCII-only .cmd wrappers in cliDir
$ascii = [System.Text.Encoding]::ASCII

$nvidiaSmiCmd = @"
@echo off
"$binDir\cuda-a770-run.exe" -- "$binDir\nvidia-smi.exe" %*
exit /b %ERRORLEVEL%
"@
[System.IO.File]::WriteAllText((Join-Path $cliDir "nvidia-smi.cmd"), ($nvidiaSmiCmd -replace "`r?`n", "`r`n") + "`r`n", $ascii)

$runCmd = @"
@echo off
"$binDir\cuda-a770-run.exe" %*
exit /b %ERRORLEVEL%
"@
[System.IO.File]::WriteAllText((Join-Path $cliDir "cuda-a770-run.cmd"), ($runCmd -replace "`r?`n", "`r`n") + "`r`n", $ascii)

$pythonCmd = @"
@echo off
setlocal
set "CUDA_A770_BIN_DIR=$binDir"
set "CUDA_A770_TESTBED=$TestbedRoot"
set "CUDA_A770_AUTO_ENABLE=1"
set "CUDA_A770_DISABLE=0"
if not defined CUDA_A770_CACHE_DIR set "CUDA_A770_CACHE_DIR=$CacheDir"
set "ZES_ENABLE_SYSMAN=1"
set "UR_L0_USE_IMMEDIATE_COMMANDLISTS=1"
set "PYTHONUTF8=1"
if not defined HF_HOME set "HF_HOME=$HfHome"
if defined PYTHONPATH (set "PYTHONPATH=$InstallRoot\python;%PYTHONPATH%") else (set "PYTHONPATH=$InstallRoot\python")
set "PATH=$binDir;%PATH%;$oneApiPathTail"
if exist "$binDir\ocloc64.dll" set "OCLOC_PATH=$binDir\ocloc64.dll"
"$VenvPython" -X utf8 %*
exit /b %ERRORLEVEL%
"@
[System.IO.File]::WriteAllText((Join-Path $cliDir "cuda-a770-python.cmd"), ($pythonCmd -replace "`r?`n", "`r`n") + "`r`n", $ascii)

$shellCmd = @"
@echo off
set "CUDA_A770_BIN_DIR=$binDir"
set "CUDA_A770_AUTO_ENABLE=1"
set "CUDA_A770_DISABLE=0"
if not defined CUDA_A770_CACHE_DIR set "CUDA_A770_CACHE_DIR=$CacheDir"
set "ZES_ENABLE_SYSMAN=1"
set "UR_L0_USE_IMMEDIATE_COMMANDLISTS=1"
set "PYTHONUTF8=1"
if not defined HF_HOME set "HF_HOME=$HfHome"
set "PATH=$venvScripts;$binDir;%PATH%;$oneApiPathTail"
if exist "$binDir\ocloc64.dll" set "OCLOC_PATH=$binDir\ocloc64.dll"
prompt [cuda-a770] `$P`$G
echo [cuda-a770] Interactive shell active (Intel Arc A770).
echo   BinDir  : $binDir
echo   Python  : $VenvPython
echo   Commands: nvidia-smi, python, cuda-a770-run, cuda-a770-uninstall
echo   Type 'exit' to leave this shell.
cmd.exe /K
"@
[System.IO.File]::WriteAllText((Join-Path $cliDir "cuda-a770-shell.cmd"), ($shellCmd -replace "`r?`n", "`r`n") + "`r`n", $ascii)

$uninstallCmd = @"
@echo off
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "$uninstallDest" %*
exit /b %ERRORLEVEL%
"@
[System.IO.File]::WriteAllText((Join-Path $cliDir "cuda-a770-uninstall.cmd"), ($uninstallCmd -replace "`r?`n", "`r`n") + "`r`n", $ascii)

$testSuiteScript = Join-Path $InstallRoot "tests\compat_suite\run_compat_suite.py"
$testCmd = @"
@echo off
call "%~dp0cuda-a770-python.cmd" "$testSuiteScript" --install-root "$InstallRoot" %*
exit /b %ERRORLEVEL%
"@
[System.IO.File]::WriteAllText((Join-Path $cliDir "cuda-a770-test.cmd"), ($testCmd -replace "`r?`n", "`r`n") + "`r`n", $ascii)

Write-Host "[deploy] Generated 6 ASCII .cmd wrappers in $cliDir" -ForegroundColor Cyan

# 3. Generate profile.ps1 (fast load, zero GPU calls on startup)
$oneApiArrayLiteral = ($oneApiBinDirs | ForEach-Object { "    '$_'" }) -join ",`r`n"

$profilePs1 = @"
# Auto-generated by cuda-a770 deploy-terminal.ps1
# Provides opt-in per-session toggles: cuda-a770-on, cuda-a770-off, cuda-a770-status

`$script:_CUDA_A770_ROOT = '$InstallRoot'
`$script:_CUDA_A770_BIN  = '$binDir'
`$script:_CUDA_A770_TESTBED = '$TestbedRoot'
`$script:_CUDA_A770_CLI  = '$cliDir'
`$script:_CUDA_A770_VENV_SCRIPTS = '$venvScripts'
`$script:_CUDA_A770_VENV_PYTHON  = '$VenvPython'
`$script:_CUDA_A770_CACHE_DIR    = '$CacheDir'
`$script:_CUDA_A770_HF_HOME      = '$HfHome'
`$script:_CUDA_A770_ONEAPI_DIRS  = @(
$oneApiArrayLiteral
)
`$script:_CUDA_A770_ENV_KEYS = @(
    'CUDA_A770_BIN_DIR',
    'CUDA_A770_TESTBED',
    'CUDA_A770_AUTO_ENABLE',
    'CUDA_A770_DISABLE',
    'CUDA_A770_CACHE_DIR',
    'CUDA_A770_SPOOF_NAME',
    'CUDA_A770_COMPUTE_CAP',
    'CUDA_A770_FP64_MODE',
    'CUDA_A770_TRACE',
    'ZES_ENABLE_SYSMAN',
    'UR_L0_USE_IMMEDIATE_COMMANDLISTS',
    'PYTHONUTF8',
    'HF_HOME',
    'OCLOC_PATH'
)

function global:cuda-a770-on {
    param(
        [string]`$SpoofName = '',
        [string]`$ComputeCap = '',
        [ValidateSet('', 'emulate', 'fp32')]
        [string]`$Fp64Mode = '',
        [switch]`$Trace,
        [switch]`$NoVenv,
        [switch]`$Quiet
    )

    if (-not `$global:_CUDA_A770_SAVED) {
        `$savedEnv = @{}
        foreach (`$k in `$script:_CUDA_A770_ENV_KEYS) {
            `$savedEnv[`$k] = [Environment]::GetEnvironmentVariable(`$k, 'Process')
        }
        `$global:_CUDA_A770_SAVED = @{
            Path   = `$env:PATH
            Env    = `$savedEnv
            Prompt = (Get-Item function:prompt -ErrorAction SilentlyContinue).ScriptBlock
        }
    }

    `$prepend = @()
    if (-not `$NoVenv -and (Test-Path `$script:_CUDA_A770_VENV_SCRIPTS)) {
        `$prepend += `$script:_CUDA_A770_VENV_SCRIPTS
    }
    `$prepend += `$script:_CUDA_A770_BIN

    `$tail = @(`$script:_CUDA_A770_ONEAPI_DIRS | Where-Object { Test-Path `$_ })

    `$excludeSet = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)
    foreach (`$d in (`$prepend + `$tail)) {
        [void]`$excludeSet.Add(`$d.TrimEnd('\'))
    }

    `$existing = @(`$env:PATH -split ';' | Where-Object { `$_ -and (-not `$excludeSet.Contains(`$_.TrimEnd('\'))) })
    `$env:PATH = (`$prepend + `$existing + `$tail) -join ';'

    `$env:CUDA_A770_BIN_DIR = `$script:_CUDA_A770_BIN
    if (`$script:_CUDA_A770_TESTBED) { `$env:CUDA_A770_TESTBED = `$script:_CUDA_A770_TESTBED }
    `$env:CUDA_A770_AUTO_ENABLE = '1'
    [Environment]::SetEnvironmentVariable('CUDA_A770_DISABLE', `$null, 'Process')
    if (-not `$env:CUDA_A770_CACHE_DIR) {
        `$env:CUDA_A770_CACHE_DIR = `$script:_CUDA_A770_CACHE_DIR
    }
    `$env:ZES_ENABLE_SYSMAN = '1'
    `$env:UR_L0_USE_IMMEDIATE_COMMANDLISTS = '1'
    `$env:PYTHONUTF8 = '1'
    if (-not `$env:HF_HOME) {
        `$env:HF_HOME = `$script:_CUDA_A770_HF_HOME
    }
    `$bundledOcloc = Join-Path `$script:_CUDA_A770_BIN 'ocloc64.dll'
    if (Test-Path -LiteralPath `$bundledOcloc -PathType Leaf) {
        `$env:OCLOC_PATH = `$bundledOcloc
    }

    if (`$SpoofName)  { `$env:CUDA_A770_SPOOF_NAME = `$SpoofName }
    if (`$ComputeCap) { `$env:CUDA_A770_COMPUTE_CAP = `$ComputeCap }
    if (`$Fp64Mode)   { `$env:CUDA_A770_FP64_MODE = `$Fp64Mode }
    if (`$Trace)      { `$env:CUDA_A770_TRACE = '1' }

    if (-not `$global:_CUDA_A770_PROMPT_SET) {
        `$origPrompt = `$global:_CUDA_A770_SAVED.Prompt
        `$global:_CUDA_A770_PROMPT_SET = `$true
        function global:prompt {
            if (`$origPrompt) {
                "[cuda-a770] " + (& `$origPrompt)
            } else {
                "[cuda-a770] PS `$(`$executionContext.SessionState.Path.CurrentLocation)> "
            }
        }
    }

    if (-not `$Quiet) {
        Write-Host '[cuda-a770] Session activated (current PowerShell window only).' -ForegroundColor Cyan
        Write-Host "  BinDir : `$(`$script:_CUDA_A770_BIN)"
        if (-not `$NoVenv) { Write-Host "  Python : `$(`$script:_CUDA_A770_VENV_PYTHON)" }
        Write-Host "  Off    : cuda-a770-off"
    }
}

function global:cuda-a770-off {
    param([switch]`$Quiet)

    if (-not `$global:_CUDA_A770_SAVED) {
        if (-not `$Quiet) {
            Write-Host '[cuda-a770] Session is not active.' -ForegroundColor Yellow
        }
        return
    }

    `$saved = `$global:_CUDA_A770_SAVED
    `$env:PATH = `$saved.Path
    foreach (`$k in `$saved.Env.Keys) {
        [Environment]::SetEnvironmentVariable(`$k, `$saved.Env[`$k], 'Process')
    }

    if (`$saved.Prompt) {
        Set-Item -Path function:global:prompt -Value `$saved.Prompt
    } else {
        Remove-Item -Path function:global:prompt -ErrorAction SilentlyContinue
    }

    [Environment]::SetEnvironmentVariable('CUDA_A770_DISABLE', '1', 'Process')
    Remove-Variable -Name _CUDA_A770_SAVED -Scope Global -ErrorAction SilentlyContinue
    Remove-Variable -Name _CUDA_A770_PROMPT_SET -Scope Global -ErrorAction SilentlyContinue

    if (-not `$Quiet) {
        Write-Host '[cuda-a770] Session deactivated; PATH/env restored and child Python autoload disabled (CUDA_A770_DISABLE=1).' -ForegroundColor Green
    }
}

function global:cuda-a770-status {
    param([switch]`$LiveProbes)
    `$active = [bool]`$global:_CUDA_A770_SAVED
    Write-Host "Session Active    : `$(if (`$active) { 'ON' } else { 'OFF' })"
    Write-Host "BinDir            : `$(`$script:_CUDA_A770_BIN) (exists: `$(Test-Path `$script:_CUDA_A770_BIN))"
    Write-Host "CliDir            : `$(`$script:_CUDA_A770_CLI) (exists: `$(Test-Path `$script:_CUDA_A770_CLI))"
    Write-Host "xpu-daily Python  : `$(`$script:_CUDA_A770_VENV_PYTHON) (exists: `$(Test-Path `$script:_CUDA_A770_VENV_PYTHON))"
    Write-Host "System32 nvcuda   : `$(Test-Path 'C:\Windows\System32\nvcuda.dll') (expected: False)"
    foreach (`$k in `$script:_CUDA_A770_ENV_KEYS) {
        `$v = [Environment]::GetEnvironmentVariable(`$k, 'Process')
        if (`$null -ne `$v -and `$v -ne '') {
            if (`$k -match 'KEY|TOKEN|SECRET') { `$v = '<masked>' }
            Write-Host "  `$k = `$v"
        }
    }

    # P0.5: Active Routing & Workarounds panel (bounded subprocess: 8s cached / 30s live probes, never throws).
    try {
        if (Test-Path `$script:_CUDA_A770_VENV_PYTHON) {
            `$pyLines = @(
                "import json, os, sys",
                "os.environ['CUDA_A770_DISABLE'] = '1'",
                "os.environ.pop('CUDA_A770_AUTO_ENABLE', None)",
                "res = {}",
                "try:",
                "    from cuda_a770.shims import esimd_l0",
                "    st = esimd_l0.get_stats()",
                "    res['esimd'] = {'enabled': st.get('enabled'), 'native_available': st.get('native_available'), 'registered_specs': st.get('registered_specs'), 'native_loaded': st.get('kernels_native_loaded'), 'native_launches': st.get('launches_native_total'), 'python_launches': st.get('launches_python_total'), 'fallbacks': st.get('fallback_reasons', {}), 'native_disabled_stems': st.get('native_disabled_stems', [])}",
                "except Exception as e:",
                "    res['esimd_error'] = type(e).__name__",
                "try:",
                "    from cuda_a770._workaround_probes import collect_status_snapshot",
                "    live = os.environ.get('CUDA_A770_STATUS_LIVE_PROBES', '0') == '1'",
                "    res['workarounds_info'] = collect_status_snapshot(run_probes=live)",
                "except Exception as e:",
                "    res['wa_error'] = type(e).__name__",
                "print('XLUDA_PANEL_JSON=' + json.dumps(res, sort_keys=True))"
            )
            `$pyScript = (`$pyLines) -join [Environment]::NewLine
            `$psi = New-Object System.Diagnostics.ProcessStartInfo
            `$psi.FileName = `$script:_CUDA_A770_VENV_PYTHON
            `$psi.Arguments = '-B -X utf8 -c "' + `$pyScript + '"'
            `$psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
            `$psi.UseShellExecute = `$false
            `$psi.RedirectStandardOutput = `$true
            `$psi.RedirectStandardError = `$false
            `$psi.CreateNoWindow = `$true
            `$psi.EnvironmentVariables['PYTHONWARNINGS'] = 'ignore'
            `$psi.EnvironmentVariables['PYTHONIOENCODING'] = 'utf-8'
            `$psi.EnvironmentVariables['PYTHONDONTWRITEBYTECODE'] = '1'
            `$psi.EnvironmentVariables['PYTHONPATH'] = (Join-Path `$script:_CUDA_A770_ROOT 'python')
            if (`$LiveProbes) { `$psi.EnvironmentVariables['CUDA_A770_STATUS_LIVE_PROBES'] = '1' }
            `$proc = New-Object System.Diagnostics.Process
            `$proc.StartInfo = `$psi
            `$null = `$proc.Start()
            `$timeoutMs = 8000
            if (`$LiveProbes) { `$timeoutMs = 30000 }
            `$outTask = `$proc.StandardOutput.ReadToEndAsync()
            if (`$proc.WaitForExit(`$timeoutMs)) {
                `$out = `$outTask.Result
                foreach (`$line in (`$out -split '\r?\n')) {
                    if (`$line.StartsWith('XLUDA_PANEL_JSON=')) {
                        `$j = `$line.Substring(17) | ConvertFrom-Json
                        Write-Host "Active Routing & Workarounds:"
                        if (`$j.esimd) {
                            Write-Host "  ESIMD Layer B    : enabled=`$(`$j.esimd.enabled) native_dll=`$(`$j.esimd.native_available) specs=`$(`$j.esimd.registered_specs) native_loaded=`$(`$j.esimd.native_loaded)"
                            Write-Host "  ESIMD Launches   : native=`$(`$j.esimd.native_launches) python_l0=`$(`$j.esimd.python_launches)"
                        }
                        if (`$j.esimd_error) { Write-Host "  ESIMD Stats Error: `$(`$j.esimd_error)" }
                        if (`$j.workarounds_info) {
                            `$wi = `$j.workarounds_info
                            Write-Host "  Workaround Mode  : live_probes=`$(`$LiveProbes.IsPresent) cache_dir=`$(`$wi.cache_dir)"
                            foreach (`$w in `$wi.workarounds) {
                                Write-Host "  WA `$(`$w.id.PadRight(30)) : state=`$(`$w.state) reason=`$(`$w.reason) tier=`$(`$w.tier)"
                            }
                            if (`$wi.warnings -and `$wi.warnings.Count -gt 0) { Write-Host "  WA Warnings      : `$(`$wi.warnings -join ', ')" }
                        }
                        break
                    }
                }
            } else {
                try { `$proc.Kill() } catch {}
                Write-Host ("Active Routing & Workarounds: (query timed out after {0}s; use -LiveProbes or check python env)" -f (`$timeoutMs / 1000))
            }
            `$proc.Dispose()
        }
    } catch {
        Write-Host "Active Routing & Workarounds: (panel query unavailable: `$(`$_.Exception.GetType().Name))"
    }
}
"@

[System.IO.File]::WriteAllText($profileSnippetPath, $profilePs1, $utf8NoBom)
Write-Host "[deploy] Wrote $profileSnippetPath" -ForegroundColor Cyan

# 4. Copy uninstall script
if (Test-Path $uninstallSource) {
    Copy-Item -Path $uninstallSource -Destination $uninstallDest -Force
    Write-Host "[deploy] Copied uninstall script to $uninstallDest" -ForegroundColor Cyan
} else {
    Write-Warning "Uninstall script not found at $uninstallSource"
}

if (-not $NoUserEnvChanges) {
# 5. Update User PATH idempotently (ONLY cliDir, NEVER binDir)
$normCli = $cliDir.TrimEnd('\')
$normBin = $binDir.TrimEnd('\')
$rawUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$parts = @()
if ($rawUserPath) {
    $parts = @($rawUserPath -split ";" | Where-Object { $_ -and $_.Trim() -ne "" })
}

$filtered = @()
$hasCli = $false
$removedBin = $false
foreach ($entry in $parts) {
    $trimmed = $entry.Trim().TrimEnd('\')
    if ($trimmed.Equals($normBin, [System.StringComparison]::OrdinalIgnoreCase)) {
        $removedBin = $true
        continue
    }
    if ($trimmed.Equals($normCli, [System.StringComparison]::OrdinalIgnoreCase)) {
        if (-not $hasCli) {
            $filtered += $cliDir
            $hasCli = $true
        }
        continue
    }
    $filtered += $entry.Trim()
}

if (-not $hasCli) {
    $filtered += $cliDir
}

$newUserPath = $filtered -join ";"
if ($newUserPath -ne $rawUserPath) {
    [Environment]::SetEnvironmentVariable("Path", $newUserPath, "User")
    Write-Host "[deploy] Updated User PATH with $cliDir (removedBin=$removedBin)" -ForegroundColor Cyan
} else {
    Write-Host "[deploy] User PATH already contains $cliDir" -ForegroundColor Green
}

# Broadcast WM_SETTINGCHANGE so new terminals pick up User PATH immediately
try {
    $sig = @"
[DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Auto)]
public static extern IntPtr SendMessageTimeout(
    IntPtr hWnd, uint Msg, UIntPtr wParam, string lParam,
    uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);
"@
    $win32 = Add-Type -MemberDefinition $sig -Name "Win32EnvBroadcast" -Namespace "CudaA770" -PassThru -ErrorAction SilentlyContinue
    if ($win32) {
        [UIntPtr]$res = [UIntPtr]::Zero
        [void]$win32::SendMessageTimeout([IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, "Environment", 0x0002, 5000, [ref]$res)
    }
} catch {
    Write-Warning "WM_SETTINGCHANGE broadcast skipped: $_"
}

# 6. Inject cleanly delimited block into PowerShell $PROFILE
$beginMarker = "# >>> cuda-a770 >>>"
$endMarker = "# <<< cuda-a770 <<<"
$block = @"
$beginMarker
if (Test-Path "`$env:LOCALAPPDATA\cuda-a770\profile.ps1") { . "`$env:LOCALAPPDATA\cuda-a770\profile.ps1" }
$endMarker
"@

$targetProfiles = @(
    (Join-Path $env:USERPROFILE "Documents\WindowsPowerShell\Microsoft.PowerShell_profile.ps1")
)
$pwshProfile = Join-Path $env:USERPROFILE "Documents\PowerShell\Microsoft.PowerShell_profile.ps1"
$pwshParent = Split-Path -Parent $pwshProfile
if ((Get-Command pwsh -ErrorAction SilentlyContinue) -or (Test-Path $pwshParent)) {
    $targetProfiles += $pwshProfile
}

$pattern = "(?s)# >>> cuda-a770 >>>.*?# <<< cuda-a770 <<<"
foreach ($prof in $targetProfiles) {
    $parent = Split-Path -Parent $prof
    if (-not (Test-Path $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    $content = ""
    if (Test-Path $prof) {
        $content = [System.IO.File]::ReadAllText($prof)
    }
    if ($content -match $pattern) {
        $updated = [regex]::Replace($content, $pattern, $block)
    } elseif ($content.Length -gt 0) {
        $sep = if ($content.EndsWith("`n")) { "`r`n" } else { "`r`n`r`n" }
        $updated = $content + $sep + $block + "`r`n"
    } else {
        $updated = $block + "`r`n"
    }
    [System.IO.File]::WriteAllText($prof, $updated, $utf8NoBom)
    Write-Host "[deploy] Updated PowerShell profile: $prof" -ForegroundColor Cyan
}

} # end if (-not $NoUserEnvChanges)

Write-Host "[deploy] DONE. Open a new terminal and run: nvidia-smi" -ForegroundColor Green
