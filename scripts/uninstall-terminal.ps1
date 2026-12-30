<#
.SYNOPSIS
    Cleanly removes cuda-a770 terminal integration.

.DESCRIPTION
    - Removes %LOCALAPPDATA%\cuda-a770\cli (and any accidental \bin entry) from User PATH.
    - Strips the # >>> cuda-a770 >>> ... # <<< cuda-a770 <<< block from PowerShell profiles.
    - Removes %LOCALAPPDATA%\cuda-a770 unless -KeepFiles is specified.
#>
[CmdletBinding()]
param(
    [string]$InstallRoot = (Join-Path $env:LOCALAPPDATA "cuda-a770"),
    [switch]$KeepFiles
)

$ErrorActionPreference = "Stop"

$cliDir = (Join-Path $InstallRoot "cli").TrimEnd('\')
$binDir = (Join-Path $InstallRoot "bin").TrimEnd('\')

# 1. Remove entries from User PATH
$rawUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
if ($rawUserPath) {
    $parts = @($rawUserPath -split ";" | Where-Object { $_ -and $_.Trim() -ne "" })
    $filtered = @()
    $removed = @()
    foreach ($entry in $parts) {
        $trimmed = $entry.Trim().TrimEnd('\')
        if ($trimmed.Equals($cliDir, [System.StringComparison]::OrdinalIgnoreCase) -or
            $trimmed.Equals($binDir, [System.StringComparison]::OrdinalIgnoreCase)) {
            $removed += $entry.Trim()
        } else {
            $filtered += $entry.Trim()
        }
    }
    if ($removed.Count -gt 0) {
        [Environment]::SetEnvironmentVariable("Path", ($filtered -join ";"), "User")
        Write-Host "[uninstall] Removed from User PATH: $($removed -join ', ')" -ForegroundColor Cyan
        try {
            $sig = @"
[DllImport("user32.dll", SetLastError = true, CharSet = CharSet.Auto)]
public static extern IntPtr SendMessageTimeout(
    IntPtr hWnd, uint Msg, UIntPtr wParam, string lParam,
    uint fuFlags, uint uTimeout, out UIntPtr lpdwResult);
"@
            $win32 = Add-Type -MemberDefinition $sig -Name "Win32EnvBroadcastUninst" -Namespace "CudaA770" -PassThru -ErrorAction SilentlyContinue
            if ($win32) {
                [UIntPtr]$res = [UIntPtr]::Zero
                [void]$win32::SendMessageTimeout([IntPtr]0xffff, 0x001A, [UIntPtr]::Zero, "Environment", 0x0002, 5000, [ref]$res)
            }
        } catch {}
    } else {
        Write-Host "[uninstall] User PATH has no cuda-a770 entries." -ForegroundColor Green
    }
}

# 2. Strip block from PowerShell profiles
$profiles = @(
    (Join-Path $env:USERPROFILE "Documents\WindowsPowerShell\Microsoft.PowerShell_profile.ps1"),
    (Join-Path $env:USERPROFILE "Documents\PowerShell\Microsoft.PowerShell_profile.ps1")
)
$pattern = "(?s)(\r?\n)*# >>> cuda-a770 >>>.*?# <<< cuda-a770 <<<\r?\n?"
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

foreach ($prof in $profiles) {
    if (Test-Path $prof) {
        $content = [System.IO.File]::ReadAllText($prof)
        if ($content -match "# >>> cuda-a770 >>>") {
            $cleaned = [regex]::Replace($content, $pattern, "`r`n").Trim()
            if ($cleaned.Length -gt 0) {
                [System.IO.File]::WriteAllText($prof, $cleaned + "`r`n", $utf8NoBom)
                Write-Host "[uninstall] Removed cuda-a770 block from $prof" -ForegroundColor Cyan
            } else {
                Remove-Item -Path $prof -Force
                Write-Host "[uninstall] Removed empty profile $prof" -ForegroundColor Cyan
            }
        }
    }
}

# 3. Remove installed directory unless -KeepFiles
if (-not $KeepFiles) {
    if (Test-Path $InstallRoot) {
        Remove-Item -Path $InstallRoot -Recurse -Force
        Write-Host "[uninstall] Deleted $InstallRoot" -ForegroundColor Cyan
    } else {
        Write-Host "[uninstall] $InstallRoot does not exist." -ForegroundColor Green
    }
} else {
    Write-Host "[uninstall] Kept files in $InstallRoot (-KeepFiles)." -ForegroundColor Yellow
}

Write-Host "[uninstall] DONE. Restart open terminals to clear old PATH." -ForegroundColor Green
