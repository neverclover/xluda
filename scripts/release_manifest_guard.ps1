param(
    [Parameter(Mandatory = $true)][string]$BundleDir
)

$ErrorActionPreference = 'Stop'

function ConvertTo-PosixRel([string]$fullPath, [string]$rootWithSep) {
    $p = [System.IO.Path]::GetFullPath($fullPath)
    if (-not $p.StartsWith($rootWithSep, [System.StringComparison]::OrdinalIgnoreCase)) {
        return $null
    }
    return $p.Substring($rootWithSep.Length).Replace('\', '/')
}

$result = [ordered]@{
    ok            = $false
    checked_files = 0
    missing       = @()
    mismatched    = @()
    extra         = @()
    unsafe_paths  = @()
    error         = $null
}

try {
    $root = [System.IO.Path]::GetFullPath($BundleDir)
    if (-not (Test-Path -LiteralPath $root -PathType Container)) {
        throw "BundleDir not found or not a directory: $root"
    }
    $rootWithSep = $root.TrimEnd('\') + '\'
    $manifestPath = Join-Path $root 'release_manifest.json'
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw "Missing release_manifest.json in $root"
    }
    $manifestRaw = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8
    $manifest = $manifestRaw | ConvertFrom-Json
    if ($null -eq $manifest -or $null -eq $manifest.files) {
        throw "Manifest requires a files object"
    }
    $ver = $manifest.format_version
    if (-not ($ver -is [int] -or $ver -is [long]) -or [int64]$ver -ne 1) {
        throw "Unsupported manifest format_version (must be integer 1)"
    }

    $expectedNames = @()
    $missing = New-Object System.Collections.ArrayList
    $mismatched = New-Object System.Collections.ArrayList
    $unsafe = New-Object System.Collections.ArrayList

    foreach ($prop in $manifest.files.PSObject.Properties) {
        $name = [string]$prop.Name
        $rec = $prop.Value
        $expectedNames += $name
        $segments = $name.Split('/')
        $isBad = [string]::IsNullOrWhiteSpace($name) -or $name.StartsWith('/') -or $name.Contains(':') -or $name.Contains('\')
        if (-not $isBad) {
            foreach ($seg in $segments) {
                if ($seg -eq '' -or $seg -eq '.' -or $seg -eq '..') { $isBad = $true; break }
            }
        }
        $full = $null
        if (-not $isBad) {
            try {
                $full = [System.IO.Path]::GetFullPath((Join-Path $root $name.Replace('/', '\')))
            } catch {
                $isBad = $true
            }
        }
        if ($isBad -or $null -eq $full -or -not $full.StartsWith($rootWithSep, [System.StringComparison]::OrdinalIgnoreCase) -or $full -eq $root) {
            [void]$unsafe.Add($name)
            continue
        }
        if ($null -eq $rec -or -not ($rec.bytes -is [int] -or $rec.bytes -is [long]) -or [int64]$rec.bytes -lt 0 -or [string]::IsNullOrEmpty([string]$rec.sha256)) {
            [void]$mismatched.Add($name)
            continue
        }
        if (-not (Test-Path -LiteralPath $full -PathType Leaf)) {
            [void]$missing.Add($name)
            continue
        }
        $item = Get-Item -LiteralPath $full -Force
        if (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0) {
            [void]$unsafe.Add($name)
            continue
        }
        $actualLen = [int64]$item.Length
        $actualSha = (Get-FileHash -LiteralPath $full -Algorithm SHA256).Hash.ToLowerInvariant()
        $expectedSha = ([string]$rec.sha256).ToLowerInvariant()
        $result.checked_files += 1
        if ($actualLen -ne [int64]$rec.bytes -or $actualSha -ne $expectedSha) {
            [void]$mismatched.Add($name)
        }
    }

    $expectedSet = @{}
    foreach ($n in $expectedNames) { $expectedSet[$n] = $true }

    $extra = New-Object System.Collections.ArrayList
    $allFiles = Get-ChildItem -LiteralPath $root -Recurse -File -Force
    foreach ($f in $allFiles) {
        $rel = ConvertTo-PosixRel $f.FullName $rootWithSep
        if ($null -eq $rel -or $rel -eq 'release_manifest.json') { continue }
        if (-not $expectedSet.ContainsKey($rel)) {
            [void]$extra.Add($rel)
        }
    }

    $result.missing = @($missing)
    $result.mismatched = @($mismatched)
    $result.unsafe_paths = @($unsafe)
    $result.extra = @($extra)
    $result.ok = ($missing.Count -eq 0 -and $mismatched.Count -eq 0 -and $extra.Count -eq 0 -and $unsafe.Count -eq 0)
} catch {
    $result.error = $_.Exception.Message
}

$json = $result | ConvertTo-Json -Compress -Depth 5
Write-Output $json
if ($result.ok) {
    exit 0
}
exit 2
