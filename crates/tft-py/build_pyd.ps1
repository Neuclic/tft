<#
.SYNOPSIS
    Builds `crates/tft-py` and installs the compiled Python extension as `crates/tft-py/python/tft_py.pyd`.
.DESCRIPTION
    Automatically detects MSVC `link.exe`; when unavailable, falls back to the Rust toolchain's
    bundled `rust-lld.exe` (`-C linker-flavor=lld-link`) combined with `$env:USERPROFILE\.xwin`
    CRT/SDK import libraries and the target Python 3.11 `libs` directory.
#>
[CmdletBinding()]
param(
    [string]$PythonExe = "E:\OneDragon\.install\python\cpython-3.11.12-windows-x86_64-none\python.exe",
    [string]$XwinDir = (Join-Path $env:USERPROFILE ".xwin"),
    [switch]$DebugBuild,
    [switch]$Offline,
    [switch]$Portable,
    [switch]$SkipVerify
)

$ErrorActionPreference = "Stop"

$CrateDir = $PSScriptRoot
if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}
$PythonRoot = Split-Path -Parent $PythonExe
$PythonLibs = Join-Path $PythonRoot "libs"
if (-not (Test-Path (Join-Path $PythonLibs "python311.lib"))) {
    throw "Python import library python311.lib not found under: $PythonLibs"
}

$env:PYO3_PYTHON = $PythonExe

# Configure linker flags: use MSVC link.exe if available, else rust-lld + .xwin.
$hasMsvcLink = $null -ne (Get-Command "link.exe" -ErrorAction SilentlyContinue)
$rustFlagsList = [System.Collections.Generic.List[string]]::new()

if (-not $hasMsvcLink) {
    $sysroot = (& rustc --print sysroot).Trim()
    $rustLld = Join-Path $sysroot "lib\rustlib\x86_64-pc-windows-msvc\bin\rust-lld.exe"
    if (-not (Test-Path $rustLld)) {
        throw "Neither MSVC link.exe nor rust-lld.exe ($rustLld) was found."
    }
    $crtLib  = Join-Path $XwinDir "crt\lib\x86_64"
    $ucrtLib = Join-Path $XwinDir "sdk\lib\ucrt\x86_64"
    $umLib   = Join-Path $XwinDir "sdk\lib\um\x86_64"
    foreach ($dir in @($crtLib, $ucrtLib, $umLib)) {
        if (-not (Test-Path $dir)) {
            throw "Required xwin library directory not found: $dir"
        }
    }
    $rustFlagsList.Add("-C linker=$rustLld")
    $rustFlagsList.Add("-C linker-flavor=lld-link")
    $rustFlagsList.Add("-L native=$crtLib")
    $rustFlagsList.Add("-L native=$ucrtLib")
    $rustFlagsList.Add("-L native=$umLib")
    Write-Host "[tft-py] Linker mode: rust-lld + xwin ($XwinDir)"
} else {
    Write-Host "[tft-py] Linker mode: MSVC link.exe"
}

$rustFlagsList.Add("-L native=$PythonLibs")
if (-not $Portable -and -not $DebugBuild) {
    $rustFlagsList.Add("-C target-cpu=native")
}
if ($env:RUSTFLAGS) {
    $rustFlagsList.Add($env:RUSTFLAGS)
}
$env:RUSTFLAGS = ($rustFlagsList -join " ")

$profile = if ($DebugBuild) { "debug" } else { "release" }
$cargoArgs = [System.Collections.Generic.List[string]]::new()
$cargoArgs.Add("build")
if (-not $DebugBuild) {
    $cargoArgs.Add("--release")
}
if ($Offline) {
    $cargoArgs.Add("--offline")
}

Write-Host "[tft-py] PYO3_PYTHON = $env:PYO3_PYTHON"
Write-Host "[tft-py] Building ($profile): cargo $($cargoArgs -join ' ')"

Push-Location $CrateDir
try {
    & cargo @cargoArgs
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build failed with exit code $LASTEXITCODE"
    }

    $dllPath = Join-Path $CrateDir "target\$profile\tft_py.dll"
    if (-not (Test-Path $dllPath)) {
        throw "Expected compiled DLL not found at: $dllPath"
    }

    $outDir = Join-Path $CrateDir "python"
    if (-not (Test-Path $outDir)) {
        New-Item -ItemType Directory -Path $outDir | Out-Null
    }
    $pydPath = Join-Path $outDir "tft_py.pyd"
    # Clean up any previously parked old .pyd files that are no longer locked
    Get-ChildItem -Path (Join-Path $CrateDir "target") -Filter "tft_py.old.*.pyd" -ErrorAction SilentlyContinue |
        ForEach-Object { Remove-Item -Path $_.FullName -Force -ErrorAction SilentlyContinue }
    try {
        Copy-Item -Path $dllPath -Destination $pydPath -Force -ErrorAction Stop
    } catch [System.IO.IOException] {
        # On Windows, a loaded .pyd cannot be overwritten in-place, but can be atomically renamed
        # on the same volume while existing processes keep their mapped image section safely intact.
        $ts = Get-Date -Format "yyyyMMdd_HHmmss_fff"
        $parked = Join-Path $CrateDir "target\tft_py.old.$ts.pyd"
        Write-Host "[tft-py] Active lock on $pydPath; parking old image at $parked"
        Move-Item -Path $pydPath -Destination $parked -Force
        Copy-Item -Path $dllPath -Destination $pydPath -Force
    }
    Write-Host "[tft-py] Installed extension: $pydPath"

    if (-not $SkipVerify) {
        Write-Host "[tft-py] Verifying import in Python 3.11..."
        & $PythonExe -c "import sys; sys.path.insert(0, r'$outDir'); import tft_py; print(f'tft_py v{tft_py.version()} loaded successfully (rayon threads={tft_py.thread_count()})')"
        if ($LASTEXITCODE -ne 0) {
            throw "Python import verification failed with exit code $LASTEXITCODE"
        }
    }
} finally {
    Pop-Location
}
