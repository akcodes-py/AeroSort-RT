$ErrorActionPreference = "Stop"

$RootDir = Split-Path -Parent $PSScriptRoot
Set-Location $RootDir

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "vswhere.exe not found at $vswhere"
}

$vsPath = & $vswhere -products * -version "[17.0,18.0)" -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vsPath) {
    throw "Visual Studio 2022 Build Tools with VC++ x64 not found."
}

$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "vcvars64.bat not found at $vcvars"
}

$envLines = cmd.exe /c "`"$vcvars`" >nul && set"
foreach ($line in $envLines) {
    if ($line -match "^([^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
    }
}

$trtBin = "C:\TensorRT-10.16.1.11\bin"
$trtLib = "C:\TensorRT-10.16.1.11\lib"
$nsysDir = "C:\Program Files\NVIDIA Corporation\Nsight Systems 2024.6.2\target-windows-x64"
$env:PATH = "$trtBin;$trtLib;$nsysDir;$env:PATH"

$buildDir = Join-Path $RootDir "build"
if (-not (Test-Path $buildDir)) {
    New-Item -ItemType Directory -Path $buildDir | Out-Null
}

& cmake -S $RootDir -B $buildDir -G Ninja `
    -DCMAKE_BUILD_TYPE=Release `
    -DTENSORRT_ROOT="C:/TensorRT-10.16.1.11" `
    -DCMAKE_CUDA_COMPILER="C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v12.8/bin/nvcc.exe"
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

& cmake --build $buildDir --parallel
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Build succeeded: $buildDir"
