param(
    [string]$NativeDirectory,
    [switch]$FetchSamples
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$demo = Join-Path $root 'build/document-winforms'
$gui = Join-Path $demo 'gui'
$assets = Join-Path $demo 'slanet'
$samples = Join-Path $demo 'samples'
$project = Join-Path $PSScriptRoot 'DocumentDemo.csproj'

if (-not $NativeDirectory) {
    $nativeBuild = Join-Path $demo 'native'
    cmake -S $root -B $nativeBuild -A x64 -DBUILD_TESTING=OFF
    if ($LASTEXITCODE -ne 0) { throw 'Native CMake configuration failed.' }
    cmake --build $nativeBuild --config Release --target lw-ocr-ppm lw-detect-ppm
    if ($LASTEXITCODE -ne 0) { throw 'Native build failed.' }
    $NativeDirectory = Join-Path $nativeBuild 'Release'
}
$NativeDirectory = (Resolve-Path $NativeDirectory).Path

if (-not (Test-Path (Join-Path $assets 'encoder.onnx')) -or
    -not (Test-Path (Join-Path $assets 'decoder.bin'))) {
    python (Join-Path $root 'tools/prepare_slanet_assets.py') (Join-Path $root 'models/extensions/SLANet_plus/inference.onnx') $assets
    if ($LASTEXITCODE -ne 0) { throw 'SLANet preparation failed. Install requirements-converter.txt and retry.' }
}
if ($FetchSamples) {
    $upstream = 'https://raw.githubusercontent.com/sdcb/SimdPaddleOCR/c24efb0f1e2ddc9d5ecdf251b3b1d448c996f3b4/test/assets/v3'
    New-Item -ItemType Directory -Force -Path $samples | Out-Null
    foreach ($file in 'layout.jpg', 'table-wireless.png', 'unwarp.jpg', 'seal.png') {
        curl.exe --fail --location --retry 3 --output (Join-Path $samples $file) "$upstream/$file"
        if ($LASTEXITCODE -ne 0) { throw "Unable to download $file." }
    }
}
dotnet build $project -c Release -o $gui
if ($LASTEXITCODE -ne 0) { throw 'WinForms build failed.' }
& (Join-Path $gui 'DocumentDemo.exe') $root $NativeDirectory
