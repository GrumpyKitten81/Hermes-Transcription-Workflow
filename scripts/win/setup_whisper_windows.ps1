#Requires -Version 5.1
# Builds whisper.cpp with Vulkan GPU support (AMD RX 7900 XTX) and downloads models.
$ErrorActionPreference = "Stop"

$WhisperHome = if ($env:WHISPER_HOME) { $env:WHISPER_HOME } else { "C:\Local\_Tools\whisper.cpp" }
$GgmlModels = @("ggml-large-v3.bin", "ggml-large-v3-turbo.bin")
$VadModel = "ggml-silero-v6.2.0.bin"

function Assert-Prerequisite($Name, $Check, $InstallHint) {
    if (-not (& $Check)) {
        Write-Error "Missing prerequisite: $Name. Install via: $InstallHint"
    }
    Write-Host "OK: $Name"
}

Assert-Prerequisite "git" { Get-Command git -ErrorAction SilentlyContinue } "winget install Git.Git"
Assert-Prerequisite "Vulkan SDK" { $env:VULKAN_SDK -and (Test-Path $env:VULKAN_SDK) } "winget install KhronosGroup.VulkanSDK (then restart the shell)"

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
Assert-Prerequisite "MSVC Build Tools" {
    (Test-Path $vswhere) -and (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath)
} "winget install Microsoft.VisualStudio.2022.BuildTools --override '--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended'"

$Cmake = (Get-Command cmake -ErrorAction SilentlyContinue).Source
if (-not $Cmake) {
    $vsPath = & $vswhere -latest -products * -property installationPath
    $Cmake = "$vsPath\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
}
Assert-Prerequisite "cmake" { Test-Path $Cmake } "winget install Kitware.CMake"

if (-not (Test-Path "$WhisperHome\.git")) {
    Write-Host "Cloning whisper.cpp into $WhisperHome..."
    git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git $WhisperHome
} else {
    Write-Host "Updating whisper.cpp at $WhisperHome..."
    git -C $WhisperHome pull --ff-only
}

Write-Host "Building whisper-cli with Vulkan..."
& $Cmake -S $WhisperHome -B "$WhisperHome\build" -DGGML_VULKAN=1
if ($LASTEXITCODE -ne 0) { Write-Error "cmake configure failed" }
& $Cmake --build "$WhisperHome\build" -j --config Release
if ($LASTEXITCODE -ne 0) { Write-Error "cmake build failed" }

$CliPath = "$WhisperHome\build\bin\Release\whisper-cli.exe"
if (-not (Test-Path $CliPath)) { Write-Error "whisper-cli not found at $CliPath" }

$downloads = @{}
foreach ($model in $GgmlModels) {
    $downloads[$model] = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/$model"
}
$downloads[$VadModel] = "https://huggingface.co/ggml-org/whisper-vad/resolve/main/$VadModel"

foreach ($entry in $downloads.GetEnumerator()) {
    $target = "$WhisperHome\models\$($entry.Key)"
    if (Test-Path $target) {
        Write-Host "Model already present: $($entry.Key)"
        continue
    }
    Write-Host "Downloading $($entry.Key)..."
    curl.exe -L --fail -C - -o $target $entry.Value
    if ($LASTEXITCODE -ne 0) { Write-Error "Download failed: $($entry.Value)" }
}

Write-Host "Running smoke test..."
& $CliPath --help *> $null
if ($LASTEXITCODE -ne 0) { Write-Error "whisper-cli smoke test failed" }

Write-Host @"

whisper.cpp setup complete.

Add these lines to .env:

TRANSCRIPTION_BACKEND=local
WHISPER_CLI_PATH=$CliPath
WHISPER_MODEL_PATH=$WhisperHome\models\ggml-large-v3-turbo.bin
WHISPER_VAD_MODEL_PATH=$WhisperHome\models\$VadModel
WHISPER_BEAM_SIZE=5
WHISPER_FLASH_ATTN=1
LOCAL_CHUNK_DURATION_MINUTES=10
OVERLAP_MINUTES=1
LOCAL_MAX_DURATION_SECONDS=14400

# Keep pipeline output and temp files off the repo (RAM drive):
# AUDIOANALYSIS_RAM_ROOT=B:\AudioAnalysis
# OUTPUT_DIR=B:\AudioAnalysis\output

# LM Studio for transcript correction and analysis:
LOCAL_MODEL_BASE_URL=http://127.0.0.1:1234/v1
LOCAL_MODEL_NAME=google/gemma-4-26b-a4b-qat
LOCAL_MODEL_REASONING_EFFORT=none
LOCAL_MODEL_MAX_TOKENS=auto
# Optional: cap classification output tokens (unset = use LOCAL_MODEL_MAX_TOKENS)
# TRANSCRIPT_CLASSIFICATION_MAX_TOKENS=1024
# Requirements JSON guards (truncated chunks are retried as smaller parts):
REQUIREMENTS_CLASSIFICATION_MAX_TOKENS=4096
REQUIREMENTS_EXTRACTION_MAX_TOKENS=8192

Speed profile: WHISPER_MODEL_PATH=$WhisperHome\models\ggml-large-v3-turbo.bin
"@
