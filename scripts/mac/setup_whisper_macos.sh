#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "ERROR: this setup profile is intended for Apple Silicon macOS." >&2
  exit 64
fi

if ! command -v poetry >/dev/null 2>&1; then
  echo "ERROR: poetry not found. Install Poetry first: https://python-poetry.org/docs/#installation" >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "ERROR: ffmpeg not found. Install it with: brew install ffmpeg" >&2
  exit 1
fi

WHISPER_HOME="${WHISPER_HOME:-${HOME}/.local/share/whisper.cpp}"
GGML_MODELS=("ggml-large-v3.bin" "ggml-large-v3-turbo.bin")
VAD_MODEL="ggml-silero-v6.2.0.bin"

if [ ! -d "${WHISPER_HOME}/.git" ]; then
  echo "Cloning whisper.cpp into ${WHISPER_HOME}..."
  git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "${WHISPER_HOME}"
else
  echo "Updating whisper.cpp at ${WHISPER_HOME}..."
  git -C "${WHISPER_HOME}" pull --ff-only
fi

echo "Building whisper-cli with Metal..."
cmake -S "${WHISPER_HOME}" -B "${WHISPER_HOME}/build" -DGGML_METAL=1
cmake --build "${WHISPER_HOME}/build" -j

CLI_PATH="${WHISPER_HOME}/build/bin/whisper-cli"
if [ ! -x "${CLI_PATH}" ]; then
  echo "ERROR: whisper-cli not found at ${CLI_PATH}" >&2
  exit 1
fi

mkdir -p "${WHISPER_HOME}/models"
for model in "${GGML_MODELS[@]}"; do
  target="${WHISPER_HOME}/models/${model}"
  if [ -f "${target}" ]; then
    echo "Model already present: ${model}"
    continue
  fi
  echo "Downloading ${model}..."
  curl -L "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/${model}" -o "${target}"
done

vad_target="${WHISPER_HOME}/models/${VAD_MODEL}"
if [ ! -f "${vad_target}" ]; then
  echo "Downloading ${VAD_MODEL}..."
  curl -L "https://huggingface.co/ggml-org/whisper-vad/resolve/main/${VAD_MODEL}" -o "${vad_target}"
fi

cat <<EOF

whisper.cpp (Metal) setup complete.

Recommended macOS quality profile (whisper.cpp + Strata):

TRANSCRIPTION_BACKEND=local
LOCAL_ASR_ENGINE=whisper_cpp
WHISPER_HOME=${WHISPER_HOME}
WHISPER_CLI_PATH=${CLI_PATH}
WHISPER_MODEL_PATH=${WHISPER_HOME}/models/ggml-large-v3-turbo.bin
WHISPER_VAD_MODEL_PATH=${WHISPER_HOME}/models/${VAD_MODEL}
RUN_PROFILE_PATH=${PROJECT_ROOT}/src/audioanalysis/prompts/run_profile_strata.json

Start Strata on port 8080, configure LOCAL_MODEL_API_KEY if required, then run:
  audioanalysis run /path/to/audio-folder

EOF
