#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

if [ "$(uname -s)" != "Linux" ]; then
  echo "ERROR: this setup profile is intended for Ubuntu Linux." >&2
  exit 64
fi

if [ "$(id -u)" -eq 0 ]; then
  echo "ERROR: run this script as your normal user, without sudo." >&2
  echo "The script uses sudo only for Ubuntu package installation." >&2
  exit 64
fi

echo "Installing Ubuntu CPU build and workflow dependencies..."
sudo apt-get update
sudo apt-get install -y build-essential cmake git curl ffmpeg python3 python3-venv pipx openssh-client

export PATH="${PATH}:${HOME}/.local/bin"
if ! command -v poetry >/dev/null 2>&1; then
  pipx install poetry
fi
cd "${PROJECT_ROOT}"
poetry install

WHISPER_HOME="${WHISPER_HOME:-${HOME}/.local/share/whisper.cpp}"
WHISPER_CLI_PATH="${WHISPER_HOME}/build/bin/whisper-cli"
MODEL_DIR="${WHISPER_HOME}/models"
VAD_MODEL="ggml-silero-v6.2.0.bin"

if [ ! -d "${WHISPER_HOME}/.git" ]; then
  git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "${WHISPER_HOME}"
else
  git -C "${WHISPER_HOME}" pull --ff-only
fi

cmake -S "${WHISPER_HOME}" -B "${WHISPER_HOME}/build" \
  -DGGML_CPU=ON -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_OPENCL=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "${WHISPER_HOME}/build" --parallel

if [ ! -x "${WHISPER_CLI_PATH}" ]; then
  echo "ERROR: whisper-cli not found at ${WHISPER_CLI_PATH}." >&2
  exit 1
fi

mkdir -p "${MODEL_DIR}"
"${WHISPER_HOME}/models/download-ggml-model.sh" large-v3-turbo

if [ ! -f "${MODEL_DIR}/${VAD_MODEL}" ]; then
  curl --fail --location --continue-at - \
    --output "${MODEL_DIR}/${VAD_MODEL}.part" \
    "https://huggingface.co/ggml-org/whisper-vad/resolve/main/${VAD_MODEL}"
  mv "${MODEL_DIR}/${VAD_MODEL}.part" "${MODEL_DIR}/${VAD_MODEL}"
fi

echo "Testing Whisper Turbo and Silero VAD on CPU..."
"${WHISPER_CLI_PATH}" --no-gpu \
  -m "${MODEL_DIR}/ggml-large-v3-turbo.bin" \
  -f "${WHISPER_HOME}/samples/jfk.wav" -l en -bs 5 \
  --vad -vm "${MODEL_DIR}/${VAD_MODEL}"

cat <<EOF
whisper.cpp Ubuntu CPU setup complete.

WHISPER_CLI_PATH=${WHISPER_CLI_PATH}
WHISPER_MODEL_PATH=${MODEL_DIR}/ggml-large-v3-turbo.bin
WHISPER_VAD_MODEL_PATH=${MODEL_DIR}/${VAD_MODEL}
WHISPER_NO_GPU=1
LOCAL_CHUNK_DURATION_MINUTES=10
OVERLAP_MINUTES=1
LOCAL_MAX_DURATION_SECONDS=14400

Run a folder or ZIP batch:
audioanalysis run /path/to/audio-folder-or.zip
EOF
