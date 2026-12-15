#!/usr/bin/env bash
set -euo pipefail

# TERMUX_VERSION is primary; the com.termux PREFIX substring also covers Termux forks.
if [[ -z "${TERMUX_VERSION:-}" && "${PREFIX:-}" != *com.termux* ]]; then
  echo "Error: this script requires Termux (TERMUX_VERSION or com.termux PREFIX)." >&2
  exit 2
fi

WHISPER_HOME="${WHISPER_HOME:-$HOME/whisper.cpp}"
MODEL_NAME="${WHISPER_MODEL_NAME:-medium}"

echo "Installing build dependencies..."
pkg update -y
pkg install -y git cmake clang make ffmpeg curl

if [ ! -d "${WHISPER_HOME}/.git" ]; then
  echo "Cloning whisper.cpp into ${WHISPER_HOME}..."
  git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git "${WHISPER_HOME}"
else
  echo "whisper.cpp already present at ${WHISPER_HOME}"
fi

echo "Downloading ggml-${MODEL_NAME} model..."
bash "${WHISPER_HOME}/models/download-ggml-model.sh" "${MODEL_NAME}"

echo "Building whisper-cli..."
cmake -S "${WHISPER_HOME}" -B "${WHISPER_HOME}/build" -DGGML_NO_OPENMP=ON
cmake --build "${WHISPER_HOME}/build" -j"$(nproc)"

CLI_PATH="${WHISPER_HOME}/build/bin/whisper-cli"
MODEL_PATH="${WHISPER_HOME}/models/ggml-${MODEL_NAME}.bin"

if [ ! -f "${CLI_PATH}" ]; then
  echo "Error: whisper-cli not found at ${CLI_PATH}" >&2
  exit 1
fi

if [ ! -f "${MODEL_PATH}" ]; then
  echo "Error: model not found at ${MODEL_PATH}" >&2
  exit 1
fi

cat <<EOF

whisper.cpp setup complete.

Add these lines to .env.termux:

TRANSCRIPTION_BACKEND=local
WHISPER_CLI_PATH=${CLI_PATH}
WHISPER_MODEL_PATH=${MODEL_PATH}
WHISPER_THREADS=4
LOCAL_CHUNK_DURATION_MINUTES=10

Benchmark small vs medium with the same test recording before choosing a default.
EOF
