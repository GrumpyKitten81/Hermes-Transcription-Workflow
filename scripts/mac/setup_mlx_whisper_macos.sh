#!/usr/bin/env bash
set -euo pipefail

# Apple Silicon: mlx-whisper ASR in the project Poetry venv (in-process, not mlx-server).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
  echo "ERROR: mlx-whisper setup is intended for Apple Silicon macOS." >&2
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

export POETRY_VIRTUALENVS_PATH="${POETRY_VIRTUALENVS_PATH:-${PROJECT_ROOT}/.poetry-venvs}"

poetry run python -c 'import sys; sys.exit("Optional MLX setup requires Python 3.11 or later" if sys.version_info < (3, 11) else 0)'

echo "Installing Hermes-Transcription-Workflow with macOS mlx-whisper dependencies..."
poetry install --only main --with mac --no-interaction

echo "Verifying mlx-whisper import..."
poetry run python -c "import mlx_whisper; print('mlx-whisper OK')"

DEFAULT_MODEL="mlx-community/whisper-large-v3-turbo"
cat <<EOF

mlx-whisper setup complete.

Recommended macOS quality profile (mlx-whisper turbo + LM Studio):

TRANSCRIPTION_BACKEND=local
LOCAL_ASR_ENGINE=mlx_whisper
MLX_WHISPER_MODEL=${DEFAULT_MODEL}
RUN_PROFILE_PATH=${PROJECT_ROOT}/src/audioanalysis/prompts/run_profile_mac_mlx.json
LM_STUDIO_AUTO_LOAD=0

Start LM Studio on port 1234, then run:
  audioanalysis run /path/to/audio-folder

Optional whisper.cpp Metal setup (Windows-aligned ASR): ${SCRIPT_DIR}/setup_whisper_macos.sh

EOF
