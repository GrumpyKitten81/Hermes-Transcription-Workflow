#!/usr/bin/env bash
set -euo pipefail
# TERMUX_VERSION is primary; the com.termux PREFIX substring also covers Termux forks.
if [[ -z "${TERMUX_VERSION:-}" && "${PREFIX:-}" != *com.termux* ]]; then
  echo "Error: this script requires Termux (TERMUX_VERSION or com.termux PREFIX)." >&2
  exit 2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV_DIR="${AUDIOANALYSIS_TERMUX_VENV:-$HOME/.local/share/audioanalysis-termux/venv}"
if ! command -v python >/dev/null 2>&1; then
  echo "Error: install Python first: pkg install python" >&2
  exit 1
fi
if ! command -v rclone >/dev/null 2>&1; then
  echo "Error: install rclone first: pkg install rclone" >&2
  exit 1
fi
python -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install "$ROOT_DIR"
echo "Installed. Configure storage and rclone separately; see docs/termux.md."
