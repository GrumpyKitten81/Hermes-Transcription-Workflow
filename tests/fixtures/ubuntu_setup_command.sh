#!/usr/bin/env bash
set -euo pipefail

command_name="$(basename "$0")"
printf '%s' "${command_name}" >> "${SETUP_TEST_LOG}"
printf ' %s' "$@" >> "${SETUP_TEST_LOG}"
printf '\n' >> "${SETUP_TEST_LOG}"

case "${command_name}" in
  id)
    printf '%s\n' "${SETUP_TEST_UID:-1000}"
    ;;
  python3)
    if [ "${SETUP_TEST_FAIL_DOWNLOAD:-0}" = 1 ]; then exit 33; fi
    mkdir -p "${WHISPER_HOME}/models" "${WHISPER_HOME}/samples"
    touch "${WHISPER_HOME}/samples/jfk.wav"
    touch "${WHISPER_HOME}/models/ggml-large-v3-turbo.bin"
    touch "${WHISPER_HOME}/models/ggml-silero-v6.2.0.bin"
    ;;
  cmake)
    if [ "$1" = --build ]; then
      mkdir -p "${WHISPER_HOME}/build/bin"
      ln -sf "$(readlink -f "$0")" "${WHISPER_HOME}/build/bin/whisper-cli"
    fi
    ;;
  download-ggml-model.sh)
    if [ "${SETUP_TEST_FAIL_DOWNLOAD:-0}" = 1 ]; then
      exit 33
    fi
    touch "${WHISPER_HOME}/models/ggml-$1.bin"
    ;;
  curl)
    while [ "$#" -gt 0 ]; do
      if [ "$1" = --output ]; then
        shift
        touch "$1"
      fi
      shift
    done
    ;;
esac
