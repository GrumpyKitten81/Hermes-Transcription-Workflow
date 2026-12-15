"""Resolve local ASR paths per invocation, including Termux and macOS defaults."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from audioanalysis.core.settings import RuntimeSettings


@dataclass(frozen=True)
class AsrSettings:
    executable: Path
    model: Path
    threads: int
    timeout_seconds: float
    flash_attention: bool
    vad_model: str | None


def resolve_asr_settings(settings: RuntimeSettings) -> AsrSettings:
    termux = bool(settings.get("TERMUX_VERSION")) or "com.termux" in settings.get("PREFIX", "")
    windows = os.name == "nt"
    home = (
        Path(r"C:\Local\_Tools\whisper.cpp")
        if windows
        else Path.home() / "whisper.cpp"
        if termux
        else Path.home() / ".local/share/whisper.cpp"
    )
    executable = home / "build/bin" / ("Release/whisper-cli.exe" if windows else "whisper-cli")
    model = home / "models" / ("ggml-medium.bin" if termux else "ggml-large-v3-turbo.bin")
    return AsrSettings(
        executable=Path(settings.get("WHISPER_CLI_PATH") or executable).expanduser(),
        model=Path(settings.get("WHISPER_MODEL_PATH") or model).expanduser(),
        threads=max(1, int(settings.get("WHISPER_THREADS") or os.cpu_count() or 1)),
        timeout_seconds=float(settings.get("WHISPER_TIMEOUT", "7200")),
        flash_attention=settings.get(
            "WHISPER_FLASH_ATTN", "1" if sys.platform == "darwin" else "0"
        ).lower()
        in {"1", "true", "yes"},
        vad_model=settings.get("WHISPER_VAD_MODEL_PATH"),
    )
