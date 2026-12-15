"""Optional mlx-whisper ASR; unrelated to the removed experimental audio-LLM backend."""

import json
import sys
from types import SimpleNamespace

import pytest

from audioanalysis.adapters.asr import mlx as mlx_module
from audioanalysis.adapters.asr.mlx import (
    MlxTranscriptionError,
    resolve_mlx_whisper_model,
    run_mlx_whisper,
    transcribe_chunk_mlx,
)
from audioanalysis.config.environment import capture_settings


def test_resolve_mlx_whisper_model_uses_quality_default(monkeypatch):
    monkeypatch.delenv("MLX_WHISPER_MODEL", raising=False)

    assert (
        resolve_mlx_whisper_model(settings=capture_settings())
        == "mlx-community/whisper-large-v3-turbo"
    )


def test_run_mlx_whisper_calls_package_and_writes_segments(monkeypatch, tmp_path):
    audio = tmp_path / "chunk.wav"
    audio.write_bytes(b"wav")
    output_path = tmp_path / "out" / "chunk.json"
    calls = []

    def fake_transcribe(path, **kwargs):
        calls.append((path, kwargs))
        return {
            "text": "Hallo Welt",
            "language": "de",
            "segments": [{"text": "Hallo Welt"}],
        }

    monkeypatch.setitem(sys.modules, "mlx_whisper", SimpleNamespace(transcribe=fake_transcribe))
    monkeypatch.setenv("MLX_WHISPER_MODEL", "mlx-community/whisper-large-v3-mlx")
    monkeypatch.setenv("MLX_WHISPER_WORD_TIMESTAMPS", "true")

    result = run_mlx_whisper(audio, output_path, lang_code="de", settings=capture_settings())

    assert result["text"] == "Hallo Welt"
    assert result["language"] == "de"
    assert result["local_asr_engine"] == "mlx_whisper"
    assert result["asr_model"] == "mlx-community/whisper-large-v3-mlx"
    assert result["segments_path"] == str(output_path)
    assert json.loads(output_path.read_text(encoding="utf-8"))["text"] == "Hallo Welt"
    assert calls == [
        (
            str(audio),
            {
                "path_or_hf_repo": "mlx-community/whisper-large-v3-mlx",
                "word_timestamps": True,
                "language": "de",
            },
        )
    ]


def test_transcribe_chunk_mlx_reuses_cached_json(monkeypatch, tmp_path):
    chunk = tmp_path / "chunk_0000.wav"
    chunk.write_bytes(b"wav")
    out_dir = tmp_path / "mlx_whisper_out"
    out_dir.mkdir()
    output_path = out_dir / "chunk_0000.json"
    output_path.write_text(
        json.dumps({"text": "Cached text", "language": "de", "segments": []}),
        encoding="utf-8",
    )
    calls = []

    def fail_run(*_args, **_kwargs):
        calls.append(1)
        raise AssertionError("should not re-transcribe")

    monkeypatch.setattr(mlx_module, "run_mlx_whisper", fail_run)
    result = transcribe_chunk_mlx(
        chunk, lang_code="de", output_dir=tmp_path, settings=capture_settings()
    )

    assert result["text"] == "Cached text"
    assert calls == []


def test_transcribe_chunk_mlx_uses_chunk_output_directory(monkeypatch, tmp_path):
    chunk = tmp_path / "chunk_0000.wav"
    chunk.write_bytes(b"wav")

    def fake_run(audio_path, output_path, *, lang_code=None, settings=None, services=None):
        return {
            "text": "text",
            "language": lang_code,
            "local_asr_engine": "mlx_whisper",
            "asr_model": "model",
            "segments_path": str(output_path),
        }

    monkeypatch.setattr(mlx_module, "run_mlx_whisper", fake_run)

    result = transcribe_chunk_mlx(chunk, lang_code="de", settings=capture_settings())

    assert result["segments_path"] == str(tmp_path / "mlx_whisper_out" / "chunk_0000.json")


def test_transcribe_chunk_mlx_can_write_to_explicit_output_directory(monkeypatch, tmp_path):
    chunk = tmp_path / "source" / "note.m4a"
    chunk.parent.mkdir()
    chunk.write_bytes(b"audio")
    cache_dir = tmp_path / "cache"

    def fake_run(audio_path, output_path, *, lang_code=None, settings=None, services=None):
        return {
            "text": "text",
            "language": lang_code,
            "local_asr_engine": "mlx_whisper",
            "asr_model": "model",
            "segments_path": str(output_path),
        }

    monkeypatch.setattr(mlx_module, "run_mlx_whisper", fake_run)

    result = transcribe_chunk_mlx(
        chunk, lang_code="de", output_dir=cache_dir, settings=capture_settings()
    )

    assert result["segments_path"] == str(cache_dir / "mlx_whisper_out" / "note.json")


def test_run_mlx_whisper_raises_on_empty_text(monkeypatch, tmp_path):
    audio = tmp_path / "chunk.wav"
    audio.write_bytes(b"wav")
    monkeypatch.setitem(
        sys.modules,
        "mlx_whisper",
        SimpleNamespace(transcribe=lambda *_args, **_kwargs: {"text": ""}),
    )

    with pytest.raises(MlxTranscriptionError, match="empty"):
        run_mlx_whisper(audio, tmp_path / "out.json", lang_code="de", settings=capture_settings())
