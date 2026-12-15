import json

import pytest

from audioanalysis.adapters.asr import whisper_cpp as local_module
from audioanalysis.adapters.asr.whisper_cpp import (
    DEFAULT_WHISPER_TIMEOUT_SECONDS,
    LocalTranscriptionError,
    parse_whisper_json,
    prepare_whisper_wav,
    resolve_whisper_timeout,
    run_whisper_cli,
    transcribe_chunk_local,
)
from audioanalysis.config.environment import capture_settings


def test_parse_whisper_json_reads_segments_and_language(tmp_path):
    json_path = tmp_path / "out.json"
    json_path.write_text(
        json.dumps(
            {
                "language": "de",
                "transcription": [
                    {"text": "Hallo"},
                    {"text": "Welt"},
                ],
            }
        ),
        encoding="utf-8",
    )

    result = parse_whisper_json(json_path)

    assert result.text == "Hallo Welt"
    assert result.language == "de"


def test_prepare_whisper_wav_builds_expected_ffmpeg_command(monkeypatch, tmp_path):
    source = tmp_path / "chunk.m4a"
    target = tmp_path / "chunk.16k.wav"
    calls = []

    monkeypatch.setattr(
        local_module,
        "find_ffmpeg_tools",
        lambda custom_path=None, *, settings=None, services=None: None,
    )
    monkeypatch.setattr(
        local_module.subprocess,
        "run",
        lambda command, **kwargs: calls.append(command),
    )

    prepare_whisper_wav(source, target, settings=capture_settings())

    assert calls == [
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(target),
        ]
    ]


def test_resolve_whisper_timeout_defaults_to_two_hour_audio_budget(monkeypatch):
    monkeypatch.delenv("WHISPER_TIMEOUT", raising=False)
    monkeypatch.delenv("OPENAI_TIMEOUT", raising=False)

    assert resolve_whisper_timeout(settings=capture_settings()) == DEFAULT_WHISPER_TIMEOUT_SECONDS


def test_resolve_whisper_timeout_is_not_shortened_by_openai_timeout(monkeypatch):
    monkeypatch.delenv("WHISPER_TIMEOUT", raising=False)
    monkeypatch.setenv("OPENAI_TIMEOUT", "120")

    assert resolve_whisper_timeout(settings=capture_settings()) == DEFAULT_WHISPER_TIMEOUT_SECONDS


def test_run_whisper_cli_invokes_binary_and_parses_json(monkeypatch, tmp_path):
    cli = tmp_path / "whisper-cli"
    cli.write_bytes(b"cli")
    model = tmp_path / "ggml-medium.bin"
    model.write_bytes(b"model")
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"wav")
    prefix = tmp_path / "result"
    json_path = prefix.with_suffix(".json")
    json_path.write_text(
        json.dumps({"language": "en", "text": "Hello world"}),
        encoding="utf-8",
    )

    monkeypatch.setenv("WHISPER_CLI_PATH", str(cli))
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(model))
    monkeypatch.setenv("WHISPER_THREADS", "2")
    monkeypatch.setenv("WHISPER_NO_GPU", "1")
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setattr(local_module.subprocess, "run", fake_run)

    result = run_whisper_cli(wav, prefix, lang_code="en", settings=capture_settings())

    assert result.text == "Hello world"
    assert result.language == "en"
    assert calls[0][:4] == [str(cli), "-m", str(model), "-f"]
    assert "-l" in calls[0]
    assert calls[0][calls[0].index("-l") + 1] == "en"
    assert "--no-gpu" in calls[0]


def test_gpu_is_not_disabled_by_default(monkeypatch):
    monkeypatch.delenv("WHISPER_NO_GPU", raising=False)
    assert "--no-gpu" not in local_module.quality_flags(settings=capture_settings())


def test_run_whisper_cli_raises_on_missing_json(monkeypatch, tmp_path):
    cli = tmp_path / "whisper-cli"
    cli.write_bytes(b"cli")
    model = tmp_path / "ggml-medium.bin"
    model.write_bytes(b"model")
    wav = tmp_path / "audio.wav"
    wav.write_bytes(b"wav")

    monkeypatch.setenv("WHISPER_CLI_PATH", str(cli))
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(model))
    monkeypatch.setattr(local_module.subprocess, "run", lambda *_args, **_kwargs: None)

    with pytest.raises(LocalTranscriptionError, match="JSON output not found"):
        run_whisper_cli(wav, tmp_path / "missing", lang_code="de", settings=capture_settings())


def test_transcribe_chunk_local_uses_existing_wav_without_reencoding(monkeypatch, tmp_path):
    chunk = tmp_path / "chunk_0000.wav"
    chunk.write_bytes(b"wav")
    expected = local_module.WhisperResult(
        text="Chunk text",
        language="de",
        json_path=tmp_path / "chunk.json",
    )

    monkeypatch.setattr(local_module, "run_whisper_cli", lambda *_args, **_kwargs: expected)
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(tmp_path / "model.bin"))
    (tmp_path / "model.bin").write_bytes(b"model")

    result = transcribe_chunk_local(chunk, lang_code="de", settings=capture_settings())

    assert result["text"] == "Chunk text"
    assert result["language"] == "de"
    assert result["local_asr_engine"] == "whisper_cpp"
    assert result["asr_model"] == str(tmp_path / "model.bin")
    assert result["whisper_json"] == str(tmp_path / "chunk.json")


def test_mac_quality_defaults_and_explicit_disable(tmp_path, monkeypatch):
    monkeypatch.setattr(local_module.sys, "platform", "darwin")
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(tmp_path / "turbo.bin"))
    monkeypatch.delenv("WHISPER_FLASH_ATTN", raising=False)
    monkeypatch.delenv("WHISPER_VAD_MODEL_PATH", raising=False)
    vad = tmp_path / "ggml-silero-v6.2.0.bin"
    vad.touch()
    flags = local_module.quality_flags(settings=capture_settings())
    assert "-fa" in flags
    assert flags[flags.index("-vm") + 1] == str(vad)
    monkeypatch.setenv("WHISPER_FLASH_ATTN", "0")
    monkeypatch.setenv("WHISPER_VAD_MODEL_PATH", "")
    flags = local_module.quality_flags(settings=capture_settings())
    assert "-fa" not in flags and "--vad" not in flags
