import json
from pathlib import Path

import pytest

import audioanalysis.adapters.asr.chunking as asr_chunking
from audioanalysis import __version__
from audioanalysis.adapters.asr import transcription as transcriber_module
from audioanalysis.adapters.asr.chunking import split_audio_to_chunks
from audioanalysis.adapters.asr.transcription import transcribe_audio, transcribe_chunk
from audioanalysis.adapters.storage.transcripts import save_transcription
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.audio import resolve_local_asr_engine, resolve_transcription_backend
from audioanalysis.core.language import normalize_language
from audioanalysis.infrastructure import ffmpeg as ffmpeg_module
from audioanalysis.infrastructure.ffmpeg import (
    parse_time_to_seconds,
    probe_audio_duration_seconds,
    run_ffmpeg_extract,
    validate_time_parameters,
)


def test_version():
    assert __version__ == "0.1.0"


@pytest.mark.parametrize(
    "value,expected",
    [
        ("30", 30.0),
        ("1:30", 90.0),
        ("00:01:30", 90.0),
        ("2:00:00", 7200.0),
    ],
)
def test_parse_time_to_seconds(value: str, expected: float):
    assert parse_time_to_seconds(value) == expected


@pytest.mark.parametrize(
    "start_time,end_time,audio_duration",
    [
        (None, None, 100.0),
        (0.0, 10.0, 20.0),
        (5.0, None, 30.0),
        (None, 10.0, 30.0),
    ],
)
def test_validate_time_parameters_ok(start_time, end_time, audio_duration):
    validate_time_parameters(start_time, end_time, audio_duration)


@pytest.mark.parametrize(
    "start_time,end_time,audio_duration",
    [
        (-1, None, 100),
        (None, -5, 100),
        (120, None, 100),
        (None, 200, 100),
        (10, 5, 100),
        (1, 1, 100),
    ],
)
def test_validate_time_parameters_errors(start_time, end_time, audio_duration):
    with pytest.raises(ValueError):
        validate_time_parameters(start_time, end_time, audio_duration)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("EN", ("EN", "en")),
        ("de", ("DE", "de")),
        ("es", ("ES", "es")),
    ],
)
def test_normalize_language(value, expected):
    assert normalize_language(value) == expected


def test_normalize_language_rejects_unsupported():
    with pytest.raises(ValueError, match="DE, EN, ES|DE, ES, EN|EN, DE, ES"):
        normalize_language("FR")


def test_probe_audio_duration_seconds_parses_ffprobe_output(monkeypatch, tmp_path):
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"audio")

    def fake_run(command, **kwargs):
        assert "ffprobe" in command[0]
        return type("Result", (), {"stdout": "12.345\n"})()

    monkeypatch.setattr(ffmpeg_module.subprocess, "run", fake_run)
    monkeypatch.setattr(
        ffmpeg_module,
        "find_ffmpeg_tools",
        lambda custom_path=None, *, settings=None, services=None: None,
    )

    assert probe_audio_duration_seconds(audio, settings=capture_settings()) == 12.345


def test_probe_audio_duration_seconds_rejects_invalid_ffprobe_output(monkeypatch, tmp_path):
    audio = tmp_path / "audio.m4a"
    audio.write_bytes(b"audio")

    monkeypatch.setattr(
        ffmpeg_module.subprocess,
        "run",
        lambda command, **kwargs: type("Result", (), {"stdout": "not-a-number\n"})(),
    )
    monkeypatch.setattr(
        ffmpeg_module,
        "find_ffmpeg_tools",
        lambda custom_path=None, *, settings=None, services=None: None,
    )

    with pytest.raises(ValueError, match="Could not parse audio duration"):
        probe_audio_duration_seconds(audio, settings=capture_settings())


def test_run_ffmpeg_extract_builds_expected_command(monkeypatch, tmp_path):
    source = tmp_path / "source.m4a"
    target = tmp_path / "out" / "sample.mp3"
    calls = []

    monkeypatch.setattr(
        ffmpeg_module,
        "find_ffmpeg_tools",
        lambda custom_path=None, *, settings=None, services=None: None,
    )
    monkeypatch.setattr(
        ffmpeg_module.subprocess,
        "run",
        lambda command, **kwargs: calls.append((command, kwargs)),
    )

    run_ffmpeg_extract(
        input_path=source,
        output_path=target,
        start_time=1.25,
        duration=3.5,
        bitrate="96k",
        settings=capture_settings(),
    )

    assert calls == [
        (
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-ss",
                "1.250",
                "-t",
                "3.500",
                "-i",
                str(source),
                "-vn",
                "-acodec",
                "libmp3lame",
                "-b:a",
                "96k",
                str(target),
            ],
            {"check": True},
        )
    ]


def test_split_audio_to_chunks_returns_original_for_short_audio(monkeypatch, tmp_path):
    audio = tmp_path / "short.m4a"
    audio.write_bytes(b"audio")
    chunks_dir = tmp_path / "chunks"
    calls = []

    monkeypatch.setattr(
        asr_chunking,
        "probe_audio_duration_seconds",
        lambda path, *, settings=None, services=None: 60.0,
    )
    monkeypatch.setattr(
        asr_chunking,
        "run_ffmpeg_extract",
        lambda **kwargs: calls.append(kwargs),
    )

    assert split_audio_to_chunks(audio, chunks_dir, settings=capture_settings()) == [audio]
    assert [{k: v for k, v in call.items() if k != "settings"} for call in calls] == []


@pytest.mark.parametrize(
    "engine",
    ["whisper_cpp", "mlx_whisper"],
)
def test_split_audio_to_chunks_converts_short_local_audio_to_wav(monkeypatch, tmp_path, engine):
    audio = tmp_path / "short.m4a"
    audio.write_bytes(b"audio")
    chunks_dir = tmp_path / "chunks"
    calls = []

    monkeypatch.setenv("LOCAL_ASR_ENGINE", engine)
    monkeypatch.setattr(
        asr_chunking,
        "probe_audio_duration_seconds",
        lambda path, *, settings=None, services=None: 20.0,
    )
    monkeypatch.setattr(
        asr_chunking,
        "run_ffmpeg_extract_wav",
        lambda **kwargs: calls.append(kwargs),
    )

    paths = split_audio_to_chunks(audio, chunks_dir, backend="local", settings=capture_settings())

    assert paths == [chunks_dir / "chunk_0000.wav"]
    assert [{k: v for k, v in call.items() if k != "settings"} for call in calls] == [
        {
            "input_path": audio,
            "output_path": chunks_dir / "chunk_0000.wav",
            "start_time": 0.0,
            "duration": 20.0,
        }
    ]


def test_split_audio_to_chunks_extracts_time_window(monkeypatch, tmp_path):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    chunks_dir = tmp_path / "chunks"
    calls = []

    monkeypatch.setattr(
        asr_chunking,
        "probe_audio_duration_seconds",
        lambda path, *, settings=None, services=None: 100.0,
    )
    monkeypatch.setattr(
        asr_chunking,
        "run_ffmpeg_extract",
        lambda **kwargs: calls.append(kwargs),
    )

    paths = split_audio_to_chunks(
        audio, chunks_dir, start_time=5.0, end_time=20.0, settings=capture_settings()
    )

    assert paths == [chunks_dir / "extracted_5000_20000.mp3"]
    assert [{k: v for k, v in call.items() if k != "settings"} for call in calls] == [
        {
            "input_path": audio,
            "output_path": chunks_dir / "extracted_5000_20000.mp3",
            "start_time": 5.0,
            "duration": 15.0,
            "bitrate": "128k",
        }
    ]


def test_split_audio_to_chunks_creates_expected_long_audio_chunks(monkeypatch, tmp_path):
    audio = tmp_path / "long.m4a"
    audio.write_bytes(b"audio")
    chunks_dir = tmp_path / "chunks"
    calls = []

    monkeypatch.setenv("CHUNK_DURATION_MINUTES", "15")
    monkeypatch.setenv("OVERLAP_MINUTES", "1")
    monkeypatch.setattr(
        asr_chunking,
        "probe_audio_duration_seconds",
        lambda path, *, settings=None, services=None: 1900.0,
    )
    monkeypatch.setattr(
        asr_chunking,
        "run_ffmpeg_extract",
        lambda **kwargs: calls.append(kwargs),
    )

    paths = split_audio_to_chunks(audio, chunks_dir, settings=capture_settings())

    assert paths == [
        chunks_dir / "chunk_0000.mp3",
        chunks_dir / "chunk_0001.mp3",
        chunks_dir / "chunk_0002.mp3",
    ]
    assert [call["start_time"] for call in calls] == [0.0, 840.0, 1680.0]
    assert [call["duration"] for call in calls] == [900.0, 900.0, 220.0]


def test_resolve_transcription_backend_defaults_to_cloud(monkeypatch):
    monkeypatch.delenv("TRANSCRIPTION_BACKEND", raising=False)
    assert resolve_transcription_backend(settings=capture_settings()) == "cloud"


def test_resolve_transcription_backend_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "invalid")
    with pytest.raises(ValueError, match="Unsupported TRANSCRIPTION_BACKEND"):
        resolve_transcription_backend(settings=capture_settings())


def test_resolve_local_asr_engine_rejects_unknown_value(monkeypatch):
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "invalid")
    with pytest.raises(ValueError, match="Unsupported LOCAL_ASR_ENGINE"):
        resolve_local_asr_engine(settings=capture_settings())


def test_split_audio_to_chunks_creates_wav_chunks_for_local_backend(monkeypatch, tmp_path):
    audio = tmp_path / "long.m4a"
    audio.write_bytes(b"audio")
    chunks_dir = tmp_path / "chunks"
    calls = []

    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "whisper_cpp")
    monkeypatch.setenv("LOCAL_CHUNK_DURATION_MINUTES", "10")
    monkeypatch.setenv("OVERLAP_MINUTES", "1")
    monkeypatch.setattr(
        asr_chunking,
        "probe_audio_duration_seconds",
        lambda path, *, settings=None, services=None: 2829.0,
    )
    monkeypatch.setattr(
        asr_chunking,
        "run_ffmpeg_extract_wav",
        lambda **kwargs: calls.append(kwargs),
    )

    paths = split_audio_to_chunks(audio, chunks_dir, backend="local", settings=capture_settings())

    assert paths[0].name == "chunk_0000.wav"
    assert all(path.suffix == ".wav" for path in paths)
    assert len(paths) == 6
    assert calls[0]["input_path"] == audio
    assert calls[0]["start_time"] == 0.0
    assert calls[0]["duration"] == 600.0
    assert calls[1]["start_time"] == 540.0


def test_split_audio_to_chunks_creates_wav_chunks_for_long_whisper_cpp_audio(monkeypatch, tmp_path):
    audio = tmp_path / "long.m4a"
    audio.write_bytes(b"audio")
    chunks_dir = tmp_path / "chunks"
    calls = []

    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "whisper_cpp")
    monkeypatch.setenv("LOCAL_CHUNK_DURATION_MINUTES", "10")
    monkeypatch.setenv("OVERLAP_MINUTES", "1")
    monkeypatch.setattr(
        asr_chunking,
        "probe_audio_duration_seconds",
        lambda path, *, settings=None, services=None: 3700.0,
    )
    monkeypatch.setattr(
        asr_chunking,
        "run_ffmpeg_extract_wav",
        lambda **kwargs: calls.append(kwargs),
    )

    paths = split_audio_to_chunks(audio, chunks_dir, backend="local", settings=capture_settings())

    assert paths[0].name == "chunk_0000.wav"
    assert all(path.suffix == ".wav" for path in paths)
    assert len(paths) == 7
    assert calls[0]["input_path"] == audio


def test_transcribe_chunk_dispatches_to_local_backend(monkeypatch, tmp_path):
    chunk = tmp_path / "chunk.wav"
    chunk.write_bytes(b"wav")
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "whisper_cpp")
    monkeypatch.setattr(
        "audioanalysis.adapters.asr.whisper_cpp.transcribe_chunk_local",
        lambda chunk_path, lang_code, *, settings=None, services=None: {
            "text": "local text",
            "language": "de",
            "whisper_json": "/tmp/out.json",
        },
    )

    result = transcribe_chunk(
        chunk,
        api_key="key",
        lang_code="de",
        model_name="gpt-4o-transcribe",
        settings=capture_settings(),
    )

    assert result["text"] == "local text"


def test_transcribe_chunk_dispatches_to_mlx_backend(monkeypatch, tmp_path):
    chunk = tmp_path / "chunk.wav"
    chunk.write_bytes(b"wav")
    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "mlx_whisper")
    monkeypatch.setenv("TRIM_TRAILING_SILENCE", "false")
    monkeypatch.setattr(
        "audioanalysis.adapters.asr.mlx.transcribe_chunk_mlx",
        lambda chunk_path, lang_code, output_dir=None, *, settings=None, services=None: {
            "text": "mlx text",
            "language": "de",
            "local_asr_engine": "mlx_whisper",
            "asr_model": "mlx-community/whisper-large-v3-turbo",
            "segments_path": "/tmp/out.json",
        },
    )

    result = transcribe_chunk(
        chunk,
        api_key="key",
        lang_code="de",
        model_name="gpt-4o-transcribe",
        settings=capture_settings(),
    )

    assert result["text"] == "mlx text"
    assert result["local_asr_engine"] == "mlx_whisper"


def test_transcribe_audio_fail_fast_raises_on_chunk_error(monkeypatch, tmp_path):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "out"

    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "mlx_whisper")
    monkeypatch.setenv("TRIM_TRAILING_SILENCE", "false")
    monkeypatch.setattr(
        transcriber_module,
        "split_audio_to_chunks",
        lambda *args, **kwargs: [audio],
    )
    monkeypatch.setattr(
        transcriber_module,
        "transcribe_chunk",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("asr failed")),
    )

    with pytest.raises(RuntimeError, match="Transcription failed.*asr failed"):
        transcribe_audio(
            audio_path=audio,
            language="DE",
            output_dir=output_dir,
            start_time=None,
            end_time=None,
            api_key="",
            backend="local",
            fail_fast=True,
            settings=capture_settings(),
        )


def test_save_transcription_records_local_backend_metadata(monkeypatch, tmp_path):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "output"
    model = tmp_path / "ggml-medium.bin"
    model.write_bytes(b"model")
    cli = tmp_path / "whisper-cli"
    cli.write_bytes(b"cli")

    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "whisper_cpp")
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(model))
    monkeypatch.setenv("WHISPER_CLI_PATH", str(cli))

    saved = save_transcription(
        [{"chunk_index": 0, "chunk_name": "chunk.wav", "chunk_path": "chunk.wav", "text": "Hallo"}],
        audio,
        "DE",
        output_dir,
        settings=capture_settings(),
    )

    data = json.loads(Path(saved["json_path"]).read_text(encoding="utf-8"))
    assert data["transcription_backend"] == "local"
    assert data["local_asr_engine"] == "whisper_cpp"
    assert data["whisper_model"] == str(model)
    assert data["asr_model"] == str(model)


def test_save_transcription_records_mlx_backend_metadata(monkeypatch, tmp_path):
    audio = tmp_path / "note.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "output"

    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setenv("LOCAL_ASR_ENGINE", "mlx_whisper")
    monkeypatch.setenv("MLX_WHISPER_MODEL", "mlx-community/whisper-large-v3-turbo")

    saved = save_transcription(
        [
            {
                "chunk_index": 0,
                "chunk_name": "chunk.wav",
                "chunk_path": "chunk.wav",
                "text": "Hallo",
                "local_asr_engine": "mlx_whisper",
                "asr_model": "mlx-community/whisper-large-v3-turbo",
                "segments_path": "/tmp/out.json",
            }
        ],
        audio,
        "DE",
        output_dir,
        settings=capture_settings(),
    )

    data = json.loads(Path(saved["json_path"]).read_text(encoding="utf-8"))
    assert data["transcription_backend"] == "local"
    assert data["local_asr_engine"] == "mlx_whisper"
    assert data["asr_model"] == "mlx-community/whisper-large-v3-turbo"
