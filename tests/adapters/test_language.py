import pytest

from audioanalysis.adapters.asr import language as language_module
from audioanalysis.adapters.asr.language import (
    classify_transcript_language,
    create_language_sample,
    detect_language,
)
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.detected_language import (
    LanguageDetection,
    LanguageDetectionError,
    normalize_detected_language,
)


def test_normalize_detected_language_accepts_supported_aliases():
    assert normalize_detected_language("German") == "DE"
    assert normalize_detected_language("english") == "EN"
    assert normalize_detected_language("espanol") == "ES"
    assert normalize_detected_language("español") == "ES"


def test_normalize_detected_language_rejects_unsupported_language():
    assert normalize_detected_language("French") is None


def test_classify_transcript_language_limits_result_to_supported_codes(monkeypatch):
    def fake_create_response(**kwargs):
        assert kwargs["api_key"] == "test-key"
        assert kwargs["max_output_tokens"] == 16
        return {"output_text": "ES"}

    monkeypatch.setattr(language_module, "create_response", fake_create_response)
    assert (
        classify_transcript_language("Hola mundo", api_key="test-key", settings=capture_settings())
        == "ES"
    )


def test_classify_transcript_language_returns_none_for_unknown(monkeypatch):
    monkeypatch.setattr(
        language_module,
        "create_response",
        lambda **kwargs: {"output_text": "UNKNOWN"},
    )

    assert (
        classify_transcript_language("Bonjour", api_key="test-key", settings=capture_settings())
        is None
    )


def test_create_language_sample_uses_ffmpeg_extract_with_96k_bitrate(monkeypatch, tmp_path):
    audio = tmp_path / "voice.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "out"
    calls = []

    monkeypatch.setattr(
        language_module, "get_file_hash", lambda path, *, settings=None, services=None: "abc12345"
    )
    monkeypatch.setattr(
        language_module,
        "run_ffmpeg_extract",
        lambda **kwargs: calls.append(kwargs),
    )

    sample = create_language_sample(
        audio, output_dir, sample_seconds=30, settings=capture_settings()
    )

    assert sample == output_dir / "language_samples" / "voice_abc12345_sample.mp3"
    assert [{k: v for k, v in call.items() if k != "settings"} for call in calls] == [
        {
            "input_path": audio,
            "output_path": sample,
            "duration": 30,
            "bitrate": "96k",
            "audio_filter": (
                "silenceremove=start_periods=1:start_duration=0.5:start_threshold=-50dB"
            ),
        }
    ]


def test_detect_language_falls_back_to_de_when_classifier_fails(monkeypatch, tmp_path):
    audio = tmp_path / "voice.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "out"

    monkeypatch.setattr(
        language_module,
        "create_language_sample",
        lambda *_args, **_kwargs: tmp_path / "sample.mp3",
    )
    monkeypatch.setattr(
        language_module,
        "create_transcription",
        lambda **_kwargs: {"text": "bonjour tout le monde"},
    )
    monkeypatch.setattr(
        language_module,
        "classify_transcript_language",
        lambda *_args, **_kwargs: None,
    )

    detection = detect_language(audio, output_dir, api_key="test-key", settings=capture_settings())

    assert detection == LanguageDetection(
        language="DE",
        iso_code="de",
        confidence=0.0,
        sample_transcript="bonjour tout le monde",
        source="fallback_default",
    )


def test_detect_language_raises_when_fallback_disabled(monkeypatch, tmp_path):
    audio = tmp_path / "voice.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "out"

    monkeypatch.setenv("LANGUAGE_FALLBACK_ENABLED", "false")
    monkeypatch.setattr(
        language_module,
        "create_language_sample",
        lambda *_args, **_kwargs: tmp_path / "sample.mp3",
    )
    monkeypatch.setattr(
        language_module,
        "create_transcription",
        lambda **_kwargs: {"text": "bonjour tout le monde"},
    )
    monkeypatch.setattr(
        language_module,
        "classify_transcript_language",
        lambda *_args, **_kwargs: None,
    )

    with pytest.raises(LanguageDetectionError, match="fallback is disabled"):
        detect_language(audio, output_dir, api_key="test-key", settings=capture_settings())


def test_detect_language_uses_local_whisper_backend(monkeypatch, tmp_path):
    audio = tmp_path / "voice.m4a"
    audio.write_bytes(b"audio")
    output_dir = tmp_path / "out"

    monkeypatch.setenv("TRANSCRIPTION_BACKEND", "local")
    monkeypatch.setattr(
        language_module,
        "create_language_sample",
        lambda *_args, **_kwargs: tmp_path / "sample.mp3",
    )
    monkeypatch.setattr(
        language_module,
        "detect_language_local",
        lambda sample_path, out_dir, *, settings=None, services=None: LanguageDetection(
            language="EN",
            iso_code="en",
            confidence=0.9,
            sample_transcript="Hello there",
            source="whisper_local",
        ),
    )

    detection = detect_language(audio, output_dir, api_key="test-key", settings=capture_settings())

    assert detection.language == "EN"
    assert detection.source == "whisper_local"


def test_detect_language_local_uses_mlx_engine(monkeypatch, tmp_path):
    sample = tmp_path / "sample.wav"
    sample.write_bytes(b"wav")
    output_dir = tmp_path / "out"

    monkeypatch.setenv("LOCAL_ASR_ENGINE", "mlx_whisper")
    monkeypatch.setattr(
        "audioanalysis.adapters.asr.mlx.detect_language_mlx",
        lambda sample_path, out_dir, *, settings=None, services=None: ("DE", "Hallo"),
    )

    detection = language_module.detect_language_local(
        sample, output_dir, settings=capture_settings()
    )

    assert detection.language == "DE"
    assert detection.source == "whisper_local"
