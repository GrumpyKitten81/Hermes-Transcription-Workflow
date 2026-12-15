from __future__ import annotations

import json
from pathlib import Path

import pytest

from audioanalysis.adapters.llm.routing import ProfileModelRouter
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.profiles import (
    DEFAULT_RUN_PROFILE_PATH,
    load_run_profile,
    parse_run_profile,
    profile_from_settings,
)
from audioanalysis.config.routing import (
    apply_asr_settings,
    apply_llm_request_timeout_override,
    apply_step_overrides,
)


def test_default_run_profile_loads() -> None:
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())
    assert profile.provider == "lm_studio"
    assert "local_gemma" in profile.models
    assert "remote_qwen" in profile.models
    assert profile.resolve_step("correct_transcript") == "local_gemma"
    assert profile.resolve_step("classify_context") == "local_gemma"


def test_default_local_gemma_uses_125k_auto_max_tokens() -> None:
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())
    gemma = profile.models["local_gemma"].with_effective_context(125184)
    assert gemma.min_context_length == 125000
    assert gemma.max_tokens is None
    assert gemma.resolved_max_tokens == 83597
    assert gemma.correction_chunk_chars() == 23376


def test_remote_qwen_correction_chunk_uses_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", raising=False)
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())
    qwen = profile.models["remote_qwen"].with_effective_context(131072)
    chunk_chars = qwen.correction_chunk_chars()
    assert chunk_chars > 20000


def test_apply_step_override() -> None:
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())
    updated = apply_step_overrides(profile, ["correct_transcript=local_gemma"])
    assert updated.resolve_step("correct_transcript") == "local_gemma"


def test_apply_llm_request_timeout_override(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())
    before = next(iter(profile.models.values())).timeout_seconds
    monkeypatch.delenv("AUDIOANALYSIS_LLM_REQUEST_TIMEOUT", raising=False)
    assert apply_llm_request_timeout_override(profile, settings=capture_settings()) is profile

    monkeypatch.setenv("AUDIOANALYSIS_LLM_REQUEST_TIMEOUT", "7200")
    updated = apply_llm_request_timeout_override(profile, settings=capture_settings())
    for config in updated.models.values():
        assert config.timeout_seconds == 7200.0
    assert before != 7200.0


def test_profile_from_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_MODEL_NAME", "test/model")
    monkeypatch.setenv("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:9999/v1")
    profile = profile_from_settings(settings=capture_settings())
    default = profile.models["default"]
    assert default.model == "test/model"
    assert default.base_url.endswith("/v1")


def test_model_manager_tracks_usage(monkeypatch: pytest.MonkeyPatch) -> None:
    profile = load_run_profile(DEFAULT_RUN_PROFILE_PATH, settings=capture_settings())

    def fake_preflight(config, *, settings=None, services=None):
        return config.min_context_length

    monkeypatch.setattr(
        "audioanalysis.adapters.llm.routing.ensure_lm_studio_ready_for_config",
        fake_preflight,
    )
    monkeypatch.setattr(
        "audioanalysis.adapters.llm.routing.ensure_worker_ready",
        lambda config, *, settings=None, services=None: None,
    )

    manager = ProfileModelRouter(profile, settings=capture_settings())
    classify = manager.model_for_step("classify_context")
    assert classify.slot_id == "local_gemma"
    assert "classify_context" in manager.models_used


def test_auto_max_tokens_derives_larger_correction_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRANSCRIPT_CORRECTION_CHUNK_CHARS", raising=False)
    payload = {
        "version": 1,
        "provider": "lm_studio",
        "models": {
            "local_gemma": {
                "model": "google/gemma-4-26b-a4b-qat",
                "base_url": "http://127.0.0.1:1234/v1",
                "min_context_length": 75000,
                "max_tokens": "auto",
            }
        },
        "steps": {"correct_transcript": "local_gemma"},
    }
    profile = parse_run_profile(payload, settings=capture_settings())
    gemma = profile.models["local_gemma"].with_effective_context(75008)
    assert gemma.resolved_max_tokens > 30000
    assert gemma.correction_chunk_chars() > 8400


def test_parse_run_profile_from_json(tmp_path: Path) -> None:
    payload = {
        "version": 1,
        "provider": "lm_studio",
        "models": {
            "slot_a": {
                "model": "vendor/model-a",
                "base_url": "http://127.0.0.1:1234/v1",
                "min_context_length": 8192,
                "max_tokens": 4096,
            }
        },
        "steps": {"classify_context": "slot_a"},
    }
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    profile = parse_run_profile(
        json.loads(path.read_text(encoding="utf-8")), settings=capture_settings()
    )
    assert profile.model_for_step("classify_context").model == "vendor/model-a"


def test_parse_run_profile_asr_model_and_beam_size() -> None:
    payload = {
        "version": 1,
        "provider": "lm_studio",
        "asr": {
            "engine": "whisper_cpp",
            "model": r"C:\tools\ggml-large-v3-turbo.bin",
            "beam_size": 5,
        },
        "models": {
            "default": {
                "model": "test/model",
                "base_url": "http://127.0.0.1:1234/v1",
                "min_context_length": 8192,
            }
        },
        "steps": {"classify_context": "default"},
    }
    profile = parse_run_profile(payload, settings=capture_settings())
    assert profile.asr.engine == "whisper_cpp"
    assert profile.asr.model_path == r"C:\tools\ggml-large-v3-turbo.bin"
    assert profile.asr.beam_size == 5
    assert profile.asr_engine == "whisper_cpp"


def test_mac_ornith_run_profile_uses_whisper_cpp_engine() -> None:
    profile_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "audioanalysis"
        / "prompts"
        / "run_profile_mac_ornith.json"
    )
    profile = load_run_profile(profile_path, settings=capture_settings())
    assert profile.asr.engine == "whisper_cpp"
    assert profile.asr.beam_size == 5
    assert profile.provider == "lm_studio"
    assert profile.resolve_step("correct_transcript") == "local_gemma"


def test_mac_mlx_run_profile_uses_mlx_whisper_engine() -> None:
    profile_path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "audioanalysis"
        / "prompts"
        / "run_profile_mac_mlx.json"
    )
    profile = load_run_profile(profile_path, settings=capture_settings())
    assert profile.asr.engine == "mlx_whisper"
    assert profile.provider == "lm_studio"
    assert profile.resolve_step("correct_transcript") == "local_gemma"


def test_apply_asr_settings_sets_whisper_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WHISPER_MODEL_PATH", raising=False)
    monkeypatch.delenv("WHISPER_BEAM_SIZE", raising=False)
    profile = parse_run_profile(
        {
            "version": 1,
            "provider": "lm_studio",
            "asr": {
                "engine": "whisper_cpp",
                "model": r"C:\models\turbo.bin",
                "beam_size": 3,
            },
            "models": {
                "default": {
                    "model": "test/model",
                    "base_url": "http://127.0.0.1:1234/v1",
                    "min_context_length": 8192,
                }
            },
            "steps": {},
        },
        settings=capture_settings(),
    )
    resolved = apply_asr_settings(profile, capture_settings())
    assert resolved["LOCAL_ASR_ENGINE"] == "whisper_cpp"
    assert resolved["WHISPER_MODEL_PATH"] == r"C:\models\turbo.bin"
    assert resolved["WHISPER_BEAM_SIZE"] == "3"


def test_profile_from_env_fallback_reads_whisper_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WHISPER_MODEL_PATH", r"C:\env\model.bin")
    monkeypatch.setenv("WHISPER_BEAM_SIZE", "7")
    profile = profile_from_settings(settings=capture_settings())
    assert profile.asr.model_path == r"C:\env\model.bin"
    assert profile.asr.beam_size == 7


def test_mac_ornith_run_profile_single_llm() -> None:
    path = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "audioanalysis"
        / "prompts"
        / "run_profile_mac_ornith.json"
    )
    profile = load_run_profile(path, settings=capture_settings())
    assert profile.asr.engine == "whisper_cpp"
    assert profile.asr.beam_size == 5
    assert set(profile.models) == {"local_gemma"}
    gemma = profile.models["local_gemma"]
    assert gemma.model == "google/gemma-4-26b-a4b-qat"
    assert gemma.device == "local"
    for step, slot_id in profile.steps.items():
        assert slot_id == "local_gemma", f"step {step} should use local_gemma"


def test_explicit_local_asr_model_overrides_profile_path(tmp_path, monkeypatch):
    local = tmp_path / "turbo.bin"
    local.touch()
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(local))
    profile = parse_run_profile(
        {
            "asr": {"model": "C:/other-system/turbo.bin"},
            "models": {"local": {"model": "synthetic"}},
        },
        settings=capture_settings(),
    )
    resolved = apply_asr_settings(profile, capture_settings())
    assert resolved["WHISPER_MODEL_PATH"] == str(local)
