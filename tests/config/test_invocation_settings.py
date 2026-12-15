import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest

from audioanalysis.adapters.llm import completion
from audioanalysis.config import asr
from audioanalysis.config.asr import resolve_asr_settings
from audioanalysis.core.settings import RuntimeSettings


def test_settings_are_an_immutable_snapshot():
    original = {"LOCAL_MODEL_API_KEY": "synthetic-private-value"}
    settings = RuntimeSettings(original)
    original["LOCAL_MODEL_API_KEY"] = "changed"
    assert settings["LOCAL_MODEL_API_KEY"] == "synthetic-private-value"
    with pytest.raises(TypeError):
        settings.inputs["LOCAL_MODEL_API_KEY"] = "changed"
    assert "synthetic-private-value" not in repr(settings)
    assert dict(settings.with_values({"LOCAL_MODEL_NAME": "second"})) == {
        "LOCAL_MODEL_API_KEY": "synthetic-private-value",
        "LOCAL_MODEL_NAME": "second",
    }
    assert "LOCAL_MODEL_NAME" not in settings


def test_concurrent_requests_keep_model_credentials_and_options_separate(monkeypatch):
    before = dict(os.environ)
    barrier = threading.Barrier(2)
    captured = {}

    def request(**kwargs):
        barrier.wait(timeout=5)
        captured[kwargs["model"]] = (kwargs["base_url"], kwargs["api_key"], kwargs["temperature"])
        return {"choices": [{"message": {"content": kwargs["model"]}, "finish_reason": "stop"}]}

    monkeypatch.setattr(completion, "create_chat_completion", request)
    settings = [
        RuntimeSettings(
            {
                "LOCAL_MODEL_NAME": name,
                "LOCAL_MODEL_API_KEY": name + "-key",
                "LOCAL_MODEL_BASE_URL": "http://" + name + "/v1",
                "LOCAL_MODEL_TEMPERATURE": temperature,
            }
        )
        for name, temperature in (("one", "0.1"), ("two", "0.7"))
    ]
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(completion.complete_text, "system", "text", settings=s)
            for s in settings
        ]
        assert [f.result(timeout=10) for f in futures] == ["one", "two"]
    assert captured == {
        "one": ("http://one/v1", "one-key", 0.1),
        "two": ("http://two/v1", "two-key", 0.7),
    }
    assert dict(os.environ) == before


def test_termux_asr_defaults_are_resolved_per_invocation(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(asr, "os", SimpleNamespace(name="posix", cpu_count=os.cpu_count))
    termux = resolve_asr_settings(RuntimeSettings({"TERMUX_VERSION": "synthetic"}))
    desktop = resolve_asr_settings(RuntimeSettings())
    assert termux.model.name == "ggml-medium.bin"
    assert termux.model.parent.parent.name == "whisper.cpp"
    assert desktop.model.name == "ggml-large-v3-turbo.bin"
    assert termux.model != desktop.model


def test_arbitrarily_named_slot_credentials_are_redacted_at_http_boundary(monkeypatch):
    import io
    from urllib.error import HTTPError

    from audioanalysis.config.profiles import parse_run_profile
    from audioanalysis.infrastructure import http

    secret = "synthetic-arbitrary-credential"
    settings = RuntimeSettings({"CUSTOM_AUTH": secret})
    profile = parse_run_profile(
        {"models": {"slot": {"model": "synthetic", "api_key_env": "CUSTOM_AUTH"}}},
        settings=settings,
    )

    def reject(request, **kwargs):
        raise HTTPError(request.full_url, 401, "denied", {}, io.BytesIO(secret.encode()))

    monkeypatch.setattr(http, "urlopen", reject)
    with pytest.raises(http.OpenAIRestError) as error:
        http.get_json("/models", api_key=profile.models["slot"].api_key)
    assert secret not in str(error.value)
    assert "[redacted]" in str(error.value)
    assert secret not in repr(profile.models["slot"])


def test_settings_obey_the_mapping_protocol():
    settings = RuntimeSettings({"name": "one", "other": "two"})
    assert list(settings.values()) == ["one", "two"]
    assert dict(settings.items()) == {"name": "one", "other": "two"}
    assert settings.get("missing", 7) == 7


def test_run_profile_copies_and_freezes_slot_and_step_maps():
    from audioanalysis.core.models import RunProfile

    slots = {}
    steps = {"correct_transcript": "local"}
    profile = RunProfile(version=1, provider="lm_studio", models=slots, steps=steps)
    slots["unexpected"] = None
    steps["correct_transcript"] = "changed"
    assert not profile.models
    assert profile.steps["correct_transcript"] == "local"
    with pytest.raises(TypeError):
        profile.models["other"] = None
    with pytest.raises(TypeError):
        profile.steps["correct_transcript"] = "other"


def test_requirement_budget_respects_the_configured_minimum_context():
    from audioanalysis.core.chunking import derive_requirements_chunk_chars
    from audioanalysis.core.requirement_budget import requirements_chunk_chars

    settings = RuntimeSettings(
        {"LOCAL_MODEL_MIN_CONTEXT_LENGTH": "131072", "LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH": "1024"}
    )
    assert requirements_chunk_chars(settings=settings) == derive_requirements_chunk_chars(
        131072, settings=settings
    )
