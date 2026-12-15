import pytest

from audioanalysis.adapters.llm import preflight as preflight_module
from audioanalysis.adapters.llm.preflight import (
    ensure_lm_studio_ready,
    ensure_openai_compatible_ready_for_config,
    is_model_loaded_with_context,
    load_lm_studio_model,
    parse_lm_studio_link_status,
    resolve_model_key,
    resolve_target_context_length,
)
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.models import LlmModelConfig


def test_resolve_model_key_matches_publisher_prefix():
    models = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "display_name": "Gemma 4 26B A4B QAT",
            "loaded_instances": [],
        }
    ]

    assert resolve_model_key("gemma-4-26b-a4b-qat", models) == "google/gemma-4-26b-a4b-qat"


def test_resolve_model_key_prefers_loaded_duplicate():
    models = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "format": "gguf",
            "max_context_length": 262144,
            "loaded_instances": [],
        },
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "format": "mlx",
            "max_context_length": 262144,
            "loaded_instances": [
                {"config": {"context_length": 262144}},
            ],
        },
    ]

    assert resolve_model_key("google/gemma-4-26b-a4b-qat", models) == "google/gemma-4-26b-a4b-qat"


def test_resolve_target_context_length_uses_loaded_or_max_available():
    models = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "max_context_length": 262144,
            "loaded_instances": [
                {"config": {"context_length": 262144}},
            ],
        }
    ]

    assert resolve_target_context_length("google/gemma-4-26b-a4b-qat", models, 50176) == 262144

    unloaded = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "max_context_length": 262144,
            "loaded_instances": [],
        }
    ]
    assert resolve_target_context_length("google/gemma-4-26b-a4b-qat", unloaded, 50176) == 262144


def test_parse_lm_studio_link_status_extracts_remote_device():
    output = """This device: i714700KF
Status: Online

Found 1 device:

  - MacStudlexander.home
    Status: connected
    Identifier: abc123
    Loaded Models Instances:
      - google/gemma-4-26b-a4b-qat
"""

    status = parse_lm_studio_link_status(output)

    assert status is not None
    assert status.local_device == "i714700KF"
    assert status.remote_devices[0][0] == "MacStudlexander.home"
    assert status.remote_devices[0][2] == ("google/gemma-4-26b-a4b-qat",)


def test_is_model_loaded_with_context_true_when_sufficient():
    models = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "loaded_instances": [
                {"config": {"context_length": 50176}},
            ],
        }
    ]

    assert is_model_loaded_with_context(models, "google/gemma-4-26b-a4b-qat", 50176)


def test_is_model_loaded_with_context_false_when_missing():
    models = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "loaded_instances": [],
        }
    ]

    assert not is_model_loaded_with_context(models, "google/gemma-4-26b-a4b-qat", 50176)


def test_ensure_lm_studio_ready_skips_load_when_already_loaded(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_NAME", "google/gemma-4-26b-a4b-qat")
    monkeypatch.setenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", "50176")

    models = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "loaded_instances": [
                {"config": {"context_length": 50176}},
            ],
        }
    ]

    monkeypatch.setattr(preflight_module, "fetch_lm_studio_models", lambda **kwargs: models)
    monkeypatch.setattr(
        preflight_module,
        "fetch_lm_studio_link_status",
        lambda *, settings=None, services=None: None,
    )
    monkeypatch.setattr(
        preflight_module,
        "fetch_lm_studio_context_length",
        lambda **kwargs: 50176,
    )
    monkeypatch.setattr(
        preflight_module, "ensure_local_worker_ready", lambda *, settings=None, services=None: None
    )
    load_calls: list[str] = []
    monkeypatch.setattr(
        preflight_module,
        "load_lm_studio_model",
        lambda model_key, context_length, **kwargs: load_calls.append(model_key),
    )

    assert ensure_lm_studio_ready(settings=capture_settings()) == 50176
    assert load_calls == []


def test_ensure_lm_studio_ready_loads_when_missing(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_NAME", "google/gemma-4-26b-a4b-qat")
    monkeypatch.setenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", "50176")
    monkeypatch.setenv("LM_STUDIO_AUTO_LOAD", "1")

    models = [
        {
            "type": "llm",
            "key": "google/gemma-4-26b-a4b-qat",
            "loaded_instances": [],
        }
    ]
    load_calls: list[tuple[str, int]] = []

    monkeypatch.setattr(preflight_module, "fetch_lm_studio_models", lambda **kwargs: models)
    monkeypatch.setattr(
        preflight_module,
        "fetch_lm_studio_link_status",
        lambda *, settings=None, services=None: None,
    )
    monkeypatch.setattr(
        preflight_module,
        "load_lm_studio_model",
        lambda model_key, context_length, **kwargs: load_calls.append((model_key, context_length))
        or {"status": "loaded"},
    )
    monkeypatch.setattr(
        preflight_module,
        "verify_lm_studio_context_length",
        lambda *, settings=None, services=None: 50176,
    )
    monkeypatch.setattr(
        preflight_module, "ensure_local_worker_ready", lambda *, settings=None, services=None: None
    )

    assert ensure_lm_studio_ready(settings=capture_settings()) == 50176
    assert load_calls == [("google/gemma-4-26b-a4b-qat", 50176)]


def test_load_lm_studio_model_posts_to_v1_endpoint(monkeypatch):
    captured: dict[str, object] = {}

    def fake_post_json(path, payload, **kwargs):
        captured["path"] = path
        captured["payload"] = payload
        captured["kwargs"] = kwargs
        return {"status": "loaded"}

    monkeypatch.setattr(preflight_module, "post_json", fake_post_json)

    response = load_lm_studio_model(
        "google/gemma-4-26b-a4b-qat", 50176, settings=capture_settings()
    )

    assert response["status"] == "loaded"
    assert captured["path"] == "/api/v1/models/load"
    assert captured["payload"] == {
        "model": "google/gemma-4-26b-a4b-qat",
        "context_length": 50176,
        "echo_load_config": True,
    }


def _strata_slot_config(*, settings=None, services=None) -> LlmModelConfig:
    return LlmModelConfig(
        slot_id="local_strata",
        model="qwen3.8-flash-next-iq3_s",
        base_url="http://127.0.0.1:8080/v1",
        min_context_length=131072,
        max_tokens=None,
        reasoning_effort=None,
        timeout_seconds=3600.0,
        device="strata",
        settings=capture_settings(),
    )


def test_ensure_openai_compatible_ready_for_config_matches_model_id(monkeypatch):
    config = _strata_slot_config()
    monkeypatch.setattr(
        preflight_module,
        "fetch_openai_compatible_models",
        lambda **kwargs: [{"id": "qwen3.8-flash-next-iq3_s"}],
    )
    monkeypatch.setattr(
        preflight_module, "should_run_worker_probe", lambda *, settings=None, services=None: True
    )
    probe_calls: list[LlmModelConfig] = []
    monkeypatch.setattr(
        preflight_module,
        "ensure_worker_ready",
        lambda model, *, settings=None, services=None: probe_calls.append(model),
    )

    context_length = ensure_openai_compatible_ready_for_config(config, settings=capture_settings())

    assert context_length == 131072
    assert probe_calls == [config]


def test_ensure_openai_compatible_ready_for_config_rejects_missing_model(monkeypatch):
    config = _strata_slot_config()
    monkeypatch.setattr(
        preflight_module,
        "fetch_openai_compatible_models",
        lambda **kwargs: [{"id": "other-model"}],
    )

    with pytest.raises(preflight_module.LocalModelError, match="not found in /models"):
        ensure_openai_compatible_ready_for_config(config, settings=capture_settings())
