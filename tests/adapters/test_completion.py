import json
import os

import pytest

import audioanalysis.adapters.llm.context as llm_context
import audioanalysis.adapters.llm.readiness as llm_readiness
import audioanalysis.core.llm_options as core_llm_options
from audioanalysis.adapters.llm import completion as completion_module
from audioanalysis.adapters.llm import context as _context_backend
from audioanalysis.adapters.llm.completion import (
    build_llm_diagnostics,
    complete_json,
    complete_text,
    extract_assistant_content,
    extract_finish_reason,
)
from audioanalysis.adapters.llm.context import (
    extract_loaded_context_length,
    fetch_lm_studio_context_length,
    verify_lm_studio_context_length,
)
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.llm import (
    DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH,
    DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS,
    LocalModelError,
)
from audioanalysis.core.llm_options import (
    local_model_effective_context_length,
    local_model_extra_body,
    local_model_min_context_length,
    local_model_name,
    local_model_temperature,
    local_model_timeout,
    local_reasoning_effort,
    model_identifiers_match,
    model_uses_qwen_reasoning_effort,
    normalize_model_identifier,
    resolve_api_reasoning_effort,
    validate_context_length,
)
from audioanalysis.infrastructure.http import OpenAIRestError, create_chat_completion


def test_local_model_name_defaults_to_gemma(monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL_NAME", raising=False)
    assert local_model_name(settings=capture_settings()) == "gemma-4-26B-a4b"


def test_local_reasoning_effort_defaults_to_medium(monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL_REASONING_EFFORT", raising=False)
    assert local_reasoning_effort(settings=capture_settings()) == "medium"


def test_local_reasoning_effort_none_disables_parameter(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "none")
    assert local_reasoning_effort(settings=capture_settings()) is None


def test_resolve_api_reasoning_effort_sends_none_for_lm_studio_gemma(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "none")
    monkeypatch.setenv("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1")
    assert (
        resolve_api_reasoning_effort(
            None, model_name="google/gemma-4-26b-a4b-qat", settings=capture_settings()
        )
        == "none"
    )


def test_resolve_api_reasoning_effort_sends_low_for_qwen_when_none(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "none")
    monkeypatch.setenv("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:1234/v1")
    assert (
        resolve_api_reasoning_effort(
            None, model_name="qwen/qwen3.8-27b", settings=capture_settings()
        )
        == "low"
    )


def test_model_uses_qwen_reasoning_effort():
    assert model_uses_qwen_reasoning_effort("qwen/qwen3.8-27b")
    assert not model_uses_qwen_reasoning_effort("google/gemma-4-26b-a4b-qat")


def test_resolve_api_reasoning_effort_omits_none_outside_lm_studio(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "none")
    monkeypatch.setenv("LOCAL_MODEL_BASE_URL", "http://127.0.0.1:9000/v1")
    monkeypatch.setattr(
        core_llm_options, "uses_lm_studio_reasoning", lambda *, settings=None, services=None: False
    )
    assert resolve_api_reasoning_effort(None, settings=capture_settings()) is None


def test_local_model_timeout_defaults_to_long_local_run(monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL_TIMEOUT", raising=False)
    monkeypatch.delenv("OPENAI_TIMEOUT", raising=False)

    assert local_model_timeout(settings=capture_settings()) == DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS


def test_local_model_timeout_is_not_shortened_by_openai_timeout(monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL_TIMEOUT", raising=False)
    monkeypatch.setenv("OPENAI_TIMEOUT", "120")

    assert local_model_timeout(settings=capture_settings()) == DEFAULT_LOCAL_MODEL_TIMEOUT_SECONDS


def test_local_model_temperature_parses_configured_value(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_TEMPERATURE", "0")

    assert local_model_temperature(settings=capture_settings()) == 0.0


def test_local_model_temperature_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_TEMPERATURE", "cold")

    with pytest.raises(LocalModelError, match="LOCAL_MODEL_TEMPERATURE"):
        local_model_temperature(settings=capture_settings())


def test_local_model_extra_body_parses_chat_template_kwargs(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')

    assert local_model_extra_body(settings=capture_settings()) == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_local_model_extra_body_rejects_invalid_json(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_CHAT_TEMPLATE_KWARGS", "{not-json")

    with pytest.raises(LocalModelError, match="LOCAL_MODEL_CHAT_TEMPLATE_KWARGS"):
        local_model_extra_body(settings=capture_settings())


def test_local_reasoning_effort_rejects_invalid_value(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "turbo")
    with pytest.raises(LocalModelError, match="LOCAL_MODEL_REASONING_EFFORT"):
        local_reasoning_effort(settings=capture_settings())


def test_extract_assistant_content_ignores_reasoning_fields():
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Bereinigter Text",
                    "reasoning_content": "Interne Überlegungen",
                }
            }
        ]
    }

    assert extract_assistant_content(response) == "Bereinigter Text"


def test_extract_assistant_content_falls_back_to_reasoning_content():
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "fortify-scan-review",
                }
            }
        ]
    }

    assert extract_assistant_content(response) == "fortify-scan-review"


def test_extract_finish_reason_reads_first_choice():
    response = {"choices": [{"finish_reason": "length", "message": {"content": "x"}}]}
    assert extract_finish_reason(response) == "length"


def test_complete_text_raises_when_finish_reason_is_length(monkeypatch):
    def fake_create_chat_completion(**_kwargs):
        return {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "Abgeschnitten"},
                }
            ]
        }

    monkeypatch.setattr(completion_module, "create_chat_completion", fake_create_chat_completion)

    with pytest.raises(LocalModelError, match="finish_reason=length"):
        complete_text("System", "User", operation="correct_transcript", settings=capture_settings())


def test_complete_text_allows_length_truncation_when_disabled(monkeypatch):
    def fake_create_chat_completion(**_kwargs):
        return {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {"role": "assistant", "content": "q3-priorisierung"},
                }
            ]
        }

    monkeypatch.setattr(completion_module, "create_chat_completion", fake_create_chat_completion)

    assert (
        complete_text(
            "System",
            "User",
            operation="infer_recording_label",
            fail_on_length_truncation=False,
            settings=capture_settings(),
        )
        == "q3-priorisierung"
    )


def test_complete_text_sends_reasoning_effort(monkeypatch):
    captured: dict[str, object] = {}

    def fake_create_chat_completion(**kwargs):
        captured.update(kwargs)
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Ergebnis",
                        "reasoning_content": "Denkprozess",
                    }
                }
            ]
        }

    monkeypatch.setattr(completion_module, "create_chat_completion", fake_create_chat_completion)
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "high")

    result = complete_text("System", "User", operation="test_op", settings=capture_settings())

    assert result == "Ergebnis"
    assert captured["reasoning_effort"] == "high"
    assert captured["model"] == local_model_name(settings=capture_settings())
    assert captured["timeout"] == local_model_timeout(settings=capture_settings())


def test_complete_json_disables_reasoning_effort(monkeypatch):
    captured: dict[str, object] = {}

    def fake_create_chat_completion(**kwargs):
        captured.update(kwargs)
        return {"choices": [{"message": {"role": "assistant", "content": "{}"}}]}

    monkeypatch.setattr(completion_module, "create_chat_completion", fake_create_chat_completion)
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "high")

    result = complete_json(
        "System", "User", operation="extract_requirements", settings=capture_settings()
    )

    assert result == "{}"
    assert "reasoning_effort" not in captured


@pytest.mark.parametrize(
    "name,expected",
    [("google/gemma-4-26b-a4b-qat", "none"), ("qwen3.8-27b-oq4e-mtp-textonly", "low")],
)
def test_profile_disabled_reasoning_ignores_legacy_environment(monkeypatch, name, expected):
    from audioanalysis.config.profiles import parse_run_profile

    captured = {}
    monkeypatch.setenv("LOCAL_MODEL_REASONING_EFFORT", "high")
    monkeypatch.setattr(
        core_llm_options, "uses_lm_studio_reasoning", lambda *, settings=None, services=None: True
    )
    monkeypatch.setattr(
        completion_module,
        "create_chat_completion",
        lambda **kw: (captured.update(kw) or {"choices": [{"message": {"content": "{}"}}]}),
    )
    profile = parse_run_profile(
        {"models": {"test": {"model": name, "reasoning_effort": "none"}}},
        settings=capture_settings(),
    )
    assert (
        complete_json("System", "User", model=profile.models["test"], settings=capture_settings())
        == "{}"
    )
    assert captured["reasoning_effort"] == expected


def test_complete_text_forwards_provider_chat_template_options(monkeypatch):
    captured: dict[str, object] = {}

    def fake_create_chat_completion(**kwargs):
        captured.update(kwargs)
        return {"choices": [{"message": {"role": "assistant", "content": "Ergebnis"}}]}

    monkeypatch.setattr(completion_module, "create_chat_completion", fake_create_chat_completion)
    monkeypatch.setenv("LOCAL_MODEL_TEMPERATURE", "0")
    monkeypatch.setenv("LOCAL_MODEL_CHAT_TEMPLATE_KWARGS", '{"enable_thinking": false}')

    result = complete_text(
        "System", "User", operation="provider_options_test", settings=capture_settings()
    )

    assert result == "Ergebnis"
    assert captured["temperature"] == 0.0
    assert captured["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_create_chat_completion_includes_reasoning_effort(monkeypatch):
    captured = {}

    def fake_request_json(
        path,
        api_key,
        body,
        content_type,
        timeout=None,
        base_url=None,
        *,
        settings=None,
        services=None,
    ):
        captured["body"] = body
        return {"choices": []}

    monkeypatch.setattr("audioanalysis.infrastructure.http._request_json", fake_request_json)

    create_chat_completion(
        model="gemma-4-26B-a4b",
        messages=[{"role": "user", "content": "Hi"}],
        api_key="",
        reasoning_effort="medium",
        base_url="http://127.0.0.1:1234/v1",
        settings=capture_settings(),
    )

    payload = json.loads(captured["body"].decode("utf-8"))
    assert payload["reasoning_effort"] == "medium"


def test_complete_text_timeout_includes_diagnostics(monkeypatch):
    def fake_create_chat_completion(**_kwargs):
        raise OpenAIRestError(
            "OpenAI API request timed out after 120s on /chat/completions: timed out"
        )

    monkeypatch.setattr(completion_module, "create_chat_completion", fake_create_chat_completion)
    monkeypatch.setattr(
        core_llm_options, "uses_lm_studio_reasoning", lambda *, settings=None, services=None: False
    )
    monkeypatch.setenv("LOCAL_MODEL_TIMEOUT", "120")

    with pytest.raises(LocalModelError) as exc_info:
        complete_text(
            "System prompt",
            "User prompt with transcript",
            operation="correct_transcript",
            extra={"transcript_chars": 25000},
            settings=capture_settings(),
        )

    message = str(exc_info.value)
    assert "nicht rechtzeitig geantwortet" in message
    assert "timed out after 120s" in message
    assert "operation: correct_transcript" in message
    assert "Analyse-Worker" in message
    assert "total_prompt_chars:" in message
    assert "transcript_chars: 25000" in message
    assert "system_prompt_chars:" in message
    assert "user_prompt_chars:" in message


def test_worker_recovery_hint_uses_lm_studio_on_windows_profile(monkeypatch):
    monkeypatch.setattr(
        core_llm_options, "uses_lm_studio_reasoning", lambda *, settings=None, services=None: True
    )
    hint = core_llm_options.worker_recovery_hint()
    assert "audioanalysis doctor" in hint
    assert "slotctl" not in hint


def test_worker_recovery_hint_uses_configured_server(monkeypatch):
    monkeypatch.setattr(
        core_llm_options, "uses_lm_studio_reasoning", lambda *, settings=None, services=None: False
    )
    hint = core_llm_options.worker_recovery_hint()
    assert "audioanalysis doctor" in hint
    exc = OpenAIRestError(
        "API connection lost on /chat/completions: Remote end closed connection without response "
        "(server closed the connection without a response)"
    )
    assert completion_module.classify_rest_failure(exc) == "connection_lost"


def test_ensure_local_worker_ready_raises_clear_error_on_timeout(monkeypatch):
    def fake_create_chat_completion(**_kwargs):
        raise OpenAIRestError(
            "OpenAI API request timed out after 60s on /chat/completions: timed out"
        )

    monkeypatch.setattr(llm_readiness, "create_chat_completion", fake_create_chat_completion)
    monkeypatch.setattr(
        core_llm_options, "uses_lm_studio_reasoning", lambda *, settings=None, services=None: False
    )
    monkeypatch.setenv("LOCAL_WORKER_PROBE_TIMEOUT", "60")

    with pytest.raises(LocalModelError) as exc_info:
        llm_readiness.ensure_local_worker_ready(settings=capture_settings())

    message = str(exc_info.value)
    assert "operation: probe_local_worker" in message
    assert "Analyse-Worker" in message


def test_build_llm_diagnostics_reports_sizes():
    diag = build_llm_diagnostics(
        "abc",
        "defghij",
        operation="analyze_transcript",
        base_url="http://127.0.0.1:1234/v1",
        model_name="test/model",
        timeout_seconds=1200.0,
        extra={"source_transcript_chars": 7},
        settings=capture_settings(),
    )

    assert diag.system_chars == 3
    assert diag.user_chars == 7
    assert diag.total_chars == 10
    assert "source_transcript_chars: 7" in diag.format_error(RuntimeError("failed"))


def test_normalize_model_identifier_strips_publisher_prefix():
    assert normalize_model_identifier("google/gemma-4-26b-a4b") == "gemma-4-26b-a4b"
    assert normalize_model_identifier("gemma-4-26B-a4b") == "gemma-4-26b-a4b"


def test_model_identifiers_match_configured_name():
    assert model_identifiers_match("gemma-4-26B-a4b", "google/gemma-4-26b-a4b")
    assert not model_identifiers_match("gemma-4-26B-a4b", "llama-3.1-8b")


def test_extract_loaded_context_length_reads_v1_payload():
    payload = {
        "models": [
            {
                "type": "llm",
                "key": "google/gemma-4-26b-a4b",
                "display_name": "Gemma 4 26B A4B",
                "max_context_length": 262144,
                "loaded_instances": [
                    {
                        "id": "google/gemma-4-26b-a4b",
                        "config": {"context_length": 131072, "offload_kv_cache_to_gpu": True},
                    }
                ],
            }
        ]
    }

    context_length, max_context = extract_loaded_context_length(payload, "gemma-4-26B-a4b")

    assert context_length == 131072
    assert max_context == 262144


def test_fetch_lm_studio_context_length_uses_v1_models(monkeypatch):
    def fake_get_json(path, **kwargs):
        assert path == "/api/v1/models"
        return {
            "models": [
                {
                    "type": "llm",
                    "key": "google/gemma-4-26b-a4b",
                    "loaded_instances": [
                        {"config": {"context_length": 65536}},
                    ],
                }
            ]
        }

    monkeypatch.setattr(_context_backend, "get_json", fake_get_json)

    assert (
        fetch_lm_studio_context_length(model_name="gemma-4-26B-a4b", settings=capture_settings())
        == 65536
    )


def test_verify_lm_studio_context_length_rejects_small_cache(monkeypatch):
    monkeypatch.setattr(
        llm_context,
        "fetch_lm_studio_context_length",
        lambda **kwargs: 4096,
    )
    monkeypatch.delenv("LOCAL_MODEL_SKIP_CONTEXT_CHECK", raising=False)

    with pytest.raises(LocalModelError, match="Kontextlänge"):
        verify_lm_studio_context_length(settings=capture_settings())


def test_verify_lm_studio_context_length_accepts_sufficient_cache(monkeypatch):
    monkeypatch.setattr(
        llm_context,
        "fetch_lm_studio_context_length",
        lambda **kwargs: DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH,
    )

    assert (
        verify_lm_studio_context_length(settings=capture_settings())
        == DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH
    )


def test_verify_lm_studio_context_length_can_be_skipped(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_SKIP_CONTEXT_CHECK", "1")
    monkeypatch.delenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", raising=False)
    monkeypatch.setattr(
        llm_context,
        "fetch_lm_studio_context_length",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("should not fetch")),
    )

    assert (
        verify_lm_studio_context_length(settings=capture_settings())
        == DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH
    )


def test_local_model_min_context_length_defaults_to_64k(monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", raising=False)

    assert (
        local_model_min_context_length(settings=capture_settings())
        == DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH
    )


def test_context_length_resolution_does_not_change_process_settings(monkeypatch):
    monkeypatch.delenv("LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH", raising=False)
    assert validate_context_length(262144) == 262144
    assert "LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH" not in os.environ


def test_local_model_effective_context_length_respects_minimum(monkeypatch):
    monkeypatch.setenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", "196608")
    monkeypatch.setenv("LOCAL_MODEL_EFFECTIVE_CONTEXT_LENGTH", "65536")
    assert local_model_effective_context_length(settings=capture_settings()) == 196608


@pytest.mark.parametrize(
    "provider,engine,expected",
    [
        ("lm_studio", "mlx_whisper", "low"),
        ("openai_compatible", "whisper_cpp", None),
    ],
)
def test_profile_provider_controls_reasoning_independently_of_asr(provider, engine, expected):
    from audioanalysis.core.settings import RuntimeSettings

    assert (
        resolve_api_reasoning_effort(
            "none",
            model_name="qwen3-test",
            provider=provider,
            settings=RuntimeSettings({"LOCAL_ASR_ENGINE": engine}),
        )
        == expected
    )


def test_legacy_reasoning_compatibility_does_not_depend_on_asr_engine():
    from audioanalysis.core.llm_options import uses_lm_studio_reasoning
    from audioanalysis.core.settings import RuntimeSettings

    for engine in ("whisper_cpp", "mlx_whisper"):
        settings = RuntimeSettings(
            {"LOCAL_ASR_ENGINE": engine, "LOCAL_MODEL_BASE_URL": "http://localhost:8080/v1"}
        )
        assert not uses_lm_studio_reasoning(settings=settings)


def test_openai_profile_requests_do_not_inherit_asr_reasoning_policy(monkeypatch):
    from audioanalysis.config.profiles import parse_run_profile
    from audioanalysis.core.settings import RuntimeSettings

    captured = {}

    def request(**kwargs):
        captured.update(kwargs)
        return {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(completion_module, "create_chat_completion", request)
    settings = RuntimeSettings({"LOCAL_ASR_ENGINE": "whisper_cpp"})
    profile = parse_run_profile(
        {
            "provider": "openai_compatible",
            "models": {"remote": {"model": "qwen3-test", "reasoning_effort": "none"}},
        },
        settings=settings,
    )
    assert (
        complete_json("system", "text", model=profile.models["remote"], settings=settings) == "{}"
    )
    assert "reasoning_effort" not in captured
