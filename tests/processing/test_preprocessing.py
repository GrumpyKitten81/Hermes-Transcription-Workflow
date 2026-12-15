import json
from pathlib import Path

import pytest

import audioanalysis.infrastructure.http as infrastructure_http
from audioanalysis.adapters.storage.preprocessing import save_preprocessed_transcript
from audioanalysis.bootstrap import build_services
from audioanalysis.config.contexts import load_context_config
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.contexts import format_context_correction_prompt
from audioanalysis.core.transcript import TranscriptQualityError
from audioanalysis.processing import preprocessing as preprocess_module
from audioanalysis.processing.preprocessing import (
    classify_transcript_context,
    correct_transcript,
    preprocess_transcript,
)


def test_load_context_config_parses_expected_contexts():
    config = load_context_config(settings=capture_settings())
    context_ids = [context.id for context in config["contexts"]]
    assert context_ids == ["geschaeftlich_softdev", "privat", "unklar"]
    assert config["classification_prompt"]
    assert config["correction_base_prompt"]
    softdev = next(
        context for context in config["contexts"] if context.id == "geschaeftlich_softdev"
    )
    assert softdev.terms
    assert "API" in softdev.terms
    assert "Backend" in softdev.terms


def test_correction_prompt_requires_semantic_fidelity_and_allows_only_unintelligible_omissions():
    prompt = load_context_config(settings=capture_settings())["correction_base_prompt"]

    assert "Reihenfolge des Eingangstranskripts ist bindend" in prompt
    assert "Verschiebe, vertausche, sortiere oder gruppiere nichts um" in prompt
    assert "jede verständliche Aussage, Frage und rhetorische Frage" in prompt
    assert "Negationen noch Gewissheit, Intensität, Wertung oder Unsicherheit" in prompt
    assert "Namen und Begriffe" in prompt
    assert (
        "Wirklich unverständliche oder abgebrochene ASR-Fragmente dürfen ohne Ersatz entfallen"
        in prompt
    )


def test_classify_transcript_context_returns_selected_context(monkeypatch):
    monkeypatch.setattr(
        infrastructure_http,
        "create_response",
        lambda **_kwargs: {"output_text": "geschaeftlich_softdev"},
    )

    classification = classify_transcript_context(
        "Wir besprechen das Jira Ticket.",
        api_key="test-key",
        settings=capture_settings(),
        services=build_services(),
    )

    assert classification.context_id == "geschaeftlich_softdev"
    assert classification.is_failure is False


def test_classify_transcript_context_raises_when_model_returns_unknown(monkeypatch):
    monkeypatch.setattr(
        infrastructure_http,
        "create_response",
        lambda **_kwargs: {"output_text": "unknown"},
    )

    with pytest.raises(TranscriptQualityError, match="no valid context id"):
        classify_transcript_context(
            "Hallo Welt", api_key="test-key", settings=capture_settings(), services=build_services()
        )


def test_correct_transcript_uses_context_prompt(monkeypatch):
    config = load_context_config(settings=capture_settings())
    context = next(item for item in config["contexts"] if item.id == "privat")
    captured = {}

    def fake_create_response(**kwargs):
        captured["prompt"] = kwargs["input"]
        return {"output_text": "Bereinigter Text"}

    monkeypatch.setattr(infrastructure_http, "create_response", fake_create_response)

    cleaned = correct_transcript(
        transcript="wir treffen uns morgen",
        context=context,
        language="DE",
        api_key="test-key",
        settings=capture_settings(),
        services=build_services(),
    )

    assert cleaned == "Bereinigter Text"
    assert "fortlaufenden Fließtext" in captured["prompt"]
    assert context.correction_prompt in captured["prompt"]


def test_format_context_correction_prompt_includes_terms():
    config = load_context_config(settings=capture_settings())
    context = next(item for item in config["contexts"] if item.id == "geschaeftlich_softdev")

    prompt = format_context_correction_prompt(context)

    assert context.correction_prompt in prompt
    assert "Typische Begriffe" in prompt
    assert "- API" in prompt
    assert "- Backend" in prompt


def test_load_context_config_parses_term_corrections(tmp_path):
    config_path = tmp_path / "contexts.json"
    config_path.write_text(
        json.dumps(
            {
                "classification_prompt": "{context_list}",
                "correction_base_prompt": "Korrigiere.",
                "contexts": [
                    {
                        "id": "privat",
                        "label": "Privat",
                        "classification_hint": "Privat",
                        "correction_prompt": "Privat.",
                        "terms": ["Melissa"],
                        "term_corrections": [
                            {
                                "wrong": "Melisse",
                                "correct": "Melissa",
                                "note": "Personenname",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    context = load_context_config(config_path, settings=capture_settings())["contexts"][0]
    prompt = format_context_correction_prompt(context)

    assert context.term_corrections == (
        {"wrong": "Melisse", "correct": "Melissa", "note": "Personenname"},
    )
    assert "Bekannte Falscherkennungen" in prompt
    assert "- Melisse -> Melissa (Personenname)" in prompt


def test_preprocess_transcript_raises_for_unklar_context(monkeypatch):
    monkeypatch.setattr(
        preprocess_module,
        "classify_transcript_context",
        lambda *_args, **_kwargs: preprocess_module.ContextClassification(
            context_id="unklar",
            label="Unklar – fehlgeschlagene Transkription",
            is_failure=True,
        ),
    )

    with pytest.raises(TranscriptQualityError, match="unklar"):
        preprocess_transcript(
            transcript="asdf qwer zxcv",
            language="DE",
            output_dir=Path("."),
            transcript_path=Path("transcript.txt"),
            json_path=Path("transcript.json"),
            api_key="test-key",
            settings=capture_settings(),
            services=build_services(),
        )


def test_preprocess_transcript_writes_cleaned_files(tmp_path, monkeypatch):
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    transcript_path = output_dir / "note_DE_20260101_transcript.txt"
    transcript_path.write_text("git hub pull request", encoding="utf-8")
    json_path = output_dir / "note_DE_20260101_detailed.json"
    json_path.write_text(json.dumps({"combined_text": "git hub pull request"}), encoding="utf-8")

    monkeypatch.setattr(
        preprocess_module,
        "classify_transcript_context",
        lambda *_args, **_kwargs: preprocess_module.ContextClassification(
            context_id="geschaeftlich_softdev",
            label="Geschäftlich – Softwareentwicklung",
            is_failure=False,
        ),
    )
    monkeypatch.setattr(
        preprocess_module,
        "correct_transcript",
        lambda **_kwargs: "GitHub Pull Request",
    )

    result = preprocess_transcript(
        transcript="git hub pull request",
        language="DE",
        output_dir=output_dir,
        transcript_path=transcript_path,
        json_path=json_path,
        api_key="test-key",
        settings=capture_settings(),
        services=build_services(),
    )

    cleaned_path = output_dir / "note_DE_20260101_transcript_bereinigt.txt"
    assert result.cleaned_path == cleaned_path
    assert cleaned_path.read_text(encoding="utf-8") == "GitHub Pull Request\n"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["cleaned_text"] == "GitHub Pull Request"
    assert data["context_id"] == "geschaeftlich_softdev"


def test_save_preprocessed_transcript_updates_json_and_cleaned_file(tmp_path):
    transcript_path = tmp_path / "voice_DE_20260101_transcript.txt"
    transcript_path.write_text("original", encoding="utf-8")
    json_path = tmp_path / "voice_DE_20260101_detailed.json"
    json_path.write_text('{"combined_text":"original"}', encoding="utf-8")
    classification = preprocess_module.ContextClassification(
        context_id="privat",
        label="Privat",
        is_failure=False,
    )

    cleaned_path = save_preprocessed_transcript(
        transcript_path=transcript_path,
        json_path=json_path,
        original_text="original",
        cleaned_text="bereinigt",
        classification=classification,
        settings=capture_settings(),
    )

    assert cleaned_path.name == "voice_DE_20260101_transcript_bereinigt.txt"
    assert cleaned_path.read_text(encoding="utf-8") == "bereinigt\n"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["original_text"] == "original"
    assert data["context_label"] == "Privat"
