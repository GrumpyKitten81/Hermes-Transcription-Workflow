import json

import pytest

from audioanalysis.application.correction import CorrectionResult
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.requirements import load_requirements_config, load_requirements_template
from audioanalysis.core.chunking import derive_requirements_chunk_chars
from audioanalysis.core.llm import DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH
from audioanalysis.core.requirement_budget import requirements_chunk_chars
from audioanalysis.core.requirements import (
    RequirementsConfigError,
    merge_requirements,
    merge_topic_classifications,
    resolve_requirement_topic_id,
    validate_requirements_payload,
)
from audioanalysis.processing.json_response import parse_llm_json, parse_llm_json_with_repair
from audioanalysis.processing.prompts import (
    build_requirements_extraction_prompts,
    build_topic_classification_prompts,
)
from audioanalysis.processing.requirements import (
    extract_requirements_from_transcript,
    requirements_classification_max_tokens,
    requirements_extraction_max_tokens,
    should_extract_requirements,
)


def test_load_requirements_config_parses_topics():
    config = load_requirements_config(settings=capture_settings())
    topic_ids = [topic.id for topic in config["topics"]]
    assert topic_ids == [
        "software_produkte",
        "ki_assistenten",
        "arbeitsprozesse",
        "andere_arbeitspakete",
    ]
    assert config["trigger_context_id"] == "geschaeftlich_softdev"


def test_build_topic_classification_prompts_includes_transcript():
    system_prompt, user_prompt = build_topic_classification_prompts(
        "Wir brauchen Aufgabenportal-Anpassungen.",
        template=load_requirements_template(None, settings=capture_settings()),
    )

    assert "Mehrere Bereiche" in system_prompt or "JSON" in system_prompt
    assert "software_produkte" in user_prompt
    assert "Wir brauchen Aufgabenportal-Anpassungen." in user_prompt


def test_build_topic_classification_prompts_includes_segment_hint():
    _, user_prompt = build_topic_classification_prompts(
        "Abschnittstext.",
        segment_index=2,
        total_segments=5,
        template=load_requirements_template(None, settings=capture_settings()),
    )

    assert "Abschnitt 2 von 5" in user_prompt
    assert "Abschnittstext." in user_prompt


def test_requirements_chunk_chars_derives_from_context(monkeypatch):
    monkeypatch.delenv("REQUIREMENTS_CHUNK_CHARS", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", raising=False)
    expected = derive_requirements_chunk_chars(
        DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH, 30000, settings=capture_settings()
    )
    assert requirements_chunk_chars(settings=capture_settings()) == expected


def test_merge_topic_classifications_or_present_flags():
    config = load_requirements_config(settings=capture_settings())
    merged = merge_topic_classifications(
        [
            {
                "topics_present": ["software_produkte"],
                "topics": [
                    {
                        "id": "software_produkte",
                        "label": "Softwareentwicklung",
                        "present": True,
                        "rationale": "Aufgabenportal im ersten Teil",
                    },
                    {
                        "id": "ki_assistenten",
                        "label": "KI",
                        "present": False,
                        "rationale": "",
                    },
                ],
            },
            {
                "topics_present": ["ki_assistenten"],
                "topics": [
                    {
                        "id": "software_produkte",
                        "label": "Softwareentwicklung",
                        "present": False,
                        "rationale": "",
                    },
                    {
                        "id": "ki_assistenten",
                        "label": "KI",
                        "present": True,
                        "rationale": "Copilot im zweiten Teil",
                    },
                ],
            },
        ],
        config["topics"],
    )

    assert set(merged["topics_present"]) == {"software_produkte", "ki_assistenten"}
    topics_by_id = {topic["id"]: topic for topic in merged["topics"]}
    assert topics_by_id["software_produkte"]["present"] is True
    assert topics_by_id["ki_assistenten"]["present"] is True
    assert "Aufgabenportal im ersten Teil" in topics_by_id["software_produkte"]["rationale"]
    assert "Copilot im zweiten Teil" in topics_by_id["ki_assistenten"]["rationale"]


def test_merge_requirements_deduplicates_by_statement():
    merged = merge_requirements(
        [
            [
                {
                    "id": "req-001",
                    "statement": "Das Aufgabenportal muss Aufgaben nach Priorität filtern können.",
                    "topic_ids": ["software_produkte"],
                    "source": {
                        "quote": "Aufgaben nach Priorität filtern",
                        "context": "Erster Chunk.",
                    },
                    "metadata": {"priority_hint": "explizit", "requirement_type": "functional"},
                }
            ],
            [
                {
                    "id": "req-002",
                    "statement": (
                        "  das aufgabenportal   muss aufgaben nach " "priorität filtern können. "
                    ),
                    "topic_ids": ["software_produkte"],
                    "source": {"quote": "Duplikat", "context": "Zweiter Chunk."},
                    "metadata": {"priority_hint": "implizit", "requirement_type": "functional"},
                },
                {
                    "id": "req-003",
                    "statement": "Die API muss unter 200 ms antworten.",
                    "topic_ids": ["software_produkte"],
                    "source": {"quote": "200 ms", "context": "Zweiter Chunk."},
                    "metadata": {"priority_hint": "explizit", "requirement_type": "non_functional"},
                },
            ],
        ]
    )

    assert len(merged) == 2
    assert merged[0]["source"]["quote"] == "Aufgaben nach Priorität filtern"
    assert merged[1]["statement"] == "Die API muss unter 200 ms antworten."


def test_resolve_requirement_topic_id_corrects_common_typos():
    known = [
        "software_produkte",
        "ki_assistenten",
        "arbeitsprozesse",
        "andere_arbeitspakete",
    ]
    assert resolve_requirement_topic_id("ki_assistenten", known) == "ki_assistenten"
    assert resolve_requirement_topic_id("ki_assiente", known) == "ki_assistenten"
    assert resolve_requirement_topic_id("arbeitsprozesse", known) == "arbeitsprozesse"


def test_validate_requirements_payload_accepts_typo_in_topic_ids():
    config = load_requirements_config(settings=capture_settings())
    validated = validate_requirements_payload(
        {
            "topic_classification": {
                "topics_present": ["ki_assistenten"],
                "topics": [
                    {
                        "id": "ki_assistenten",
                        "label": "KI",
                        "present": True,
                        "rationale": "KI besprochen",
                    }
                ],
            },
            "requirements": [
                {
                    "id": "req-001",
                    "statement": "Der Assistent muss Kontext behalten.",
                    "topic_ids": ["ki_assiente"],
                    "source": {
                        "quote": "Kontext behalten",
                        "context": "Der Assistent muss Kontext behalten.",
                    },
                    "metadata": {"priority_hint": "explizit"},
                }
            ],
        },
        config["topics"],
    )

    assert validated["requirements"][0]["topic_ids"] == ["ki_assistenten"]


def test_parse_llm_json_strips_code_fence():
    payload = parse_llm_json(
        '```json\n{"topic_classification": {"topics_present": [], "topics": []}}\n```',
        settings=capture_settings(),
        services=build_services(),
    )
    assert "topic_classification" in payload


def test_parse_llm_json_repairs_trailing_commas():
    payload = parse_llm_json(
        '{"topic_classification": {"topics_present": [], "topics": [],},}',
        settings=capture_settings(),
        services=build_services(),
    )
    assert payload["topic_classification"]["topics_present"] == []


def test_parse_llm_json_extracts_object_from_surrounding_text():
    payload = parse_llm_json(
        "Hier ist das Ergebnis:\n"
        '{"topic_classification": {"topics_present": [], "topics": []}}\n'
        "Fertig.",
        settings=capture_settings(),
        services=build_services(),
    )
    assert "topic_classification" in payload


def test_parse_llm_json_with_repair_uses_llm_fallback(monkeypatch):
    calls: list[str] = []

    def fake_repair(raw_text, error, **_kwargs):
        calls.append(raw_text)
        return '{"topic_classification": {"topics_present": [], "topics": []}}'

    monkeypatch.setattr(
        "audioanalysis.processing.json_response.repair_llm_json_text",
        fake_repair,
    )

    payload = parse_llm_json_with_repair(
        "{invalid json", settings=capture_settings(), services=build_services()
    )

    assert payload["topic_classification"]["topics_present"] == []
    assert calls == ["{invalid json"]


def test_validate_requirements_payload_rejects_unknown_topic():
    config = load_requirements_config(settings=capture_settings())
    with pytest.raises(RequirementsConfigError, match="Unknown requirement topic id"):
        validate_requirements_payload(
            {
                "topic_classification": {
                    "topics_present": ["unknown"],
                    "topics": [
                        {
                            "id": "unknown",
                            "label": "X",
                            "present": True,
                            "rationale": "test",
                        }
                    ],
                },
                "requirements": [],
            },
            config["topics"],
        )


def test_validate_requirements_payload_accepts_atomic_requirement():
    config = load_requirements_config(settings=capture_settings())
    validated = validate_requirements_payload(
        {
            "topic_classification": {
                "topics_present": ["software_produkte"],
                "topics": [
                    {
                        "id": "software_produkte",
                        "label": "Softwareentwicklung",
                        "present": True,
                        "rationale": "Aufgabenportal besprochen",
                    }
                ],
            },
            "requirements": [
                {
                    "id": "req-001",
                    "statement": "Das Aufgabenportal muss Aufgaben nach Priorität filtern können.",
                    "topic_ids": ["software_produkte"],
                    "source": {
                        "quote": "Aufgabenportal braucht Prioritätsstufen",
                        "context": (
                            "Wir haben besprochen, dass Aufgabenportal "
                            "braucht Prioritätsstufen im Sprint."
                        ),
                    },
                    "metadata": {
                        "product_mentions": ["Aufgabenportal"],
                        "priority_hint": "explizit",
                    },
                }
            ],
        },
        config["topics"],
    )

    assert len(validated["requirements"]) == 1
    assert (
        validated["requirements"][0]["source"]["quote"] == "Aufgabenportal braucht Prioritätsstufen"
    )
    assert validated["requirements"][0]["metadata"]["requirement_type"] == "unklar"


def test_validate_requirements_payload_normalizes_requirement_type():
    config = load_requirements_config(settings=capture_settings())
    validated = validate_requirements_payload(
        {
            "topic_classification": {
                "topics_present": ["software_produkte"],
                "topics": [
                    {
                        "id": "software_produkte",
                        "label": "Softwareentwicklung",
                        "present": True,
                        "rationale": "Performance besprochen",
                    }
                ],
            },
            "requirements": [
                {
                    "id": "req-002",
                    "statement": "Die API muss unter 200 ms antworten.",
                    "topic_ids": ["software_produkte"],
                    "source": {
                        "quote": "unter 200 ms",
                        "context": "Die API muss unter 200 ms antworten.",
                    },
                    "metadata": {
                        "priority_hint": "explizit",
                        "requirement_type": "non_functional",
                    },
                }
            ],
        },
        config["topics"],
    )

    assert validated["requirements"][0]["metadata"]["requirement_type"] == "non_functional"


def test_should_extract_requirements_only_for_business_context():
    assert (
        should_extract_requirements(
            "geschaeftlich_softdev", settings=capture_settings(), services=build_services()
        )
        is True
    )
    assert (
        should_extract_requirements(
            "privat", settings=capture_settings(), services=build_services()
        )
        is False
    )


def test_extract_requirements_from_transcript_orchestrates_steps(monkeypatch):
    calls: list[str] = []

    def fake_complete_json(system_prompt, user_prompt, **kwargs):
        operation = kwargs.get("operation")
        calls.append(str(operation))
        if operation == "classify_requirement_topics":
            return json.dumps(
                {
                    "topic_classification": {
                        "topics_present": ["software_produkte"],
                        "topics": [
                            {
                                "id": "software_produkte",
                                "label": "Softwareentwicklung",
                                "present": True,
                                "rationale": "Aufgabenportal",
                            }
                        ],
                    }
                }
            )
        return json.dumps(
            {
                "topic_classification": {
                    "topics_present": ["software_produkte"],
                    "topics": [],
                },
                "requirements": [
                    {
                        "id": "req-001",
                        "statement": "Aufgabenportal erweitern.",
                        "topic_ids": ["software_produkte"],
                        "source": {
                            "quote": "Aufgabenportal erweitern",
                            "context": "Wir müssen Aufgabenportal erweitern.",
                        },
                        "metadata": {"priority_hint": "explizit"},
                    }
                ],
            }
        )

    monkeypatch.setattr(
        "audioanalysis.adapters.llm.completion.complete_json",
        fake_complete_json,
    )

    result = extract_requirements_from_transcript(
        "Wir müssen Aufgabenportal erweitern.",
        transcript_context_id="geschaeftlich_softdev",
        source_file="test.txt",
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls == ["classify_requirement_topics", "extract_requirements"]
    assert result["transcript_context_id"] == "geschaeftlich_softdev"
    assert len(result["requirements"]) == 1


def test_extract_requirements_skips_extraction_when_no_topics(monkeypatch):
    def fake_complete_json(system_prompt, user_prompt, **kwargs):
        return json.dumps(
            {
                "topic_classification": {
                    "topics_present": [],
                    "topics": [
                        {
                            "id": "software_produkte",
                            "label": "Softwareentwicklung",
                            "present": False,
                            "rationale": "Kein Requirements-Diskurs",
                        }
                    ],
                }
            }
        )

    monkeypatch.setattr(
        "audioanalysis.adapters.llm.completion.complete_json",
        fake_complete_json,
    )

    result = extract_requirements_from_transcript(
        "Nur Smalltalk.",
        transcript_context_id="geschaeftlich_softdev",
        settings=capture_settings(),
        services=build_services(),
    )

    assert result["requirements"] == []


def test_extract_requirements_from_transcript_chunks_long_text(monkeypatch):
    monkeypatch.setenv("REQUIREMENTS_CHUNK_CHARS", "1000")
    calls: list[dict[str, object]] = []

    def fake_complete_json(system_prompt, user_prompt, **kwargs):
        operation = kwargs.get("operation")
        extra = kwargs.get("extra") or {}
        calls.append({"operation": operation, **extra})
        if operation == "classify_requirement_topics":
            return json.dumps(
                {
                    "topic_classification": {
                        "topics_present": ["software_produkte"],
                        "topics": [
                            {
                                "id": "software_produkte",
                                "label": "Softwareentwicklung",
                                "present": True,
                                "rationale": "Aufgabenportal",
                            }
                        ],
                    }
                }
            )
        segment_index = extra.get("segment_index")
        return json.dumps(
            {
                "topic_classification": {
                    "topics_present": ["software_produkte"],
                    "topics": [],
                },
                "requirements": [
                    {
                        "id": "req-001",
                        "statement": f"Anforderung aus Abschnitt {segment_index}.",
                        "topic_ids": ["software_produkte"],
                        "source": {
                            "quote": "Aufgabenportal erweitern",
                            "context": "Wir müssen Aufgabenportal erweitern.",
                        },
                        "metadata": {"priority_hint": "explizit"},
                    }
                ],
            }
        )

    monkeypatch.setattr(
        "audioanalysis.adapters.llm.completion.complete_json",
        fake_complete_json,
    )

    long_text = ("Erster Satz. Zweiter Satz. Dritter Satz. " * 80).strip()
    result = extract_requirements_from_transcript(
        long_text,
        transcript_context_id="geschaeftlich_softdev",
        source_file="test.txt",
        settings=capture_settings(),
        services=build_services(),
    )

    classify_calls = [call for call in calls if call["operation"] == "classify_requirement_topics"]
    extract_calls = [call for call in calls if call["operation"] == "extract_requirements"]
    assert len(classify_calls) > 1
    assert len(extract_calls) > 1
    assert all(call.get("chunking") is True for call in classify_calls)
    assert all(call.get("chunking") is True for call in extract_calls)
    assert len(result["requirements"]) == len(extract_calls)


def test_requirements_classification_has_bounded_output_budget(monkeypatch):
    monkeypatch.delenv("REQUIREMENTS_CLASSIFICATION_MAX_TOKENS", raising=False)
    assert (
        requirements_classification_max_tokens(
            settings=capture_settings(), services=build_services()
        )
        == 4096
    )

    monkeypatch.setenv("REQUIREMENTS_CLASSIFICATION_MAX_TOKENS", "2048")
    assert (
        requirements_classification_max_tokens(
            settings=capture_settings(), services=build_services()
        )
        == 2048
    )


def test_requirements_extraction_has_bounded_output_budget(monkeypatch):
    monkeypatch.delenv("REQUIREMENTS_EXTRACTION_MAX_TOKENS", raising=False)
    assert (
        requirements_extraction_max_tokens(settings=capture_settings(), services=build_services())
        == 8192
    )

    monkeypatch.setenv("REQUIREMENTS_EXTRACTION_MAX_TOKENS", "4096")
    assert (
        requirements_extraction_max_tokens(settings=capture_settings(), services=build_services())
        == 4096
    )


def test_requirements_retries_only_truncated_chunks_as_halves(monkeypatch):
    from audioanalysis.core.llm import LocalModelError

    monkeypatch.setenv("REQUIREMENTS_CHUNK_CHARS", "2000")
    calls: list[tuple[str, int]] = []

    def fake_complete_json(_system_prompt, _user_prompt, **kwargs):
        operation = kwargs["operation"]
        transcript_chars = kwargs["extra"]["transcript_chars"]
        calls.append((operation, transcript_chars))
        if transcript_chars > 1100:
            raise LocalModelError("finish_reason=length")
        if operation == "classify_requirement_topics":
            return json.dumps(
                {
                    "topic_classification": {
                        "topics_present": ["software_produkte"],
                        "topics": [
                            {
                                "id": "software_produkte",
                                "label": "Softwareentwicklung",
                                "present": True,
                                "rationale": "Anforderung vorhanden",
                            }
                        ],
                    }
                }
            )
        return json.dumps(
            {
                "topic_classification": {"topics_present": ["software_produkte"], "topics": []},
                "requirements": [],
            }
        )

    monkeypatch.setattr(
        "audioanalysis.adapters.llm.completion.complete_json",
        fake_complete_json,
    )

    result = extract_requirements_from_transcript(
        "A" * 1800,
        transcript_context_id="geschaeftlich_softdev",
        settings=capture_settings(),
        services=build_services(),
    )

    classify_lengths = [
        length for operation, length in calls if operation == "classify_requirement_topics"
    ]
    assert classify_lengths[0] == 1800
    assert len(classify_lengths) == 3
    assert all(length <= 1100 for length in classify_lengths[1:])
    extract_lengths = [length for operation, length in calls if operation == "extract_requirements"]
    assert extract_lengths[0] == 1800
    assert len(extract_lengths) == 3
    assert all(length <= 1100 for length in extract_lengths[1:])
    assert result["topic_classification"]["topics_present"] == ["software_produkte"]


def test_build_requirements_extraction_prompts_includes_present_topics():
    topic_classification = {
        "topics_present": ["software_produkte"],
        "topics": [
            {
                "id": "software_produkte",
                "label": "Softwareentwicklung",
                "present": True,
                "rationale": "Aufgabenportal",
            }
        ],
    }
    _, user_prompt = build_requirements_extraction_prompts(
        "Transkripttext",
        topic_classification,
        template=load_requirements_template(None, settings=capture_settings()),
    )

    assert "software_produkte" in user_prompt
    assert "Transkripttext" in user_prompt
    assert "Aufgaben" in user_prompt
    assert "functional" in user_prompt


def test_correction_result_dataclass():
    from pathlib import Path

    from audioanalysis.core.transcript import ContextClassification

    result = CorrectionResult(
        cleaned_path=Path("out.txt"),
        classification=ContextClassification(
            context_id="geschaeftlich_softdev",
            label="Geschäftlich",
            is_failure=False,
        ),
    )
    assert result.classification.context_id == "geschaeftlich_softdev"
