import json

import pytest

import audioanalysis.infrastructure.http as infrastructure_http
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.reports import enabled_report_prompts, load_report_prompts
from audioanalysis.core.reports import (
    ReportPrompt,
    count_words,
    markdown_report_filename,
    resolve_report_model,
    topological_sort_reports,
)
from audioanalysis.processing.reports import run_reports


def test_load_report_prompts_from_json(tmp_path):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "prompt": "Summarize.",
                        "model": "gpt-4o-mini",
                    },
                    {
                        "id": "Action Items",
                        "title": "Actions",
                        "prompt": "Extract actions.",
                        "source": "summary",
                        "model": "gpt-5.4-mini",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    loaded = load_report_prompts(config, settings=capture_settings())

    assert [prompt.id for prompt in loaded] == ["summary", "action-items"]
    assert loaded[1].title == "Actions"
    assert loaded[1].source == "summary"


def test_load_report_prompts_rejects_duplicate_ids(tmp_path):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {"id": "summary", "title": "One", "prompt": "Prompt", "model": "gpt-4o-mini"},
                    {"id": "summary", "title": "Two", "prompt": "Prompt", "model": "gpt-4o-mini"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):
        load_report_prompts(config, settings=capture_settings())


def test_load_report_prompts_rejects_unknown_source(tmp_path):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {"id": "actions", "title": "Actions", "prompt": "Prompt", "source": "missing"},
                ]
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="unknown source"):
        load_report_prompts(config, settings=capture_settings())


def test_topological_sort_reports_detects_cycles():
    prompts = [
        ReportPrompt(id="a", title="A", prompt="A", source="b", model="gpt-4o-mini"),
        ReportPrompt(id="b", title="B", prompt="B", source="a", model="gpt-4o-mini"),
    ]

    with pytest.raises(ValueError, match="Cyclic"):
        topological_sort_reports(prompts)


def test_default_config_has_disabled_legacy_actions():
    loaded = load_report_prompts(settings=capture_settings())
    by_id = {report.id: report for report in loaded}

    assert set(by_id) == {"summary", "actions-transcript", "actions"}
    assert by_id["actions-transcript"].enabled is False
    assert by_id["actions"].source == "summary"
    assert by_id["actions"].model == "gpt-5.4-mini"


def test_enabled_report_prompts_skips_disabled(tmp_path):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "prompt": "Summarize.",
                        "model": "gpt-4o-mini",
                    },
                    {
                        "id": "actions-transcript",
                        "title": "Legacy",
                        "enabled": False,
                        "prompt": "Extract actions.",
                        "model": "gpt-4o-mini",
                    },
                    {
                        "id": "actions",
                        "title": "Actions",
                        "source": "summary",
                        "prompt": "Extract actions.",
                        "model": "gpt-5.4-mini",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    enabled = enabled_report_prompts(config, settings=capture_settings())

    assert [report.id for report in enabled] == ["summary", "actions"]


def test_markdown_report_filename_sanitizes_report_id():
    assert markdown_report_filename("20260516_120000_note", "Action Items") == (
        "20260516_120000_note_action-items.md"
    )


def test_run_reports_writes_one_markdown_file_per_prompt(tmp_path, monkeypatch):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "prompt": "Summarize.",
                        "model": "gpt-4o-mini",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_create_response(**kwargs):
        calls.append(kwargs)
        return {"output_text": "# Report\n\nDone."}

    monkeypatch.setattr(infrastructure_http, "create_response", fake_create_response)

    generated = run_reports(
        transcript="Hello",
        language="EN",
        metadata={"base_name": "20260516_120000_note", "audio_path": "note.m4a"},
        output_dir=tmp_path / "out",
        api_key="test-key",
        config_path=config,
        settings=capture_settings(),
        services=build_services(),
    )

    assert len(generated) == 1
    assert calls[0]["api_key"] == "test-key"
    assert generated[0].path.name == "20260516_120000_note_summary.md"
    assert generated[0].path.read_text(encoding="utf-8").startswith("# Report")


def test_count_words():
    assert count_words("one two three") == 3
    assert count_words("") == 0


def test_resolve_report_model_by_word_count_short(monkeypatch):
    monkeypatch.delenv("REPORT_WORD_THRESHOLD", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_MODEL_SHORT", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_MODEL_LONG", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_MAX_OUTPUT_TOKENS", raising=False)

    report = ReportPrompt(
        id="summary",
        title="Summary",
        prompt="Summarize.",
        model={
            "type": "by_word_count",
            "short": "gpt-4o-mini",
            "long": "gpt-5.5",
            "threshold": 250,
            "reasoning_effort": "high",
            "max_output_tokens": 16000,
        },
    )
    resolved = resolve_report_model(report, " ".join(["word"] * 250), settings=capture_settings())

    assert resolved.model == "gpt-4o-mini"
    assert resolved.reasoning is None
    assert resolved.max_output_tokens == 16000


def test_resolve_report_model_by_word_count_long(monkeypatch):
    monkeypatch.delenv("REPORT_WORD_THRESHOLD", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_MODEL_SHORT", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_MODEL_LONG", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_REASONING_EFFORT", raising=False)
    monkeypatch.delenv("OPENAI_SUMMARY_MAX_OUTPUT_TOKENS", raising=False)

    report = ReportPrompt(
        id="summary",
        title="Summary",
        prompt="Summarize.",
        model={
            "type": "by_word_count",
            "short": "gpt-4o-mini",
            "long": "gpt-5.5",
            "threshold": 250,
            "reasoning_effort": "high",
            "max_output_tokens": 16000,
        },
    )
    resolved = resolve_report_model(report, " ".join(["word"] * 251), settings=capture_settings())

    assert resolved.model == "gpt-5.5"
    assert resolved.reasoning == {"effort": "high"}
    assert resolved.max_output_tokens == 16000


def test_run_reports_uses_short_model_for_summary(tmp_path, monkeypatch):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "prompt": "Summarize.",
                        "model": {
                            "type": "by_word_count",
                            "short": "gpt-4o-mini",
                            "long": "gpt-5.5",
                            "threshold": 250,
                            "reasoning_effort": "high",
                            "max_output_tokens": 16000,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_create_response(**kwargs):
        calls.append(kwargs)
        return {"output_text": "# Report\n\nDone."}

    monkeypatch.setattr(infrastructure_http, "create_response", fake_create_response)
    monkeypatch.delenv("OPENAI_SUMMARY_MAX_OUTPUT_TOKENS", raising=False)

    run_reports(
        transcript=" ".join(["word"] * 10),
        language="EN",
        metadata={"base_name": "20260516_120000_note", "audio_path": "note.m4a"},
        output_dir=tmp_path / "out",
        api_key="test-key",
        config_path=config,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls[0]["model"] == "gpt-4o-mini"
    assert calls[0]["reasoning"] is None
    assert calls[0]["max_output_tokens"] == 16000


def test_run_reports_uses_long_model_for_summary(tmp_path, monkeypatch):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "prompt": "Summarize.",
                        "model": {
                            "type": "by_word_count",
                            "short": "gpt-4o-mini",
                            "long": "gpt-5.5",
                            "threshold": 250,
                            "reasoning_effort": "high",
                            "max_output_tokens": 16000,
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_create_response(**kwargs):
        calls.append(kwargs)
        return {"output_text": "# Report\n\nDone."}

    monkeypatch.setattr(infrastructure_http, "create_response", fake_create_response)
    monkeypatch.delenv("OPENAI_SUMMARY_MAX_OUTPUT_TOKENS", raising=False)

    run_reports(
        transcript=" ".join(["word"] * 300),
        language="EN",
        metadata={"base_name": "20260516_120000_note", "audio_path": "note.m4a"},
        output_dir=tmp_path / "out",
        api_key="test-key",
        config_path=config,
        settings=capture_settings(),
        services=build_services(),
    )

    assert calls[0]["model"] == "gpt-5.5"
    assert calls[0]["reasoning"] == {"effort": "high"}
    assert calls[0]["max_output_tokens"] == 16000


def test_run_reports_actions_use_summary_cascade(tmp_path, monkeypatch):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "prompt": "Summarize.",
                        "model": "gpt-4o-mini",
                    },
                    {
                        "id": "actions",
                        "title": "Action Items",
                        "source": "summary",
                        "prompt": "Extract actions.",
                        "model": "gpt-5.4-mini",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_create_response(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return {"output_text": "# Summary\n\nMeeting on Tuesday."}
        return {"output_text": "# Actions\n\nFollow up."}

    monkeypatch.setattr(infrastructure_http, "create_response", fake_create_response)

    generated = run_reports(
        transcript="original transcript text",
        language="EN",
        metadata={"base_name": "20260516_120000_note", "audio_path": "note.m4a"},
        output_dir=tmp_path / "out",
        api_key="test-key",
        config_path=config,
        settings=capture_settings(),
        services=build_services(),
    )

    assert len(generated) == 2
    assert calls[1]["model"] == "gpt-5.4-mini"
    assert "Meeting on Tuesday." in calls[1]["input"]
    assert "original transcript text" not in calls[1]["input"]
    assert "Summary:\n" in calls[1]["input"]


def test_run_reports_legacy_actions_when_enabled(tmp_path, monkeypatch):
    config = tmp_path / "reports.json"
    config.write_text(
        json.dumps(
            {
                "reports": [
                    {
                        "id": "summary",
                        "title": "Summary",
                        "prompt": "Summarize.",
                        "model": "gpt-4o-mini",
                    },
                    {
                        "id": "actions-transcript",
                        "title": "Legacy Actions",
                        "enabled": True,
                        "prompt": "Extract actions from transcript.",
                        "model": "gpt-4o-mini",
                    },
                    {
                        "id": "actions",
                        "title": "Action Items",
                        "source": "summary",
                        "prompt": "Extract actions.",
                        "model": "gpt-5.4-mini",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_create_response(**kwargs):
        calls.append(kwargs)
        return {"output_text": "done"}

    monkeypatch.setattr(infrastructure_http, "create_response", fake_create_response)

    generated = run_reports(
        transcript="original transcript text",
        language="EN",
        metadata={"base_name": "20260516_120000_note", "audio_path": "note.m4a"},
        output_dir=tmp_path / "out",
        api_key="test-key",
        config_path=config,
        settings=capture_settings(),
        services=build_services(),
    )

    assert len(generated) == 3
    assert len(calls) == 3
    assert "Transcript:\noriginal transcript text" in calls[1]["input"]
