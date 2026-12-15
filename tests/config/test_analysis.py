import pytest

from audioanalysis.bootstrap import build_services
from audioanalysis.config.analysis import (
    load_analysis_config,
    load_analysis_template,
    load_example_template,
)
from audioanalysis.config.environment import capture_settings
from audioanalysis.processing.analysis import analyze_transcript
from audioanalysis.processing.prompts import build_analysis_prompts


def test_load_analysis_config_parses_expected_fields():
    config = load_analysis_config(settings=capture_settings())

    assert config["system_prompt"]
    assert config["example_file"] == "Summary.md"
    assert config["user_prompt_template"]
    assert "{example}" in config["user_prompt_template"]
    assert "{transcript}" in config["user_prompt_template"]
    assert "geschaeftlich_softdev" in config["context_prompts"]


def test_load_example_template_reads_summary_md():
    config = load_analysis_config(settings=capture_settings())
    example = load_example_template(config)

    assert "# [Thema 1:" in example
    assert "# Management Summary" in example
    assert "Zusammenfassung & Schlüsselaussagen" in example
    assert "Handlungsanweisungen" in example
    assert "nicht-private, nicht-Smalltalk-Themen" in example


def test_build_analysis_prompts_includes_template_and_transcript():
    transcript = "Sprecher A: Wir müssen das Ticket bis Freitag schließen."

    system_prompt, user_prompt = build_analysis_prompts(
        transcript, template=load_analysis_template(None, settings=capture_settings())
    )

    assert "Systematically extract all information" in system_prompt
    assert "exactly one Management Summary" in system_prompt
    assert "Structural template:" in user_prompt
    assert "# [Thema 1:" in user_prompt
    assert "# Management Summary" in user_prompt
    assert transcript in user_prompt


def test_build_analysis_prompts_appends_context_prompt_for_business():
    transcript = "Sprecher A: Sprint-Review."

    system_prompt, _ = build_analysis_prompts(
        transcript,
        transcript_context_id="geschaeftlich_softdev",
        template=load_analysis_template(None, settings=capture_settings()),
    )

    assert "professional conversation" in system_prompt
    assert "Management Summary" in system_prompt


def test_build_analysis_prompts_resolves_example_relative_to_config(tmp_path):
    prompts_dir = tmp_path / "prompts"
    prompts_dir.mkdir()
    (prompts_dir / "Summary.md").write_text("# Beispiel\n\n[Platzhalter]", encoding="utf-8")
    config_path = prompts_dir / "analysis.json"
    config_path.write_text(
        """{
  "system_prompt": "System",
  "example_file": "Summary.md",
  "user_prompt_template": "Vorlage:\\n\\n{example}\\n\\nText:\\n\\n{transcript}"
}""",
        encoding="utf-8",
    )

    _, user_prompt = build_analysis_prompts(
        "Test-Transkript", template=load_analysis_template(config_path, settings=capture_settings())
    )

    assert "# Beispiel" in user_prompt
    assert "Test-Transkript" in user_prompt


def test_load_example_template_raises_when_file_missing(tmp_path):
    config_path = tmp_path / "analysis.json"
    config_path.write_text(
        """{
  "system_prompt": "System",
  "example_file": "Missing.md",
  "user_prompt_template": "{example} {transcript}"
}""",
        encoding="utf-8",
    )
    config = load_analysis_config(config_path, settings=capture_settings())

    with pytest.raises(FileNotFoundError, match="Missing.md"):
        load_example_template(config)


def test_build_analysis_prompts_adds_segment_hint_for_chunks():
    transcript = "Sprecher A: Sprint-Review."

    _, user_prompt = build_analysis_prompts(
        transcript,
        segment_index=2,
        total_segments=4,
        template=load_analysis_template(None, settings=capture_settings()),
    )

    assert "segment 2 of 4" in user_prompt
    assert "Management Summary" in user_prompt
    assert transcript in user_prompt


def test_analyze_transcript_uses_built_prompts(monkeypatch):
    captured: dict[str, str] = {}

    def fake_complete_text(system_prompt: str, user_prompt: str, **kwargs: object) -> str:
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        captured.update(
            {key: value for key, value in kwargs.items() if isinstance(value, (str, int))}
        )
        return "# Report"

    monkeypatch.setattr(
        "audioanalysis.adapters.llm.completion.complete_text",
        fake_complete_text,
    )

    result = analyze_transcript(
        "Hallo Welt", settings=capture_settings(), services=build_services()
    )

    assert result == "# Report"
    assert "Systematically extract all information" in captured["system_prompt"]
    assert "Hallo Welt" in captured["user_prompt"]
    assert "# Management Summary" in captured["user_prompt"]
