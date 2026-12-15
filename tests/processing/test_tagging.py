from __future__ import annotations

import json
from pathlib import Path

import audioanalysis.adapters.llm.completion as llm_completion
import audioanalysis.application.tagging as application_tagging
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.processing import tagging as tagger


def test_normalize_tags_cleans_lists_and_lowercases_keywords():
    tags = tagger.normalize_tags(
        {
            "tags": {
                "title": "  Daily   Status  ",
                "summary": "Kurz.",
                "keywords": ["Smoketests", "smoketests", "API", "", "Grafana-Dashboard"],
                "persons": "Michael, Anna; Michael",
                "projects": None,
                "decisions": ["a", "b", "c", "d", "e", "f"],
            }
        }
    )
    assert tags["title"] == "Daily Status"
    assert tags["keywords"] == ["smoketests", "API", "grafana-dashboard"]
    assert tags["persons"] == ["Michael", "Anna"]
    assert tags["projects"] == []
    assert len(tags["decisions"]) == 5
    assert tags["action_items"] == []


def test_should_run_tagging_respects_flag(monkeypatch):
    monkeypatch.delenv("PIPELINE_TAGGING_ENABLED", raising=False)
    assert tagger.should_run_tagging(settings=capture_settings()) is True
    assert tagger.should_run_tagging(is_failure=True, settings=capture_settings()) is False
    monkeypatch.setenv("PIPELINE_TAGGING_ENABLED", "false")
    assert tagger.should_run_tagging(settings=capture_settings()) is False


def test_tag_transcript_chunks_and_merges(monkeypatch):
    calls: list[str] = []

    def fake_complete(system_prompt, user_prompt, **kwargs):
        calls.append(user_prompt)
        assert kwargs["operation"] == "tag_transcript"
        if "Abschnitts-Ergebnisse" in user_prompt:
            return json.dumps({"tags": {"title": "Gesamt", "keywords": ["x", "y"]}})
        return json.dumps({"tags": {"title": f"Teil {len(calls)}", "keywords": ["x"]}})

    monkeypatch.setattr(llm_completion, "complete_json", fake_complete)
    monkeypatch.setenv("TAGGING_CHUNK_CHARS", "2000")
    transcript = ("Satz mit {klammern} und Inhalt. " * 40 + "\n\n") * 4

    tags = tagger.tag_transcript(
        transcript,
        context_label="Arbeit",
        folder="04_Protokoll/X",
        settings=capture_settings(),
        services=build_services(),
    )

    assert tags["title"] == "Gesamt"
    assert len(calls) >= 3  # >=2 segments + merge
    assert "{klammern}" in calls[0]
    assert "04_Protokoll/X" in calls[0]


def test_tag_run_dir_writes_tags_and_updates_meta(monkeypatch, tmp_path: Path):
    run_dir = tmp_path / "2026-11-25" / "095229_test"
    run_dir.mkdir(parents=True)
    (run_dir / "transcript_bereinigt.txt").write_text("Hallo Welt.", encoding="utf-8")
    (run_dir / "context_classification.json").write_text(
        json.dumps({"context_id": "privat", "context_label": "Privat"}), encoding="utf-8"
    )
    (run_dir / "meta.json").write_text(json.dumps({"recording_id": "x"}), encoding="utf-8")

    monkeypatch.setattr(
        llm_completion,
        "complete_json",
        lambda *a, **k: '```json\n{"tags": {"title": "Test-Titel", "keywords": ["a"]}}\n```',
    )
    path = application_tagging.tag_run_dir(
        run_dir, settings=capture_settings(), services=build_services()
    )

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["schema_version"] == 1
    assert document["transcript_context_id"] == "privat"
    assert document["tags"]["title"] == "Test-Titel"
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["display_title"] == "Test-Titel"
