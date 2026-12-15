import pytest

from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.processing.analysis import (
    AnalysisError,
    analysis_chunk_chars,
    analyze_transcript,
    merge_analysis_reports,
    split_transcript_for_analysis,
)


def test_merge_analysis_reports_joins_multiple_parts():
    merged = merge_analysis_reports(["# Teil 1", "## Thema"])

    assert merged.startswith("# Abschnitt 1")
    assert "# Abschnitt 2" in merged


def test_merge_analysis_reports_returns_single_part_unchanged():
    assert merge_analysis_reports(["# Report"]) == "# Report"


def test_split_transcript_for_analysis_uses_derived_chunk_size(monkeypatch):
    monkeypatch.setenv("ANALYSIS_CHUNK_CHARS", "1000")
    long_text = ("Satz eins. " * 400).strip()

    chunks = split_transcript_for_analysis(
        long_text, settings=capture_settings(), services=build_services()
    )

    assert len(chunks) > 1
    assert all(len(chunk) <= 1000 for chunk in chunks)


def test_analyze_transcript_chunks_long_text(monkeypatch):
    calls: list[dict[str, object]] = []

    def fake_analyze_segment(
        transcript: str,
        config_path=None,
        transcript_context_id=None,
        *,
        segment_index=None,
        model=None,
        total_segments=None,
        chunking=False,
        settings=None,
        services=None,
    ) -> str:
        calls.append(
            {
                "chars": len(transcript),
                "segment_index": segment_index,
                "total_segments": total_segments,
                "chunking": chunking,
            }
        )
        return f"report-{segment_index}"

    monkeypatch.setattr(
        "audioanalysis.processing.analysis.analyze_transcript_segment",
        fake_analyze_segment,
    )
    monkeypatch.setenv("ANALYSIS_CHUNK_CHARS", "1000")

    result = analyze_transcript(
        "Wort. " * 500, settings=capture_settings(), services=build_services()
    )

    assert len(calls) > 1
    assert all(call["chunking"] for call in calls)
    assert "# Abschnitt 1" in result
    assert "report-1" in result


def test_analyze_transcript_respects_max_chunks(monkeypatch):
    monkeypatch.setenv("ANALYSIS_CHUNK_CHARS", "100")
    monkeypatch.setenv("ANALYSIS_MAX_CHUNKS", "2")

    with pytest.raises(AnalysisError, match="ANALYSIS_MAX_CHUNKS"):
        split_transcript_for_analysis(
            "Wort. " * 500, settings=capture_settings(), services=build_services()
        )


def test_analysis_chunk_chars_derives_from_context(monkeypatch):
    from audioanalysis.core.chunking import derive_analysis_chunk_chars
    from audioanalysis.core.llm import DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH

    monkeypatch.delenv("ANALYSIS_CHUNK_CHARS", raising=False)
    monkeypatch.delenv("LOCAL_MODEL_MIN_CONTEXT_LENGTH", raising=False)
    expected = derive_analysis_chunk_chars(
        DEFAULT_LOCAL_MODEL_MIN_CONTEXT_LENGTH, 30000, settings=capture_settings()
    )
    assert analysis_chunk_chars(settings=capture_settings()) == expected


def test_prompt_composition_only_needs_loaded_data():
    from audioanalysis.core.prompting import PromptTemplate
    from audioanalysis.processing.prompts import build_analysis_prompts

    source = {"system_prompt": "system", "user_prompt_template": "{example}: {transcript}"}
    template = PromptTemplate(source, "example")
    source["system_prompt"] = "changed"
    assert build_analysis_prompts("text", template=template) == ("system", "example: text")
