import os
from datetime import datetime
from pathlib import Path

from audioanalysis.adapters.storage.identity import create_transcript_id, write_transcript_id_file
from audioanalysis.adapters.storage.metadata import (
    parse_recording_datetime,
    parse_recording_timestamp,
)
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.recording import (
    format_transcript_id,
    parse_transcript_json_timestamp,
    slugify_label,
)
from audioanalysis.processing.labeling import (
    DEFAULT_PURPOSE_LABEL,
    extract_label_from_response,
    extract_opening_label,
    infer_label_llm,
    label_sample_chars,
    opening_excerpt,
    resolve_recording_label,
)


def test_parse_recording_datetime_from_audio_stem(tmp_path: Path) -> None:
    audio = tmp_path / "20260706_104618_Sprache_260706_092838.m4a"
    audio.write_bytes(b"audio")

    parsed = parse_recording_datetime(audio)

    assert parsed == datetime(2026, 7, 6, 10, 46, 18)


def test_parse_recording_datetime_from_parent_folder(tmp_path: Path) -> None:
    folder = tmp_path / "20260707_115404_Sprache_260707_110230"
    folder.mkdir()
    audio = folder / "recording.m4a"
    audio.write_bytes(b"audio")

    parsed = parse_recording_datetime(audio)

    assert parsed == datetime(2026, 7, 7, 11, 54, 4)


def test_parse_recording_timestamp_marks_name_match(tmp_path: Path) -> None:
    audio = tmp_path / "20260706_104618_Sprache_260706_092838.m4a"
    audio.write_bytes(b"audio")

    recording = parse_recording_timestamp(audio)

    assert recording.time_from_name is True
    assert recording.recording_datetime == datetime(2026, 7, 6, 10, 46, 18)


def test_format_transcript_id_uses_recording_time_when_from_name() -> None:
    recording = parse_recording_timestamp(Path("20260706_104618_Sprache_260706_092838.m4a"))
    transcript_dt = datetime(2026, 7, 8, 15, 30, 0)

    assert format_transcript_id(recording, transcript_dt) == "TID-20260706-1046"


def test_format_transcript_id_uses_transcript_time_on_mtime_fallback(
    tmp_path: Path,
) -> None:
    audio = tmp_path / "voice_note.m4a"
    audio.write_bytes(b"audio")
    recording_mtime = datetime(2026, 7, 5, 9, 15, 0)
    os.utime(audio, (recording_mtime.timestamp(), recording_mtime.timestamp()))

    recording = parse_recording_timestamp(audio)
    transcript_dt = parse_transcript_json_timestamp("20260708_153045")

    assert recording.time_from_name is False
    assert format_transcript_id(recording, transcript_dt) == "TID-20260705-1530"


def test_format_transcript_id_uses_name_hint_for_termux_layout(tmp_path: Path) -> None:
    audio = tmp_path / "Voice_Note.m4a"
    audio.write_bytes(b"audio")

    recording = parse_recording_timestamp(
        audio,
        name_hint="20260516_123045_Voice_Note_1",
    )
    transcript_dt = parse_transcript_json_timestamp("20260516_130000")

    assert recording.time_from_name is True
    assert format_transcript_id(recording, transcript_dt) == "TID-20260516-1230"


def test_write_transcript_id_file_creates_named_artifact(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    path = write_transcript_id_file(run_dir, "TID-20260706-1046")

    assert path == run_dir / "TID-20260706-1046.txt"
    assert path.read_text(encoding="utf-8") == "TID-20260706-1046\n"


def test_create_transcript_id_writes_file(tmp_path: Path) -> None:
    audio = tmp_path / "20260706_104618_Sprache_260706_092838.m4a"
    audio.write_bytes(b"audio")
    run_dir = tmp_path / "run"
    run_dir.mkdir()

    transcript_id, path = create_transcript_id(
        audio,
        "20260708_153045",
        run_dir=run_dir,
    )

    assert transcript_id == "TID-20260706-1046"
    assert path.name == "TID-20260706-1046.txt"


def test_slugify_label_normalizes_text() -> None:
    assert slugify_label("Meeting mit Melissa") == "meeting-mit-melissa"
    assert slugify_label("  Fortify Scan Review  ") == "fortify-scan-review"


def test_extract_opening_label_meeting_mit() -> None:
    transcript = "Meeting mit Melissa. Hallo, guten Morgen."

    assert extract_opening_label(transcript, settings=capture_settings()) == "meeting-mit-melissa"


def test_extract_opening_label_jour_fix() -> None:
    transcript = "Opus Jofix. Heiz zusammen. Gar nicht da?"

    assert extract_opening_label(transcript, settings=capture_settings()) == "jour-fix"


def test_extract_opening_label_meeting_topic() -> None:
    transcript = "Meeting zur Migration, Part 2. Martin? Dann fangen wir an."

    assert extract_opening_label(transcript, settings=capture_settings()) == "meeting-migration"


def test_opening_excerpt_limits_to_first_minutes(monkeypatch) -> None:
    monkeypatch.setenv("RECORDING_LABEL_SAMPLE_CHARS", "200")

    transcript = "A" * 500
    assert len(opening_excerpt(transcript, settings=capture_settings())) == 200
    assert label_sample_chars(settings=capture_settings()) == 200


def test_opening_excerpt_prefers_sentence_boundary(monkeypatch) -> None:
    monkeypatch.setenv("RECORDING_LABEL_SAMPLE_CHARS", "120")

    transcript = ("Erster Satz. " * 5) + ("Zweiter Satz. " * 20)
    excerpt = opening_excerpt(transcript, settings=capture_settings())

    assert excerpt.endswith(".")
    assert len(excerpt) <= 120


def test_resolve_recording_label_uses_opening_before_llm(monkeypatch) -> None:
    monkeypatch.setattr(
        "audioanalysis.processing.labeling.infer_label_llm",
        lambda _transcript, *, settings=None, services=None: (_ for _ in ()).throw(
            AssertionError("LLM should not run")
        ),
    )
    audio = Path("20260706_113829_Sprache_260706_110026.m4a")

    label = resolve_recording_label(
        "Meeting mit Melissa. Hi.", audio, settings=capture_settings(), services=build_services()
    )

    assert label == "meeting-mit-melissa"


def test_resolve_recording_label_falls_back_to_llm(monkeypatch, tmp_path: Path) -> None:
    audio = tmp_path / "20260708_100514_Sprache_260708_093730.m4a"
    audio.write_bytes(b"audio")

    monkeypatch.setattr(
        "audioanalysis.processing.labeling.infer_label_llm",
        lambda _transcript, **_kwargs: "fortify-scan-demo",
    )

    label = resolve_recording_label(
        "Guten Morgen, kurzes Update zum Scan.",
        audio,
        settings=capture_settings(),
        services=build_services(),
    )

    assert label == "fortify-scan-demo"


def test_infer_label_llm_returns_slugified_fallback_on_empty(monkeypatch) -> None:
    monkeypatch.setattr(
        "audioanalysis.adapters.llm.completion.complete_text",
        lambda *_args, **_kwargs: "   ",
    )

    assert (
        infer_label_llm("irgend ein text", settings=capture_settings(), services=build_services())
        == DEFAULT_PURPOSE_LABEL
    )


def test_extract_label_from_response_prefers_last_slug_line() -> None:
    response = "Das Gespräch dreht sich um einen Scan.\n" "fortify-scan-review"

    assert extract_label_from_response(response) == "fortify-scan-review"


def test_extract_label_from_response_ignores_reasoning_and_uses_backticks() -> None:
    response = (
        "Candidate: `planung-q3-themen` or `priorisierung-q3-epics`.\n"
        "nach-wichtigkeit-zu-sortieren"
    )

    assert extract_label_from_response(response) == "priorisierung-q3-epics"


def test_extract_label_from_response_rejects_blocked_slug() -> None:
    assert extract_label_from_response("no") == DEFAULT_PURPOSE_LABEL


def test_infer_label_llm_returns_fallback_on_local_model_error(monkeypatch) -> None:
    from audioanalysis.core.llm import LocalModelError

    def raise_error(*_args, **_kwargs):
        raise LocalModelError("probe failed")

    monkeypatch.setattr("audioanalysis.adapters.llm.completion.complete_text", raise_error)

    assert (
        infer_label_llm("irgend ein text", settings=capture_settings(), services=build_services())
        == DEFAULT_PURPOSE_LABEL
    )


def test_infer_label_llm_allows_length_truncation(monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_complete_text(*_args, **kwargs):
        captured.update(kwargs)
        return "q3-priorisierung"

    monkeypatch.setattr("audioanalysis.adapters.llm.completion.complete_text", fake_complete_text)

    assert (
        infer_label_llm(
            "Wir besprechen die Q3 Priorisierung.",
            settings=capture_settings(),
            services=build_services(),
        )
        == "q3-priorisierung"
    )
    assert captured["fail_on_length_truncation"] is False
    assert captured["max_tokens"] == 1024
