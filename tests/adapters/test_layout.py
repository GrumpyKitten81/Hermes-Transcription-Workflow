from pathlib import Path

from audioanalysis.adapters.storage.layout import RunOutputLayout, reorganize_legacy_output


def test_run_output_layout_uses_staging_path(tmp_path: Path) -> None:
    audio = tmp_path / "20260706_104618_Sprache_260706_092838.m4a"
    audio.write_bytes(b"audio")
    layout = RunOutputLayout.for_audio(
        tmp_path / "output",
        audio,
        language="DE",
        run_id="20260707_120000",
    )

    assert layout.run_dir == tmp_path / "output" / "_staging" / "20260707_120000"
    assert layout.transcript_path.name == "transcript.txt"
    assert layout.cleaned_transcript_path.name == "transcript_bereinigt.txt"
    assert layout.analysis_path.name == "analysis.md"
    assert layout.requirements_path.name == "requirements.json"
    expected = tmp_path / "output" / "_asr_cache"
    expected /= f"{audio.stem}_6ed8919ce20490a5e3ad8630a4fab694"
    assert layout.audio_chunks_dir == expected


def test_finalize_recording_folder_moves_staging_to_date_slug(tmp_path: Path) -> None:
    audio = tmp_path / "20260706_113829_Sprache_260706_110026.m4a"
    audio.write_bytes(b"audio")
    layout = RunOutputLayout.for_audio(
        tmp_path / "output",
        audio,
        run_id="20260708_120000",
    )
    layout.transcript_path.write_text("raw", encoding="utf-8")

    finalized = layout.finalize_recording_folder("meeting-mit-melissa")

    assert finalized.run_dir == tmp_path / "output" / "2026-07-06" / "113829_meeting-mit-melissa"
    assert finalized.purpose_label == "meeting-mit-melissa"
    assert finalized.transcript_path.read_text(encoding="utf-8") == "raw"
    assert not layout.run_dir.exists()
    assert not (tmp_path / "output" / "_staging").exists()


def test_finalize_recording_folder_mirrors_input_subdirs(tmp_path: Path) -> None:
    input_root = tmp_path / "in"
    audio = (
        input_root
        / "20"
        / "20260706_113829_Sprache_260706_110026"
        / "20260706_113829_Sprache_260706_110026.m4a"
    )
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"audio")
    layout = RunOutputLayout.for_audio(
        tmp_path / "output",
        audio,
        run_id="20260708_120000",
        input_root=input_root,
    )
    layout.transcript_path.write_text("raw", encoding="utf-8")

    finalized = layout.finalize_recording_folder("meeting-mit-melissa")

    assert finalized.run_dir == (
        tmp_path
        / "output"
        / "20"
        / "20260706_113829_Sprache_260706_110026"
        / "2026-07-06"
        / "113829_meeting-mit-melissa"
    )


def test_finalize_recording_folder_adds_suffix_on_collision(tmp_path: Path) -> None:
    audio = tmp_path / "20260706_113829_Sprache_260706_110026.m4a"
    audio.write_bytes(b"audio")

    layout = RunOutputLayout.for_audio(tmp_path / "output", audio, run_id="run-a")
    layout.transcript_path.write_text("first", encoding="utf-8")
    first = layout.finalize_recording_folder("meeting-mit-melissa")

    layout2 = RunOutputLayout.for_audio(tmp_path / "output", audio, run_id="run-b")
    layout2.transcript_path.write_text("second", encoding="utf-8")
    second = layout2.finalize_recording_folder("meeting-mit-melissa")

    assert first.run_dir == tmp_path / "output" / "2026-07-06" / "113829_meeting-mit-melissa"
    assert second.run_dir == tmp_path / "output" / "2026-07-06" / "113829_meeting-mit-melissa_2"


def test_run_output_layout_paths_legacy_run_dir(tmp_path: Path) -> None:
    run_dir = tmp_path / "output" / "legacy-recording" / "20260707_120000"
    run_dir.mkdir(parents=True)
    layout = RunOutputLayout.for_run_dir(run_dir, language="DE")

    assert layout.run_dir == run_dir
    assert layout.transcript_path.name == "transcript.txt"


def test_reorganize_legacy_output(tmp_path: Path) -> None:
    legacy = tmp_path / "output"
    legacy.mkdir()
    recording = "20260706_104618_Sprache_260706_092838"
    run = "20260706_205641"
    (legacy / f"{recording}_DE_{run}_transcript.txt").write_text("raw", encoding="utf-8")
    (legacy / f"{recording}_DE_{run}_transcript_bereinigt.txt").write_text(
        "clean", encoding="utf-8"
    )
    (legacy / f"{recording}_DE_{run}_detailed.json").write_text("{}", encoding="utf-8")
    (legacy / f"{recording}_DE_{run}_transcript_bereinigt_analysis_20260706_205935.md").write_text(
        "# report",
        encoding="utf-8",
    )

    moved = reorganize_legacy_output(legacy)
    run_dir = legacy / recording / run

    assert run_dir.is_dir()
    assert (run_dir / "transcript.txt").read_text(encoding="utf-8") == "raw"
    assert (run_dir / "transcript_bereinigt.txt").read_text(encoding="utf-8") == "clean"
    assert (run_dir / "transcript.json").is_file()
    assert (run_dir / "analysis.md").read_text(encoding="utf-8") == "# report"
    assert len(moved) == 4
