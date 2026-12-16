import json
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import audioanalysis.adapters.storage.delivery as storage_delivery
from audioanalysis.adapters.llm import completion as local_llm
from audioanalysis.adapters.llm.routing import ProfileModelRouter
from audioanalysis.application import batch as workflow
from audioanalysis.bootstrap import build_services
from audioanalysis.cli import main, run_parser
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.profiles import parse_run_profile
from audioanalysis.config.workflow import resolve_config, workflow_settings
from audioanalysis.core.settings_flags import setting_flag
from audioanalysis.infrastructure.inputs import discover_inputs, extract_zip
from audioanalysis.infrastructure.model_locks import ModelRequestLock
from audioanalysis.infrastructure.state import FileLock


def config(tmp_path, **values):
    return resolve_config(
        SimpleNamespace(output_dir=str(tmp_path / "out"), **values), settings=capture_settings()
    )


def fake_processing(monkeypatch, *, fail_name=None, settings=None, services=None):
    profile = parse_run_profile(
        {"models": {"local": {"model": "synthetic"}}, "steps": {"correct_transcript": "local"}},
        settings=capture_settings(),
    )
    monkeypatch.setattr(workflow, "prepare", lambda *_, settings=None, services=None: profile)
    monkeypatch.setattr(
        ProfileModelRouter, "preflight_steps", lambda *_, settings=None, services=None: {}
    )

    def process(audio, **kwargs):
        if audio.name == fail_name:
            raise RuntimeError("synthetic ASR failure")
        root = kwargs["input_root"]
        relative = audio.relative_to(root) if root else Path(audio.name)
        run = kwargs["output_dir"] / relative.parent / audio.stem
        run.mkdir(parents=True, exist_ok=True)
        (run / "execution_report.json").write_text('{"status":"ok"}')
        (run / "transcript_bereinigt.txt").write_text("Synthetic text")
        return {"language": "DE", "run_dir": run}

    monkeypatch.setattr(workflow.pipeline, "process_file", process)


def test_config_precedence_and_relative_paths(tmp_path, monkeypatch):
    path = tmp_path / "workflow.json"
    path.write_text(
        json.dumps(
            {
                "output_dir": "results",
                "archive_dir": "archive",
                "parallel_jobs": 2,
                "analysis": True,
            }
        )
    )
    monkeypatch.setenv("AUDIOANALYSIS_PARALLEL_JOBS", "3")
    monkeypatch.setenv("PIPELINE_ANALYSIS_ENABLED", "false")
    resolved = resolve_config(
        SimpleNamespace(config=str(path), parallel_jobs=4), settings=capture_settings()
    )
    assert resolved.output_dir == tmp_path / "results"
    assert resolved.archive_dir == tmp_path / "archive"
    assert resolved.parallel_jobs == 4
    assert resolved.analysis is False
    assert (
        resolve_config(
            SimpleNamespace(config=str(path), analysis=True), settings=capture_settings()
        ).analysis
        is True
    )


@pytest.mark.parametrize(
    "name",
    ["../escape.wav", "/absolute.wav", "C:/outside.wav", "dir\\outside.wav", "x/../../outside.wav"],
)
def test_zip_rejects_unsafe_members(tmp_path, name):
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        info = zipfile.ZipInfo(name)
        info.filename = name  # Preserve invalid separators that Windows normalizes on construction.
        handle.writestr(info, "synthetic")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_zip(archive, tmp_path / "stage")
    assert not (tmp_path / "stage").exists()


def test_zip_link_and_size_limit(tmp_path):
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        info = zipfile.ZipInfo("link.wav")
        info.create_system = 3
        info.external_attr = 0o120777 << 16
        handle.writestr(info, "target")
    with pytest.raises(ValueError):
        extract_zip(archive, tmp_path / "stage")
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("file.wav", "123")
    with pytest.raises(ValueError, match="size limit"):
        extract_zip(archive, tmp_path / "stage", max_bytes=2)


def test_recursive_zip_and_duplicate_file_names(tmp_path):
    archive = tmp_path / "Aufnahmen ä.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("eins/Notiz ä.wav", "one")
        handle.writestr("zwei/Notiz ä.wav", "two")
        handle.writestr("readme.txt", "ignore")
    with discover_inputs([archive], tmp_path / "stage") as files:
        assert len(files) == 2
        assert {p.read_text() for p, _ in files} == {"one", "two"}
        assert all(root in path.parents for path, root in files)


def test_batch_delivery_selects_only_current_results(tmp_path, monkeypatch):
    fake_processing(monkeypatch)
    source = tmp_path / "input"
    source.mkdir()
    (source / "one.wav").touch()
    settings = config(tmp_path, archive_dir=str(tmp_path / "archive"))
    stale = settings.output_dir / "stale"
    stale.mkdir(parents=True)
    (stale / "transcript_bereinigt.txt").write_text("Old result")
    result = workflow.run_batch(
        [source], settings, settings=capture_settings(), services=build_services()
    )
    assert result["status"] == "completed"
    with zipfile.ZipFile(result["delivery"]["batch_zip"]) as handle:
        assert not any("stale" in name for name in handle.namelist())
        assert any("one/transcript_bereinigt.txt" in name for name in handle.namelist())
    assert (tmp_path / "archive/transcripts_index.jsonl").is_file()


def test_delivery_failure_keeps_successful_transcripts(tmp_path, monkeypatch):
    fake_processing(monkeypatch)
    audio = tmp_path / "note.wav"
    audio.touch()
    monkeypatch.setattr(
        storage_delivery,
        "build_recording_zip",
        lambda *_, settings=None, services=None: (_ for _ in ()).throw(
            OSError("archive unavailable")
        ),
    )
    result = workflow.run_batch(
        [audio],
        config(tmp_path, archive_dir=str(tmp_path / "archive")),
        settings=capture_settings(),
        services=build_services(),
    )
    assert result["status"] == "partial"
    assert "archive unavailable" in result["errors"][0]
    assert (Path(result["files"][0]["run_dir"]) / "transcript_bereinigt.txt").is_file()
    assert list((tmp_path / "out").glob("delivery_*.zip"))


def test_file_failure_does_not_drop_other_results(tmp_path, monkeypatch):
    fake_processing(monkeypatch, fail_name="bad.wav")
    for name in ("good.wav", "bad.wav"):
        (tmp_path / name).touch()
    result = workflow.run_batch(
        [tmp_path / "good.wav", tmp_path / "bad.wav"],
        config(tmp_path, parallel_jobs=2),
        settings=capture_settings(),
        services=build_services(),
    )
    assert result["status"] == "partial"
    assert {f["status"] for f in result["files"]} == {"ok", "failed"}
    assert result["delivery"]["batch_zip"].is_file()


def test_file_lock_cannot_be_taken_twice(tmp_path):
    lock = tmp_path / "operation.lock"
    with FileLock(lock):
        with pytest.raises(RuntimeError, match="Another operation"):
            with FileLock(lock):
                pytest.fail("overlapping operation")
    with FileLock(lock):
        pass


def test_model_slot_lock_covers_network_requests(monkeypatch):
    profile = parse_run_profile(
        {"models": {"local": {"model": "synthetic"}}, "steps": {"correct_transcript": "local"}},
        settings=capture_settings(),
    )
    slot = next(iter(profile.models))
    manager = ProfileModelRouter(
        profile, slot_locks={slot: ModelRequestLock()}, settings=capture_settings()
    )
    model = profile.models[slot]
    monkeypatch.setattr(manager, "ensure_ready", lambda _, *, settings=None, services=None: model)
    first_step = next(name for name, value in profile.steps.items() if value == slot)
    shared = manager.model_for_step(first_step)
    active = maximum = 0
    guard = threading.Lock()

    def request(**_):
        nonlocal active, maximum
        with guard:
            active += 1
            maximum = max(maximum, active)
        time.sleep(0.02)
        with guard:
            active -= 1
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}

    monkeypatch.setattr(local_llm, "create_chat_completion", request)
    with ThreadPoolExecutor(max_workers=3) as executor:
        assert (
            list(
                executor.map(
                    lambda _, *, settings=None, services=None: local_llm.complete_text(
                        "sys", "text", model=shared, settings=capture_settings()
                    ),
                    range(3),
                )
            )
            == ["ok"] * 3
        )
    assert maximum == 1


def test_config_flags_do_not_leak_between_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("PIPELINE_ANALYSIS_ENABLED", "false")
    settings = replace(config(tmp_path), analysis=True)
    resolved = workflow_settings(settings, capture_settings())
    assert setting_flag("PIPELINE_ANALYSIS_ENABLED", settings=resolved)
    assert not setting_flag("PIPELINE_ANALYSIS_ENABLED", settings=capture_settings())


def test_new_cli_and_explicit_disable(tmp_path):
    args = run_parser().parse_args(["input.wav", "--no-analysis", "--archive-dir", "false"])
    settings = resolve_config(args, settings=capture_settings())
    assert settings.analysis is False and settings.archive_dir is None
    assert (
        main(
            ["doctor", "--run-profile", str(tmp_path / "missing.json")], settings=capture_settings()
        )
        == 1
    )


def test_cache_identity_uses_audio_beyond_first_megabyte(tmp_path):
    from audioanalysis.infrastructure.audio_cache import audio_chunks_cache_dir

    paths = []
    for folder, tail in (("one", b"one"), ("two", b"two")):
        audio = tmp_path / folder / "same.wav"
        audio.parent.mkdir()
        audio.write_bytes(b"0" * (1024 * 1024) + tail)
        paths.append(audio_chunks_cache_dir(tmp_path / "out", audio))
    assert paths[0] != paths[1]


def test_failed_analysis_still_delivers_partial_transcript(tmp_path, monkeypatch):
    fake_processing(monkeypatch)
    run = tmp_path / "out/partial"
    run.mkdir(parents=True)
    (run / "transcript_bereinigt.txt").write_text("Useful partial result")
    (run / "execution_report.json").write_text('{"status":"failed"}')

    def fail(*a, **k):
        error = RuntimeError("analysis failed")
        error.run_dir = run
        raise error

    monkeypatch.setattr(workflow.pipeline, "process_file", fail)
    audio = tmp_path / "note.wav"
    audio.touch()
    result = workflow.run_batch(
        [audio], config(tmp_path), settings=capture_settings(), services=build_services()
    )
    assert result["status"] == "partial"
    assert result["files"][0]["status"] == "failed"
    assert result["files"][0]["run_dir"] == str(run)
    assert result["delivery"]["batch_zip"].is_file()


def test_doctor_reports_loaded_context_instead_of_profile_minimum(tmp_path, monkeypatch):
    profile = parse_run_profile(
        {"models": {"local": {"model": "synthetic", "min_context_length": 65536}}},
        settings=capture_settings(),
    )
    monkeypatch.setattr(workflow, "prepare", lambda *_, settings=None, services=None: profile)
    monkeypatch.setattr(
        ProfileModelRouter, "preflight_steps", lambda *_, settings=None, services=None: {}
    )
    loaded = replace(profile.models["local"], effective_context_length=262144)
    monkeypatch.setattr(
        ProfileModelRouter,
        "ready_slots",
        lambda _, *, settings=None, services=None: {"local": loaded},
    )
    summary = workflow.doctor(
        config(tmp_path), settings=capture_settings(), services=build_services()
    )
    assert summary["profile"]["models"]["local"]["effective_context_length"] == 262144


@pytest.mark.parametrize("kind", ["file", "folder", "zip"])
def test_mp4_inputs_use_the_shared_batch_pipeline(tmp_path, monkeypatch, kind):
    fake_processing(monkeypatch)
    audio = tmp_path / "Aufnahme ä.MP4"
    audio.write_bytes(b"synthetic discovery fixture")
    source = audio
    if kind == "folder":
        source = tmp_path
    elif kind == "zip":
        source = tmp_path / "input.zip"
        with zipfile.ZipFile(source, "w") as archive:
            archive.write(audio, "nested/Aufnahme ä.MP4")
    result = workflow.run_batch(
        [source], config(tmp_path), settings=capture_settings(), services=build_services()
    )
    assert result["status"] == "completed"
    assert len(result["files"]) == 1
    assert result["delivery"]["batch_zip"].is_file()


def test_mac_defaults_to_portable_strata_profile(monkeypatch):
    monkeypatch.setattr("audioanalysis.config.workflow.sys.platform", "darwin")
    for key in (
        "RUN_PROFILE_PATH",
        "AUDIOANALYSIS_CONFIG",
        "PIPELINE_TOPIC_CLASSIFICATION_ENABLED",
    ):
        monkeypatch.delenv(key, raising=False)
    settings = resolve_config(SimpleNamespace(), settings=capture_settings())
    assert settings.run_profile.name == "run_profile_strata.json"
    assert settings.topic_classification is True
    assert (
        resolve_config(
            SimpleNamespace(topic_classification=False), settings=capture_settings()
        ).topic_classification
        is False
    )
    from audioanalysis.config.profiles import load_run_profile

    profile = load_run_profile(settings.run_profile, settings=capture_settings())
    assert profile.asr.model_path is None
    assert profile.models[profile.resolve_step("correct_transcript")].device == "strata"


def test_zip_rejects_original_backslash_after_platform_normalization(tmp_path, monkeypatch):
    archive = tmp_path / "input.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        info = zipfile.ZipInfo("outside.wav")
        info.filename = "dir\\outside.wav"
        handle.writestr(info, "synthetic")
    original_init = zipfile.ZipInfo.__init__

    def windows_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.filename = self.filename.replace("\\", "/")

    monkeypatch.setattr(zipfile.ZipInfo, "__init__", windows_init)
    with pytest.raises(ValueError, match="Unsafe"):
        extract_zip(archive, tmp_path / "stage")
    assert not (tmp_path / "stage").exists()


def test_zip_rejects_excess_entries_and_existing_symlink_parent(tmp_path):
    archive = tmp_path / "recordings.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("nested/audio.wav", b"audio")
    stage = tmp_path / "stage"
    with pytest.raises(ValueError, match="entry count"):
        extract_zip(archive, stage, max_files=0)
    stage.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (stage / "nested").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Creating directory symlinks requires privileges on this platform")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        extract_zip(archive, stage)
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize(
    "name", ["nested/audio.wav:stream", "nested./audio.wav", "NUL.wav", "nested/COM1.wav"]
)
def test_zip_rejects_ambiguous_windows_paths(tmp_path, name):
    archive = tmp_path / "recordings.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr(name, b"audio")
    with pytest.raises(ValueError, match="Unsafe ZIP"):
        extract_zip(archive, tmp_path / "stage")
