import json
import threading
import time
from dataclasses import replace

import pytest

import audioanalysis.adapters.storage.identity as storage_identity
from audioanalysis.adapters.llm import completion
from audioanalysis.application import pipeline
from audioanalysis.application.evaluations import builtins as evaluation_builtins
from audioanalysis.application.reporting import ExecutionReportCollector, operation_to_step
from audioanalysis.bootstrap import build_services
from audioanalysis.config.environment import capture_settings


def test_operation_to_step_mapping():
    assert operation_to_step("classify_context") == "correct_transcript"
    assert operation_to_step("infer_recording_label") == "infer_label"
    assert operation_to_step("unknown_operation") == "unknown_operation"


def test_collector_records_step_timing_and_skip(tmp_path):
    collector = ExecutionReportCollector(
        run_id="run-1", recording_id="rec-1", settings=capture_settings()
    )
    with collector.step("transcribe") as step:
        time.sleep(0.01)
        step.set_details({"chunks": 2})
    collector.skip_step("analyze_transcript", "PIPELINE_ANALYSIS_ENABLED=false")

    report_path = tmp_path / "execution_report.json"
    collector.write(report_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert payload["version"] == 1
    assert payload["status"] == "ok"
    assert payload["total_duration_s"] >= 0.01
    assert payload["steps"][0]["name"] == "transcribe"
    assert payload["steps"][0]["status"] == "ok"
    assert payload["steps"][0]["details"]["chunks"] == 2
    assert payload["steps"][1]["status"] == "skipped"
    assert payload["steps"][1]["reason"] == "PIPELINE_ANALYSIS_ENABLED=false"


def test_collector_records_errors_and_failed_status(tmp_path):
    collector = ExecutionReportCollector(
        run_id="run-1", recording_id="rec-1", settings=capture_settings()
    )
    with pytest.raises(RuntimeError, match="boom"):
        with collector.step("correct_transcript"):
            raise RuntimeError("boom")

    report_path = tmp_path / "execution_report.json"
    collector.write(report_path)
    payload = json.loads(report_path.read_text(encoding="utf-8"))

    assert payload["status"] == "failed"
    assert payload["steps"][0]["status"] == "failed"
    assert payload["errors"][0]["error_type"] == "RuntimeError"
    assert payload["errors"][0]["message"] == "boom"


def test_collector_records_llm_calls(tmp_path):
    collector = ExecutionReportCollector(
        run_id="run-1", recording_id="rec-1", settings=capture_settings()
    )
    collector.record_llm_call(
        operation="correct_transcript",
        model="qwen/test",
        duration_s=1.234,
        prompt_chars=12000,
        max_tokens=30000,
        reasoning_effort="none",
        slot_id="remote_qwen",
        finish_reason="stop",
        usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
    )
    collector.write(tmp_path / "execution_report.json")
    payload = json.loads((tmp_path / "execution_report.json").read_text(encoding="utf-8"))

    assert payload["llm_calls"][0]["step"] == "correct_transcript"
    assert payload["llm_calls"][0]["usage"]["total_tokens"] == 150


def test_explicit_diagnostic_sink_isolation(monkeypatch):
    monkeypatch.setattr(
        completion,
        "create_chat_completion",
        lambda **kwargs: {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
    )
    services = build_services()
    results = {}

    def worker(name):
        collector = ExecutionReportCollector(run_id=name, recording_id=name)
        invocation = replace(services, diagnostics=collector)
        invocation.text.complete_text(
            "system", "text", operation=name, diagnostics=invocation.diagnostics
        )
        results[name] = [call.operation for call in collector.llm_calls]

    threads = [threading.Thread(target=worker, args=(name,)) for name in ("one", "two")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == {"one": ["one"], "two": ["two"]}
    assert services.diagnostics is None


def test_pipeline_writes_execution_report(monkeypatch, tmp_path):
    from tests.application.test_pipeline_steps import _install_process_file_mocks

    _install_process_file_mocks(monkeypatch)
    monkeypatch.delenv("PIPELINE_ANALYSIS_ENABLED", raising=False)
    monkeypatch.delenv("PIPELINE_REQUIREMENTS_ENABLED", raising=False)

    audio = tmp_path / "20260709_120000_note.m4a"
    audio.write_bytes(b"audio")

    result = pipeline.process_file(
        audio_path=audio,
        language="DE",
        output_dir=tmp_path / "output",
        conversation_context=None,
        settings=capture_settings(),
        services=build_services(),
    )

    report_path = result["run_dir"] / "execution_report.json"
    assert report_path.is_file()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["total_duration_s"] > 0
    step_names = [step["name"] for step in payload["steps"]]
    assert "transcribe" in step_names
    assert "correct_transcript" in step_names
    assert "analyze_transcript" in step_names
    assert payload["asr"]["engine"] == "whisper_cpp"
    assert payload["artifacts"]["execution_report"] == str(report_path)


def test_pipeline_writes_execution_report_on_correction_failure(monkeypatch, tmp_path):
    from tests.application.test_pipeline_steps import _install_process_file_mocks

    _install_process_file_mocks(monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "correct_transcript_file",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("correction failed")),
    )

    audio = tmp_path / "20260709_120000_note.m4a"
    audio.write_bytes(b"audio")

    with pytest.raises(RuntimeError, match="correction failed"):
        pipeline.process_file(
            audio_path=audio,
            language="DE",
            output_dir=tmp_path / "output",
            conversation_context=None,
            settings=capture_settings(),
            services=build_services(),
        )

    report_files = list((tmp_path / "output").rglob("execution_report.json"))
    assert report_files
    payload = json.loads(report_files[0].read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["errors"][0]["step"] == "correct_transcript"


def test_analysis_failure_retains_run_location_and_artifacts(monkeypatch, tmp_path):
    from tests.application.test_pipeline_steps import _install_process_file_mocks

    _install_process_file_mocks(monkeypatch)
    monkeypatch.setenv("PIPELINE_ANALYSIS_ENABLED", "true")
    monkeypatch.setattr(
        evaluation_builtins,
        "analyze_transcript",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("analysis output truncated")),
    )
    audio = tmp_path / "note.wav"
    audio.write_bytes(b"audio")
    with pytest.raises(RuntimeError, match="analysis output truncated") as caught:
        pipeline.process_file(
            audio,
            "DE",
            tmp_path / "out",
            None,
            settings=capture_settings(),
            services=build_services(),
        )
    run = caught.value.run_dir
    assert (run / "transcript_bereinigt.txt").is_file()
    assert (run / "meta.json").is_file()
    report = json.loads((run / "execution_report.json").read_text())
    assert report["status"] == "failed"
    assert report["artifacts"]["cleaned_transcript"] == str(run / "transcript_bereinigt.txt")


def test_transcript_id_artifact_points_to_final_run_folder(monkeypatch, tmp_path):
    from audioanalysis.adapters.storage.identity import create_transcript_id
    from tests.application.test_pipeline_steps import _install_process_file_mocks

    _install_process_file_mocks(monkeypatch)
    monkeypatch.setattr(storage_identity, "create_transcript_id", create_transcript_id)
    audio = tmp_path / "note.wav"
    audio.write_bytes(b"audio")
    result = pipeline.process_file(
        audio, "DE", tmp_path / "out", None, settings=capture_settings(), services=build_services()
    )
    metadata = json.loads((result["run_dir"] / "meta.json").read_text())
    artifact = metadata["artifacts"]["transcript_id"]
    assert artifact.startswith(str(result["run_dir"]))
    assert artifact.endswith(".txt")
    assert any(str(path) == artifact for path in result["run_dir"].glob("TID-*.txt"))


def test_pipeline_metadata_uses_routed_analysis_model(monkeypatch, tmp_path):
    from audioanalysis.config.profiles import parse_run_profile
    from tests.application.test_pipeline_steps import _install_process_file_mocks

    _install_process_file_mocks(monkeypatch)
    monkeypatch.setenv("LOCAL_MODEL_NAME", "unrelated-model")
    monkeypatch.setenv("LOCAL_MODEL_BASE_URL", "http://localhost:1234/v1")
    profile = parse_run_profile(
        {
            "models": {
                "strata": {"model": "synthetic-strata", "base_url": "http://localhost:8080/v1"}
            },
            "steps": {"analyze_transcript": "strata"},
        },
        settings=capture_settings(),
    )
    audio = tmp_path / "note.wav"
    audio.write_bytes(b"synthetic")
    result = pipeline.process_file(
        audio,
        language="DE",
        output_dir=tmp_path / "output",
        conversation_context=None,
        profile=profile,
        settings=capture_settings(),
        services=build_services(),
    )
    meta = json.loads((result["run_dir"] / "meta.json").read_text())
    assert meta["local_analysis_model"] == "synthetic-strata"
    assert meta["local_analysis_base_url"] == "http://localhost:8080/v1"
