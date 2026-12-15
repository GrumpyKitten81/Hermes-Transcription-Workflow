import json
import zipfile
from dataclasses import replace
from types import SimpleNamespace

import pytest

from audioanalysis.adapters.llm.routing import ProfileModelRouter
from audioanalysis.adapters.storage.delivery import build_delivery_zip, build_recording_zip
from audioanalysis.application import pipeline, resume
from audioanalysis.application.evaluations.catalog import build_evaluation_registry
from audioanalysis.application.evaluations.runner import run_evaluations
from audioanalysis.application.reporting import ExecutionReportCollector
from audioanalysis.bootstrap import build_services
from audioanalysis.cli import main as cli_main
from audioanalysis.config.evaluations import load_evaluations
from audioanalysis.config.workflow import resolve_config, workflow_settings
from audioanalysis.core.evaluations import (
    Evaluation,
    EvaluationContext,
    EvaluationRegistry,
    EvaluationResult,
)
from audioanalysis.core.settings import RuntimeSettings
from tests.application.test_pipeline_steps import _install_process_file_mocks


def definition(identifier, *, dependencies=(), run=None, **kwargs):
    return Evaluation(
        id=identifier,
        run=run or (lambda ctx, inputs: EvaluationResult({"id": identifier})),
        depends_on=dependencies,
        **kwargs,
    )


@pytest.fixture
def context(tmp_path):
    services = build_services()
    layout = services.storage.layout.for_run_dir(tmp_path / "run", language="DE")
    layout.cleaned_transcript_path.write_text("Synthetic transcript")
    return EvaluationContext(
        "Synthetic transcript",
        "DE",
        "privat",
        "Private",
        False,
        layout,
        None,
        RuntimeSettings(),
        services,
    )


def collector(ctx):
    return ExecutionReportCollector(run_id=ctx.layout.run_id, recording_id=ctx.layout.recording_id)


def test_dependency_plan_orders_diamond_and_includes_disabled_prerequisites(context):
    registry = EvaluationRegistry(
        [
            definition("final", dependencies=("left", "right")),
            definition("right", dependencies=("source",)),
            definition("left", dependencies=("source",)),
            definition("source", enabled=lambda _: False),
        ]
    )
    assert [entry.id for entry in registry.plan(["final"])] == ["source", "left", "right", "final"]
    result = run_evaluations(registry, context, collector(context), selected=["final"])
    assert set(result.results) == {"source", "left", "right", "final"}


@pytest.mark.parametrize(
    "entries,message",
    [
        ([definition("same"), definition("same")], "Duplicate"),
        ([definition("bad", dependencies=("absent",))], "Unknown"),
        (
            [definition("one", dependencies=("two",)), definition("two", dependencies=("one",))],
            "Cyclic",
        ),
        ([definition("one", after=("two",)), definition("two", after=("one",))], "Cyclic"),
        ([definition("../escape")], "Invalid"),
        ([definition("correction")], "reserved"),
        ([definition("other", step="transcribe")], "reserved"),
    ],
)
def test_invalid_registry_fails_before_execution(entries, message):
    with pytest.raises(ValueError, match=message):
        EvaluationRegistry(entries)


def test_failed_dependency_blocks_consumer_but_independent_evaluation_finishes(context):
    def fail(ctx, inputs):
        raise ValueError("unusable result")

    registry = EvaluationRegistry(
        [
            definition("consumer", dependencies=("source",), run=lambda *_: pytest.fail("blocked")),
            definition("source", run=fail),
            definition("independent"),
        ]
    )
    report = collector(context)
    result = run_evaluations(registry, context, report)
    assert result.statuses == {"source": "failed", "consumer": "blocked", "independent": "ok"}
    assert report.status == "partial"
    assert "consumer" not in result.results


def test_fatal_failure_preserves_success_and_records_unstarted_nodes(context):
    def fail(ctx, inputs):
        raise ValueError("fatal")

    registry = EvaluationRegistry(
        [
            definition("done"),
            definition("failed", run=fail, failure_policy="fail"),
            definition("pending"),
        ]
    )
    report = collector(context)
    with pytest.raises(ValueError, match="fatal"):
        run_evaluations(registry, context, report)
    manifest = json.loads((context.layout.run_dir / "evaluations/index.json").read_text())
    assert manifest["evaluations"]["done"]["status"] == "ok"
    assert manifest["evaluations"]["pending"]["status"] == "blocked"
    assert report.status == "failed"


def cascade_config(tmp_path, *, extra=()):
    path = tmp_path / "evaluations.json"
    path.write_text(
        json.dumps(
            {
                "evaluations": [
                    {
                        "id": "decisions",
                        "prompt": "Extract decisions",
                        "format": "json",
                        "required_fields": ["decisions"],
                        "enabled": False,
                    },
                    {
                        "id": "actions",
                        "prompt": "Derive actions",
                        "depends_on": ["decisions"],
                        "include_transcript": False,
                    },
                    *extra,
                ]
            }
        )
    )
    return path


def text_services(services, calls):
    def json_call(system, user, **kwargs):
        calls.append((kwargs["operation"], json.loads(user)))
        return '{"decisions":["Ship the change"]}'

    def text_call(system, user, **kwargs):
        inputs = json.loads(user)
        calls.append((kwargs["operation"], inputs))
        assert inputs["evaluations"]["decisions"]["decisions"] == ["Ship the change"]
        assert "transcript" not in inputs
        return "# Actions\nVerify delivery"

    return replace(
        services,
        text=replace(
            services.text,
            complete_json=json_call,
            complete_text=text_call,
        ),
    )


def test_prompt_cascade_is_available_in_pipeline_resume_and_archives(tmp_path, monkeypatch):
    _install_process_file_mocks(monkeypatch)
    path = cascade_config(tmp_path)
    settings = RuntimeSettings(
        {
            "AUDIOANALYSIS_EVALUATIONS_CONFIG": str(path),
            "PIPELINE_FOLDER_CLASSIFICATION_ENABLED": "false",
            "PIPELINE_TAGGING_ENABLED": "false",
        }
    )
    calls = []
    services = text_services(build_services(), calls)
    audio = tmp_path / "20260709_120000_note.wav"
    audio.write_bytes(b"synthetic")
    result = pipeline.process_file(
        audio, "DE", tmp_path / "out", None, settings=settings, services=services
    )
    run = result["run_dir"]
    assert [operation for operation, _ in calls] == ["decisions", "actions"]
    assert calls[0][1]["transcript"] == "lokal bereinigt"
    archive = build_recording_zip(run, tmp_path / "archive")
    with zipfile.ZipFile(archive) as handle:
        assert {
            "evaluations/actions.md",
            "evaluations/decisions.json",
            "evaluations/index.json",
        } <= set(handle.namelist())
    batch = build_delivery_zip(tmp_path / "out", tmp_path / "batch.zip", run_dirs=[run])
    with zipfile.ZipFile(batch) as handle:
        assert any(name.endswith("evaluations/actions.md") for name in handle.namelist())

    # Resume the same configurable sink, without ASR, recomputes its dependencies once.
    (run / "context_classification.json").write_text('{"context_id":"privat"}')
    monkeypatch.setattr(pipeline, "process_file", lambda *a, **k: pytest.fail("No ASR"))
    preflight = []
    monkeypatch.setattr(
        ProfileModelRouter, "preflight_steps", lambda self, steps: preflight.extend(steps)
    )
    monkeypatch.setattr(ProfileModelRouter, "model_for_step", lambda *args: None)
    config = resolve_config(
        SimpleNamespace(output_dir=str(tmp_path / "resumed"), evaluations_config=str(path)),
        settings=RuntimeSettings(),
    )
    outcome = resume.resume_run(
        run, config, steps=["actions"], settings=RuntimeSettings(), services=services
    )
    assert outcome["status"] == "completed", outcome
    assert preflight == ["decisions", "actions"]
    assert calls[2][1]["language"] == "DE"
    assert [operation for operation, _ in calls] == ["decisions", "actions"] * 2
    report = json.loads((run / "execution_report.json").read_text())
    assert report["artifacts"]["evaluation:actions"].endswith("actions.md")
    assert len([step for step in report["steps"] if step["name"] == "actions"]) == 1

    upstream = resume.resume_run(
        run,
        config,
        steps=["decisions"],
        settings=RuntimeSettings(),
        services=services,
    )
    assert upstream["status"] == "partial"
    meta = json.loads((run / "meta.json").read_text())
    assert "evaluation:actions" not in meta["artifacts"]
    assert (run / "evaluations/actions.md").is_file()
    with zipfile.ZipFile(upstream["delivery"]["batch_zip"]) as handle:
        assert not any(name.endswith("evaluations/actions.md") for name in handle.namelist())
    refreshed = resume.resume_run(
        run,
        config,
        steps=["actions"],
        settings=RuntimeSettings(),
        services=services,
    )
    assert refreshed["status"] == "completed", refreshed


def test_rerunning_upstream_invalidates_stale_downstream_and_keeps_unrelated(context, tmp_path):
    registry = EvaluationRegistry(
        [
            definition("source"),
            definition("consumer", dependencies=("source",)),
            definition("unrelated"),
        ]
    )
    run_evaluations(registry, context, collector(context))
    report = collector(context)
    run_evaluations(registry, context, report, selected=["source"])
    manifest = json.loads((context.layout.run_dir / "evaluations/index.json").read_text())
    assert manifest["evaluations"]["consumer"]["status"] == "stale"
    assert manifest["evaluations"]["unrelated"]["status"] == "ok"
    archive = build_recording_zip(context.layout.run_dir, tmp_path / "archive")
    with zipfile.ZipFile(archive) as handle:
        assert "evaluations/consumer.json" not in handle.namelist()
        assert "evaluations/unrelated.json" in handle.namelist()
    assert report.status == "partial"


def test_configured_cascade_can_depend_on_builtin_analysis(context, tmp_path, monkeypatch):
    from audioanalysis.application.evaluations import builtins

    path = tmp_path / "evaluations.json"
    path.write_text(
        json.dumps(
            {
                "evaluations": [
                    {
                        "id": "risks",
                        "prompt": "Identify risks",
                        "depends_on": ["analysis"],
                        "include_transcript": False,
                        "model_step": "analyze_transcript",
                    }
                ]
            }
        )
    )
    seen = []
    monkeypatch.setattr(builtins, "analyze_transcript", lambda *a, **k: "# Evidence")
    services = replace(
        context.services,
        text=replace(
            context.services.text,
            complete_text=lambda system, user, **kw: seen.append(json.loads(user)) or "# Risks",
        ),
    )
    ctx = replace(
        context,
        settings=RuntimeSettings({"AUDIOANALYSIS_EVALUATIONS_CONFIG": str(path)}),
        services=services,
    )
    registry = build_evaluation_registry(settings=ctx.settings)
    result = run_evaluations(registry, ctx, collector(ctx), selected=["risks"])
    assert seen[0]["evaluations"]["analysis"] == "# Evidence"
    assert set(result.results) == {"analysis", "risks"}
    assert registry.entries["risks"].model_steps == ("analyze_transcript",)


@pytest.mark.parametrize(
    "item",
    [
        {"id": "bad", "prompt": "x", "enabled": "true"},
        {"id": "bad", "prompt": "x", "depends_on": "analysis"},
        {"id": "bad", "prompt": "x", "required_fields": ["result"]},
        {"id": "bad", "prompt": "x", "unknown": True},
        {"id": "bad", "prompt": ""},
    ],
)
def test_invalid_prompt_configuration_is_rejected(tmp_path, item):
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps({"evaluations": [item]}))
    with pytest.raises(ValueError):
        load_evaluations(settings=RuntimeSettings({"AUDIOANALYSIS_EVALUATIONS_CONFIG": str(path)}))


def test_json_validation_failure_blocks_dependent_prompt(context, tmp_path):
    path = cascade_config(tmp_path)
    services = replace(
        context.services,
        text=replace(
            context.services.text,
            complete_json=lambda *a, **k: "{}",
            complete_text=lambda *a, **k: pytest.fail("Invalid JSON must not feed a consumer"),
        ),
    )
    ctx = replace(
        context,
        services=services,
        settings=RuntimeSettings({"AUDIOANALYSIS_EVALUATIONS_CONFIG": str(path)}),
    )
    registry = build_evaluation_registry(settings=ctx.settings)
    result = run_evaluations(registry, ctx, collector(ctx), selected=["actions"])
    assert result.statuses == {"decisions": "failed", "actions": "blocked"}
    assert not (ctx.layout.run_dir / "evaluations/actions.md").exists()


def test_workflow_evaluation_path_precedence_and_job_cli(tmp_path):
    workflow = tmp_path / "workflow.json"
    workflow.write_text(json.dumps({"evaluations_config": "evaluations.json"}))
    config = resolve_config(SimpleNamespace(config=str(workflow)), settings=RuntimeSettings())
    assert config.evaluations_config == tmp_path / "evaluations.json"
    explicit = resolve_config(
        SimpleNamespace(config=str(workflow), evaluations_config="false"),
        settings=RuntimeSettings({"AUDIOANALYSIS_EVALUATIONS_CONFIG": "/unused"}),
    )
    assert explicit.evaluations_config is None
    assert (
        workflow_settings(explicit, RuntimeSettings()).get("AUDIOANALYSIS_EVALUATIONS_CONFIG") == ""
    )


def test_cli_accepts_custom_resume_id_and_rejects_unknown_before_model_calls(tmp_path, capsys):
    run = tmp_path / "run"
    run.mkdir()
    result = cli_main(["resume", str(run), "--steps", "does_not_exist"], settings=RuntimeSettings())
    assert result == 1
    assert "Unknown evaluation" in capsys.readouterr().err


def test_source_change_invalidates_previous_results_even_without_selected_evaluations(context):
    registry = EvaluationRegistry(
        [definition("source"), definition("consumer", dependencies=("source",))]
    )
    run_evaluations(registry, context, collector(context))
    result = run_evaluations(
        registry, context, collector(context), selected=[], source_changed=True
    )
    assert result.statuses == {"source": "stale", "consumer": "stale"}


def test_optional_dependency_staleness_excludes_legacy_filename_from_delivery(context, tmp_path):
    def save(ctx, inputs):
        path = ctx.layout.run_dir / "analysis.md"
        path.write_text("Old result")
        return EvaluationResult("Old result", {"analysis": path})

    registry = EvaluationRegistry(
        [
            definition("source"),
            definition("consumer", run=save, after=("source",), artifact_keys=("analysis",)),
        ]
    )
    run_evaluations(registry, context, collector(context))
    run_evaluations(registry, context, collector(context), selected=["source"])
    assert (context.layout.run_dir / "analysis.md").is_file()  # Preserve local results.
    archive = build_recording_zip(context.layout.run_dir, tmp_path / "archive")
    with zipfile.ZipFile(archive) as handle:
        assert "analysis.md" not in handle.namelist()


def test_eligibility_exception_is_recorded_as_a_failure(context):
    def fail(_):
        raise ValueError("Invalid eligibility configuration")

    report = collector(context)
    result = run_evaluations(
        EvaluationRegistry([definition("bad", skip_reason=fail)]), context, report
    )
    assert result.statuses == {"bad": "failed"}
    assert report.status == "partial"
    assert report.errors[0].step == "bad"


def test_prompt_json_accepts_fences_and_cascades_parsed_object(context, tmp_path):
    path = cascade_config(tmp_path)
    calls = []
    services = text_services(context.services, calls)
    services = replace(
        services,
        text=replace(
            services.text,
            complete_json=lambda *a, **k: '```json\n{"decisions":["Ship the change"]}\n```',
        ),
    )
    ctx = replace(
        context,
        services=services,
        settings=RuntimeSettings({"AUDIOANALYSIS_EVALUATIONS_CONFIG": str(path)}),
    )
    result = run_evaluations(
        build_evaluation_registry(settings=ctx.settings), ctx, collector(ctx), selected=["actions"]
    )
    assert result.statuses == {"decisions": "ok", "actions": "ok"}


def test_custom_step_preflight_resolves_fallback_and_rejects_missing_slots(tmp_path, monkeypatch):
    from audioanalysis.config.profiles import profile_from_settings

    settings = RuntimeSettings({"AUDIOANALYSIS_LOCK_DIR": str(tmp_path / "locks")})
    profile = profile_from_settings(settings=settings)
    manager = ProfileModelRouter(profile, settings=settings)
    warmed = []
    monkeypatch.setattr(
        manager, "ensure_ready", lambda slot: warmed.append(slot) or profile.models[slot]
    )
    manager.preflight_steps(["custom_evaluation"])
    assert warmed == [profile.resolve_step("custom_evaluation")]
    invalid = ProfileModelRouter(
        replace(profile, steps={"custom_evaluation": "missing"}), settings=settings
    )
    monkeypatch.setattr(
        invalid, "ensure_ready", lambda slot: pytest.fail("Validate before warming models")
    )
    with pytest.raises(KeyError, match="custom_evaluation"):
        invalid.preflight_steps(["custom_evaluation"])
