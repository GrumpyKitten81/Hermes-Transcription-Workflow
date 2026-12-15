"""Recompute selected transcript steps without repeating ASR."""

from __future__ import annotations

import json
import uuid
from dataclasses import replace
from pathlib import Path

from audioanalysis.application.batch import prepare
from audioanalysis.application.correction import correct_transcript_file
from audioanalysis.application.delivery import deliver_runs
from audioanalysis.application.evaluations.catalog import build_evaluation_registry
from audioanalysis.application.evaluations.runner import run_evaluations
from audioanalysis.application.reporting import ExecutionReportCollector
from audioanalysis.config.contexts import load_context_config
from audioanalysis.config.routing import apply_asr_settings
from audioanalysis.config.workflow import workflow_settings
from audioanalysis.core.contexts import context_by_id
from audioanalysis.core.evaluations import EvaluationContext, EvaluationRegistry
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import ContextClassification
from audioanalysis.processing.correction import correct_transcript_local
from audioanalysis.processing.quality import apply_transcript_structure


def resume_run(
    run: Path,
    config,
    *,
    steps: list[str],
    context_id: str | None = None,
    overrides=(),
    evaluation_registry: EvaluationRegistry | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
):
    run = run.resolve()
    if not run.is_dir():
        raise FileNotFoundError(f"Run directory missing: {run}")
    layout = services.storage.layout.from_run_dir(run)
    identifier = uuid.uuid4().hex
    outcome = {"id": identifier, "status": "running", "run_dir": str(run), "errors": []}
    operation = config.output_dir / ".operations" / f"{identifier}.json"
    settings = workflow_settings(config, settings)
    language = config.language
    if language == "AUTO":
        language = services.storage.read_json(run / "meta.json").get("language") or "AUTO"
    registry = evaluation_registry or build_evaluation_registry(settings=settings)
    selected = [step for step in steps if step != "correction"]
    plan = registry.plan(selected)
    if not steps:
        raise ValueError("Select at least one resume step")
    with services.storage.file_lock(run / ".resume.lock"):
        profile = prepare(config, overrides, check_asr=False, settings=settings, services=services)
        settings = apply_asr_settings(profile, settings)
        manager = services.text.create_router(profile, settings=settings)
        model_steps = [name for entry in plan for name in entry.routing_steps]
        if "correction" in steps:
            model_steps.append("correct_transcript")
        if "correction" in steps and context_id is None:
            model_steps.append("classify_context")
        manager.preflight_steps(model_steps)
        collector = ExecutionReportCollector(
            run_id=layout.run_id,
            recording_id=layout.recording_id,
            profile=profile,
            model_manager=manager,
            settings=settings,
        )
        classification_file = run / "context_classification.json"
        classification = (
            json.loads(classification_file.read_text(encoding="utf-8"))
            if classification_file.is_file()
            else {}
        )
        cid = context_id or classification.get("context_id")
        services.storage.write_json(operation, outcome)
        services = replace(services, diagnostics=collector)
        try:
            if "correction" in steps:
                with collector.step("correct_transcript"):
                    if cid and context_id:
                        context = context_by_id(load_context_config(settings=settings)["contexts"])[
                            cid
                        ]
                        raw = layout.transcript_path.read_text(encoding="utf-8")
                        cleaned = correct_transcript_local(
                            apply_transcript_structure(raw),
                            context,
                            language,
                            None,
                            model_manager=manager,
                            settings=settings,
                            services=services,
                        )
                        layout.cleaned_transcript_path.write_text(cleaned + "\n", encoding="utf-8")
                        services.storage.save_context_classification(
                            run,
                            ContextClassification(
                                context_id=cid, label=context.label, is_failure=False
                            ),
                        )
                        services.storage.write_correction_review(run, raw, cleaned)
                    else:
                        result = correct_transcript_file(
                            layout.transcript_path,
                            language=language,
                            cleaned_path=layout.cleaned_transcript_path,
                            model_manager=manager,
                            settings=settings,
                            services=services,
                        )
                        cid = result.classification.context_id
            if selected or "correction" in steps:
                if not cid:
                    raise ValueError("Missing classification; resume correction first")
                classification = services.storage.read_json(classification_file)
                existing = {}
                if "folders" not in {entry.id for entry in plan}:
                    existing["folders"] = services.storage.read_json(
                        run / "folder_classification.json"
                    )
                run_evaluations(
                    registry,
                    EvaluationContext(
                        transcript=layout.cleaned_transcript_path.read_text(encoding="utf-8"),
                        language=language,
                        context_id=cid,
                        context_label=str(classification.get("context_label", "")),
                        is_failure=bool(classification.get("is_failure", False)),
                        layout=layout,
                        model_manager=manager,
                        settings=settings,
                        services=services,
                        existing=existing,
                    ),
                    collector,
                    selected=selected,
                    fail_fast=True,
                    source_changed="correction" in steps,
                )
            outcome["status"] = "completed"
        except Exception as exc:
            outcome["status"] = "partial"
            outcome["errors"].append(str(exc))
            collector.status = "failed"
        finally:
            collector.write(run / f"execution_report_resume_{identifier}.json")
            previous = (
                json.loads(layout.execution_report_path.read_text(encoding="utf-8"))
                if layout.execution_report_path.is_file()
                else {}
            )
            if previous:
                services.storage.write_json(
                    run / f"execution_report_before_resume_{identifier}.json", previous
                )
            current = collector.to_dict()
            replaced = {s["name"] for s in current["steps"]}
            current["steps"] = [
                s for s in previous.get("steps", []) if s["name"] not in replaced
            ] + current["steps"]
            current["errors"] = [
                e for e in previous.get("errors", []) if e["step"] not in replaced
            ] + current["errors"]
            current["asr"] = previous.get("asr", {})
            manifest = services.storage.read_json(run / "evaluations/index.json")
            unavailable = {
                key
                for identifier, entry in manifest.get("evaluations", {}).items()
                if entry.get("status") != "ok"
                for key in (
                    registry.entries[identifier].output_keys
                    if identifier in registry.entries
                    else entry.get("artifacts", {}).keys()
                )
            }
            current["artifacts"] = {
                key: value
                for key, value in previous.get("artifacts", {}).items()
                if key not in unavailable
            } | current["artifacts"]
            for key, name in {
                "transcript": "transcript.txt",
                "cleaned_transcript": "transcript_bereinigt.txt",
            }.items():
                if (run / name).is_file():
                    current["artifacts"][key] = str(run / name)
            statuses = {s["status"] for s in current["steps"]}
            current["status"] = (
                "failed"
                if "failed" in statuses
                else "partial"
                if current["errors"] or "warning" in statuses
                else "rejected"
                if "rejected" in statuses
                else "ok"
            )
            services.storage.write_json(layout.execution_report_path, current)
            meta_path = run / "meta.json"
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta.setdefault("models_used", {}).update(manager.models_used)
                meta.update(
                    last_resume_id=identifier,
                    transcript_context_id=cid,
                    artifacts=current["artifacts"],
                    pipeline_status=current["status"],
                )
                if classification_file.is_file():
                    meta["context_label"] = json.loads(
                        classification_file.read_text(encoding="utf-8")
                    ).get("context_label")
                services.storage.write_json(meta_path, meta)
            can_deliver = outcome["status"] == "completed" and current["status"] in {
                "ok",
                "partial",
            }
            if current["status"] != "ok" and outcome["status"] == "completed":
                outcome["status"] = "partial"
                outcome["errors"].append("Run still contains incomplete steps")
            if can_deliver:
                try:
                    outcome["delivery"] = deliver_runs([run], config, identifier, services=services)
                except Exception as exc:
                    outcome["status"] = "partial"
                    outcome["errors"].append(f"Delivery failed: {exc}")
            services.storage.write_json(operation, outcome)
    return outcome
