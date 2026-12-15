"""Platform-independent batch orchestration and delivery."""

from __future__ import annotations

import json
import tempfile
import uuid
from pathlib import Path

from audioanalysis.application import pipeline
from audioanalysis.application.context import read_context
from audioanalysis.application.delivery import deliver_runs
from audioanalysis.application.evaluations.catalog import build_evaluation_registry
from audioanalysis.application.executor import PipelineJobExecutor
from audioanalysis.config.environment import redact_secrets
from audioanalysis.config.profiles import load_run_profile, resolve_run_profile_path
from audioanalysis.config.routing import (
    apply_asr_settings,
    apply_llm_request_timeout_override,
    apply_step_overrides,
)
from audioanalysis.config.workflow import WorkflowConfig, workflow_settings
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.core.transcript import TranscriptRejectedError


def prepare(
    config: WorkflowConfig,
    overrides=(),
    *,
    check_asr=True,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
):
    if check_asr and not services.audio.configure_ffmpeg(settings.get("FFMPEG_PATH")):
        raise FileNotFoundError("FFmpeg/ffprobe missing; configure PATH or FFMPEG_PATH")
    profile = load_run_profile(
        config.run_profile or resolve_run_profile_path(settings=settings), settings=settings
    )
    profile = apply_llm_request_timeout_override(profile, settings=settings)
    profile = apply_step_overrides(profile, list(overrides))
    settings = apply_asr_settings(profile, settings)
    if check_asr:
        validate_asr(profile.asr.engine, settings=settings, services=services)
    return profile


def validate_asr(
    engine, *, settings: RuntimeSettings = DEFAULT_SETTINGS, services: Services = DEFAULT_SERVICES
):
    if engine == "whisper_cpp":
        services.audio.resolve_whisper_cli(settings=settings)
        services.audio.resolve_whisper_model(settings=settings)
    elif engine == "mlx_whisper":
        import importlib.util
        import platform

        if platform.system() != "Darwin" or importlib.util.find_spec("mlx_whisper") is None:
            raise ValueError("mlx-whisper requires macOS and the optional mac dependencies")
    else:
        raise ValueError(f"Unsupported ASR engine: {engine}")


def doctor(
    config: WorkflowConfig,
    overrides=(),
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict:
    from audioanalysis.config.routing import profile_summary

    settings = workflow_settings(config, settings)
    registry = build_evaluation_registry(settings=settings)
    plan = registry.plan(registry.defaults(settings))
    profile = prepare(config, overrides, settings=settings, services=services)
    settings = apply_asr_settings(profile, settings)
    manager = services.text.create_router(profile, settings=settings)
    manager.preflight_steps(
        [
            "classify_context",
            "infer_label",
            "correct_transcript",
            "repair_llm_json",
            *(name for entry in plan for name in entry.routing_steps),
        ]
    )
    return {
        "output_dir": str(config.output_dir),
        "archive_dir": str(config.archive_dir) if config.archive_dir else None,
        "delivery_dir": str(config.delivery_dir) if config.delivery_dir else None,
        "profile": profile_summary(profile, manager),
        "available_evaluations": list(registry.entries),
        "evaluations": [
            {
                "id": entry.id,
                "depends_on": list(entry.depends_on),
                "model_steps": list(entry.routing_steps),
            }
            for entry in plan
        ],
    }


def run_batch(
    sources: list[Path],
    config: WorkflowConfig,
    *,
    overrides=(),
    input_root: Path | None = None,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    services: Services = DEFAULT_SERVICES,
) -> dict:
    operation_id = uuid.uuid4().hex
    summary = {"id": operation_id, "status": "running", "files": [], "errors": []}
    report = config.output_dir / ".operations" / f"{operation_id}.json"
    settings = workflow_settings(config, settings)
    registry = build_evaluation_registry(settings=settings)
    plan = registry.plan(registry.defaults(settings))
    with services.storage.file_lock(config.output_dir / ".workflow.lock"):
        if config.temp_dir is not None:
            config.temp_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="audioanalysis-", dir=config.temp_dir) as temporary:
            with services.storage.discover_inputs(
                sources, Path(temporary), excluded_roots=[config.output_dir]
            ) as inputs:
                profile = prepare(config, overrides, settings=settings, services=services)
                settings = apply_asr_settings(profile, settings)
                context = read_context(str(config.context) if config.context else None)
                executor = PipelineJobExecutor(
                    profile,
                    parallel_jobs=config.parallel_jobs,
                    settings=settings,
                    services=services,
                )
                try:
                    executor.create_manager().preflight_steps(
                        [
                            "classify_context",
                            "infer_label",
                            "correct_transcript",
                            "repair_llm_json",
                            *(name for entry in plan for name in entry.routing_steps),
                        ]
                    )
                    print(
                        f"Preflight: output={config.output_dir} "
                        f"ASR={profile.asr.engine} LLM={profile.provider}",
                        flush=True,
                    )
                    services.storage.write_json(report, summary)

                    def process(item):
                        audio, root = item
                        return pipeline.process_file(
                            audio,
                            evaluation_registry=registry,
                            language=config.language,
                            output_dir=config.output_dir,
                            conversation_context=context,
                            model_manager=executor.create_manager(),
                            profile=profile,
                            profile_overrides=list(overrides),
                            parallel_jobs=config.parallel_jobs,
                            input_root=input_root or root,
                            settings=settings,
                            services=services,
                        )

                    futures = [executor.submit(process, item) for item in inputs]
                    completed = []
                    for (audio, _), future in zip(inputs, futures):
                        entry = {"source": str(audio)}
                        try:
                            result = future.result()
                            run = Path(result["run_dir"])
                            execution = json.loads((run / "execution_report.json").read_text())
                            entry.update(status=execution["status"], run_dir=str(run))
                            if execution["status"] in {"ok", "partial"}:
                                completed.append(run)
                            if execution["status"] == "partial":
                                summary["errors"].append(f"Partial result: {audio.name}")
                        except TranscriptRejectedError as exc:
                            entry.update(
                                status="rejected", error=redact_secrets(str(exc), settings=settings)
                            )
                        except Exception as exc:
                            entry.update(
                                status="failed", error=redact_secrets(str(exc), settings=settings)
                            )
                            summary["errors"].append(redact_secrets(str(exc), settings=settings))
                            run = getattr(exc, "run_dir", None)
                            if isinstance(run, Path) and run.resolve().is_relative_to(
                                config.output_dir.resolve()
                            ):
                                entry["run_dir"] = str(run)
                                if (run / "transcript_bereinigt.txt").is_file():
                                    completed.append(run)
                        summary["files"].append(entry)
                        services.storage.write_json(report, summary)
                    try:
                        summary["delivery"] = deliver_runs(
                            completed, config, operation_id, services=services
                        )
                    except Exception as exc:
                        summary["errors"].append(
                            redact_secrets(f"Delivery failed: {exc}", settings=settings)
                        )
                    summary["status"] = (
                        ("partial" if completed else "failed") if summary["errors"] else "completed"
                    )
                    services.storage.write_json(report, summary)
                    return summary
                finally:
                    executor.shutdown()
