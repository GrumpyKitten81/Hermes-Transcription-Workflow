"""Execute a planned graph and publish only successful evaluation results."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType

from audioanalysis.application.reporting import ExecutionReportCollector
from audioanalysis.core.evaluations import EvaluationContext, EvaluationRegistry, EvaluationResult


@dataclass
class EvaluationRun:
    results: dict[str, EvaluationResult] = field(default_factory=dict)
    artifacts: dict[str, str] = field(default_factory=dict)
    statuses: dict[str, str] = field(default_factory=dict)


def run_evaluations(
    registry: EvaluationRegistry,
    ctx: EvaluationContext,
    collector: ExecutionReportCollector,
    *,
    selected: Sequence[str] | None = None,
    fail_fast: bool = False,
    source_changed: bool = False,
) -> EvaluationRun:
    requested = tuple(selected) if selected is not None else registry.defaults(ctx.settings)
    plan = registry.plan(requested)
    run = EvaluationRun()
    manifest = ctx.layout.run_dir / "evaluations/index.json"
    previous = ctx.services.storage.read_json(manifest)
    entries: dict[str, dict] = dict(previous.get("evaluations", {}))
    planned = {evaluation.id for evaluation in plan}
    changed = set(planned) | (set(entries) if source_changed else set())
    while True:
        stale = {
            key
            for key, value in entries.items()
            if key not in changed
            and changed.intersection([*value.get("depends_on", []), *value.get("after", [])])
        }
        if not stale:
            break
        changed.update(stale)
    for key in changed - planned:
        entries[key]["status"] = "stale"
        run.statuses[key] = "stale"
        with collector.step(entries[key]["step"]) as step:
            step.mark_warning("Dependency recomputed; resume this evaluation to refresh its result")
    for evaluation in plan:
        entries[evaluation.id] = {
            "step": evaluation.step,
            "version": evaluation.version,
            "depends_on": list(evaluation.depends_on),
            "after": list(evaluation.after),
            "artifacts": entries.get(evaluation.id, {}).get("artifacts", {}),
        }
    try:
        for evaluation in plan:
            identifier = evaluation.id
            with collector.step(evaluation.step) as step:
                try:
                    missing = [key for key in evaluation.depends_on if key not in run.results]
                    reason = (
                        f"Dependencies unavailable: {', '.join(missing)}"
                        if missing
                        else evaluation.skip_reason(ctx)
                    )
                    if reason:
                        run.statuses[identifier] = "blocked" if missing else "skipped"
                        step.mark_skipped(reason)
                        entries[identifier]["reason"] = reason
                        continue
                    dependencies: Mapping[str, EvaluationResult] = MappingProxyType(
                        {
                            key: run.results[key]
                            for key in (*evaluation.depends_on, *evaluation.after)
                            if key in run.results
                        }
                    )
                    print(f"Auswertung: {identifier}", flush=True)
                    result = evaluation.run(ctx, dependencies)
                    if not isinstance(result, EvaluationResult):
                        raise TypeError(f"Evaluation {identifier} must return EvaluationResult")
                    artifacts = dict(result.artifacts)
                    if not artifacts:
                        suffix = "md" if evaluation.output_format == "markdown" else "json"
                        path = ctx.layout.run_dir / f"evaluations/{identifier}.{suffix}"
                        if suffix == "md":
                            if not isinstance(result.value, str):
                                raise TypeError("Markdown evaluations must return text")
                            ctx.services.storage.ensure_directory(path.parent)
                            ctx.services.storage.write_text(path, result.value.rstrip() + "\n")
                        else:
                            ctx.services.storage.write_json(path, result.value)
                        artifacts[f"evaluation:{identifier}"] = path
                    if set(artifacts) != set(evaluation.output_keys):
                        raise ValueError(f"Undeclared artifact keys for {identifier}")
                    for path in artifacts.values():
                        resolved = path.resolve()
                        if (
                            ctx.layout.run_dir.resolve() not in resolved.parents
                            or not path.is_file()
                        ):
                            raise ValueError(f"Invalid output artifact of evaluation {identifier}")
                    result = EvaluationResult(result.value, artifacts, result.details)
                    run.results[identifier] = result
                    run.artifacts.update({key: str(path) for key, path in artifacts.items()})
                    collector.set_artifacts(run.artifacts)
                    entries[identifier]["artifacts"] = {
                        key: path.relative_to(ctx.layout.run_dir).as_posix()
                        for key, path in artifacts.items()
                    }
                    step.set_details(dict(result.details))
                    step.set_details(
                        {"llm_calls": collector.llm_call_count_for_step(evaluation.step)}
                    )
                    run.statuses[identifier] = "ok"
                except Exception as exc:
                    run.statuses[identifier] = "failed"
                    if fail_fast or evaluation.failure_policy == "fail":
                        raise
                    collector.record_error(evaluation.step, exc)
                    step.mark_warning(str(exc))
        if selected is None:
            included = {entry.id for entry in plan}
            for entry in registry.entries.values():
                if entry.id not in included:
                    collector.skip_step(entry.step, "evaluation disabled")
        return run
    finally:
        for evaluation in plan:
            if evaluation.id not in run.statuses:
                run.statuses[evaluation.id] = "blocked"
                collector.skip_step(evaluation.step, "evaluation execution aborted")
        ctx.services.storage.write_json(
            manifest,
            {
                "version": 1,
                "requested": list(requested),
                "evaluations": {
                    key: {**value, "status": run.statuses.get(key, value.get("status", "failed"))}
                    for key, value in entries.items()
                },
            },
        )
        run.artifacts["evaluations"] = str(manifest)
        collector.set_artifacts({"evaluations": str(manifest)})
