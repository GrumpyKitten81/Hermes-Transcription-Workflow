"""Adapt prompt definitions to the same contract as Python evaluations."""

import json
from collections.abc import Mapping

from audioanalysis.core.evaluations import (
    Evaluation,
    EvaluationContext,
    EvaluationResult,
    PromptEvaluation,
)
from audioanalysis.processing.json_response import parse_llm_json


def prompt_evaluation(spec: PromptEvaluation) -> Evaluation:
    def run(
        ctx: EvaluationContext, dependencies: Mapping[str, EvaluationResult]
    ) -> EvaluationResult:
        model = (
            ctx.model_manager.model_for_step(spec.model_step or spec.id)
            if ctx.model_manager
            else None
        )
        inputs = {
            "language": ctx.language,
            "context_id": ctx.context_id,
            "evaluations": {key: value.value for key, value in dependencies.items()},
        }
        if spec.include_transcript:
            inputs["transcript"] = ctx.transcript
        user_prompt = json.dumps(inputs, ensure_ascii=False)
        if spec.format == "json":
            instruction = (
                spec.prompt + "\nReturn exactly one JSON object, without Markdown or commentary."
            )
            if spec.required_fields:
                instruction += " Required keys: " + ", ".join(spec.required_fields)
            raw = ctx.services.text.complete_json(
                instruction,
                user_prompt,
                model=model,
                operation=spec.id,
                settings=ctx.settings,
                diagnostics=ctx.services.diagnostics,
            )
            value = parse_llm_json(raw, settings=ctx.settings, services=ctx.services)
            if spec.required_fields and (
                not isinstance(value, dict) or any(key not in value for key in spec.required_fields)
            ):
                raise ValueError(f"Evaluation {spec.id} did not return its required JSON fields")
        else:
            value = ctx.services.text.complete_text(
                spec.prompt,
                user_prompt,
                model=model,
                operation=spec.id,
                fail_on_length_truncation=True,
                settings=ctx.settings,
                diagnostics=ctx.services.diagnostics,
            )
            if not value.strip():
                raise ValueError(f"Evaluation {spec.id} returned empty Markdown")
        return EvaluationResult(value)

    return Evaluation(
        id=spec.id,
        step=spec.id,
        run=run,
        depends_on=spec.depends_on,
        model_steps=(spec.model_step or spec.id,),
        enabled=lambda _: spec.enabled,
        output_format=spec.format,
        failure_policy=spec.failure_policy,
    )
