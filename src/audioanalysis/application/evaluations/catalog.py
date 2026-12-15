"""Compose built-in, declarative and explicitly supplied Python evaluations."""

from collections.abc import Sequence

from audioanalysis.application.evaluations.builtins import builtin_evaluations
from audioanalysis.application.evaluations.prompts import prompt_evaluation
from audioanalysis.config.evaluations import load_evaluations
from audioanalysis.core.evaluations import Evaluation, EvaluationRegistry
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def build_evaluation_registry(
    *,
    settings: RuntimeSettings = DEFAULT_SETTINGS,
    extra: Sequence[Evaluation] = (),
) -> EvaluationRegistry:
    return EvaluationRegistry(
        [
            *builtin_evaluations(),
            *(prompt_evaluation(spec) for spec in load_evaluations(settings=settings)),
            *extra,
        ]
    )
