"""Load declarative evaluations without importing execution or provider code."""

import json
from pathlib import Path

from audioanalysis.core.evaluations import PromptEvaluation, validate_evaluation_id
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings


def load_evaluations(
    *, settings: RuntimeSettings = DEFAULT_SETTINGS
) -> tuple[PromptEvaluation, ...]:
    path = settings.get("AUDIOANALYSIS_EVALUATIONS_CONFIG")
    if not path:
        return ()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"evaluations"}:
        raise ValueError("Evaluations config must contain only an 'evaluations' list")
    if not isinstance(data["evaluations"], list):
        raise ValueError("evaluations must be a list")
    allowed = set(PromptEvaluation.__dataclass_fields__)
    results = []
    for item in data["evaluations"]:
        if not isinstance(item, dict) or set(item) - allowed:
            raise ValueError("Unknown evaluation configuration fields")
        identifier = validate_evaluation_id(item.get("id"))
        prompt = item.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Evaluation {identifier} needs a nonempty prompt")
        values = dict(item)
        for key in ("depends_on", "required_fields"):
            value = values.get(key, [])
            if not isinstance(value, list) or any(not isinstance(v, str) or not v for v in value):
                raise ValueError(f"{identifier}.{key} must be a list of nonempty strings")
            if len(set(value)) != len(value):
                raise ValueError(f"Duplicate values in {identifier}.{key}")
            values[key] = tuple(value)
        for key in ("enabled", "include_transcript"):
            if key in values and not isinstance(values[key], bool):
                raise ValueError(f"{identifier}.{key} must be boolean")
        if values.get("format", "markdown") not in ("json", "markdown"):
            raise ValueError(f"Invalid output format for {identifier}")
        if values["required_fields"] and values.get("format") != "json":
            raise ValueError("required_fields requires JSON output")
        if values.get("failure_policy", "warning") not in ("warning", "fail"):
            raise ValueError(f"Invalid failure policy for {identifier}")
        if "model_step" in values:
            validate_evaluation_id(values["model_step"])
        results.append(PromptEvaluation(**values))
    return tuple(results)
