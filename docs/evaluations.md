# Adding and cascading evaluations

The local recording pipeline and `resume` use the same evaluation registry.
Preprocessing supplies a corrected transcript, language and context classification.
Registered evaluations then determine their prerequisites. Each prerequisite runs at
most once per recording and invocation. Configurations are checked for unknown IDs,
duplicate definitions and cycles before ASR and model preflight.

## Configuring prompt evaluations

A custom JSON file is enough to add Markdown or JSON evaluations:

```json
{
  "evaluations": [
    {
      "id": "facts",
      "enabled": false,
      "format": "json",
      "required_fields": ["decisions"],
      "prompt": "Extract supported decisions. Return a JSON object with decisions as a list."
    },
    {
      "id": "risks",
      "depends_on": ["facts"],
      "include_transcript": false,
      "prompt": "Examine the decisions in evaluations.facts for risks. Identify inferences. Output Markdown."
    },
    {
      "id": "next_steps",
      "depends_on": ["facts", "risks"],
      "include_transcript": false,
      "prompt": "Create next steps based on evaluations.facts and evaluations.risks. Output Markdown."
    }
  ]
}
```

```sh
audioanalysis run recordings.zip --evaluations-config /path/to/evaluations.json
audioanalysis resume /path/to/run --steps next_steps --evaluations-config /path/to/evaluations.json
```

Alternatively, `evaluations_config` in workflow JSON selects the file; its path is
relative to that JSON file. The environment variable is `AUDIOANALYSIS_EVALUATIONS_CONFIG`.
`--evaluations-config false` disables the additional configuration. `doctor`, `job start`,
inbox and scheduler use the same workflow resolution. `doctor` also shows available
IDs and the active evaluation plan.

Model input is a JSON object with `language`, `context_id`, optional `transcript`, and
`evaluations`, a mapping from predecessor ID to result content. Multiple predecessors
allow results from different evaluations to be combined. `include_transcript: false`
passes only metadata and predecessor results.

`enabled` controls automatic selection (default true). Required prerequisites run even
with `enabled: false`; explicit resume selection also enables them. `depends_on` can
name built-in IDs: `folders`, `tagging`, `analysis`, `topics`, `requirements`. Their
existing switches still control automatic selection. Context rules remain active even
with explicit selection. Requirements extraction uses `topics` as a prerequisite and
reuses its result.

The evaluation ID also defaults to the model step in the run profile. Use
`"model_step": "analyze_transcript"` to reuse existing routing, or add, for example,
`"steps": {"risks": "local_strata"}` to the run profile. Without an explicit mapping,
the existing profile fallback applies. Providers and credentials remain in the run
profile and private environment, respectively.

`format` is `markdown` (default) or `json` (a JSON object). `required_fields` checks
required keys in a JSON object; it does not replace full domain validation. Use a
Python module for custom schemas, chunking or multistage algorithms. Prompt evaluations
process their input in one model call; compact predecessor reports can serve as
sources for large inputs.

## Registering Python evaluations

A module exports an `Evaluation` and returns an `EvaluationResult`:

```python
from audioanalysis.core.evaluations import Evaluation, EvaluationResult


def evaluate(ctx, inputs):
    requirements = inputs["requirements"].value["requirements"]
    return EvaluationResult({"count": len(requirements)})


REQUIREMENT_COUNT = Evaluation(
    id="requirement_count",
    run=evaluate,
    depends_on=("requirements",),
    model_steps=(),  # This algorithm does not itself need a model.
)
```

Add the module to the registry once in `application/evaluations/catalog.py`.
For embedded calls, `build_evaluation_registry(extra=[REQUIREMENT_COUNT])` accepts
additional definitions; `process_file` and `resume_run` accept this registry as
`evaluation_registry`. Pipeline, resume, CLI and archiving need no new branches for
each evaluation type.

`ctx` contains the transcript, language, context, layout, model router, settings and
injected services. `inputs` contains declared predecessors as named `EvaluationResult`
objects. An evaluation must not modify their contents. `after` defines optional
predecessors: they are considered only when also selected. This lets tagging use an
existing folder result without forcing folder classification.

For context-specific execution, `skip_reason(ctx)` can return a reason to skip.
`failure_policy="warning"` (default) allows independent evaluations to continue;
`"fail"` stops the run after an error. Dependent consumers do not run with substitute
data when required prerequisites fail or are skipped. A model evaluation declares
its `model_steps`; without an explicit declaration, its step name applies. `version`
records the evaluation version in the result manifest.

## Results, resume and delivery

New evaluations are saved automatically under `evaluations/ID.json` or
`evaluations/ID.md`. `evaluations/index.json` records steps, versions, dependencies,
status and result files. Existing evaluations keep their filenames. Custom writers
can return `artifacts`; their keys must be declared as `artifact_keys`. Additional
files included in delivery must be under `evaluations/`.

Resume recomputes selected evaluations and their required prerequisites. Other existing
consumers of those prerequisites are marked `stale`. Repeating correction makes all
existing evaluation results stale in the manifest. The run reports `partial` until
those consumers are recomputed. Old local files are preserved; stale or failed results
are not delivered as current results.

Batch and recording ZIPs contain the manifest and declared successful additional files.
Independent results survive resume. The execution report and `meta.json` automatically
include additional artifacts.

The existing optional Termux cloud-report path through `prompts/reports.json` remains
compatible. The new evaluation configuration applies to the shared local
`run`/job/inbox pipeline and its resume workflow.
