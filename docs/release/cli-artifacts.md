# CLI, configuration and artifact contract

One installed command: `audioanalysis`. All subcommands offer `--help`.
Relative CLI paths are resolved against the working directory. Resources are read
from the installed package; runtime use requires neither a repository nor Poetry.

## Commands

| Invocation | Behavior |
| --- | --- |
| `transcribe AUDIO {DE,EN,ES,AUTO}` | Single transcription; `--backend cloud\|local`, `--asr-engine whisper_cpp\|mlx_whisper`, `--output-dir`, `--start-time`, `--end-time`. AUTO requires local ASR. |
| `run INPUT...` | Process files, recursive folders or ZIPs with local ASR and LLM; create a local batch ZIP. |
| `doctor` | Check effective workflow/model configuration, FFmpeg, ASR and active LLM slots; process no recordings. |
| `resume RUN --steps STEP...` | `correction`, `folders`, `tagging`, `analysis`, `topics`, `requirements` and registered evaluation IDs; no ASR. `--context-id` allows explicit correction classification. Deliver results again. |
| `tag RUN...` | Add tags through resume and deliver to configured destinations. |
| `delivery --output-dir DIR` | Package existing results into a ZIP; `--per-recording --archive-dir DIR` for recording ZIPs. |
| `index --archive-dir DIR` | Rebuild the CSV/JSONL index from recording ZIPs. |
| `archive migrate SOURCE... --archive-dir DIR` | Import old result folders or batch ZIPs; preview by default, write with `--apply`. |
| `output reorganize [DIR]` | Reorganize flat outputs; write with `--apply`. |
| `output sort [DIR] --target-root DIR` | Copy by taxonomy; `--move` moves, `--multi` copies into multiple folders. Write with `--apply`. |
| `watch upload` / `watch analysis` | Termux watchers; see the Termux guide. |
| `job start INPUT...` | Background run; requires a new empty output directory. `--timeout` is the maximum duration in seconds (default 86400). |
| `job status STATE` / `job cancel STATE` | Read verified status or request controlled cancellation. |
| `inbox run --config FILE` | Process stable files from a configured source once. |
| `schedule install --config FILE [--activate]` | Prepare a macOS LaunchAgent; activate explicitly with `--activate`. |
| `schedule status` / `schedule uninstall` | Check or remove this project's LaunchAgent. |

`run`, `doctor`, `resume`, `tag` and `job start` support `--config`, `--run-profile`,
`--output-dir`, `--temp-dir`, `--archive-dir`, `--delivery-dir`, `--language`,
`--parallel-jobs`, `--context`, `--evaluations-config`, plus `--analysis`, `--requirements`,
`--topic-classification`, `--tagging` and their `--no-…` counterparts.
These commands accept repeated `--model-slot STEP=SLOT` options.
Folder classification is controlled by `PIPELINE_FOLDER_CLASSIFICATION_ENABLED`
(default true); it has no separate workflow-JSON switch.
`run` and `job start` accept `--input-root` to mirror relative input folders.
Analysis and requirements are opt-in. Topic classification is enabled by default on
macOS and opt-in on other platforms; tagging is enabled by default.

## Configuration

Precedence: explicit CLI option > process environment > `.env` in the working directory >
workflow JSON > default. For `watch`, `.env.termux` takes precedence over `.env`;
existing process values are not overwritten. `AUDIOANALYSIS_CONFIG` selects workflow
JSON. Paths inside that JSON are relative to its directory. Model routing, model
names, endpoints and chunk parameters remain in a separate run profile.

| Workflow field | Environment | Default |
| --- | --- | --- |
| `output_dir` | `OUTPUT_DIR` | `./output` |
| `temp_dir` | `AUDIOANALYSIS_TEMP_DIR` | System temporary directory |
| `archive_dir` | `AUDIOANALYSIS_ARCHIVE_DIR` | Disabled |
| `delivery_dir` | `AUDIOANALYSIS_ONEDRIVE_DELIVERY_DIR` | Disabled |
| `run_profile` | `RUN_PROFILE_PATH` | Bundled platform profile |
| `evaluations_config` | `AUDIOANALYSIS_EVALUATIONS_CONFIG` | No additional file |
| `parallel_jobs` | `AUDIOANALYSIS_PARALLEL_JOBS` | 1 |
| `language` | `AUDIOANALYSIS_LANGUAGE` | AUTO |
| `context` | `AUDIOANALYSIS_CONTEXT` | No file |
| `analysis`, `requirements`, `topic_classification`, `tagging` | Corresponding `PIPELINE_*_ENABLED` | false, false, macOS: true / otherwise false, true |

Archive and delivery paths can be disabled with `false`. There is no automatic RAM-drive
or OneDrive discovery. Models are not loaded automatically by default;
`LM_STUDIO_AUTO_LOAD=1` explicitly enables loading. Existing Whisper and LLM environment
options remain available for their respective backends.

## Results, status and delivery

Each recording produces `transcript.txt`, `transcript.json`, `transcript_bereinigt.txt`,
`context_classification.json`, `meta.json`, `execution_report.json` and `TID-*.txt`.
Depending on context, it also produces `folder_classification.json`, `tags.json` and
correction reviews. Opt-in outputs are `analysis.md`, `requirements.json` and
`topic_classification.json`. Additional evaluations create `evaluations/ID.json` or
`.md`; their manifest `evaluations/index.json` and successful results are included
in delivery. Dependencies, registration and resume behavior: [Evaluations](../evaluations.md).
Input subfolders are preserved; staging and final folders avoid collisions.
`_cache` and `_asr_cache` are internal recovery data and are excluded from delivery.

Every batch has an atomically written `.operations/ID.json` with status, individual
file results, delivery paths and errors. Delivery uses exactly this job's recording
folders with usable corrected transcripts. Even after a later required step fails,
these partial results are packaged with their failed execution reports; the operation
remains `partial` with exit code 1. Delivery creates a local `delivery_ID.zip`, optionally
recording ZIPs under `ARCHIVE/YYYY/MM/DD`, and rebuilds the archive index. A configured
delivery destination receives another copy of the batch ZIP. Failure of a required
destination yields `partial` and exit code 1; local results are preserved.

Recording reports use `ok`, `partial`, `failed`, `rejected`; skipped steps include a
reason. Resume preserves before/after reports and updates the current report before
delivery. Old archives with additional fields remain readable. Flat recording ZIPs
are indexed directly; nested batch ZIPs are imported through `archive migrate`.

Jobs use `starting`, `running`, `completed`, `partial`, `failed`, `timed_out`,
`cancelled`, `rejected` or `unknown`. Exit code alone does not prove success: completion
requires a matching operation report and expected artifacts. When process identity is
uncertain, the CLI reports `unknown`; cancellation does not signal unrelated processes.

Exit codes: 0 for a successful command; 1 for runtime/configuration/delivery failure or
unknown job status; 2 for argparse syntax errors. Transcript rejection alone is a
documented file result, not a technical processing failure. `job status` also returns
exit code 1 for known terminal failures; running and cancelled states appear in JSON.

Model slots support `api_key_env` for separate credentials from the environment.
See [Operations](configuration-data-flows.md#model-credentials-and-concurrency) for
cross-process model locks and quality settings.
