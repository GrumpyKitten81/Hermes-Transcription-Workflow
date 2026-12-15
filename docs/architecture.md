# Architecture

Hermes-Transcription-Workflow separates domain processing, application workflows and
external services. The installed entry point remains `audioanalysis` or
`audioanalysis.cli:main`. Internal Python import paths are not compatibility interfaces.

## Packages and dependencies

| Package | Responsibility | Internal dependencies |
| --- | --- | --- |
| `core` | Domain types, errors, validation, chunk budgets and service protocols | `core` and the standard library only |
| `config` | Resolve environment, workflow JSON, run profiles and prompt files | `core`, `config` |
| `processing` | Correction, quality checks, classification, tagging, analysis and requirements | `core`, `processing` |
| `application` | Orchestrate recordings, batches, resume, delivery, jobs and inbox | `core`, `config`, `processing`, `application` |
| `adapters` | ASR, LLM and artifact storage; Termux and scheduler entry points | Domain types, infrastructure and required domain functions |
| `infrastructure` | HTTP, FFmpeg, cache identity, atomic files, locks and process control | `core`, `infrastructure` |
| `cli` | Subcommand arguments, output and exit codes | Application services and adapter composition |

`bootstrap.build_services()` connects concrete adapters through explicit, immutable
service groups. Processing receives these groups as `services` and does not import
concrete providers. Pure domain rules, error classes and settings calculations are
used directly from `core`, rather than wired as adapters. Outbound ASR, LLM and storage
adapters import neither the CLI nor application workflows and do not access the
service container. Package initializers do not load optional integrations. The CLI
loads Termux only for the selected watch subcommand.

Architecture tests under `tests/architecture` check layer boundaries and the import
graph, including type imports and statically resolvable dynamic imports. They prevent
cycles, file access in domain processing and process-environment access outside
invocation resolution.

## Configuration and processing

The CLI loads `.env` or `.env.termux`, then creates an immutable `RuntimeSettings`
snapshot. Standard `Mapping` operations remain available; input values are held in a
protected copy. Run-profile slot and step mappings are also protected against later
mutation. Workflow settings, model slots and local ASR settings are resolved into
typed values. Existing precedence is preserved: an explicitly configured ASR model
path from the environment overrides the profile path. Cross-process jobs receive
inputs through arguments and the child-process environment, never stored credentials.

Batch and resume derive invocation settings without changing `os.environ`.
`config.workflow.workflow_settings` is a pure transformation without temporary process
state or context managers. Provider functions also receive the snapshot explicitly.
Detected model context belongs to the resolved model slot; processing does not export
it back to the process environment.

`application.pipeline.process_file` processes one recording. Correction, context
classification, segmentation, retry rules and quality assessment are separate processing
services. ASR dispatch, audio chunking, FFmpeg, caching and transcript serialization
also have separate modules. Storage adapters write reports and transcripts; domain
processing creates their contents. `config` loads prompt files and relative examples
as `PromptTemplate`; `processing.prompts` assembles model prompts without file access.
Profile-router construction belongs to the application layer. The configured LLM
provider determines reasoning compatibility independently of the ASR engine and operating
system. Existing error type names in result reports are preserved.

Batch and resume use `application.delivery` for the same archiving and delivery.
Termux uses the shared language, correction, quality and reporting services while
retaining its ordering, upload confirmation, email and deletion safeguards. Resume
tagging continues to take the context label, primary folder and source file from
existing artifacts.

## Concurrency and diagnostics

The batch executor distributes recordings across threads. Model access uses operating
system locks for the normalized endpoint/model combination. These apply across independent
jobs and differently named profile slots sharing a local lock directory. Preflight,
model probes and actual requests use the same lock; different models can run concurrently.
Operating system locks are released when the process terminates. Job and archive locks
continue to protect their respective output destinations.

The LLM adapter explicitly receives a `DiagnosticSink`. It imports no execution report
and uses no global or thread-local collector binding. Each recording gets a derived
service group with its own sink. Report schemas and artifact names are unchanged.

`application.jobs` supervises a dedicated subprocess; `cli.worker` is its private entry
point. Process groups or Windows Job Objects encapsulate process control. The inbox
acknowledges stable files individually; the macOS LaunchAgent starts the same inbox
service. Hermes uses only the installed CLI.

## Verification and resources

Tests are grouped by layer under `tests/`. They use synthetic files and controlled
backends. Package smoke checks exercise installed wheels and sdists, including the
CLI, and block unexpected HTTP requests. Type checks for `core` and `bootstrap`
additionally verify key callback and adapter protocols in local and GitHub CI.
Real device and model acceptance remains a separate step.

Prompt files remain under `audioanalysis/prompts`; resolution through `importlib.resources`
depends on neither the working directory nor module depth. `scripts/` contains only
platform installation and release checks.

Options and artifact contract: [CLI reference](release/cli-artifacts.md).
Setup and data transfer: [Operations](release/configuration-data-flows.md).
Verification procedures: [Release verification](release/package-verification.md).

## Extensible evaluations

`core.evaluations` defines the evaluation contract and an immutable registry with
dependency planning. `application.evaluations.catalog` registers built-in, configured
and additional Python evaluations. The shared runner handles ordering, status, result
handoff and the artifact manifest for pipeline and resume. Model preflight derives
from the same plan. Requirements extraction reuses the preceding topic-classification result.

The registry is built per invocation and can be shared across recording threads;
results and execution status remain specific to each recording. Normal execution and
resume contain no evaluation-specific branches. See [Evaluations](evaluations.md)
for contracts and examples.
