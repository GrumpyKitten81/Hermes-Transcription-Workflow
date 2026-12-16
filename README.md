# Hermes-Transcription-Workflow

Hermes-Transcription-Workflow transcribes recordings, corrects transcripts and produces
structured results. The shared CLI runs on Windows, macOS and Linux. Termux provides
verified upload and optional analysis; Hermes uses the same job management.

Use it to keep transcripts, corrected text, structured reports and delivery artifacts
in one inspectable workflow, and to let Hermes supervise long jobs without guessing
success from log text. The architecture separates domain processing, orchestration and
external ASR/LLM/storage adapters: [architecture overview](docs/architecture.md).

Start here: [Core quickstart](docs/quickstarts/core.md) ·
[Hermes quickstart](docs/quickstarts/hermes.md) ·
[Termux upload quickstart](docs/quickstarts/termux.md) · [Support matrix](docs/support.md).
The core guide includes a free offline fixture demo and a sample result manifest.

Add evaluations through prompt configuration or Python modules and cascade them
through named dependencies: [Extend evaluations](docs/evaluations.md).

The initial [v0.1.0 preview](docs/release/v0.1.0.md) is experimental. Platform CI is
synthetic; real device/model acceptance and production readiness are not claimed.

## Installation

Install Python 3.10 or later, then install the release wheel in a virtual environment:

```sh
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade "pip>=26.2"
python -m pip install /path/to/audioanalysis-0.1.0-py3-none-any.whl
audioanalysis --help
```

For development: `poetry install --with dev`. `poetry run` requires the checkout;
the installed command works from any working directory.

Transcription requires FFmpeg and ffprobe. Local processing uses whisper.cpp and an
OpenAI-compatible LLM service such as LM Studio. The setup scripts under `scripts/mac`,
`scripts/win`, `scripts/ubuntu` and `scripts/termux` install external tools; processing
does not install dependencies. mlx-whisper is an additional ASR option for Apple
Silicon with Python 3.11 or later (`poetry install --with mac` in the checkout or `pip install mlx-whisper`
in the installed environment).

## Examples

```sh
# OpenAI transcription: configure OPENAI_API_KEY
audioanalysis transcribe recording.m4a DE --backend cloud

# Local processing: configure WHISPER_CLI_PATH and WHISPER_MODEL_PATH
audioanalysis doctor --run-profile /path/to/run_profile.json
audioanalysis run /path/to/recordings.zip --run-profile /path/to/run_profile.json
audioanalysis run /path/to/recordings --analysis --requirements

# Additional cascading evaluations
audioanalysis run /path/to/recordings --evaluations-config /path/to/evaluations.json

# Selected steps without repeating ASR
audioanalysis resume /path/to/run --steps analysis tagging

# Background job and verifiable status
audioanalysis job start recording.m4a --output-dir /path/to/new-job-output
audioanalysis job status /path/to/new-job-output/.job/state.json
```

Results and the batch ZIP remain local under `./output` by default. Configure archives
and copies to synchronized folders explicitly with `--archive-dir` and `--delivery-dir`,
respectively. Original recordings are preserved.

- [CLI, configuration and artifact contract](docs/release/cli-artifacts.md)
- [Setup, data flows and scheduling](docs/release/configuration-data-flows.md)
- [Termux](docs/termux.md)
- [Architecture](docs/architecture.md) · [Package verification](docs/release/package-verification.md)
- [Hermes skill](integrations/hermes/audioanalysis-local/SKILL.md)
- [Public language review and terminology](docs/language-review.md)

## Contributing and support

Use the bug/feature forms with redacted synthetic examples. See
[Contributing](CONTRIBUTING.md), [Security](SECURITY.md),
[Code of conduct](CODE_OF_CONDUCT.md) and [Changelog](CHANGELOG.md).
`@GrumpyKitten81` maintains issue triage, security and releases on a best-effort basis.

## Development and release

```sh
poetry run pytest -q
poetry run ruff check .
python3.12 scripts/release/run_local_ci.py
```

The configured CI checks the core on Linux, macOS and Windows without models or
credentials. Synthetic CI checks do not replace real device, model or Hermes runs.

## License

[MIT](LICENSE), Copyright (c) 2025–2026 GrumpyKitten81.
Model weights and external programs have their own terms:
[Third-party notices](THIRD_PARTY_NOTICES.md) and [license inventory](docs/release/license-inventory.md).
