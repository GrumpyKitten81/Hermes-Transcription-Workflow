# Hermes-Transcription-Workflow agent notes

## Public entrypoint

Use the installed `audioanalysis` CLI. `poetry run audioanalysis` is for development
inside this checkout. See `docs/release/cli-artifacts.md` for the public contract.
There are no compatibility wrappers for old platform quality scripts.

- Transcribe: `audioanalysis transcribe AUDIO DE --backend cloud|local`.
- Process recordings, folders or ZIPs: `audioanalysis run INPUT...`.
- Preflight: `audioanalysis doctor --run-profile PROFILE`.
- Long/agent runs: `audioanalysis job start INPUT --output-dir NEW_DIR`; follow with
  `job status STATE`. Inspect existing jobs before retrying; never remove a live lock.
- Resume steps: `audioanalysis resume RUN --steps analysis tagging`.
- Termux: `audioanalysis watch upload` or `audioanalysis watch analysis`.
- macOS scheduler: `audioanalysis schedule install --config FILE`; activation is
  explicit through `--activate`.

## Architecture and configuration

`cli` routes commands and `bootstrap` composes explicit service groups. `application`
orchestrates recordings, batches, resume, delivery and jobs; `processing` contains
provider-independent transcript processing. `core` owns types, rules and protocols.
`config` resolves immutable invocation settings. `adapters` connects ASR, LLM,
storage, Termux and scheduler; `infrastructure` owns HTTP, FFmpeg, locks and processes.
Only invocation boundaries read the process environment; services receive settings
explicitly and never mutate `os.environ`. Architecture tests enforce directed,
acyclic imports. Tests are grouped by layer under `tests/`.
Keep processing logic in Python. `scripts/{mac,win,ubuntu,termux}` only install
platform-specific dependencies. `scripts/release` contains developer verification.

Model routing is profile-driven. macOS defaults to whisper.cpp + Strata on 8080,
Windows to whisper.cpp + LM Link on 1234, Linux to whisper.cpp + LM Studio on 12400.
mlx-whisper and LM Studio remain optional on Apple Silicon. The shared Strata
profile is platform-neutral; ASR paths belong to the local environment. Do not use Windows RAM-drive paths on macOS/Linux.
No runtime command installs dependencies or automatically locates cloud destinations.

CLI values override environment/.env, workflow JSON and defaults. Set archive and
copy destinations explicitly. A configured delivery failure is a failed operation
with preserved local results. Resume uses the same delivery services. Originals,
existing archives and confirmed Termux upload state must remain intact.

## Verification

Run focused tests, then `poetry run pytest -q`, `poetry run ruff check .` and
`git diff --check`. Check core interfaces with
`poetry run mypy src/audioanalysis/core src/audioanalysis/bootstrap.py`. Release verification: `python3.12 scripts/release/run_local_ci.py`
and `scripts/release/check_pkg_termux.py`. Real platform/device/model acceptance is
separate from synthetic tests; do not claim it was performed unless observed.

## Local/private material

Historical plans and personal operating notes are kept under ignored `.private/`.
Never publish those, .env files, recordings, transcripts, caches or model weights.
Do not print secrets. A sandbox denial is not a pipeline failure; retry legitimate
local-service/network checks with the necessary execution permissions.
