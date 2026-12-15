# Public language review

Reviewed on 2026-12-16. Issue [#7](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/issues/7)
standardizes public explanatory material on English. Project name:
**Hermes-Transcription-Workflow**. Installed command and Python distribution:
**`audioanalysis`**. This review covers the working tree; release acceptance remains
with [#4](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/issues/4).

## Inventory

The file-level inventory is the [export manifest](release/export-manifest.md).
All tracked text was searched for German text, including ASCII spellings, and the
following groups were reviewed. Already English material required no translation.

| Files covered | Review outcome |
| --- | --- |
| `README.md` | English installation, core quickstart, examples, result locations and links. |
| `docs/architecture.md`, `docs/evaluations.md`, `docs/termux.md` | English architecture, extension examples, Termux quickstart and troubleshooting. Termux now points to this repository, #5 and the installed CLI rather than the removed upload starter. |
| `docs/release/cli-artifacts.md`, `configuration-data-flows.md`, `package-verification.md` | English command contract, configuration, platform defaults, scheduling, data flows and verification matrix. Paths in this row are relative to `docs/release/`. |
| `docs/release/export-manifest.md`, `license-inventory.md` | English export boundaries and license explanations; upstream attribution and unresolved findings retained. Historical license review dates are unchanged. |
| `AGENTS.md`, `.codex/skills/audio-transcription/SKILL.md`, `.codex/skills/audio-transcription/agents/openai.yaml`, `integrations/hermes/audioanalysis-local/SKILL.md` | English contributor/agent instructions and metadata; consistent project name and run-profile terminology. Hermes quickstart continues to use the installed job service. |
| `.env.example`, `pyproject.toml`, `src/audioanalysis/prompts/run_profile*.json` | English explanatory text; repository URL corrected; model routing and environment names preserved. |
| `src/audioanalysis/cli/*.py`, `application/*.py`, `adapters/**/*.py`, `config/*.py`, `core/*.py`, `processing/*.py`, `infrastructure/*.py`, package initializers and `application/evaluations/*.py` | English help, progress, diagnostics, comments and docstrings. Processing prompts reviewed separately as described below. Paths are relative to `src/audioanalysis/` after the first entry. |
| `src/audioanalysis/prompts/*.json`, `src/audioanalysis/prompts/Summary.md` | English task instructions and descriptive labels; intentional output-language examples and compatibility values retained. |
| `scripts/mac/*`, `scripts/win/*`, `scripts/ubuntu/*`, `scripts/termux/*`, `scripts/release/*.py`, `scripts/release/*.sh`, `scripts/release/*.ps1`, `scripts/release/pkg_checks/*.py` | Installer and verification messages/comments reviewed; license-inventory generator now uses English headings and fallback text. |
| `tests/**/*.py`, `tests/fixtures/ubuntu_setup_command.sh` | English test names and explanatory material; expectations and model mocks updated to the translated prompts. Synthetic multilingual inputs remain valid. |
| `.github/workflows/minimal.yml`, `.gitignore`, `poetry.lock`, `LICENSE`, `THIRD_PARTY_NOTICES.md` | Already English or machine metadata; legal attribution preserved. |
| Current GitHub issues #1–#7 and repository description/homepage | #1–#4 translated; #5–#7 and repository description already English. Issue numbers, REL identifiers, checklists, dependencies and links retained. No release or visibility change. |

No screenshots, published release notes, contributor/security/community documents or
issue/PR templates are tracked at this review. Their creation remains part of #3;
new explanatory material should use English. The remaining quickstart, demo and
hardware-evidence requirements in #2 are separate from translation.

## Terminology

| Term | Meaning |
| --- | --- |
| Recording | Source audio file. |
| Transcription | ASR conversion of audio to text. |
| Correction | Repair ASR errors while preserving meaning, order and transcript language. |
| Analysis | Structured interpretation/extraction using the configured report prompt. |
| Evaluation | Registered processing step with declared dependencies and artifacts. |
| Tagging | Produce searchable metadata. |
| Delivery | Package results locally and copy them to explicitly configured destinations. |
| Resume | Recompute selected steps from an existing run without repeating ASR. |
| Job | Supervised background invocation with verified status and artifacts. |
| Run profile | Model slots, endpoints, routing and chunk settings in JSON. |

## Intentional non-English content

- `transcript_bereinigt.txt`, context/topic/taxonomy IDs such as `geschaeftlich_softdev`,
  `privat`, `unklar`, `software_produkte` and `unbekannt`, taxonomy folder paths,
  `metadata.priority_hint` values (`explizit`, `implizit`, `unklar`) and existing status
  values are compatibility data. They are not renamed.
- `src/audioanalysis/prompts/Summary.md` is the German report-output template, not
  contributor documentation. Its headings and instructions stay German to preserve
  the existing output. `analysis.json` explicitly requests German reports while
  retaining quotations in the source language.
- `requirements.example.json`, `folder_taxonomy.example.json` and `tagging.example.json`
  demonstrate the German output requested by their task prompts. Their synthetic
  quotations, statements, rationales and tags remain German. Task instructions are
  English and still request the same output languages.
- `contexts.json` retains German ASR vocabulary such as `Architektur`.
  `processing/labeling.py` retains German speech patterns and generated-label rules;
  its English instructions still request German labels. `processing/quality.py`
  retains multilingual speech heuristics and legacy German prompt-echo markers.
  German `Abschnitt` headings in `processing/analysis.py` are part of report output.
  English prompt-echo markers are added so the translated instructions remain detectable.
- German, English and Spanish synthetic transcript data in `tests/` exercises language
  routing, correction fidelity, repeated speech and extraction. Test-specific custom
  prompts and historical metadata can remain non-English. These are data fixtures.
- Executable names, filenames, example destination paths, schema/API keys, environment
  variables, model names, URLs and legal attribution are preserved, except stale
  repository links and removed-starter instructions corrected in documentation.

`DE`, `EN`, `ES` and local `AUTO` routing remain supported. Correction retains the
transcript language; Termux cloud summary/actions retain their configured source-language
behavior. Translation does not impose English-only ASR or analysis output.

## Verification

Checked on macOS arm64 with Python 3.12.14 and Poetry 2.4.1 on 2026-12-16.
Source base: `b76c77efdebac50e0d05b7a625013a0636545dd4`, with the uncommitted Issue #7
changes applied (`working_tree_dirty: true` in the generated reports). This is working-tree
verification, not acceptance of a committed release candidate.

| Check | Observed result |
| --- | --- |
| Focused CLI, configuration, processing, provider and Hermes-skill tests | 260 passed. |
| `poetry run pytest -q` | 595 passed, 3 skipped. |
| `poetry run ruff check .` | Passed. |
| `poetry run mypy src/audioanalysis/core src/audioanalysis/bootstrap.py` | Passed, 26 source files. |
| `git diff --check` | Passed. |
| `python3.12 scripts/release/run_local_ci.py` | All gates passed, including lock consistency, tracked/export files, forbidden-content scan, Bash, ShellCheck, PowerShell parsing, actionlint and package checks. |
| `python3.12 scripts/release/check_pkg_termux.py --output-dir NEW_DIR` | Passed independently and again inside local CI: wheel/sdist metadata, isolated installation and synthetic transcription/pipeline/delivery checks. |
| Installed CLI `--help` | 20 entry points passed. |
| Relative Markdown links and heading anchors | 25 checked and resolved. |
| Bundled JSON comparison against source base | Keys, list structure, compatibility values, routing and prompt-format placeholders preserved. |
| GitHub #1–#4 | English titles and bodies read back and verified after updates; #5–#7 and repository description were already English. |

The initial sandboxed process-identity test reported `unknown`; it passed when rerun
with access to local process information. Full CI also passed with those execution
permissions. Temporary tool setup used ShellCheck 0.12.0 and actionlint 1.7.12. Local
reports are in `/tmp/hermes-language-final-ci/` (`local-ci.json` and
`packages/rel09-checks.json`); the independent package report is in
`/tmp/hermes-language-package-check/rel09-checks.json`. These temporary artifacts are
not public repository content.

These are synthetic checks. No real Android, Windows, Linux, Hermes or model acceptance
is claimed. Optional mlx-whisper hardware acceptance was not run. Release-candidate
commit evidence and the remaining support-matrix/demo work stay with #2 and #4.
