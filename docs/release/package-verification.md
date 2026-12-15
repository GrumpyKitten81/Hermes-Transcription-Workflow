# Package verification and CI

These are development tools for release candidates; the installed runtime package
does not need them. Use Python 3.12 and Poetry 2.4.1. On Windows, use `py -3.12`
instead of `python3.12` where necessary.

## Focused package verification

```sh
python3.12 scripts/release/check_pkg_termux.py --output-dir /tmp/audioanalysis-package-check
```

Choose a new empty directory outside the checkout. The check builds a wheel and sdist,
verifies resources and the console entry point, installs both packages in independent
fresh environments and runs controlled transcription, pipeline and delivery checks
outside the checkout. Installing dependencies requires network access. On macOS arm64,
`--with-mac` additionally installs and imports the locked mlx-whisper version.

Outputs: package files, `SHA256SUMS` and `rel09-checks.json`, including the source commit
and working-tree state. Checksums apply to those exact files; rebuild and verify the
final candidate before publication.

## Full local CI

```sh
python3.12 scripts/release/run_local_ci.py
```

This entry point runs source-tree checks, tests and package verification together.
Prerequisites: Python 3.12, Poetry 2.4.1, Git, Bash, ripgrep, ShellCheck, PowerShell
(`pwsh`) and actionlint. Missing tools and failed gates cause failure. `local-ci.json`
and package artifacts are written to an external temporary directory; `--output-dir`
selects a new empty directory.

Individual source-tree gates: `poetry run pytest -q`, `poetry run ruff check .`,
`poetry run mypy src/audioanalysis/core src/audioanalysis/bootstrap.py`,
`poetry check --lock --strict`, `git diff --check`,
`bash scripts/release/check_tracked_files.sh` and
`bash scripts/release/check_forbidden_strings.sh`. The last check also accepts
`--wheel FILE` to inspect a distribution. Do not use tolerated lint baselines or
historical fixed test counts as success criteria.

## Configured platform matrix

GitHub CI checks Python 3.12 on Linux, macOS and Windows, plus Python 3.10 on Linux.
Tests and Ruff require no models or credentials. Wheels and sdists are installed
outside the checkout on the Python 3.12 runners. Bash/ShellCheck run on Linux,
actionlint on Linux with Python 3.12, and PowerShell parsing on Windows. A successful
local run does not establish a successful run of this GitHub matrix. Synthetic checks
do not replace real device, desktop, model or Hermes runs.

## Export review

The public source tree follows the [export manifest](export-manifest.md). Internal Git
history, private operating notes, recordings and runtime results are excluded from the
export. Check the export tree and packages for secrets, personal data and metadata;
detect-secrets from the development environment supplements the source-tree gates.
Review findings manually and do not copy detected values into public logs. Review
release attachments and other publication surfaces separately.
