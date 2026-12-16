# Contributing

Start with an issue for significant behavior changes. Bug reports should include the
installed version, OS/Python version, backend/run-profile name, reproduction steps and
expected versus observed results. Use the issue forms and synthetic inputs. Redact
paths, endpoint credentials, names and recording content; never upload `.env` files,
real recordings/transcripts, model weights or unreviewed logs.

## Development

Use Python 3.12 and Poetry 2.4.1 for release checks. The core supports Python 3.10+;
the optional Apple Silicon MLX stack needs Python 3.11+. From the checkout:

```sh
poetry install --with dev
poetry run audioanalysis --help
poetry run pytest -q
poetry run ruff check .
poetry run mypy src/audioanalysis/core src/audioanalysis/bootstrap.py
git diff --check
python3.12 scripts/release/run_local_ci.py
```

Run focused checks first. Full local CI also needs Git, Bash, ripgrep, ShellCheck,
PowerShell and actionlint. See [package verification](docs/release/package-verification.md).
Normal users install the wheel and run `audioanalysis`; Poetry is a developer tool.

Keep application/processing logic in Python and follow [AGENTS.md](AGENTS.md) and the
[architecture](docs/architecture.md). Preserve original recordings, existing archives,
upload state and local results after delivery failures. Keep environment reads at
invocation boundaries. Public explanatory material is English; multilingual input and
configured report languages are intentional.

## Pull requests and checks

Use a feature branch and a pull request, including for maintainer changes. Describe the
problem, resulting behavior and observed verification; identify synthetic versus real
model/device tests. `main` requires current passing core checks and CodeQL, resolved
review conversations, and prohibits force-pushes/deletion. There is no required second
approval while there is only one maintainer. Once a second reviewer is available,
reconsider the approval count. Do not bypass checks to merge your own PR.

Use a draft PR until the change is ready. Squash small changes or retain meaningful
commits. Never merge unrelated dependency PRs just to clear the queue. Review each
update, its compatibility and checks. Update the [export inventory](docs/release/export-manifest.md)
when adding public files; binary demo inputs and generated outputs remain untracked.

## Ownership and security

`@GrumpyKitten81` owns issue triage, security reports and releases. This is best-effort
maintenance without a response-time guarantee. Use a small set of area labels and a
milestone when there is a concrete release target; keep dependencies explicit in issue
text. Report vulnerabilities through [SECURITY.md](SECURITY.md), not public bug forms.
See the [code of conduct](CODE_OF_CONDUCT.md) for community expectations and reporting.
