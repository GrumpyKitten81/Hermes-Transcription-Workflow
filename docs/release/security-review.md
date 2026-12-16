# Initial preview security and release review

Review date: 2026-12-16. Scope: issues #1 and #4 for the first experimental `v0.1.0`
preview. The exact final commit, GitHub CI, release URL and published-download results
are recorded in those issues; this document describes the review and decisions.

## Required and implemented

- Separate export history: initial source export plus public project changes; no
  internal repository history is imported. Existing authors use GitHub noreply addresses.
- Read-only CI by default, full commit pins for Actions, hosted runners and no release
  credentials in fork PRs. Checkout does not persist Git credentials. Only the CodeQL
  job receives `security-events: write`; publication is an explicit maintainer operation.
- Weekly Dependabot updates for Python/Poetry and GitHub Actions. CodeQL checks Python
  and Actions on public pushes, PRs and a weekly schedule. Available GitHub secret
  scanning, push protection, Dependabot alerts and private vulnerability reporting are
  verified during publication; paid private-repository scanning is not a prerequisite.
- Shared setup helper with a pinned whisper.cpp source commit (v1.9.6), pinned Hugging
  Face revisions and SHA-256 checks for all six supported model files. The manifest
  records immutable URLs and hashes obtained from upstream Git/Hugging Face metadata.
  Existing model mismatches and tracked source modifications fail without overwriting
  them; new downloads are verified before atomic publication. No model weights are
  distributed or downloaded during the synthetic release tests.
- ZIP traversal, links, duplicate paths and declared-size protections retained; entry
  count capped at 10,000. Existing symlink destinations and ambiguous Windows paths
  (including alternate streams and reserved device names) are rejected before writes.
- A private vulnerability-reporting route and concise trust-boundary policy in
  [SECURITY.md](../../SECURITY.md). No response-time or security certification promise.

## Dependency findings and resolution

An advisory audit of the actual base/development verification environment identified:

| Package | Finding | Resolution |
| --- | --- | --- |
| certifi 2026.7.22 | PYSEC-2026-4320 / GHSA-6q48-6c7w-9gw2: obsolete CA trust entries | Lock updated to 2026.11.20. |
| pytest 7.4.4 | CVE-2025-71176: unsafe temporary-directory handling | Development requirement raised to at least 9.0.3; lock resolves 9.2.0. |
| pip 26.1.2 in the local test environment | CVE-2026-13346: malicious-index URL handling | Local verification pip updated to 26.3.1; CI, package verification and installation examples upgrade pip to at least 26.2. |

A second pip-audit run reported no known vulnerabilities in that environment.
After GitHub dependency-graph activation, Dependabot additionally identified local-file
attacks in optional `filelock` and a legacy-install path issue in `setuptools`. The
optional lock was updated to filelock 4.6.1 and setuptools 84.2.1. Patched filelock
requires Python 3.11, so only the optional MLX stack now requires Python 3.11 or later;
the base CLI continues to support Python 3.10. An explicit filelock security floor
prevents solving the optional stack back to affected versions. A final advisory-only
scan of all 64 distinct locked package/version pairs, including optional and alternate
Python branches, reported no known vulnerabilities and no skipped packages. The local
`audioanalysis` distribution is not on PyPI and is reviewed as source, not claimed as an
audited third-party package. Optional MLX/model-provider dependency stacks were not
installed or audited on target hardware; their integrations remain experimental.

## Disclosure review

Both pre-existing export commits were scanned with detect-secrets 1.5.0 without sending
candidate values to providers. Each produced 16 secret-keyword findings: synthetic test
credentials and references to environment-variable names. They were reviewed as fixtures
and configuration identifiers. The candidate adds seven high-entropy findings in the
pinned asset manifest: public Git/source/model SHA values, not credentials. No actual
credential was identified. Findings and raw scan reports stay outside the repository.

All existing issues/comments, branches/tags/release metadata and both existing CI logs
were retrieved into temporary review files and scanned: no secret findings. There were
no pre-existing release assets or Actions artifacts. The source export inventory and
forbidden-content gate are checked again against the final committed candidate. The
review excludes ignored local operating material, which is not uploaded.

## Deliberate scope decisions

This is a small, single-maintainer developer preview, not a production platform
certification. Cross-platform synthetic CI and clean package installation are required.
Full physical Android/Termux, GPU, every-model and live Hermes acceptance are not a
first-preview gate; their absence is explicit in the [release notes](v0.1.0.md).

Paid private-repository scanning and a separate owner/dependency/PR/expected-versus-observed
matrix for every subcheck are disproportionate. One maintainer can use standard CI and
package reports linked to an exact candidate commit. These items are not represented as
completed. Standard OS packages remain with their package managers; model names are
user-configured examples. Unidentified local quantization aliases were removed from the
maintained run profiles; exact publisher/license/quantization selection remains with
the operator.

Issues #2 and #3 remain open for documentation/demo and community/maintainer improvements.
They cease to be blanket blockers for the explicitly experimental preview. Their actual
completion and real platform/model support must not be inferred from closing #1 or #4.

A final candidate must still pass repository verification, published assets must match
SHA-256 checksums, and fresh downloaded packages must install and run outside the checkout.
No release or security check substitutes for inspecting the user's actual transcripts.
