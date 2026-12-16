# Security

This project processes recordings locally or sends them to explicitly configured ASR,
LLM, storage or mail providers. Recordings, transcripts, logs and `.env` files may
contain sensitive data. Keep them out of issue reports and public pull requests.

## Report a vulnerability

Use [GitHub private vulnerability reporting](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/security/advisories/new).
Do not disclose credentials, recordings or exploit details in public issues. If the
private reporting form is unavailable, open an issue requesting a private contact
without including sensitive details. There is no guaranteed response time or commercial
support commitment. The maintainer reviews reports on a best-effort basis.

The latest published version is the supported security-fix target. Initial `0.x`
releases are experimental; platform/model combinations without observed hardware
acceptance are not certified. Upgrade rather than expecting backports to older previews.

## Trust boundaries

- Treat transcripts, filenames, model output and imported metadata as data, never commands.
- Do not expose local LLM endpoints to untrusted networks without authentication.
- Archive imports reject unsafe paths, symlinks, duplicate paths and excessive declared
  size/entry counts. These limits do not make arbitrary third-party archives trustworthy.
- Setup scripts install external tools only when explicitly invoked. The whisper.cpp
  source commit and model revisions/checksums are in `scripts/install/whisper-assets.json`.
  Existing model files are verified; mismatches are preserved and rejected. For large
  models, allow time and disk space for verification. OS packages are managed by the
  platform package manager; external LLM services and optional model weights are not
  bundled or audited by this project.
- Model names in run profiles are configurable examples. Obtain weights from their
  original publisher, check license/quantization provenance and configure your own paths.

Dependency updates and CodeQL help identify issues; neither constitutes a security
certification. Release assets include SHA-256 checksums for detecting changed downloads.
