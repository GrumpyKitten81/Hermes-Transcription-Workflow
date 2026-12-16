# Support and verification matrix

The project is an experimental developer preview. "Core CI" means synthetic files and
controlled backends, not measured transcription quality or device certification.

| Workflow/platform | Prerequisites | Observed evidence | Status |
| --- | --- | --- | --- |
| Core CLI on Linux | Python 3.10+ | GitHub core tests on 3.10/3.12; wheel/sdist on 3.12 | Core CI |
| Core CLI on macOS | Python 3.10+ | GitHub core tests and wheel/sdist on 3.12 | Core CI |
| Core CLI on Windows | Python 3.10+ | GitHub core tests and wheel/sdist on 3.12; PowerShell parsing | Core CI |
| Offline fixture demo | Installed CLI and demo source | Clean installed-wheel/sdist runs; no real inference | Synthetic workflow demonstration |
| Local whisper.cpp + LLM | FFmpeg/ffprobe, separately installed weights and configured providers | Provider mocks, setup checks and pipeline tests; no target hardware acceptance claimed | Experimental |
| macOS optional mlx-whisper | Apple Silicon, Python 3.11+, separate optional dependencies | Optional configuration/import path checks; no new model/hardware acceptance | Experimental |
| Windows Vulkan / LM Link | Local tools, GPU/remote providers and explicit profile | Source/syntax and controlled routing checks | Experimental |
| Android/Termux upload | Storage permission, rclone, explicit remote | Synthetic upload/integrity/state tests; no phone/background test claimed | Experimental on device |
| Android/Termux analysis | Additional ASR/LLM and optional SMTP | Controlled adapter tests | Experimental on device |
| Hermes skill and jobs | Installed executable, approved profile, ready providers | Skill contract and synthetic job/process tests | Experimental integration |
| Cloud transcription | FFmpeg/ffprobe, own OpenAI credentials | Controlled HTTP/ASR tests; provider costs and retention apply | User-configured external service |

Release evidence: [v0.1.0 notes](release/v0.1.0.md),
[cross-platform release CI](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/actions/runs/49746241029)
and [CodeQL](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/actions/runs/49746832897).
Current documentation/demo verification is recorded in [issue #2](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/issues/2)
and [issue #3](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/issues/3) and the
implementing PR. No target-hardware entry is marked accepted without an observed run.

Defaults: macOS uses whisper.cpp + Strata on 8080, Windows whisper.cpp + LM Link on
1234, Linux whisper.cpp + LM Studio on 12400. Profiles are configurable examples; model
names must match your service. DE/EN/ES and local AUTO routing are supported. Correction
keeps the input language; bundled analysis/tagging may request German output.

Quickstarts: [Core](quickstarts/core.md), [Hermes](quickstarts/hermes.md),
[Termux](quickstarts/termux.md). Report bugs with synthetic reproduction data through
the issue forms; see [Security](../SECURITY.md) for private vulnerability reporting.
