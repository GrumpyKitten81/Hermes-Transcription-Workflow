# License inventory

Review date: 2026-12-03. Basis: tracked tree, `pyproject.toml`, `poetry.lock`, model
cards (Hugging Face API) and PyPI metadata as of that date. Status terminology:

- **verified** — license established from an upstream source (model card, repository
  LICENSE or package metadata) at the review date.
- **unresolved** — identity or license not established; clarify before redistribution
  or bundling.
- No entry authorizes publication of audio or result archives. This inventory covers
  the source tree and package artifacts, not Git history (see provenance and export).

## Provenance and export

- The internal Git history (since 2025-12-05) contains only contributions from the owner
  (GrumpyKitten81) and automation agents operated by the owner. The owner explicitly
  declares that all original material in this repository (code, scripts, prompts and
  documentation) is covered by the MIT license in `LICENSE` (rights holder: GrumpyKitten81).
- Internal Git history is not published: export uses a new repository without history
  and the allowlist in `docs/release/export-manifest.md` (owner decision in the original
  export issue #9). Export with history requires separate approval.
- No audio files, reference texts, screenshots or result archives are tracked. Voice
  recordings and derived content remain internal until explicit permission is documented
  for each recording. The project's MIT license never covers recording content.

## Programs, models and weights

| Component | Location | Source | License | Acquisition | Status |
| --- | --- | --- | --- | --- | --- |
| whisper.cpp / whisper-cli | `scripts/{mac,ubuntu,termux}/setup_whisper_*`, `scripts/win/setup_whisper_windows.ps1` | [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) | MIT (Copyright (c) 2023– The ggml authors) | Setup, external build; not bundled | verified |
| Whisper ggml weights (large-v3, large-v3-turbo, medium, small, base) | Setup scripts, profiles, `.env.example` | [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) (conversions of OpenAI Whisper models, also MIT) | MIT (model card `license: mit`) | Setup/runtime download; not bundled | verified |
| ggml-silero-v6.2.0.bin (VAD) | macOS/Windows/Ubuntu setup scripts | [ggml-org/whisper-vad](https://huggingface.co/ggml-org/whisper-vad), conversion of [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT (model card `license: mit`) | Setup; not bundled | verified |
| `samples/jfk.wav` | Windows/Ubuntu setup | whisper.cpp checkout | MIT (whisper.cpp) | External setup test material; not a project demo | verified |
| mlx-community/whisper-large-v3-turbo; mlx-community/whisper-large-v3-mlx | `src/audioanalysis/adapters/asr/mlx.py`, `.env.example`, README | [mlx-community](https://huggingface.co/mlx-community) | MIT (large-v3-mlx: model card `license: mit`; turbo: derived from conversion chain of MIT base model, no separate license tag on model card) | Runtime download by mlx-whisper; not bundled | verified (turbo: derived) |
| qwen/qwen3.8-27b | Run profiles | qwen on Hugging Face | Apache-2.0 (model cards) | Runtime/operational reference; not bundled | verified; check specific local quantizations of unresolved revision for each deployment |
| hermes-3-llama-3.1-8b | Profiles, documentation | [NousResearch/Hermes-3-Llama-3.1-8B](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B) | Llama 3.1 Community License (Meta base model) | Operational reference; not bundled | verified for original variant; local quantizations: unresolved |
| google/gemma-4-26b-a4b-qat | Profiles, scripts, documentation | Google Gemma (gated on Hugging Face) | Gemma Terms of Use (individual terms; gated model card, no open license tag) | Operational reference; not bundled | unresolved: accept/review Google's terms |
| Historical local quantization labels (removed from maintained profiles) | Run profiles | Local deployment, upstream unidentified | unknown | Operational reference | removed from maintained profiles before the preview; historical references remain in this inventory |
| LM Studio, lms, LM Link | README, `src/audioanalysis/adapters/llm/preflight.py` | lmstudio.ai | Proprietary EULA | Setup/external local service; not bundled | verified (identity); EULA applies to use |
| OpenAI (gpt-4o-transcribe, gpt-4o-mini, gpt-5.x) | `src/audioanalysis/infrastructure/http.py`, profiles, scripts | api.openai.com | Terms of service (no weights or model redistribution) | External service | verified (identity); service terms apply |
| FFmpeg / ffprobe | `src/audioanalysis/infrastructure/ffmpeg.py`, setup scripts | System package or [ffmpeg.org](https://ffmpeg.org/legal.html) | LGPL/GPL depending on build configuration | Setup; bundle fallback in code, bundle not tracked | verified; check component obligations if bundling |
| Python, Poetry, pip/pipx, Git, gh, curl, CMake, Clang/Make, Bash, PowerShell, unzip, ripgrep, OpenSSH, rclone | Setup scripts, documentation | Respective providers/package managers | Each provider's open-source license | Setup/runtime; not bundled | verified (identity); versions vary by platform |
| Homebrew, Termux/pkg, termux-api, winget, MSVC Build Tools, Vulkan SDK, Metal, caffeinate, launchctl | Platform scripts, documentation | Respective platforms | Platform/provider terms | Setup/runtime | verified (identity); proprietary components usable only through the operating system |

The Python package list below is the complete locked inventory from `poetry.lock`.
A lock entry proves neither installation on every platform nor a model download.
Entries with incompatible markers (e.g. `sys_platform == "darwin" and platform_system == "Linux"`)
cannot be installed on macOS, including the proprietary NVIDIA packages (nvidia-cublas,
nvidia-cuda-nvrtc, nvidia-cudnn-cu13, nvidia-cusparselt-cu13, nvidia-nccl-cu13,
nvidia-nvshmem-cu13), which never become part of the macOS distribution. `triton` is
MIT-licensed. According to `pip list`, the isolated base installation has only
python-dotenv and watchdog as package dependencies (BSD-3-Clause and Apache-2.0 per
upstream); `scripts/release/check_pkg_termux.py` provides reproducible evidence.
The maintained whisper.cpp setup now pins source commit and model revisions/checksums
in `scripts/install/whisper-assets.json`. Other OS packages use platform package managers.
The original table is historical license evidence, not a current security assessment.

After each lock update, regenerate the table with
`poetry run python scripts/release/gen_license_inventory.py` and replace the Python
dependencies section. Verify `unresolved (review PyPI text)` entries against upstream
repositories (e.g. scipy → BSD-3-Clause, detect-secrets → Apache-2.0, cuda-toolkit → NVIDIA terms).

## Python dependencies

Original inventory: 2026-12-03. Security refresh on 2026-12-16 updated certifi and pytest
and added pytest's Pygments dependency (BSD-2-Clause per upstream package metadata).
Other historical entries retain their original license-review status.


| Package | Version | Group | License (PyPI metadata) |
| --- | --- | --- | --- |
| anyio | 4.15.1 | mac | MIT |
| certifi | 2026.11.20 | dev,mac | MPL-2.0 |
| charset-normalizer | 3.5.2 | dev,mac | MIT |
| click | 8.5.0 | mac | BSD-3-Clause |
| colorama | 0.4.6 | dev,mac | unresolved (review PyPI text) |
| cuda-bindings | 13.4.3 | mac | Apache-2.0 |
| cuda-pathfinder | 1.8.3 | mac | Apache-2.0 |
| cuda-toolkit | 13.0.3 | mac | unresolved (review PyPI text) |
| detect-secrets | 1.5.0 | dev | unresolved (review PyPI text) |
| exceptiongroup | 1.3.1 | dev,mac | unresolved (review PyPI text) |
| filelock | 4.0.12 | mac | MIT |
| fsspec | 2026.9.0 | mac | BSD-3-Clause |
| h11 | 0.16.0 | mac | MIT |
| hf-xet | 1.6.0 | mac | Apache-2.0 |
| httpcore2 | 2.13.1 | mac | BSD-3-Clause |
| httpx2 | 2.13.1 | mac | BSD-3-Clause |
| huggingface-hub | 2.1.1 | mac | Apache-2.0 |
| idna | 3.20 | dev,mac | BSD-3-Clause |
| iniconfig | 2.3.0 | dev | MIT |
| jinja2 | 3.1.6 | mac | unresolved (review PyPI text) |
| librt | 0.11.0 | dev | MIT |
| llvmlite | 0.50.0 | mac | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| markupsafe | 3.0.4 | mac | BSD-3-Clause |
| mlx | 0.32.3 | mac | MIT |
| mlx-metal | 0.32.3 | mac | MIT |
| mlx-whisper | 0.4.3 | mac | MIT |
| more-itertools | 11.1.0 | mac | MIT |
| mpmath | 1.3.0 | mac | BSD |
| mypy | 1.20.2 | dev | MIT |
| mypy-extensions | 1.1.0 | dev | unresolved (review PyPI text) |
| networkx | 3.4.2 | mac | unresolved (review PyPI text) |
| networkx | 3.7 | mac | BSD-3-Clause |
| numba | 0.68.0 | mac | BSD |
| numpy | 2.2.6 | mac | unresolved (review PyPI text) |
| numpy | 2.5.3 | mac | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| nvidia-cublas | 13.8.1.7 | mac | LicenseRef-NVIDIA-Proprietary |
| nvidia-cuda-nvrtc | 13.4.92 | mac | LicenseRef-NVIDIA-Proprietary |
| nvidia-cudnn-cu13 | 9.24.0.43 | mac | unresolved (review PyPI text) |
| nvidia-cusparselt-cu13 | 0.8.1 | mac | NVIDIA Proprietary Software |
| nvidia-nccl-cu13 | 2.30.7 | mac | unresolved (review PyPI text) |
| nvidia-nvshmem-cu13 | 3.4.5 | mac | unresolved (review PyPI text) |
| packaging | 26.2 | dev,mac | Apache-2.0 OR BSD-2-Clause |
| pathspec | 1.1.1 | dev | unresolved (review PyPI text) |
| pluggy | 1.6.0 | dev | MIT |
| pytest | 9.2.0 | dev | MIT |
| pygments | 2.21.0 | dev | BSD-2-Clause |
| python-dotenv | 1.2.2 | main | BSD-3-Clause |
| pyyaml | 6.0.3 | dev,mac | MIT |
| regex | 2026.9.29 | mac | Apache-2.0 AND CNRI-Python |
| requests | 2.34.2 | dev,mac | Apache-2.0 |
| ruff | 0.6.9 | dev | MIT |
| scipy | 1.15.3 | mac | unresolved (review PyPI text) |
| scipy | 1.18.1 | mac | unresolved (review PyPI text) |
| setuptools | 84.0.0 | mac | MIT |
| sympy | 1.14.0 | mac | BSD |
| tiktoken | 0.14.0 | mac | Mit (PyPI text) |
| tomli | 2.4.1 | dev,mac | MIT |
| torch | 2.14.1 | mac | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause  |
| tqdm | 4.70.1 | mac | MPL-2.0 AND MIT |
| triton | 3.8.0 | mac | MIT |
| truststore | 0.10.4 | mac | MIT |
| typing-extensions | 4.15.0 | dev,mac | PSF-2.0 |
| typing-extensions | 4.16.0 | dev,mac | PSF-2.0 |
| urllib3 | 2.8.0 | dev,mac | MIT |
| watchdog | 4.0.2 | main | Apache-2.0 |
