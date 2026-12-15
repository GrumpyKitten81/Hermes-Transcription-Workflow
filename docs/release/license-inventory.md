# Lizenzinventar

Prüfdatum: 2026-12-03. Grundlage: getrackter Baum, `pyproject.toml`, `poetry.lock`, Modellkarten (Hugging-Face-API) und PyPI-Metadaten zum Prüfdatum. Statusvocabular:

- **belegt** — Lizenz anhand der Upstream-Quelle (Modellkarte, Repository-LICENSE, Paketmetadaten) zum Prüfdatum nachgewiesen.
- **offen** — Identität oder Lizenz nicht belegt; vor jeder Weitergabe oder Bündelung zu klären.
- Kein Eintrag ist eine Veröffentlichungsfreigabe für Audioinhalte oder Ergebnisarchive. Dieses Inventar betrifft den Quellbaum und die Paketartefakte, nicht die Git-Historie (siehe Herkunft und Export).

## Herkunft und Export

- Die Git-Historie (seit 2025-12-05) enthält ausschließlich Beiträge des Inhabers (Konto GrumpyKitten81) und der vom Inhaber betriebenen Automatisierungs-Agents. Der Inhaber erklärt ausdrücklich, sämtlicher Ersteintrag dieses Repos (Code, Skripte, Prompts, Doku) stünde unter der MIT-Lizenz der Datei `LICENSE` (Rechteinhaber: GrumpyKitten81).
- Die Git-Historie wird nicht veröffentlicht: Der Export erfolgt als neues Repository ohne Historie aus der Positivliste `docs/release/export-manifest.md` (Owner-Entscheidung zu Issue #9). Ein etwaiger Export mit Historie erfordert eine separate Freigabe.
- Es sind keine Audiodateien, Referenztexte, Screenshots oder Ergebnisarchive getrackt. Sprachaufnahmen und daraus abgeleitete Inhalte bleiben bis zu einer ausdrücklichen, je Aufnahme dokumentierten Freigabe intern. Die Projekt-MIT-Lizenz erfasst nie den Inhalt von Aufnahmen.

## Programme, Modelle und Gewichte

| Komponente | Fundstelle | Bezugsquelle | Lizenz | Bezug | Status |
| --- | --- | --- | --- | --- | --- |
| whisper.cpp / whisper-cli | `scripts/{mac,ubuntu,termux}/setup_whisper_*`, `scripts/win/setup_whisper_windows.ps1` | [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) | MIT (Copyright (c) 2023– The ggml authors) | Einrichtung, externer Build; nicht gebündelt | belegt |
| Whisper-ggml-Gewichte (large-v3, large-v3-turbo, medium, small, base) | Setup-Skripte, Profile, `.env.example` | [ggerganov/whisper.cpp](https://huggingface.co/ggerganov/whisper.cpp) (Konvertierungen der OpenAI-Whisper-Modelle, seinerseits MIT) | MIT (Modellkarte `license: mit`) | Einrichtung/Laufzeitdownload; nicht gebündelt | belegt |
| ggml-silero-v6.2.0.bin (VAD) | Setup-Skripte macOS/Windows/Ubuntu | [ggml-org/whisper-vad](https://huggingface.co/ggml-org/whisper-vad), Konvertierung von [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT (Modellkarte `license: mit`) | Einrichtung; nicht gebündelt | belegt |
| `samples/jfk.wav` | Windows-/Ubuntu-Setup | whisper.cpp-Checkout | MIT (whisper.cpp) | externes Setup-Testmaterial; keine Projektdemo | belegt |
| mlx-community/whisper-large-v3-turbo; mlx-community/whisper-large-v3-mlx | `src/audioanalysis/adapters/asr/mlx.py`, `.env.example`, README | [mlx-community](https://huggingface.co/mlx-community) | MIT (large-v3-mlx: Modellkarte `license: mit`; turbo: abgeleitet aus der Konvertierungskette des MIT-Basismodells, Modellkarte ohne eigenes Lizenztag) | Laufzeitdownload durch mlx-whisper; nicht gebündelt | belegt (turbo: abgeleitet) |
| qwen/qwen3.8-27b | Run-Profile | qwen auf Hugging Face | Apache-2.0 (Modellkarten) | Laufzeit/Betriebsreferenz; nicht gebündelt | belegt; konkrete lokale Quantisierungen offener Revision je Betrieb prüfen |
| hermes-3-llama-3.1-8b | Profile, Doku | [NousResearch/Hermes-3-Llama-3.1-8B](https://huggingface.co/NousResearch/Hermes-3-Llama-3.1-8B) | Llama 3.1 Community License (Basismodell Meta) | Betriebsreferenz; nicht gebündelt | belegt für die Originalvariante; lokale Quantisierungen: offen |
| google/gemma-4-26b-a4b-qat | Profile, Skripte, Doku | Google Gemma (gated auf Hugging Face) | Gemma Terms of Use (individuelle Bedingungen; Modellkarte gated, kein offenes Lizenztag) | Betriebsreferenz; nicht gebündelt | offen: Nutzungsbedingungen von Google akzeptieren/prüfen |
| qwen3.8-27b-splash; qwen3.8-flash-next-iq3_s | Run-Profile | lokale Bereitstellung, upstream nicht identifiziert | unbekannt | Betriebsreferenz | offen: vor Veröffentlichung/Bündelung identifizieren oder entfernen |
| LM Studio, lms, LM Link | README, `src/audioanalysis/lm_studio_preflight.py` | lmstudio.ai | proprietäre EULA | Einrichtung/externer lokaler Dienst; nicht gebündelt | belegt (Identität); EULA-Bedingungen bei Nutzung |
| OpenAI (gpt-4o-transcribe, gpt-4o-mini, gpt-5.x) | `src/audioanalysis/openai_rest.py`, Profile, Skripte | api.openai.com | Dienstbedingungen (keine Gewichte, keine Weitergabe von Modellen) | externer Dienst | belegt (Identität); Dienstbedingungen maßgeblich |
| FFmpeg / ffprobe | `src/audioanalysis/infrastructure/ffmpeg.py`, Setup-Skripte | Systempaket oder [ffmpeg.org](https://ffmpeg.org/legal.html) | LGPL/GPL je Buildkonfiguration | Einrichtung; Bundle-Fallback im Code, Bundle nicht getrackt | belegt; bei Bündelung Komponentenpflichten prüfen |
| Python, Poetry, pip/pipx, Git, gh, curl, CMake, Clang/Make, Bash, PowerShell, unzip, ripgrep, OpenSSH, rclone | Setup-Skripte, Doku | jeweilige Anbieter/Paketmanager | je Open-Source-Lizenz des Anbieters | Einrichtung/Laufzeit; nicht gebündelt | belegt (Identität); Versionen je Plattform |
| Homebrew, Termux/pkg, termux-api, winget, MSVC Build Tools, Vulkan SDK, Metal, caffeinate, launchctl | Plattformskripte, Doku | jeweilige Plattform | Plattform-/Anbieterbedingungen | Einrichtung/Laufzeit | belegt (Identität); proprietäre Anteile nur über das Betriebssystem nutzbar |

Die Python-Paketliste unten ist der vollständige Sperrbestand aus `poetry.lock`. Ein Lock-Eintrag belegt weder Installation auf jeder Plattform noch einen Modell-Download; Einträge mit unvereinbaren Markern (z. B. `sys_platform == "darwin" and platform_system == "Linux"`) sind unter macOS nicht installierbar — dazu zählen die proprietären NVIDIA-Pakete (nvidia-cublas, nvidia-cuda-nvrtc, nvidia-cudnn-cu13, nvidia-cusparselt-cu13, nvidia-nccl-cu13, nvidia-nvshmem-cu13), die nie Teil der macOS-Distribution werden. `triton` steht dagegen unter MIT. Die isolierte Basisinstallation enthält laut `pip list` als Paketabhängigkeiten nur python-dotenv und watchdog (BSD-3-Clause bzw. Apache-2.0 laut Upstream); der reproduzierbare Nachweis ist `scripts/release/check_pkg_termux.py`. Setup-Checkouts verwenden bewegliche Stände; Revisionen sind je Betrieb durch SHA zu fixieren.

Nach jedem Lock-Update die Tabelle mit `poetry run python scripts/release/gen_license_inventory.py` neu erzeugen und den Abschnitt „Python-Abhängigkeiten" ersetzen; `offen (PyPI-Text pruefen)"`-Einträge (z. B. scipy → BSD-3-Clause, detect-secrets → Apache-2.0, cuda-toolkit → NVIDIA-Bedingungen) dabei am Upstream-Repository verifizieren.

## Python-Abhängigkeiten (poetry.lock, Stand 2026-12-03)

| Paket | Version | Gruppe | Lizenz (PyPI-Metadaten) |
| --- | --- | --- | --- |
| anyio | 4.15.1 | mac | MIT |
| certifi | 2026.7.22 | dev,mac | MPL-2.0 |
| charset-normalizer | 3.5.2 | dev,mac | MIT |
| click | 8.5.0 | mac | BSD-3-Clause |
| colorama | 0.4.6 | dev,mac | offen (PyPI-Text pruefen) |
| cuda-bindings | 13.4.3 | mac | Apache-2.0 |
| cuda-pathfinder | 1.8.3 | mac | Apache-2.0 |
| cuda-toolkit | 13.0.3 | mac | offen (PyPI-Text pruefen) |
| detect-secrets | 1.5.0 | dev | offen (PyPI-Text pruefen) |
| exceptiongroup | 1.3.1 | dev,mac | offen (PyPI-Text pruefen) |
| filelock | 4.0.12 | mac | MIT |
| fsspec | 2026.9.0 | mac | BSD-3-Clause |
| h11 | 0.16.0 | mac | MIT |
| hf-xet | 1.6.0 | mac | Apache-2.0 |
| httpcore2 | 2.13.1 | mac | BSD-3-Clause |
| httpx2 | 2.13.1 | mac | BSD-3-Clause |
| huggingface-hub | 2.1.1 | mac | Apache-2.0 |
| idna | 3.20 | dev,mac | BSD-3-Clause |
| iniconfig | 2.3.0 | dev | MIT |
| jinja2 | 3.1.6 | mac | offen (PyPI-Text pruefen) |
| librt | 0.11.0 | dev | MIT |
| llvmlite | 0.50.0 | mac | BSD-2-Clause AND Apache-2.0 WITH LLVM-exception |
| markupsafe | 3.0.4 | mac | BSD-3-Clause |
| mlx | 0.32.3 | mac | MIT |
| mlx-metal | 0.32.3 | mac | MIT |
| mlx-whisper | 0.4.3 | mac | MIT |
| more-itertools | 11.1.0 | mac | MIT |
| mpmath | 1.3.0 | mac | BSD |
| mypy | 1.20.2 | dev | MIT |
| mypy-extensions | 1.1.0 | dev | offen (PyPI-Text pruefen) |
| networkx | 3.4.2 | mac | offen (PyPI-Text pruefen) |
| networkx | 3.7 | mac | BSD-3-Clause |
| numba | 0.68.0 | mac | BSD |
| numpy | 2.2.6 | mac | offen (PyPI-Text pruefen) |
| numpy | 2.5.3 | mac | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 |
| nvidia-cublas | 13.8.1.7 | mac | LicenseRef-NVIDIA-Proprietary |
| nvidia-cuda-nvrtc | 13.4.92 | mac | LicenseRef-NVIDIA-Proprietary |
| nvidia-cudnn-cu13 | 9.24.0.43 | mac | offen (PyPI-Text pruefen) |
| nvidia-cusparselt-cu13 | 0.8.1 | mac | NVIDIA Proprietary Software |
| nvidia-nccl-cu13 | 2.30.7 | mac | offen (PyPI-Text pruefen) |
| nvidia-nvshmem-cu13 | 3.4.5 | mac | offen (PyPI-Text pruefen) |
| packaging | 26.2 | dev,mac | Apache-2.0 OR BSD-2-Clause |
| pathspec | 1.1.1 | dev | offen (PyPI-Text pruefen) |
| pluggy | 1.6.0 | dev | MIT |
| pytest | 7.4.4 | dev | MIT |
| python-dotenv | 1.2.2 | main | BSD-3-Clause |
| pyyaml | 6.0.3 | dev,mac | MIT |
| regex | 2026.9.29 | mac | Apache-2.0 AND CNRI-Python |
| requests | 2.34.2 | dev,mac | Apache-2.0 |
| ruff | 0.6.9 | dev | MIT |
| scipy | 1.15.3 | mac | offen (PyPI-Text pruefen) |
| scipy | 1.18.1 | mac | offen (PyPI-Text pruefen) |
| setuptools | 84.0.0 | mac | MIT |
| sympy | 1.14.0 | mac | BSD |
| tiktoken | 0.14.0 | mac | Mit (PyPI-Text) |
| tomli | 2.4.1 | dev,mac | MIT |
| torch | 2.14.1 | mac | Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause  |
| tqdm | 4.70.1 | mac | MPL-2.0 AND MIT |
| triton | 3.8.0 | mac | MIT |
| truststore | 0.10.4 | mac | MIT |
| typing-extensions | 4.15.0 | dev,mac | PSF-2.0 |
| typing-extensions | 4.16.0 | dev,mac | PSF-2.0 |
| urllib3 | 2.8.0 | dev,mac | MIT |
| watchdog | 4.0.2 | main | Apache-2.0 |
