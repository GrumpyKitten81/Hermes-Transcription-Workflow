# AudioAnalysis

AudioAnalysis transkribiert Aufnahmen, korrigiert Transkripte und erzeugt strukturierte
Ergebnisse. Die gemeinsame CLI läuft unter Windows, macOS und Linux. Termux bietet
verifizierten Upload und optionale Analyse; Hermes verwendet dieselbe Jobverwaltung.

Neue Auswertungen lassen sich per Prompt-Konfiguration oder Python-Modul ergänzen
und über benannte Abhängigkeiten kaskadieren: [Auswertungen erweitern](docs/evaluations.md).

## Installation

Python 3.10 oder neuer installieren und das Release-Wheel in einer virtuellen
Umgebung installieren:

```sh
python -m venv .venv
# Umgebung aktivieren, dann:
python -m pip install /path/to/audioanalysis-0.1.0-py3-none-any.whl
audioanalysis --help
```

Für die Entwicklung: `poetry install --with dev`. `poetry run` benötigt den Checkout;
der installierte Befehl funktioniert aus beliebigen Arbeitsverzeichnissen.

Für Transkription werden FFmpeg und ffprobe benötigt. Lokale Verarbeitung verwendet
whisper.cpp und einen OpenAI-kompatiblen LLM-Dienst, beispielsweise LM Studio.
Die Einrichtungsskripte unter `scripts/mac`, `scripts/win`, `scripts/ubuntu` und
`scripts/termux` installieren externe Werkzeuge; Verarbeitung installiert nichts nach.
mlx-whisper ist eine zusätzliche ASR-Option für Apple Silicon (`poetry install --with mac`
im Checkout oder `pip install mlx-whisper` in der installierten Umgebung).

## Beispiele

```sh
# OpenAI-Transkription: OPENAI_API_KEY konfigurieren
audioanalysis transcribe recording.m4a DE --backend cloud

# Lokale Verarbeitung: WHISPER_CLI_PATH und WHISPER_MODEL_PATH konfigurieren
audioanalysis doctor --run-profile /path/to/run_profile.json
audioanalysis run /path/to/recordings.zip --run-profile /path/to/run_profile.json
audioanalysis run /path/to/recordings --analysis --requirements

# Zusätzliche, kaskadierte Auswertungen
audioanalysis run /path/to/recordings --evaluations-config /path/to/evaluations.json

# Ausgewählte Schritte ohne erneute ASR
audioanalysis resume /path/to/run --steps analysis tagging

# Hintergrundauftrag und überprüfbarer Status
audioanalysis job start recording.m4a --output-dir /path/to/new-job-output
audioanalysis job status /path/to/new-job-output/.job/state.json
```

Ergebnisse und Batch-ZIP bleiben standardmäßig lokal unter `./output`. Archiv und
Kopie in einen synchronisierten Ordner werden durch `--archive-dir` beziehungsweise
`--delivery-dir` ausdrücklich konfiguriert. Originalaufnahmen bleiben erhalten.

- [CLI, Konfiguration und Ergebnisvertrag](docs/release/cli-artifacts.md)
- [Einrichtung, Datenflüsse und Scheduler](docs/release/configuration-data-flows.md)
- [Termux](docs/termux.md)
- [Architektur](docs/architecture.md) · [Paketprüfung](docs/release/package-verification.md)
- [Hermes-Skill](integrations/hermes/audioanalysis-local/SKILL.md)

## Entwicklung und Freigabe

```sh
poetry run pytest -q
poetry run ruff check .
python3.12 scripts/release/run_local_ci.py
```

Die konfigurierte CI prüft den Kern unter Linux, macOS und Windows ohne Modelle
oder Zugangsdaten.
Synthetische CI-Prüfungen ersetzen keine echten Geräte-, Modell- oder Hermes-Läufe.

## Lizenz

[MIT](LICENSE), Copyright (c) 2025–2026 GrumpyKitten81.
Modellgewichte und externe Programme haben eigene Bedingungen:
[Fremdhinweise](THIRD_PARTY_NOTICES.md) und [Lizenzinventar](docs/release/license-inventory.md).
