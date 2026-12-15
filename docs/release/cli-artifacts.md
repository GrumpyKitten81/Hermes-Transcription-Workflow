# CLI-, Konfigurations- und Artefaktvertrag

Ein installierter Befehl: `audioanalysis`. Alle Unterbefehle bieten `--help`.
Relative CLI-Pfade gelten relativ zum Arbeitsverzeichnis. Ressourcen werden aus dem
installierten Paket gelesen; ein Repository oder Poetry ist im Betrieb nicht erforderlich.

## Befehle

| Aufruf | Verhalten |
| --- | --- |
| `transcribe AUDIO {DE,EN,ES,AUTO}` | Einzeltranskription; `--backend cloud|local`, `--asr-engine whisper_cpp|mlx_whisper`, `--output-dir`, `--start-time`, `--end-time`. AUTO benötigt lokale ASR. |
| `run INPUT...` | Dateien, rekursive Ordner oder ZIPs mit lokaler ASR und LLM verarbeiten; Batch-ZIP lokal erzeugen. |
| `doctor` | Effektive Workflow-/Modellkonfiguration, FFmpeg, ASR und aktive LLM-Slots prüfen; keine Aufnahme verarbeiten. |
| `resume RUN --steps STEP...` | `correction`, `folders`, `tagging`, `analysis`, `topics`, `requirements` und registrierte Auswertungs-IDs; keine ASR. `--context-id` erlaubt explizite Korrekturklassifikation. Ergebnisse erneut liefern. |
| `tag RUN...` | Tags über die Wiederaufnahme ergänzen und mit den konfigurierten Zielen liefern. |
| `delivery --output-dir DIR` | Bestehende Ergebnisse in eine ZIP packen; `--per-recording --archive-dir DIR` für Aufnahme-ZIPs. |
| `index --archive-dir DIR` | CSV-/JSONL-Index aus Aufnahme-ZIPs neu aufbauen. |
| `archive migrate SOURCE... --archive-dir DIR` | Alte Ergebnisordner oder Batch-ZIPs übernehmen; standardmäßig Vorschau, Schreiben mit `--apply`. |
| `output reorganize [DIR]` | Flache Ausgaben umorganisieren; Schreiben mit `--apply`. |
| `output sort [DIR] --target-root DIR` | Nach Taxonomie kopieren; `--move` verschiebt, `--multi` kopiert in mehrere Ordner. Schreiben mit `--apply`. |
| `watch upload` / `watch analysis` | Termux-Watcher; Details in der Termux-Anleitung. |
| `job start INPUT...` | Hintergrundlauf; benötigt neuen leeren Ausgabeordner. `--timeout` ist die maximale Laufzeit in Sekunden (Default 86400). |
| `job status STATE` / `job cancel STATE` | Verifizierten Zustand lesen beziehungsweise kontrollierten Abbruch anfordern. |
| `inbox run --config FILE` | Stabile Dateien aus einer konfigurierten Quelle einmalig abarbeiten. |
| `schedule install --config FILE [--activate]` | macOS-LaunchAgent vorbereiten; Aktivierung ausdrücklich mit `--activate`. |
| `schedule status` / `schedule uninstall` | Eigenen LaunchAgent prüfen oder entfernen. |

`run`, `doctor`, `resume`, `tag` und `job start` unterstützen `--config`, `--run-profile`,
`--output-dir`, `--temp-dir`, `--archive-dir`, `--delivery-dir`, `--language`,
`--parallel-jobs`, `--context`, `--evaluations-config` sowie `--analysis`, `--requirements`,
`--topic-classification`, `--tagging` und ihre `--no-…`-Gegenstücke.
Diese Befehle unterstützen wiederholte `--model-slot STEP=SLOT`.
Ordnerklassifikation wird über `PIPELINE_FOLDER_CLASSIFICATION_ENABLED` gesteuert
(Default true); dafür gibt es keinen eigenen Workflow-JSON-Schalter.
`run` und `job start` akzeptieren `--input-root` zum Spiegeln relativer Eingabeordner.
Analyse und Requirements sind opt-in. Themenklassifikation ist auf macOS standardmäßig
aktiv, auf anderen Plattformen opt-in; Tags sind standardmäßig aktiv.

## Konfiguration

Priorität: explizite CLI-Option > Prozessumgebung > `.env` im Arbeitsverzeichnis >
Workflow-JSON > Default. Bei `watch` liegt `.env.termux` vor `.env`; vorhandene
Prozesswerte werden nicht überschrieben. `AUDIOANALYSIS_CONFIG` wählt das Workflow-JSON.
Pfade innerhalb des JSON gelten relativ zu dessen Verzeichnis. Modellrouting,
Modellnamen, Endpunkte und Chunkparameter bleiben im separaten Run-Profil.

| Workflow-Feld | Umgebung | Default |
| --- | --- | --- |
| `output_dir` | `OUTPUT_DIR` | `./output` |
| `temp_dir` | `AUDIOANALYSIS_TEMP_DIR` | temporäres Systemverzeichnis |
| `archive_dir` | `AUDIOANALYSIS_ARCHIVE_DIR` | deaktiviert |
| `delivery_dir` | `AUDIOANALYSIS_ONEDRIVE_DELIVERY_DIR` | deaktiviert |
| `run_profile` | `RUN_PROFILE_PATH` | mitgeliefertes Plattformprofil |
| `evaluations_config` | `AUDIOANALYSIS_EVALUATIONS_CONFIG` | keine Zusatzdatei |
| `parallel_jobs` | `AUDIOANALYSIS_PARALLEL_JOBS` | 1 |
| `language` | `AUDIOANALYSIS_LANGUAGE` | AUTO |
| `context` | `AUDIOANALYSIS_CONTEXT` | keine Datei |
| `analysis`, `requirements`, `topic_classification`, `tagging` | jeweiliges `PIPELINE_*_ENABLED` | false, false, macOS: true / sonst false, true |

Archiv- und Lieferpfade können mit `false` deaktiviert werden. Es gibt keine automatische
RAM-Laufwerk- oder OneDrive-Suche. Modelle werden standardmäßig nicht automatisch geladen;
`LM_STUDIO_AUTO_LOAD=1` aktiviert dies ausdrücklich. Bestehende Whisper- und
LLM-Umgebungsoptionen bleiben für ihre jeweiligen Backends verfügbar.

## Ergebnisse, Status und Lieferung

Pro Aufnahme entstehen `transcript.txt`, `transcript.json`, `transcript_bereinigt.txt`,
`context_classification.json`, `meta.json`, `execution_report.json` und `TID-*.txt`.
Kontextabhängig kommen `folder_classification.json`, `tags.json` und Korrekturreviews hinzu.
Opt-in erzeugt `analysis.md`, `requirements.json` und `topic_classification.json`.
Zusätzliche Auswertungen erzeugen `evaluations/ID.json` oder `.md`; ihr Manifest
`evaluations/index.json` und erfolgreiche Ergebnisse werden mit ausgeliefert.
Abhängigkeiten, Registrierung und Resume-Verhalten: [Auswertungen](../evaluations.md).
Unterordner der Eingabe bleiben erhalten; Staging und endgültige Ordner vermeiden Kollisionen.
`_cache` und `_asr_cache` sind interne Wiederanlaufdaten und werden nicht ausgeliefert.

Jeder Batch hat eine atomar geschriebene `.operations/ID.json` mit Status, einzelnen
Dateiergebnissen, Lieferpfaden und Fehlern. Lieferung verwendet genau die Aufnahmeordner dieses Auftrags mit nutzbarem
bereinigtem Transkript. Auch nach einem späteren Pflichtschrittfehler werden diese
Teilergebnisse mit ihrem fehlgeschlagenen Ausführungsbericht verpackt; der Auftrag
bleibt `partial` und liefert Exit 1. Sie erzeugt eine lokale `delivery_ID.zip`, optional
Aufnahme-ZIPs unter `ARCHIVE/YYYY/MM/DD` und baut den Archivindex neu auf. Ein gesetztes
Lieferziel erhält zusätzlich eine Kopie der Batch-ZIP. Ein Pflichtzielfehler ergibt
`partial` und Exit 1; lokale Ergebnisse bleiben erhalten.

Aufnahmeberichte verwenden `ok`, `partial`, `failed`, `rejected`; übersprungene Schritte
enthalten einen Grund. Wiederaufnahmen behalten Vorher-/Nachherberichte und aktualisieren
den aktuellen Bericht vor der Lieferung. Alte Archive mit zusätzlichen Feldern bleiben
lesbar. Flache Aufnahme-ZIPs werden direkt indiziert; verschachtelte Batch-ZIPs werden
über `archive migrate` übernommen.

Jobs verwenden `starting`, `running`, `completed`, `partial`, `failed`, `timed_out`,
`cancelled`, `rejected` oder `unknown`. Exitcode allein beweist keinen Erfolg: Abschluss verlangt
einen passenden Auftragsbericht und die erwarteten Artefakte. Bei unklarer Prozessidentität
meldet die CLI `unknown`; ein Abbruchauftrag signalisiert keine fremden Prozesse.

Exitcodes: 0 erfolgreicher Befehl; 1 Lauf-/Konfigurations-/Lieferfehler oder unklarer
Jobstatus; 2 argparse-Syntaxfehler. Reine Transkriptzurückweisungen sind dokumentierte
Dateiergebnisse, keine technischen Verarbeitungsfehler. `job status` meldet auch bekannte
terminale Fehlschläge als Exit 1; laufende und abgebrochene Zustände stehen im JSON.

Modellslots unterstützen `api_key_env` für getrennte Zugangsdaten aus der Umgebung.
Prozessübergreifende Modellsperren und Qualitätsvorgaben sind im
[Betrieb](configuration-data-flows.md#modellzugänge-und-parallelität) beschrieben.
