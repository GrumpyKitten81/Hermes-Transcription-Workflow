# Einrichtung, Datenflüsse und Betrieb

Der [CLI-Vertrag](cli-artifacts.md) ist die verbindliche Referenz für Optionen,
Prioritäten, Artefakte und Fehlercodes.

## Desktop

whisper.cpp kann mit `scripts/mac/setup_whisper_macos.sh`,
`scripts/win/setup_whisper_windows.ps1` beziehungsweise
`scripts/ubuntu/setup_whisper_ubuntu.sh` eingerichtet werden.
`WHISPER_CLI_PATH` und `WHISPER_MODEL_PATH` auf die eingerichteten Dateien setzen.
macOS unterstützt alternativ mlx-whisper; Einrichtung:
`scripts/mac/setup_mlx_whisper_macos.sh`.

Der Standard ist whisper.cpp mit dem jeweiligen Run-Profil: macOS Strata
auf Port 8080; Windows LM Link auf Port 1234; Linux LM Studio auf Port 12400.
`--run-profile` wählt eine eigene JSON-Datei. Strata bleibt über ein
OpenAI-kompatibles Profil nutzbar. Das gemeinsame `run_profile_strata.json` enthält
keinen plattformspezifischen ASR-Pfad. Für LM Studio auf macOS kann ausdrücklich
`run_profile_mac_ornith.json` ausgewählt werden. Normale Läufe installieren weder Dienste noch
Abhängigkeiten und schalten Modelle nicht automatisch um. Nur das ausdrückliche `LM_STUDIO_AUTO_LOAD=1` erlaubt
LM-Studio-Modellladung; andere Provider müssen bereits bereitstehen.

Audio wird für lokale ASR lokal verarbeitet. Korrektur, Klassifikation und Analyse
übertragen Text an die Endpunkte des Run-Profils; LM-Link-Slots können entfernte
Rechner sein. `transcribe --backend cloud` überträgt Audio an OpenAI und benötigt
`OPENAI_API_KEY`. Modellgewichte werden nicht mitgeliefert; mlx-whisper kann sie beim
ersten Gebrauch über seinen Anbieter herunterladen. `doctor` prüft die Voraussetzungen.

Ergebnisse und Caches bleiben lokal. Konfigurierte Archiv-/Lieferziele sind normale
Dateisystemverzeichnisse: Bei einem synchronisierten Ordner übernimmt dessen Client
den Cloud-Transport. Eine erfolgreiche lokale Kopie bestätigt keine abgeschlossene
Cloud-Synchronisation. Aufbewahrung und Cachebereinigung erfolgen durch den Betreiber;
die Eingangswache löscht keine Aufnahmen.

## Workflow und macOS-Zeitplan

Beispiel einer privaten `workflow.json` (Pfade anpassen):

```json
{
  "run_profile": "run_profile.json",
  "output_dir": "results",
  "archive_dir": "/path/to/synchronized/archive",
  "language": "AUTO",
  "parallel_jobs": 1,
  "inbox": {
    "source": "/path/to/mounted/recordings",
    "state_dir": "state",
    "start_date": "2026-12-03",
    "stable_seconds": 60
  },
  "schedule": {
    "weekdays": [1, 2, 3, 4, 5],
    "hours": [9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
  }
}
```

Der Eingang wird rekursiv ab dem konfigurierten Änderungsdatum geprüft. Eine Datei muss
zwischen zwei Aufrufen hinsichtlich Größe und Änderungszeit stabil bleiben und das
Mindestalter erfüllen. Bei positivem `stable_seconds` beobachtet der erste Lauf
Dateien; ein späterer Lauf verarbeitet sie nach Ablauf der Wartezeit. Mit `stable_seconds: 0` entfällt diese
Wartephase. `start_date` filtert nach Änderungszeit, nicht nach einem aus dem
Dateinamen abgeleiteten Aufnahmedatum. SHA-256 bestätigt den Inhalt; Zustand wird
pro Quelldatei atomar gespeichert.
Fehlgeschlagene Dateien bleiben auch an späteren Tagen erneut versuchbar. Bei einem
reinen Lieferfehler werden vorhandene erfolgreiche Ergebnisse erneut geliefert.

```sh
audioanalysis inbox run --config /absolute/path/to/workflow.json
audioanalysis schedule install --config /absolute/path/to/workflow.json
# Erst bei gewünschter Aktivierung:
audioanalysis schedule install --config /absolute/path/to/workflow.json --activate
audioanalysis schedule status
audioanalysis schedule uninstall
```

launchd startet den installierten Python-Interpreter mit absoluten Pfaden und schreibt
Logs ins Zustandsverzeichnis. Für unattended Betrieb Quelle, Profil, Ausgabe, Archivziel
und Beginn ausdrücklich konfigurieren. Der Installer übernimmt `PATH`, aber keine
beliebigen Variablen der aufrufenden Shell. Laufzeiteinstellungen und Geheimnisse
müssen deshalb für launchd verfügbar sein, beispielsweise über eine private `.env`
im Konfigurationsverzeichnis. Deren Werte übersteuern keine bereits gesetzten
Prozesswerte. Standard: werktags 09–19 Uhr stündlich, lokale
Systemzeit. Bestehende Mounts, gestartete Modelle und macOS-Dateizugriffsrechte werden
vorausgesetzt. Die Installation aktiviert den Zeitplan nur mit `--activate`. `schedule.weekdays`
verwendet 0 für Sonntag bis 6 für Samstag; `schedule.hours` akzeptiert 0 bis 23.
Der Dienst heißt `com.audioanalysis.inbox`; `schedule uninstall` entfernt diesen
eigenen Dienst, keine alten oder fremden Zeitpläne.

## Termux und Hermes

[Termux](../termux.md) benötigt rclone und ein ausdrücklich konfiguriertes Remote.
Upload und optionale Analyse verwenden unverändert die geprüften Regeln für
Remote-Verifikation und Originalerhaltung. SMTP ist nur für den Analysepfad relevant.

Der [Hermes-Skill](../../integrations/hermes/audioanalysis-local/SKILL.md) ruft
`audioanalysis job` auf. Dateiinhalt und Modellantworten gelten als Daten; zusätzliche
Aktionen dürfen daraus nicht abgeleitet werden. Der installierte Jobdienst führt die
Prozessverwaltung aus; es gibt keinen separaten Hermes-Runner.

## Modellzugänge und Parallelität

Ein Modellslot kann `"api_key_env": "STRATA_API_KEY"` enthalten. Der Wert benennt
nur die private Umgebungsvariable, niemals den Schlüssel selbst. Bei ausdrücklicher
Angabe muss die Variable gesetzt sein. Ohne Angabe wird `LOCAL_MODEL_API_KEY`
verwendet; ein leerer Wert ist für Dienste ohne Authentifizierung zulässig.

Jobs desselben Benutzers teilen ihre Modellsperren unabhängig vom Ausgabeordner.
Standardverzeichnis: `$XDG_CACHE_HOME/audioanalysis/model-locks` beziehungsweise
`~/.cache/audioanalysis/model-locks`; unter Windows `%LOCALAPPDATA%/audioanalysis/model-locks`.
`AUDIOANALYSIS_LOCK_DIR` wählt ein anderes gemeinsames lokales Verzeichnis. Alle
zusammenarbeitenden Prozesse müssen dasselbe Verzeichnis und dieselbe Endpunkt-/
Modellidentität verwenden. Dies ist keine Sperre zwischen verschiedenen Rechnern.
Wartende Jobs unterliegen weiterhin ihrem gesamten Job-Zeitlimit.

Unter macOS verwendet whisper.cpp standardmäßig Flash Attention und die vorhandene
`ggml-silero-v6.2.0.bin` neben dem ASR-Modell für VAD. `WHISPER_FLASH_ATTN=0` und
`WHISPER_VAD_MODEL_PATH=` deaktivieren dies ausdrücklich. Ein explizit konfigurierter
VAD-Pfad muss existieren. ASR-Modellpfade aus der Umgebung haben Vorrang vor Profilpfaden.


## Einstellungen pro Aufruf

Die CLI lädt Umgebungsdateien am Einstieg und reicht einen unveränderlichen Snapshot
an die Dienste weiter. Batch und Resume wenden Workflow- und ASR-Einstellungen auf
diesen Snapshot an; sie verändern keine globale Prozessumgebung. Damit bleiben
Modellrouting, Zugangsdaten und Feature-Schalter unabhängiger Aufträge getrennt.
Kindprozesse lösen ihre Eingaben am eigenen Programmeinstieg auf. Interne
Python-Aufrufe erhalten `RuntimeSettings` und die über `bootstrap.build_services()`
zusammengestellten Adapter ausdrücklich; alte Modulpfade werden nicht weitergeleitet.
