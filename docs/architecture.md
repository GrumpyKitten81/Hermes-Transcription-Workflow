# Architektur

AudioAnalysis trennt fachliche Verarbeitung, Anwendungsabläufe und externe Dienste.
Der installierte Einstieg bleibt `audioanalysis` beziehungsweise `audioanalysis.cli:main`.
Interne Python-Importpfade sind keine Kompatibilitätsschnittstelle.

## Pakete und Abhängigkeiten

| Paket | Zuständigkeit | Interne Abhängigkeiten |
| --- | --- | --- |
| `core` | Fachliche Typen, Fehler, Validierung, Chunkbudgets und Service-Protokolle | nur `core` und Standardbibliothek |
| `config` | Umgebung, Workflow-JSON, Run-Profile und Promptdateien auflösen | `core`, `config` |
| `processing` | Korrektur, Qualitätsprüfung, Klassifikation, Tags, Analyse und Requirements | `core`, `processing` |
| `application` | Aufnahme, Batch, Resume, Lieferung, Jobs und Inbox steuern | `core`, `config`, `processing`, `application` |
| `adapters` | ASR, LLM und Artefaktablage; Termux und Scheduler als Eingänge | Fachtypen, Infrastruktur und benötigte Fachfunktionen |
| `infrastructure` | HTTP, FFmpeg, Cacheidentität, atomare Dateien, Sperren und Prozesssteuerung | `core`, `infrastructure` |
| `cli` | Argumente, Ausgabe und Exitcodes der Unterbefehle | Anwendungsdienste und Aufbau der Adapter |

`bootstrap.build_services()` verbindet die konkreten Adapter mit expliziten,
unveränderlichen Service-Gruppen. Die Verarbeitung erhält diese Gruppen als
`services` und importiert keine konkreten Provider. Reine Fachregeln, Fehlerklassen
und Einstellungsberechnungen werden direkt aus `core` verwendet, nicht als Adapter
verdrahtet. Ausgehende ASR-, LLM- und Speicheradapter importieren weder CLI noch
Anwendungsabläufe und greifen nicht auf den Service-Container zurück. Paketinitialisierungen
laden keine optionalen Integrationen. Die CLI lädt Termux erst beim ausgewählten
Watch-Unterbefehl.

Die Architekturtests unter `tests/architecture` prüfen Schichtgrenzen und den
Importgraphen einschließlich Typimporten und statisch auflösbarer dynamischer
Imports. Sie verhindern Kreisabhängigkeiten, Dateizugriffe in der Fachverarbeitung
und Prozessumgebungszugriffe außerhalb der Eingangsauflösung.

## Konfiguration und Verarbeitung

Die CLI lädt `.env` beziehungsweise `.env.termux` und erzeugt anschließend einen
unveränderlichen `RuntimeSettings`-Snapshot. Die Standardoperationen von `Mapping` bleiben verfügbar; die Eingabewerte
liegen in einer geschützten Kopie. Auch die Slot- und Schrittzuordnungen eines
Run-Profils sind gegen nachträgliche Änderungen geschützt. Workflow-Einstellungen, Modellslots
und lokale ASR-Einstellungen werden daraus typisiert aufgelöst. Die bestehenden
Prioritäten bleiben erhalten; ein ausdrücklich gesetzter ASR-Modellpfad aus der
Umgebung hat Vorrang vor dem Profilpfad. Prozessübergreifende Jobs erhalten ihre
Eingaben über Argumente und die Kindprozessumgebung, niemals über gespeicherte
Zugangsdaten.

Batch und Resume leiten auftragsbezogene Einstellungen ab, ohne `os.environ` zu
verändern. `config.workflow.workflow_settings` ist dafür eine reine Transformation
ohne temporären Prozesszustand oder Kontextmanager. Auch Providerfunktionen erhalten den Snapshot ausdrücklich. Ermittelter
Modellkontext gehört zum aufgelösten Modellslot; die Verarbeitung exportiert ihn
nicht zurück in die Prozessumgebung.

`application.pipeline.process_file` verarbeitet eine Aufnahme. Korrektur,
Kontextklassifikation, Segmentierung, Retry-Regeln und Qualitätsbewertung sind
getrennte Verarbeitungsdienste. ASR-Dispatch, Audio-Chunking, FFmpeg, Cache und
Transkriptserialisierung liegen ebenfalls in getrennten Modulen. Speicheradapter
schreiben Berichte und Transkripte; die Fachverarbeitung erzeugt deren Inhalte.
`config` lädt Promptdateien und relative Beispiele als `PromptTemplate`;
`processing.prompts` setzt daraus ohne Dateizugriff die Modellprompts zusammen.
Der Aufbau eines Profilrouters gehört in die Anwendungsschicht. Der konfigurierte
LLM-Provider bestimmt die Reasoning-Kompatibilität unabhängig von ASR-Engine und
Betriebssystem. Bestehende Fehlertypnamen in Ergebnisberichten bleiben erhalten.

Batch und Resume verwenden `application.delivery` für dieselbe Archivierung und
Lieferung. Termux verwendet die gemeinsamen Sprach-, Korrektur-, Qualitäts- und
Berichtsdienste, behält aber seine Reihenfolge, Upload-Bestätigung, E-Mail und den
Löschschutz. Resume-Tagging übernimmt Kontextlabel, primären Ordner und Quelldatei
weiterhin aus den vorhandenen Artefakten.

## Parallelität und Diagnostik

Der Batch-Executor verteilt Aufnahmen auf Threads. Modellzugriffe verwenden
Betriebssystemsperren für die normalisierte Kombination aus Endpunkt und Modell.
Diese gelten zwischen unabhängigen Jobs und unterschiedlich benannten Profilslots
bei gemeinsamem lokalem Sperrverzeichnis. Preflight, Modellproben und eigentliche
Requests verwenden dieselbe Sperre; unterschiedliche Modelle dürfen parallel
arbeiten. Die Betriebssystemsperren werden bei Prozessabbruch freigegeben.
Auftrags- und Archivlocks schützen weiterhin die jeweiligen Ausgabeziele.

Der LLM-Adapter bekommt einen `DiagnosticSink` ausdrücklich übergeben. Er importiert
keinen Ausführungsbericht und verwendet keine globale oder threadlokale
Collector-Bindung. Pro Aufnahme wird eine eigene Service-Gruppe mit dem zugehörigen
Empfänger abgeleitet. Berichtsschema und Artefaktnamen bleiben unverändert.

`application.jobs` beaufsichtigt einen eigenen Unterprozess;
`cli.worker` ist dessen privater Programmeinstieg. Prozessgruppen beziehungsweise
Windows Job Objects kapseln die Prozesssteuerung. Inbox bestätigt stabile Dateien
einzeln; der macOS-LaunchAgent startet denselben Eingangsdienst. Hermes verwendet
ausschließlich die installierte CLI.

## Prüfung und Ressourcen

Die Tests sind nach Schichten unter `tests/` gegliedert. Sie verwenden synthetische
Dateien und kontrollierte Backends. Paket-Smokes prüfen installierte Wheels und
sdists einschließlich der CLI und unterbinden unerwartete HTTP-Anfragen.
Die Typprüfung von `core` und `bootstrap` sichert die wichtigsten Callback- und
Adapterprotokolle zusätzlich in lokaler CI und GitHub-CI ab.
Reale Geräte- und Modellabnahmen bleiben gesonderte Schritte.

Promptdateien bleiben unter `audioanalysis/prompts`; ihre Auflösung über
`importlib.resources` hängt nicht vom Arbeitsverzeichnis oder der Modultiefe ab.
In `scripts/` verbleiben ausschließlich Plattforminstallation und Release-Prüfungen.

Optionen und Ergebnisvertrag: [CLI-Referenz](release/cli-artifacts.md).
Einrichtung und Datenübertragung: [Betrieb](release/configuration-data-flows.md).
Prüfverfahren: [Release-Prüfung](release/package-verification.md).

## Erweiterbare Auswertungen

`core.evaluations` definiert den Auswertungsvertrag und eine unveränderliche Registry
mit Abhängigkeitsplanung. `application.evaluations.catalog` registriert eingebaute,
konfigurierte und zusätzliche Python-Auswertungen. Der gemeinsame Runner übernimmt
Reihenfolge, Status, Ergebnisübergabe und Artefaktmanifest für Pipeline und Resume.
Modell-Preflight wird aus demselben Plan abgeleitet. Requirements übernimmt das
Ergebnis der vorgeschalteten Themenklassifikation.

Die Registry wird pro Aufruf aufgebaut und kann zwischen Aufnahme-Threads geteilt
werden; Ergebnisse und Ausführungsstatus bleiben aufnahmespezifisch. Der normale
Ablauf und Resume enthalten keine Auswertungs-Fallunterscheidungen mehr.
Weitere Verträge und Beispiele stehen unter [Auswertungen](evaluations.md).
