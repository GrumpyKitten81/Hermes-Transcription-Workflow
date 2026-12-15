# Paketprüfung und CI

Entwicklungswerkzeuge für Release-Kandidaten; im installierten Laufzeitpaket werden
sie nicht benötigt. Python 3.12 und Poetry 2.4.1 verwenden. Unter Windows den
Python-3.12-Interpreter gegebenenfalls mit `py -3.12` statt `python3.12` aufrufen.

## Gezielte Paketprüfung

```sh
python3.12 scripts/release/check_pkg_termux.py --output-dir /tmp/audioanalysis-package-check
```

Ein neues leeres Verzeichnis außerhalb des Checkouts wählen. Die Prüfung baut
Wheel und sdist, prüft Ressourcen und Konsoleneinstieg, installiert beide Pakete in
unabhängige frische Umgebungen und führt kontrollierte Transkriptions-, Pipeline-
und Lieferprüfungen außerhalb des Checkouts aus. Für die Abhängigkeiten wird
Netzwerkzugriff benötigt. Unter macOS arm64 installiert und importiert `--with-mac`
zusätzlich das gesperrte mlx-whisper.

Ausgaben: Paketdateien, `SHA256SUMS` und `rel09-checks.json`, einschließlich
Quell-Commit und Zustand des Arbeitsbaums. Prüfsummen gelten für genau diese Dateien;
den endgültigen Kandidaten vor Veröffentlichung neu bauen und prüfen.

## Vollständige lokale CI

```sh
python3.12 scripts/release/run_local_ci.py
```

Dieser Einstieg führt Quellbaumprüfungen, Tests und Paketprüfung gemeinsam aus.
Voraussetzungen: Python 3.12, Poetry 2.4.1, Git, Bash, ripgrep, ShellCheck,
PowerShell (`pwsh`) und actionlint. Fehlende Werkzeuge und fehlgeschlagene Gates
führen zu einem Fehler. `local-ci.json` und Paketartefakte entstehen in einem
externen temporären Verzeichnis; `--output-dir` wählt ein neues leeres Verzeichnis.

Einzelne Quellbaum-Gates: `poetry run pytest -q`, `poetry run ruff check .`,
`poetry run mypy src/audioanalysis/core src/audioanalysis/bootstrap.py`,
`poetry check --lock --strict`, `git diff --check`,
`bash scripts/release/check_tracked_files.sh` und
`bash scripts/release/check_forbidden_strings.sh`. Letzteres prüft mit `--wheel FILE`
auch eine Distribution. Keine tolerierten Lint-Baselines oder historischen festen
Testzahlen als Erfolgskriterium verwenden.

## Konfigurierte Plattformmatrix

Die GitHub-CI prüft Python 3.12 unter Linux, macOS und Windows sowie Python 3.10
unter Linux. Tests und Ruff benötigen keine Modelle oder Zugangsdaten. Wheel und
sdist werden auf den Python-3.12-Runnern außerhalb des Checkouts installiert.
Bash/ShellCheck laufen unter Linux, actionlint unter Linux mit Python 3.12 und
PowerShell-Parsing unter Windows. Ein lokaler erfolgreicher Prüflauf bestätigt
keinen Lauf dieser GitHub-Matrix. Synthetische Prüfungen ersetzen keine echten
Geräte-, Desktop-, Modell- oder Hermes-Läufe.

## Exportprüfung

Der öffentliche Quellbaum folgt dem [Exportmanifest](export-manifest.md). Die interne
Git-Historie, private Betriebsunterlagen, Aufnahmen und Laufzeitergebnisse sind kein
Teil des Exports. Exportbaum und Paketdateien auf Geheimnisse, persönliche Daten
und Metadaten prüfen; detect-secrets aus der Entwicklungsumgebung ergänzt die
Quellbaum-Gates. Fundstellen manuell bewerten und keine gefundenen Werte in öffentliche
Logs übernehmen. Release-Anhänge und andere Veröffentlichungsflächen separat prüfen.
