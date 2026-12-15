# AudioAnalysis unter Termux

> **Wann ist Termux notwendig?** Termux wurde ursprünglich für die lokale Audioverarbeitung auf Android (einschließlich lokaler Transkription) eingeführt. Wer Aufnahmen lediglich automatisch zu OneDrive oder Google Drive übertragen möchte, benötigt dafür nicht zwingend Termux. Android-Apps wie FolderSync, Round Sync oder ArrowLoop sind mögliche Alternativen mit grafischer Oberfläche. Ihre Eignung für AudioAnalysis wird in [Issue #25](https://github.com/GrumpyKitten81/AudioAnalysis/issues/25) evaluiert; eine funktionale Gleichwertigkeit ist noch nicht bestätigt.

Der Upload-Watchdog sichert Android-Aufnahmen über rclone, hier am Beispiel eines
privaten OneDrive. Der Starter behält die Originale. Für den Upload genügen
Python, rclone und der Zugriff auf den Aufnahmeordner.

## Termux installieren und AudioAnalysis auschecken

1. Auf dem Android-Gerät in den offiziellen Termux-Releases unter **Assets** die
   APK für die passende Architektur herunterladen. Auf ARM64-Geräten die Datei
   mit der Endung `arm64-v8a.apk` wählen. Bei unbekannter Architektur die
   `universal.apk` verwenden. APK öffnen, dem Browser bei Bedarf die Installation
   erlauben und Termux starten. Termux und Erweiterungen wie Termux:API müssen
   aus derselben Installationsquelle stammen.
   [Offizielle Termux-Releases](https://github.com/termux/termux-app/releases/latest)

2. In Termux die Pakete aktualisieren, die Abhängigkeiten installieren und den
   Android-Speicherzugriff für den Aufnahmeordner erlauben. Die Berechtigungsabfrage
   auf dem Gerät bestätigen.

   ```bash
   pkg update && pkg upgrade
   pkg install git gh python python-ensurepip-wheels rclone
   termux-setup-storage
   ```

3. Für die GitHub CLI mit `gh auth login` die Optionen **GitHub.com**, **HTTPS**
   und **Login with a web browser** wählen. Die Frage zur Verwendung der
   GitHub-Anmeldedaten für Git bejahen und GitHub CLI im Browser autorisieren.
   Mit `gh auth status` die Anmeldung prüfen. Falls Git später eigene
   Anmeldedaten anfordert, `gh auth setup-git` ausführen.
   [GitHub CLI – Anmeldung](https://cli.github.com/manual/gh_auth_login)

4. AudioAnalysis im privaten Termux-Home auschecken. Der Branch `release`
   enthält den unten verwendeten Upload-Starter. Im gemeinsamen Android-Speicher
   wie `/sdcard` oder `~/storage/downloads` können Dateisystemfunktionen fehlen,
   die Git und Entwicklungswerkzeuge benötigen.

   ```bash
   mkdir -p ~/repos
   cd ~/repos
   gh repo clone GrumpyKitten81/AudioAnalysis -- --branch release
   cd AudioAnalysis
   git status --short --branch
   ```

## Upload zu privatem OneDrive einrichten

1. Mit `rclone config` ein Remote namens `onedrive` vom Typ `onedrive` einrichten.
   Die Freigabe im Browser auf demselben Android-Gerät mit dem privaten
   Microsoft-Konto bestätigen. Als Verbindungstyp **OneDrive Personal or Business**
   wählen und das persönliche Standardlaufwerk bestätigen. Anschließend den
   Zugriff mit `rclone about onedrive:` prüfen. Bei einem Fehler in der
   Laufwerksauswahl hilft der Abschnitt zur Fehlerbehebung weiter unten.
   [rclone-Anleitung für OneDrive](https://rclone.org/onedrive/)

2. Im Checkout `bash scripts/termux/setup_termux.sh` ausführen. Das Skript
   installiert AudioAnalysis in die virtuelle Umgebung
   `~/.local/share/audioanalysis-termux/venv`. Wer
   `AUDIOANALYSIS_TERMUX_VENV` setzt, verwendet denselben Pfad für Installation
   und Start. Die lokale Datei `.env.termux` im Checkout anlegen oder die
   passenden Werte ergänzen. Der Beispielpfad muss zum lesbaren Aufnahmeordner
   auf dem Gerät passen. Die Variablennamen mit `GDRIVE_` gelten auch für OneDrive.

   ```dotenv
   GDRIVE_REMOTE=onedrive
   GDRIVE_BASE_DIR=AudioWorkflow
   AUDIO_WATCH_DIR="/storage/emulated/0/Recordings/Voice Recorder"
   ```

   `.env.termux`, die rclone-Konfiguration und OAuth-Zugangsdaten lokal behalten.
   Weitere Einstellungen stehen in [`.env.example`](../.env.example).

3. Im Checkout `./start-termux-upload.sh` ausführen. Der Starter lädt vorhandene
   und neu hinzukommende Aufnahmen nach `onedrive:AudioWorkflow`. Mit einer
   Testaufnahme prüfen, ob die Datei im Ziel ankommt und lokal erhalten bleibt.
   Mit `Ctrl+C` lässt sich der Lauf im Vordergrund beenden. Vor einem Neustart
   prüfen, ob bereits ein Watchdog läuft.

   Der Starter wechselt in den Checkout und ruft dort die installierte CLI auf.

   ```bash
   "${AUDIOANALYSIS_TERMUX_VENV:-$HOME/.local/share/audioanalysis-termux/venv}/bin/audioanalysis" watch upload --scan-existing --keep-original
   ```

## Upload betreiben und aktualisieren

Ohne `--scan-existing` werden nur Ereignisse nach dem Start verarbeitet. Argumente
wie `--watch-dir` und `--state-path` sind mit `audioanalysis watch upload --help`
dokumentiert. Beim direkten CLI-Aufruf erlaubt
`--delete-original-after-verified-backup` das Löschen erst nach sicherer
Remote-Verifikation. `--keep-original` hat Vorrang. Bei Fehlern bleibt die Quelle
für einen späteren Versuch erhalten.

`AUDIO_WATCH_DIR`, `TERMUX_OUTPUT_DIR` und `TERMUX_UPLOAD_STATE_PATH`
ändern die Standardpfade. Standardmäßig liegen Ausgaben in `~/audioanalysis-output`
und der Zustand in `~/.audioanalysis_termux_upload_state.json`. `run.log` im
jeweiligen Ausgabeordner dokumentiert Fehler und Wiederholungen. Bei Neustart denselben
Zustand und dasselbe Remote verwenden. Begrenzte Versuche werden über
`TERMUX_MAX_RETRIES` und `TERMUX_RETRY_BACKOFF_SECONDS` eingestellt.

Für Android-Benachrichtigungen die App Termux:API und in Termux das Paket
`termux-api` installieren, die Berechtigungen erteilen und den Starter mit
`--android-notifications` aufrufen. Für längere Upload-Läufe oder Codex-Sitzungen
kann die Akku-Einstellung für Termux auf **Uneingeschränkt** gesetzt werden.
Bei Bedarf `termux-wake-lock` ausführen und anschließend mit
`termux-wake-unlock` freigeben. Auf dem Gerät prüfen, ob der Watchdog bei
ausgeschaltetem Display weiterläuft.

Vor einem Update den laufenden Watchdog beenden. Das Paket-Upgrade aktualisiert
auch GitHub CLI und ein installiertes Codex.

```bash
pkg update && pkg upgrade
cd ~/repos/AudioAnalysis
git pull --ff-only
bash scripts/termux/setup_termux.sh
./start-termux-upload.sh
```

## Fehler bei der Einrichtung

- **OneDrive-Anmeldung und Laufwerksauswahl.** Wenn rclone bereits `Got code`
  meldet, ist der Rückruf eingegangen. Ein anschließendes
  `ObjectHandle is Invalid` beim Abfragen des Laufwerks kann auftreten, wenn
  die automatische Auswahl einen anderen Laufwerkseintrag verwendet. In diesem
  Fall mit demselben Microsoft-Konto `GET /me/drive` in Microsoft Graph abfragen
  und den Wert `id` unter **Type in driveID** in `rclone config` eingeben.
  Danach erneut `rclone about onedrive:` prüfen. Bei der ursprünglichen
  Einrichtung waren anschließend Upload und Rücklesen einer Testdatei erfolgreich.
  [Microsoft Graph – Laufwerk abrufen](https://learn.microsoft.com/en-us/graph/api/drive-get?view=graph-rest-1.0)
  · [rclone-Fehlerbericht](https://github.com/rclone/rclone/issues/8695)
- **Sperre auf Android-Speicher.** Wenn `flock` auf dem gemeinsamen Speicher
  mit `Function not implemented` fehlschlägt, weicht die aktuelle Version für
  den Aufnahmeordner auf eine Sperre im privaten Termux-Verzeichnis aus.
  Nach einem Update des Checkouts das Installationsskript erneut ausführen und
  den Watchdog neu starten. Eine vorhandene Sperrdatei im Aufnahmeordner kann
  liegen bleiben.
- **Google Drive als Alternative.** Ein Google-Drive-Remote lässt sich über
  dieselben Zielvariablen einstellen. Wenn die gemeinsame rclone-App bei der
  Google-Freigabe `403: rate_limit_exceeded` für neue Anmeldungen meldet, kann
  eine eigene OAuth-Client-ID für eine Desktop-App verwendet werden.
  [rclone-Anleitung zur eigenen Client-ID](https://rclone.org/drive/#making-your-own-client-id)

## Optional mit Codex im Checkout arbeiten

1. Auf 64-Bit-Termux das Paket `codex` installieren. Das Termux-Projekt baut es
   aus dem OpenAI-Quellcode mit Android-Anpassungen.
   [Codex-Paket für Termux](https://github.com/termux/termux-packages/tree/master/packages/codex)

   ```bash
   pkg install codex
   codex --version
   ```

2. Im Browser bei ChatGPT anmelden und unter **Einstellungen → Sicherheit**
   die Gerätecode-Anmeldung für Codex aktivieren. Dann in Termux den Gerätecode
   anfordern, die angezeigte URL im Browser öffnen und den einmaligen Code dort
   eingeben. Bei einem Google-basierten Konto **Mit Google fortfahren** wählen
   und dasselbe ChatGPT-Konto mit Codex-Zugang verwenden.
   [Codex-Anmeldung per Gerätecode](https://learn.chatgpt.com/docs/auth#preferred-device-code-authentication-beta)

   ```bash
   codex login --device-auth
   ```

3. Nach der Autorisierung in Termux den Anmeldestatus prüfen und Codex im
   Repository starten. Gerätecode und gespeicherte Anmeldedaten vertraulich
   behandeln. Die CLI läuft auf dem Smartphone und sendet Modellanfragen an
   OpenAI. Die Anmeldung über ChatGPT deckt den Codex-Zugang ab.

   ```bash
   codex login status
   cd ~/repos/AudioAnalysis
   codex
   ```

Mit `codex resume` lässt sich eine frühere Sitzung auswählen, mit
`codex resume --last` die letzte fortsetzen. In der Sitzung zeigen `/status`
und `/permissions` den Status bzw. die verfügbaren Berechtigungen. `/model`
wechselt das Modell, `/review` startet eine Codeprüfung, `/compact` kürzt den
Kontext und `/exit` beendet die Sitzung.
[Codex-CLI-Referenz](https://learn.chatgpt.com/docs/developer-commands?surface=cli)

Für die Arbeit mit GitHub stehen unter anderem `gh repo list`,
`gh repo view --web`, `gh issue list`, `gh pr list` und
`gh pr checkout <nummer>` zur Verfügung.

## Optionale Analyse

Im Checkout startet die CLI aus der virtuellen Umgebung den Analysepfad.

```bash
"${AUDIOANALYSIS_TERMUX_VENV:-$HOME/.local/share/audioanalysis-termux/venv}/bin/audioanalysis" watch analysis --scan-existing
```

Dieser benötigt je nach Backend FFmpeg, OpenAI-Zugang oder ein lokales Whisper.
Für Mail ist eine SMTP-Konfiguration erforderlich. In `.env.termux` setzt
`TRANSCRIPTION_BACKEND` das Backend (`cloud` oder `local`). `OPENAI_API_KEY`
wird für Analyse und Sprachdienste benötigt. Bei `local` bezeichnen
`WHISPER_CLI_PATH` und `WHISPER_MODEL_PATH` die Whisper-CLI und die Modelldatei.
Weitere `WHISPER_*`-Optionen stehen in `.env.example`.
Für die separate Whisper-Installation steht `scripts/termux/setup_whisper_termux.sh`
zur Verfügung. Externe Termux:Boot- oder Shortcut-Aufrufe für
`src/termux/process_file.sh` und `src/termux/test_watch.py` auf die installierte
CLI umstellen.
