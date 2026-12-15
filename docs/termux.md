# Hermes-Transcription-Workflow on Termux

> **When is Termux needed?** Termux was introduced for local audio processing on
> Android, including local transcription. Automatic upload alone to OneDrive or Google
> Drive does not necessarily require Termux. Android apps such as FolderSync, Round Sync
> or ArrowLoop offer possible GUI alternatives. Their suitability is being evaluated
> in [Issue #5](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/issues/5);
> functional equivalence has not been confirmed.

The upload watcher backs up Android recordings through rclone, using OneDrive Personal
as the example below. Originals are preserved. Upload requires Python, rclone and
access to the recording folder.

## Install Termux and check out the project

1. On the Android device, download the APK matching its architecture from **Assets**
   in the [official Termux releases](https://github.com/termux/termux-app/releases/latest).
   For ARM64 devices choose the file ending in `arm64-v8a.apk`; if the architecture is
   unknown, use `universal.apk`. Open the APK, allow browser installation if prompted,
   and start Termux. Termux and extensions such as Termux:API must come from the same
   installation source.

2. In Termux, update packages, install dependencies and grant Android storage access
   for the recording folder. Confirm the permission prompt on the device.

   ```bash
   pkg update && pkg upgrade
   pkg install git gh python python-ensurepip-wheels rclone
   termux-setup-storage
   ```

3. Run `gh auth login` and choose **GitHub.com**, **HTTPS** and **Login with a web browser**.
   Allow Git to use GitHub credentials and authorize GitHub CLI in the browser. Check
   login with `gh auth status`. If Git later requests separate credentials, run
   `gh auth setup-git`. See [GitHub CLI login](https://cli.github.com/manual/gh_auth_login).

4. Check out the project in Termux's private home directory. Shared Android storage
   such as `/sdcard` or `~/storage/downloads` may lack filesystem features required by
   Git and development tools.

   ```bash
   mkdir -p ~/repos
   cd ~/repos
   gh repo clone GrumpyKitten81/Hermes-Transcription-Workflow
   cd Hermes-Transcription-Workflow
   git status --short --branch
   ```

## Set up upload to OneDrive Personal

1. Run `rclone config` to create a remote named `onedrive` of type `onedrive`.
   Authorize it in the browser on the same Android device with the personal Microsoft
   account. Choose **OneDrive Personal or Business** and confirm the personal default
   drive. Check access with `rclone about onedrive:`. For drive-selection failures,
   see troubleshooting below. See [rclone's OneDrive guide](https://rclone.org/onedrive/).

2. In the checkout run `bash scripts/termux/setup_termux.sh`. It installs the package
   in `~/.local/share/audioanalysis-termux/venv`. If you set `AUDIOANALYSIS_TERMUX_VENV`,
   use the same path for installation and startup. Create a local `.env.termux` in
   the checkout or add the appropriate values. Adjust the example path to a readable
   recording folder on the device. Variables starting with `GDRIVE_` also apply to OneDrive.

   ```dotenv
   GDRIVE_REMOTE=onedrive
   GDRIVE_BASE_DIR=AudioWorkflow
   AUDIO_WATCH_DIR="/storage/emulated/0/Recordings/Voice Recorder"
   ```

   Keep `.env.termux`, rclone configuration and OAuth credentials local.
   More settings are listed in [`.env.example`](../.env.example).

3. From the checkout, start the installed CLI:

   ```bash
   "${AUDIOANALYSIS_TERMUX_VENV:-$HOME/.local/share/audioanalysis-termux/venv}/bin/audioanalysis" watch upload --scan-existing --keep-original
   ```

   It uploads existing and new recordings to `onedrive:AudioWorkflow`. Use a test
   recording to verify that the file reaches the destination and remains local.
   Stop the foreground run with `Ctrl+C`. Check for an existing watcher before restarting.

## Operate and update upload

Without `--scan-existing`, only events after startup are processed. Options such as
`--watch-dir` and `--state-path` are documented by `audioanalysis watch upload --help`.
When invoking the CLI directly, `--delete-original-after-verified-backup` permits deletion
only after verified remote backup. `--keep-original` takes precedence. On failure, the
source remains available for another attempt.

`AUDIO_WATCH_DIR`, `TERMUX_OUTPUT_DIR` and `TERMUX_UPLOAD_STATE_PATH` override the default
paths. Outputs default to `~/audioanalysis-output` and state to
`~/.audioanalysis_termux_upload_state.json`. `run.log` in the output directory records
errors and retries. Reuse the same state and remote after restarting. Configure bounded
retries with `TERMUX_MAX_RETRIES` and `TERMUX_RETRY_BACKOFF_SECONDS`.

For Android notifications, install the Termux:API app and the `termux-api` package,
grant permissions, and add `--android-notifications` to the CLI invocation. For long
upload runs or Codex sessions, set Termux's battery setting to **Unrestricted** if needed.
Use `termux-wake-lock` when necessary and release it with `termux-wake-unlock`. Check on
the device whether the watcher keeps running with the display off.

Stop the watcher before updating. Package upgrades also update GitHub CLI and an
installed Codex.

```bash
pkg update && pkg upgrade
cd ~/repos/Hermes-Transcription-Workflow
git pull --ff-only
bash scripts/termux/setup_termux.sh
"${AUDIOANALYSIS_TERMUX_VENV:-$HOME/.local/share/audioanalysis-termux/venv}/bin/audioanalysis" watch upload --scan-existing --keep-original
```

## Setup troubleshooting

- **OneDrive login and drive selection.** If rclone reports `Got code`, the callback
  has arrived. A subsequent `ObjectHandle is Invalid` while querying the drive may mean
  automatic selection chose a different drive entry. Query `GET /me/drive` in Microsoft
  Graph using the same Microsoft account and enter its `id` under **Type in driveID**
  in `rclone config`. Then check `rclone about onedrive:` again and verify upload and
  readback of a test file. See [Microsoft Graph: get drive](https://learn.microsoft.com/en-us/graph/api/drive-get?view=graph-rest-1.0)
  and the [rclone issue](https://github.com/rclone/rclone/issues/8695).
- **Locking on Android storage.** If `flock` fails on shared storage with
  `Function not implemented`, the current version falls back to a lock in Termux's
  private directory for the recording folder. After updating the checkout, rerun setup
  and restart the watcher. An existing lock file in the recording folder can remain.
- **Google Drive alternative.** Configure a Google Drive remote using the same
  destination variables. If the shared rclone app reports `403: rate_limit_exceeded`
  for new authorizations, a custom OAuth client ID for a desktop app can be used.
  See [rclone: custom client ID](https://rclone.org/drive/#making-your-own-client-id).

## Optional development with Codex in the checkout

1. On 64-bit Termux, install `codex`. The Termux project builds it from OpenAI source
   with Android adaptations. See the [Termux Codex package](https://github.com/termux/termux-packages/tree/master/packages/codex).

   ```bash
   pkg install codex
   codex --version
   ```

2. Sign in to ChatGPT in the browser and enable Codex device-code login under
   **Settings → Security**. Request a device code in Termux, open the displayed URL
   in the browser and enter the one-time code. For a Google-based account, choose
   **Continue with Google** and use the same ChatGPT account with Codex access.
   See [Codex device-code login](https://learn.chatgpt.com/docs/auth#preferred-device-code-authentication-beta).

   ```bash
   codex login --device-auth
   ```

3. After authorization, check login status in Termux and start Codex in the repository.
   Keep device codes and stored credentials confidential. The CLI runs on the phone
   and sends model requests to OpenAI. ChatGPT login provides Codex access.

   ```bash
   codex login status
   cd ~/repos/Hermes-Transcription-Workflow
   codex
   ```

Use `codex resume` to select an earlier session or `codex resume --last` to continue the
latest. In a session, `/status` and `/permissions` show status and available permissions.
`/model` changes the model, `/review` starts code review, `/compact` compacts context and
`/exit` ends the session. See the [Codex CLI reference](https://learn.chatgpt.com/docs/developer-commands?surface=cli).

GitHub commands include `gh repo list`, `gh repo view --web`, `gh issue list`,
`gh pr list` and `gh pr checkout <number>`.

## Optional analysis

From the checkout, use the installed CLI in the virtual environment:

```bash
"${AUDIOANALYSIS_TERMUX_VENV:-$HOME/.local/share/audioanalysis-termux/venv}/bin/audioanalysis" watch analysis --scan-existing
```

Depending on the backend, this requires FFmpeg, OpenAI access or local Whisper.
Email requires SMTP configuration. In `.env.termux`, `TRANSCRIPTION_BACKEND` selects
`cloud` or `local`. `OPENAI_API_KEY` is required for analysis and cloud transcription.
For `local`, `WHISPER_CLI_PATH` and `WHISPER_MODEL_PATH` identify the Whisper CLI and
model file. Other `WHISPER_*` options are in `.env.example`.
Use `scripts/termux/setup_whisper_termux.sh` for separate Whisper installation.
Migrate external Termux:Boot or shortcut calls targeting `src/termux/process_file.sh`
or `src/termux/test_watch.py` to the installed CLI.
