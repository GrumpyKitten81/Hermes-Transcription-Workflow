# Termux upload quickstart

This path uploads Android recordings through rclone and keeps originals. It needs no
OpenAI key, LLM, FFmpeg or SMTP for upload alone. A cloud account, remote storage/quota
and network are required; provider storage or mobile data may cost money. This guide
is not an observed Android-device acceptance report. GUI alternatives remain in #5.

## Prepare Android and the checkout

Install Termux and any extensions from the same official source. In Termux:

```sh
pkg update && pkg upgrade
pkg install git python python-ensurepip-wheels rclone
termux-setup-storage
mkdir -p ~/repos
cd ~/repos
git clone https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow.git
cd Hermes-Transcription-Workflow
bash scripts/termux/setup_termux.sh
```

Confirm storage access on the device. Keep the checkout in Termux's private home,
not shared `/sdcard` storage. Setup installs the CLI in
`~/.local/share/audioanalysis-termux/venv`; if you override `AUDIOANALYSIS_TERMUX_VENV`,
use the same value at startup. The public clone needs no GitHub credentials.

## Configure a destination explicitly

Run `rclone config` and authorize your own OneDrive or Google Drive account. For the
example below, create a remote named `onedrive` and check `rclone about onedrive:`.
Create a private `.env.termux` in the checkout with adjusted values:

```dotenv
GDRIVE_REMOTE=onedrive
GDRIVE_BASE_DIR=AudioWorkflow
AUDIO_WATCH_DIR="/storage/emulated/0/Recordings/Voice Recorder"
```

`GDRIVE_` names also apply to OneDrive. Choose a readable recording folder and a
permitted remote destination. Keep `.env.termux`, rclone configuration and OAuth
credentials private. See the [detailed setup and troubleshooting](../termux.md).

## Run and verify

From the checkout:

```sh
"${AUDIOANALYSIS_TERMUX_VENV:-$HOME/.local/share/audioanalysis-termux/venv}/bin/audioanalysis" watch upload --scan-existing --keep-original
```

Check for an existing watcher first. Use a harmless synthetic/test recording and verify
that it reaches the configured destination and that the local original remains. The
watcher verifies the uploaded backup and records state; preserve that state and use the
same remote on restart. Inspect `run.log` for errors/retries. Stop the foreground watcher
with `Ctrl+C`; do not start a second watcher or remove its live lock.

Without `--scan-existing`, only new events are handled. `--keep-original` is explicit
here and wins over deletion options. Never enable deletion to troubleshoot a failed
upload. Android storage permission and background/battery behavior must be checked on
the actual phone. Optional Termux:API notifications and background settings are covered
in the detailed guide. Optional `watch analysis` adds separate ASR/LLM/mail requirements;
it is not needed for this upload-only quickstart.
