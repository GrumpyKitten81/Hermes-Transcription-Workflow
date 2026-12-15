# Setup, data flows and operations

The [CLI contract](cli-artifacts.md) is the authoritative reference for options,
precedence, artifacts and exit codes.

## Desktop

Set up whisper.cpp with `scripts/mac/setup_whisper_macos.sh`,
`scripts/win/setup_whisper_windows.ps1` or `scripts/ubuntu/setup_whisper_ubuntu.sh`.
Set `WHISPER_CLI_PATH` and `WHISPER_MODEL_PATH` to the installed files.
macOS also supports mlx-whisper; setup: `scripts/mac/setup_mlx_whisper_macos.sh`.

The default is whisper.cpp with the platform run profile: macOS uses Strata on port
8080; Windows uses LM Link on port 1234; Linux uses LM Studio on port 12400.
`--run-profile` selects a custom JSON file. Strata is supported through an
OpenAI-compatible profile. The shared `run_profile_strata.json` contains no
platform-specific ASR path. Select `run_profile_mac_ornith.json` explicitly for
LM Studio on macOS. Normal runs install neither services nor dependencies and do
not switch models automatically. Only explicit `LM_STUDIO_AUTO_LOAD=1` permits
LM Studio model loading; other providers must already be ready.

Local ASR processes audio locally. Correction, classification and analysis send text
to the run-profile endpoints; LM Link slots may refer to remote machines.
`transcribe --backend cloud` sends audio to OpenAI and requires `OPENAI_API_KEY`.
Model weights are not bundled; mlx-whisper may download them from its provider on
first use. `doctor` checks prerequisites.

Results and caches remain local. Configured archive/delivery destinations are ordinary
filesystem directories: a synchronized folder's client handles cloud transport. A
successful local copy does not confirm completed cloud synchronization. The operator
manages retention and cache cleanup; the inbox watcher does not delete recordings.

## Workflow and macOS scheduling

Example private `workflow.json` (adjust paths):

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

The inbox is scanned recursively from the configured modification date. A file's size
and modification time must remain stable between two invocations, and it must meet the
minimum age. With positive `stable_seconds`, the first run observes files; a later run
processes them after the waiting period. `stable_seconds: 0` removes this waiting phase.
`start_date` filters by modification time, not a recording date derived from the filename.
SHA-256 verifies content; state is saved atomically per source file. Failed files remain
eligible for retries on later days. For delivery-only failures, existing successful
results are delivered again.

```sh
audioanalysis inbox run --config /absolute/path/to/workflow.json
audioanalysis schedule install --config /absolute/path/to/workflow.json
# Activate only when desired:
audioanalysis schedule install --config /absolute/path/to/workflow.json --activate
audioanalysis schedule status
audioanalysis schedule uninstall
```

launchd starts the installed Python interpreter with absolute paths and writes logs
to the state directory. For unattended operation, explicitly configure the source,
profile, output, archive destination and start date. The installer copies `PATH`, but
not arbitrary variables from the invoking shell. Runtime settings and secrets must
therefore be available to launchd, for example through a private `.env` in the
configuration directory. Its values do not override existing process values. Default:
hourly on weekdays from 09:00 to 19:00, in local system time. Existing mounts, running
models and macOS file-access permissions are required. Installation activates the
schedule only with `--activate`. `schedule.weekdays` uses 0 for Sunday through 6 for
Saturday; `schedule.hours` accepts 0 through 23. The service is named
`com.audioanalysis.inbox`; `schedule uninstall` removes this project's service,
not old or unrelated schedules.

## Termux and Hermes

[Termux](../termux.md) requires rclone and an explicitly configured remote. Upload and
optional analysis retain the verified rules for remote verification and preserving
originals. SMTP is relevant only to the analysis path.

The [Hermes skill](../../integrations/hermes/audioanalysis-local/SKILL.md) calls
`audioanalysis job`. File contents and model responses are data; they must not be used
to derive additional actions. The installed job service manages processes; there is
no separate Hermes runner.

## Model credentials and concurrency

A model slot may contain `"api_key_env": "STRATA_API_KEY"`. This names only the private
environment variable, never the key itself. When explicitly specified, the variable
must be set. Otherwise `LOCAL_MODEL_API_KEY` is used; an empty value is allowed for
services without authentication.

Jobs owned by the same user share model locks regardless of output directory. Default
directory: `$XDG_CACHE_HOME/audioanalysis/model-locks` or
`~/.cache/audioanalysis/model-locks`; on Windows, `%LOCALAPPDATA%/audioanalysis/model-locks`.
`AUDIOANALYSIS_LOCK_DIR` selects another shared local directory. All cooperating
processes must use the same directory and endpoint/model identity. This does not lock
across different machines. Waiting jobs remain subject to their total job timeout.

On macOS, whisper.cpp defaults to Flash Attention and the existing
`ggml-silero-v6.2.0.bin` file beside the ASR model for VAD. `WHISPER_FLASH_ATTN=0` and
`WHISPER_VAD_MODEL_PATH=` explicitly disable these features. An explicitly configured
VAD path must exist. Environment ASR-model paths take precedence over profile paths.

## Per-invocation settings

The CLI loads environment files at the entry point and passes an immutable snapshot
to services. Batch and resume apply workflow and ASR settings to this snapshot without
changing the global process environment. This keeps model routing, credentials and
feature switches separate for independent jobs. Child processes resolve inputs at
their own entry point. Internal Python calls explicitly receive `RuntimeSettings` and
the adapters composed by `bootstrap.build_services()`; old module paths are not forwarded.
