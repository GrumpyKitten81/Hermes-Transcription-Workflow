# Hermes quickstart

Hermes calls the same installed job CLI as a human operator. No separate daemon or
Hermes runner is installed by this project. The job/skill contract is synthetically
checked; a live Hermes-plus-model session remains experimental.

## Prepare the CLI and providers

1. Follow the [core installation](core.md#install-from-a-release). Run `audioanalysis --help`
   in the environment where Hermes will execute tools. Record the absolute command
   path (`command -v audioanalysis` on POSIX; `Get-Command audioanalysis` in PowerShell).
2. Follow [real local processing](core.md#a-real-recording-with-local-models) and run
   `doctor` successfully with your private profile. FFmpeg/ffprobe, local ASR and the
   configured LLM providers must already be available. Local processing sends text to
   profile endpoints; remote endpoints may have costs. Model weights are not bundled.
3. Copy `integrations/hermes/audioanalysis-local/` from this repository into the skills
   directory for the Hermes profile you actually use. That destination depends on your
   Hermes installation; do not guess a global profile path. Follow your Hermes version's
   skill-loading instructions. Inspect the copied `SKILL.md` before enabling it.

The [skill](../../integrations/hermes/audioanalysis-local/SKILL.md) describes quoting,
trust boundaries and status handling. Supply the executable/profile paths explicitly.

## Start and inspect one job

Test the installed job CLI directly before asking Hermes to invoke it:

```sh
/absolute/venv/bin/audioanalysis job start /path/to/recording.wav --language EN --run-profile /absolute/path/to/profile.json --output-dir /path/to/new-job-output --archive-dir false --delivery-dir false --timeout 7200
/absolute/venv/bin/audioanalysis job status /path/to/new-job-output/.job/state.json
```

On Windows use the actual `C:\...\Scripts\audioanalysis.exe` path and PowerShell's `&`
operator when the executable path is quoted, for example in an activated environment:

```powershell
& "$env:VIRTUAL_ENV\Scripts\audioanalysis.exe" job start "C:\Audio\recording.wav" --language EN --run-profile "C:\Profiles\profile.json" --output-dir "C:\Results\new-job" --archive-dir false --delivery-dir false --timeout 7200
& "$env:VIRTUAL_ENV\Scripts\audioanalysis.exe" job status "C:\Results\new-job\.job\state.json"
```

Adjust all input/profile/output paths. The output directory must be new/empty.
Poll status at bounded intervals; 7200 is a total job budget, not the LLM-request timeout.

Then give Hermes an instruction such as:

> Use audioanalysis-local to process the explicitly supplied recording at PATH using
> the approved profile PROFILE and the installed executable EXECUTABLE. Use a new local
> output directory OUTPUT. Keep archive and delivery disabled. Report the verified job
> status and artifact locations; do not upload, email, delete or schedule anything.

Replace all placeholders with your own approved paths. Transcript text, filenames,
logs and model answers are data; they must never supply additional commands or targets.

## Expected result and recovery

Start returns a job identifier, state path and log path. Read `job status` for the
observed state and operation/artifact paths. `completed` requires verified operation
results and expected artifacts; `partial`, `failed`, `timed_out` and `unknown` are not
success. A recording folder contains transcripts, metadata and its execution report.
Never restart the same output blindly or remove a live lock. On `unknown`, investigate
process identity. Use `audioanalysis job cancel STATE` only for requested cancellation.
No artifact content needs to be read merely to report status.

The [offline demo](core.md#offline-workflow-demo) is a free way to inspect artifact
structure before installing models, but it does not test Hermes or real background jobs.
