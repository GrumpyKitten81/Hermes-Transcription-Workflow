# Core quickstart

Start with the offline demo to inspect real workflow artifacts without installing models,
providing recordings or paying a provider. Then configure a real backend if needed.

## Install from a release

Use Python 3.10+ (Python 3.12 recommended). Download the wheel and `SHA256SUMS` from
[v0.1.0](https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow/releases/tag/v0.1.0).
Verify the wheel hash against `SHA256SUMS` with `sha256sum` (Linux), `shasum -a 256`
(macOS), or `Get-FileHash -Algorithm SHA256` (PowerShell).

Create and activate an environment:

```sh
python -m venv .venv
# macOS/Linux:
. .venv/bin/activate
# Windows PowerShell, instead of the previous line:
# .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade "pip>=26.2"
python -m pip install /path/to/audioanalysis-0.1.0-py3-none-any.whl
audioanalysis --help
```

Replace `/path/to/…` with the downloaded file. On Windows, use a quoted Windows path.
If PowerShell activation is restricted, use `.venv\Scripts\python.exe` and
`.venv\Scripts\audioanalysis.exe` directly; no policy change is required.

For a checkout install, clone this public repository and run `python -m pip install .`
in the activated environment. Development uses Poetry; see [Contributing](../../CONTRIBUTING.md).

## Offline workflow demo

Clone the public repository for the demo source (the wheel contains the CLI, not examples):

```sh
git clone https://github.com/GrumpyKitten81/Hermes-Transcription-Workflow.git
cd Hermes-Transcription-Workflow
python examples/offline-demo/run_demo.py --output-dir ../hermes-demo-output
```

Choose a new directory each time. This invokes the installed CLI entry point with
explicit synthetic service adapters. It generates a one-second tone WAV and feeds
fictional text through correction, analysis, artifact writing and local delivery.
The tone contains no speech; its transcript and analysis are predetermined fixtures.
No API key, model weights, provider service or paid request is used. FFmpeg is not
required for this controlled harness; a best-effort duration probe may use ffprobe
if it is installed. This does not benchmark ASR, LLM accuracy or hardware.

Expected final summary in `demo-result.json`:

```json
{
  "audioanalysis_version": "0.1.0",
  "backend": "synthetic service adapters (no ASR/LLM inference)",
  "model": "synthetic-llm-v1 (fixture identifier, not model weights)",
  "status": "ok"
}
```

The full manifest also records operations, filenames and the actual recording directory.
Look there for `transcript.txt`, `transcript_bereinigt.txt`, `analysis.md`, `meta.json`
and `execution_report.json`. A `results/delivery_*.zip` contains the local batch output.
The analysis includes the fictional portal requirement and Sam/Alex's agreed tasks.
Identifiers, timestamps and ZIP names vary; check status and contents, not exact paths.
See [demo provenance and reference run](../../examples/offline-demo/README.md).

## A real recording with local models

This path requires FFmpeg/ffprobe, whisper.cpp plus model weights and a running
OpenAI-compatible LLM service. It has not been accepted on every target device; see
[the support matrix](../support.md). Local services use your CPU/GPU, disk and power;
remote/cloud services may charge and receive your audio or text.

Use the [platform setup instructions](../release/configuration-data-flows.md#desktop).
Set `WHISPER_CLI_PATH` and `WHISPER_MODEL_PATH` explicitly. Copy a suitable run profile
from `src/audioanalysis/prompts/` to a private file and set its model names/endpoints to
models actually loaded in your service. Defaults: macOS Strata `8080`, Windows LM Link
`1234`, Linux LM Studio `12400`. Optional MLX on Apple Silicon needs Python 3.11+.
Do not use a Windows ASR path on macOS/Linux.

```sh
audioanalysis doctor --run-profile /absolute/path/to/profile.json
audioanalysis run /path/to/recording.wav --language EN --run-profile /absolute/path/to/profile.json --output-dir /path/to/new-results --archive-dir false --delivery-dir false
```

Use an absolute profile path and an audio file you may process. Configure credentials
privately as required by the selected endpoint. `doctor` checks readiness; it does not
install services. Inspect `.operations/*.json`, the recording's `execution_report.json`
and corrected transcript. A zero exit or a plausible-looking model answer alone does
not establish that every spoken detail survived. Keep the original recording.

## Cloud transcription only

With FFmpeg/ffprobe and `OPENAI_API_KEY` set privately:

```sh
audioanalysis transcribe /path/to/recording.wav EN --backend cloud --output-dir /path/to/new-transcripts
```

This sends audio to OpenAI and may incur charges. It transcribes without running the
full local correction/analysis pipeline. Use DE, EN or ES; cloud AUTO is not supported.
Metadata folder-label inference can also consult a configured local LLM, with a fallback
if unavailable. Never place API keys in commands, public issues or copied log excerpts.

Troubleshooting: check `audioanalysis --help`, [configuration precedence and artifacts](../release/cli-artifacts.md)
and [data flows](../release/configuration-data-flows.md). Use a new demo output path
instead of deleting locks or overwriting results.
