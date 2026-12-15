"""Run inside the installed environment, never importing checkout modules."""

import json
import os
import subprocess
import sys
import sysconfig
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import audioanalysis
import audioanalysis.adapters.asr.transcription as asr_transcription
import audioanalysis.adapters.llm.routing as llm_routing
import audioanalysis.infrastructure.ffmpeg as infrastructure_ffmpeg
from audioanalysis.adapters.asr import whisper_cpp as local_transcriber
from audioanalysis.adapters.llm import completion as local_llm
from audioanalysis.application import batch as workflow
from audioanalysis.application import pipeline
from audioanalysis.bootstrap import build_services
from audioanalysis.cli import main as cli_main
from audioanalysis.cli import transcribe as main
from audioanalysis.config.environment import capture_settings
from audioanalysis.config.profiles import load_run_profile
from audioanalysis.core.transcript import ContextClassification
from audioanalysis.infrastructure import http as openai_rest

root = Path(audioanalysis.__file__).resolve().parent
assert Path(sys.argv[1]).resolve() in root.parents
resources = root / "prompts"
json_files = list(resources.glob("*.json"))
assert len(json_files) == 14
for path in json_files:
    json.loads(path.read_text(encoding="utf-8"))
for path in resources.glob("run_profile*.json"):
    load_run_profile(path, settings=capture_settings())
audio = Path("sample.wav")
audio.write_bytes(b"synthetic")
response = [
    {
        "text": "A short synthetic recording.",
        "chunk_index": 0,
        "chunk_name": "chunk.wav",
        "chunk_path": "chunk.wav",
    }
]
# Label inference also uses an LLM; isolate it and reject every unexpected HTTP request.
local_llm.complete_text = Mock(return_value="synthetic-recording")
openai_rest.urlopen = Mock(side_effect=AssertionError("Unexpected network in package smoke"))
with (
    patch.object(main, "configure_ffmpeg", return_value=True),
    patch.object(main, "resolve_transcription_backend", return_value="local"),
    patch.object(main, "transcribe_audio", return_value=response),
):
    assert (
        main.main(
            [str(audio), "EN", "--output-dir", "smoke-output"],
            settings=capture_settings(),
            services=build_services(),
        )
        == 0
    )
assert list(Path("smoke-output").rglob("transcript.txt"))
assert list(Path("smoke-output").rglob("*.json"))

# Exercise the installed pipeline and its real artifact writers with controlled backends.


def correct(_path, **kwargs):
    cleaned = kwargs["cleaned_path"]
    cleaned.write_text("A short synthetic recording.", encoding="utf-8")
    return SimpleNamespace(
        cleaned_path=cleaned,
        classification=ContextClassification(
            context_id="privat", label="Private", is_failure=False
        ),
    )


with (
    patch.dict(
        os.environ,
        {
            "PIPELINE_FOLDER_CLASSIFICATION_ENABLED": "false",
            "PIPELINE_TAGGING_ENABLED": "false",
            "PIPELINE_TOPIC_CLASSIFICATION_ENABLED": "false",
        },
    ),
    patch.object(local_transcriber, "resolve_whisper_model", return_value=Path("model.bin")),
    patch.object(infrastructure_ffmpeg, "configure_ffmpeg", return_value=True),
    patch.object(workflow, "validate_asr", return_value=None),
    patch.object(
        llm_routing.ProfileModelRouter,
        "preflight_steps",
        return_value={},
    ),
    patch.object(
        llm_routing.ProfileModelRouter,
        "model_for_step",
        return_value=None,
    ),
    patch.object(asr_transcription, "transcribe_audio", return_value=response),
    patch.object(pipeline, "correct_transcript_file", side_effect=correct),
):
    assert (
        cli_main(
            ["run", *[str(audio), "--language", "EN", "--output-dir", "pipeline-output"]],
            settings=capture_settings(),
        )
        == 0
    )
runs = list(Path("pipeline-output").rglob("meta.json"))
assert len(runs) == 1
assert (runs[0].parent / "execution_report.json").is_file()
assert (runs[0].parent / "transcript.txt").is_file()
bin_dir = Path(sysconfig.get_path("scripts"))
suffix = ".exe" if sys.platform == "win32" else ""
subprocess.run(
    [
        str(bin_dir / ("audioanalysis" + suffix)),
        "delivery",
        "--per-recording",
        "--output-dir",
        "pipeline-output",
        "--archive-dir",
        "archive",
    ],
    check=True,
)
subprocess.run(
    [str(bin_dir / ("audioanalysis" + suffix)), "index", "--archive-dir", "archive"], check=True
)
for command in (
    "transcribe",
    "run",
    "doctor",
    "resume",
    "tag",
    "delivery",
    "index",
    "archive",
    "output",
    "watch",
    "job",
    "inbox",
    "schedule",
):
    subprocess.run(
        [str(bin_dir / ("audioanalysis" + suffix)), command, "--help"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
assert list(Path("archive").rglob("*.zip"))
assert Path("archive/transcripts_index.jsonl").read_text().strip()
