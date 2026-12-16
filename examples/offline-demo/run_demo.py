"""Offline workflow harness: generated tone audio and explicit synthetic service adapters."""

import argparse
import json
import math
import struct
import wave
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

from audioanalysis.bootstrap import build_services
from audioanalysis.cli import main as cli_main
from audioanalysis.core.settings import RuntimeSettings

TEXT = (
    "Alex and Sam discuss a fictional task portal. The portal must filter tasks by priority. "
    "Sam will draft a synthetic example by Friday. Alex will review the example on Monday. "
    "No customer data is used. The team keeps the original files and checks the result "
    "before delivery."
)
ANALYSIS = (
    "# Synthetic task portal\n\n"
    "- The portal must filter tasks by priority.\n"
    "- Sam: draft the example by Friday.\n"
    "- Alex: review it on Monday.\n\n"
    "# Management Summary\n\n"
    "Controlled fixture output; no real model has analyzed this audio.\n"
)


class FixtureRouter:
    def __init__(self, profile):
        self.profile = profile
        self.models_used = {}

    def model_for_step(self, step):
        model = self.profile.model_for_step(step)
        self.models_used[step] = model.to_meta_dict()
        return model

    def preflight_steps(self, steps):
        return {step: self.model_for_step(step) for step in steps}

    def ready_slots(self):
        return dict(self.profile.models)


def run(output):
    # Never read real inputs, process .env settings or reuse a previous result directory.
    print("OFFLINE FIXTURE DEMO: generated tone and predetermined text; no model inference.")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    audio = output / "synthetic-tone.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        stream.writeframes(
            b"".join(
                struct.pack("<h", int(1000 * math.sin(2 * math.pi * 440 * i / 8000)))
                for i in range(8000)
            )
        )
    model_fixture = output / "synthetic-model.fixture"
    model_fixture.write_text("Synthetic metadata placeholder; not model weights.\n")
    profile = output / "fixture-profile.json"
    profile.write_text(
        json.dumps(
            {
                "version": 1,
                "asr": {"engine": "whisper_cpp"},
                "provider": "openai_compatible",
                "models": {
                    "fixture": {
                        "model": "synthetic-llm-v1",
                        "base_url": "http://127.0.0.1:9/v1",
                        "min_context_length": 8192,
                        "max_tokens": 2048,
                    }
                },
                "steps": {
                    step: "fixture"
                    for step in [
                        "classify_context",
                        "infer_label",
                        "correct_transcript",
                        "analyze_transcript",
                        "repair_llm_json",
                    ]
                },
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def complete(_system, _user, *, operation, **kwargs):
        calls.append(operation)
        responses = {
            "infer_recording_label": "demo-planung",
            "classify_context": "geschaeftlich_softdev",
            "correct_transcript": TEXT,
            "analyze_transcript": ANALYSIS,
        }
        if operation not in responses:
            raise RuntimeError(f"Unexpected fixture operation: {operation}")
        return responses[operation]

    def unavailable(*args, **kwargs):
        raise RuntimeError("Network/model calls are unavailable in the offline demo")

    services = build_services()
    services = replace(
        services,
        audio=replace(
            services.audio,
            configure_ffmpeg=lambda *a, **k: True,
            resolve_whisper_cli=lambda **k: audio,
            resolve_whisper_model=lambda **k: model_fixture,
            transcribe_audio=lambda **k: [
                {
                    "text": TEXT,
                    "language": "en",
                    "chunk_index": 0,
                    "chunk_name": audio.name,
                    "chunk_path": str(audio),
                }
            ],
        ),
        text=replace(
            services.text,
            create_router=lambda p, **k: FixtureRouter(p),
            complete_text=complete,
            complete_json=unavailable,
            create_response=unavailable,
        ),
    )
    settings = RuntimeSettings(
        {
            "PIPELINE_FOLDER_CLASSIFICATION_ENABLED": "false",
            "WHISPER_MODEL_PATH": str(model_fixture),
        }
    )
    command = [
        "run",
        str(audio),
        "--language",
        "EN",
        "--output-dir",
        str(output / "results"),
        "--run-profile",
        str(profile),
        "--archive-dir",
        "false",
        "--delivery-dir",
        "false",
        "--analysis",
        "--no-tagging",
        "--no-topic-classification",
        "--no-requirements",
    ]
    if cli_main(command, settings=settings, services=services) != 0:
        raise RuntimeError("Offline workflow failed; generated files are preserved for inspection")
    reports = list((output / "results").rglob("execution_report.json"))
    if len(reports) != 1:
        raise RuntimeError("Expected one recording execution report")
    recording = reports[0].parent
    assert json.loads(reports[0].read_text())["status"] == "ok"
    assert json.loads((recording / "transcript.json").read_text())["asr_model"] == str(
        model_fixture
    )
    assert (recording / "analysis.md").read_text().strip() == ANALYSIS.strip()
    assert " ".join((recording / "transcript_bereinigt.txt").read_text().split()) == TEXT
    assert list((output / "results").glob("delivery_*.zip"))
    manifest = {
        "audioanalysis_version": version("audioanalysis"),
        "backend": "synthetic service adapters (no ASR/LLM inference)",
        "model": "synthetic-llm-v1 (fixture identifier, not model weights)",
        "input": "One second of generated 440 Hz tone; contains no speech",
        "status": "ok",
        "operations": calls,
        "artifacts": sorted(p.name for p in recording.iterdir() if p.is_file()),
        "recording_directory": str(recording),
    }
    (output / "demo-result.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="New directory, never reused"
    )
    run(parser.parse_args().output_dir)
