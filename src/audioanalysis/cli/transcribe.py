"""
CLI entry point for the Hermes-Transcription-Workflow transcription tool.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Optional

from audioanalysis.adapters.asr.transcription import transcribe_audio
from audioanalysis.adapters.storage.identity import create_transcript_id
from audioanalysis.adapters.storage.layout import RunOutputLayout
from audioanalysis.adapters.storage.transcripts import save_transcription
from audioanalysis.config.environment import capture_settings
from audioanalysis.core.audio import resolve_transcription_backend
from audioanalysis.core.ports import DEFAULT_SERVICES, Services
from audioanalysis.core.settings import DEFAULT_SETTINGS, RuntimeSettings
from audioanalysis.infrastructure.ffmpeg import configure_ffmpeg, parse_time_to_seconds
from audioanalysis.processing.labeling import resolve_recording_label


def build_parser(*, settings: RuntimeSettings = DEFAULT_SETTINGS) -> argparse.ArgumentParser:
    default_output = settings.get("OUTPUT_DIR", "./output")
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe audio files using OpenAI gpt-4o-transcribe with automatic chunking."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  audioanalysis transcribe ./audio.mp3 EN
  audioanalysis transcribe "C:\\path\\to\\file.mp3" DE --start-time 00:01:30 --end-time 00:05:00
  audioanalysis transcribe ./spanish-note.m4a ES""",
    )

    parser.add_argument("audio_path", type=str, help="Path to the audio file to transcribe.")
    parser.add_argument(
        "language",
        type=str,
        choices=["EN", "DE", "ES", "AUTO", "en", "de", "es", "auto"],
        help="Language of the audio (EN, DE, ES, or AUTO for local whisper detection).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=default_output,
        help=f"Output directory for transcription files (default: {default_output}).",
    )
    parser.add_argument(
        "--start-time",
        type=str,
        default=None,
        help="Start time for transcription (format: HH:MM:SS, MM:SS, or seconds).",
    )
    parser.add_argument(
        "--end-time",
        type=str,
        default=None,
        help="End time for transcription (format: HH:MM:SS, MM:SS, or seconds).",
    )
    parser.add_argument("--backend", choices=["cloud", "local"])
    parser.add_argument("--asr-engine", choices=["whisper_cpp", "mlx_whisper"])
    return parser


def main(
    argv: Optional[list[str]] = None,
    *,
    settings: RuntimeSettings | None = None,
    services: Services = DEFAULT_SERVICES,
) -> int:
    if settings is None:
        settings = capture_settings()
    parser = build_parser(settings=settings)
    argv = argv if argv is not None else sys.argv[1:]
    if not argv:
        parser.print_help()
        return 0

    args = parser.parse_args(argv)

    if args.backend:
        settings = settings.with_values({"TRANSCRIPTION_BACKEND": args.backend})
    if args.asr_engine:
        settings = settings.with_values({"LOCAL_ASR_ENGINE": args.asr_engine})
    audio_path = Path(args.audio_path)
    if not audio_path.is_file():
        print(f"Error: Audio file not found: {audio_path}", file=sys.stderr)
        return 1

    try:
        start_time = parse_time_to_seconds(args.start_time) if args.start_time else None
        end_time = parse_time_to_seconds(args.end_time) if args.end_time else None
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    ffmpeg_dir = configure_ffmpeg(settings.get("FFMPEG_PATH"))
    if not ffmpeg_dir:
        print("Warning: FFmpeg not found. Set FFMPEG_PATH or ensure ffmpeg is on PATH.")

    output_dir = Path(args.output_dir)

    try:
        backend = resolve_transcription_backend(settings=settings)
        api_key = settings.get("OPENAI_API_KEY") if backend == "cloud" else None
        if backend == "cloud" and not api_key:
            raise ValueError(
                "OPENAI_API_KEY is required for cloud transcription; set it in the environment."
            )
        print(f"Preflight: output={output_dir.resolve()} transcription={backend}")
        layout = RunOutputLayout.for_audio(output_dir, audio_path, language=args.language.upper())
        transcription = transcribe_audio(
            audio_path=audio_path,
            language=args.language.upper(),
            output_dir=layout.cache_dir,
            start_time=start_time,
            end_time=end_time,
            api_key=api_key,
            layout=layout,
            fail_fast=True,
            settings=settings,
        )
        saved = save_transcription(
            transcription,
            audio_path,
            args.language.upper(),
            output_dir,
            layout=layout,
            settings=settings,
        )
        transcript_id, tid_path = create_transcript_id(
            audio_path,
            saved["timestamp"],
            run_dir=layout.run_dir,
        )
        transcript_text = saved["text_path"].read_text(encoding="utf-8")
        purpose_label = resolve_recording_label(
            transcript_text, audio_path, settings=settings, services=services
        )
        layout = layout.finalize_recording_folder(purpose_label)
        print(f"Transcript ID: {transcript_id} ({tid_path.name})")
        print(f"Output folder: {layout.run_dir}")
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f"Transcription failed: {exc}", file=sys.stderr)
        return 1

    print("Transcription completed successfully!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
