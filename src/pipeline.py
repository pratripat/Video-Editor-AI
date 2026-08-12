"""End-to-end pipeline: ingest -> audio extraction -> segmentation -> (optional) transcription + alignment.

Stage 1 steps (ingest/audio/segments) run by default with no GPU needed.
Pass ``transcribe=True`` (or the ``--transcribe`` flag) to additionally run
Whisper transcription and align it onto the fixed-interval segments (Stage 2).

Runnable as a plain script (``python -m src.pipeline <video>``) and
importable so the same call works inside a Colab cell:

    from src.pipeline import run_pipeline
    summary = run_pipeline("path/to/video.mp4", transcribe=True)
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from . import align, audio_extract, ingest, segment
from .transcribe import TranscriptionError, transcribe as run_transcription
from .utils import (
    DEFAULT_CONFIG_PATH,
    PROJECT_ROOT,
    ensure_dir,
    get_logger,
    load_config,
    resolve_from_project_root,
    setup_logging,
)

logger = get_logger(__name__)


def run_pipeline(
    video_path: str | Path,
    config: dict | None = None,
    transcribe: bool = False,
    force_transcribe: bool = False,
) -> dict:
    """Run Stage 1 (ingest -> audio -> segments) and optionally Stage 2.

    Returns a JSON-serializable summary dict with metadata, output paths,
    and segment count. Raises the module-specific errors on failure.
    """
    config = config or load_config()

    metadata = ingest.ingest(video_path)

    segment_length = float(config["segment_length_seconds"])
    audio_cfg = config.get("audio", {})
    sample_rate = int(audio_cfg.get("sample_rate", 16000))
    channels = int(audio_cfg.get("channels", 1))

    audio_dir = ensure_dir(resolve_from_project_root(config["paths"]["audio_dir"]))
    segments_dir = ensure_dir(resolve_from_project_root(config["paths"]["segments_dir"]))

    audio_path = audio_extract.extract_audio(
        metadata.file_path,
        audio_dir / f"{metadata.video_id}.wav",
        sample_rate=sample_rate,
        channels=channels,
    )

    segments = segment.build_segments(metadata.video_id, metadata.duration, segment_length)
    segment.validate_segments(segments, metadata.duration)
    segments_path = segment.write_segments(
        segments, segments_dir / f"{metadata.video_id}.json"
    )

    summary = {
        "video_id": metadata.video_id,
        "metadata": {
            "duration_seconds": metadata.duration,
            "fps": metadata.fps,
            "width": metadata.width,
            "height": metadata.height,
            "codec": metadata.codec,
            "file_size_bytes": metadata.file_size,
        },
        "segment_length_seconds": segment_length,
        "num_segments": len(segments),
        "audio_path": str(audio_path),
        "segments_path": str(segments_path),
    }

    if transcribe:
        transcript_dir = ensure_dir(
            resolve_from_project_root(config["paths"]["transcript_output_dir"])
        )
        transcript_path = run_transcription(
            audio_path,
            model_size=config.get("whisper_model_size", "small"),
            language=config.get("whisper_language"),
            output_dir=transcript_dir,
            force=force_transcribe,
        )
        align.enrich_video(metadata.video_id, segments_path, transcript_path)
        summary["transcript_path"] = str(transcript_path)
        summary["transcribed"] = True

    logger.info(
        "Pipeline complete: %s -> %d segments @ %.1fs each",
        metadata.video_id, len(segments), segment_length,
    )
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="video -> metadata + audio + segments (+ optional transcription)"
    )
    parser.add_argument("video", help="Path to the raw video file")
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to config.yaml (default: configs/config.yaml)",
    )
    parser.add_argument(
        "--transcribe",
        action="store_true",
        help="Also run Whisper transcription + align onto segments (Stage 2)",
    )
    parser.add_argument(
        "--force-transcribe",
        action="store_true",
        help="Re-run transcription even if a cached raw transcript exists",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable debug logging"
    )
    args = parser.parse_args(argv)

    setup_logging(logging.DEBUG if args.verbose else logging.INFO)
    try:
        summary = run_pipeline(
            args.video,
            load_config(args.config),
            transcribe=args.transcribe,
            force_transcribe=args.force_transcribe,
        )
    except (ingest.VideoError, audio_extract.AudioExtractionError,
            TranscriptionError) as exc:
        logger.error("%s", exc)
        raise SystemExit(1)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

