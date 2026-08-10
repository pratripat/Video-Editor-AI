"""Audio extraction via FFmpeg.

Output is deliberately mono / 16 kHz / WAV — the exact format Whisper
(Stage 2) expects, so no re-encoding is needed later. A quick WAV-header
verification runs after extraction so a misconfigured ffmpeg can't
silently produce a wrong-format file.
"""
from __future__ import annotations

import shutil
import subprocess
import wave
from pathlib import Path

from .ingest import probe_video_file
from .utils import get_logger

logger = get_logger(__name__)


class AudioExtractionError(RuntimeError):
    """Raised when audio cannot be extracted."""


class NoAudioTrackError(AudioExtractionError):
    """Raised when the video contains no audio track to extract."""


def has_audio_track(video_path: str | Path) -> bool:
    """Return True if the video has at least one audio stream."""
    probe = probe_video_file(video_path)
    return any(s.get("codec_type") == "audio" for s in probe.get("streams", []))


def verify_wav(path: str | Path, sample_rate: int = 16000, channels: int = 1) -> bool:
    """Confirm the WAV header really is {channels}-ch @ {sample_rate} Hz."""
    path = Path(path)
    try:
        with wave.open(str(path), "rb") as wf:
            actual_sr, actual_ch = wf.getframerate(), wf.getnchannels()
    except (wave.Error, OSError) as exc:
        raise AudioExtractionError(f"{path} is not a readable WAV: {exc}") from exc
    if actual_sr != sample_rate or actual_ch != channels:
        raise AudioExtractionError(
            f"WAV at {path} is {actual_ch}-channel @ {actual_sr} Hz; "
            f"expected {channels}-channel @ {sample_rate} Hz"
        )
    return True


def extract_audio(
    video_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
    channels: int = 1,
) -> Path:
    """Extract a mono {sample_rate} Hz WAV from a video using ffmpeg.

    Raises NoAudioTrackError for videos without an audio track (a clear
    error, not a crash) and AudioExtractionError on any ffmpeg failure.
    """
    video = Path(video_path)
    if not video.is_file():
        raise AudioExtractionError(f"Video file not found: {video}")
    if not has_audio_track(video):
        raise NoAudioTrackError(
            f"'{video.name}' has no audio track — nothing to extract."
        )

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise AudioExtractionError("ffmpeg not found on PATH — is FFmpeg installed?")

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg,
        "-y",
        "-i", str(video),
        "-vn",
        "-ac", str(channels),
        "-ar", str(sample_rate),
        "-acodec", "pcm_s16le",
        "-f", "wav",
        str(output),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except OSError as exc:
        raise AudioExtractionError(f"Failed to run ffmpeg: {exc}") from exc

    if proc.returncode != 0:
        detail = proc.stderr.strip() or "unknown error"
        raise AudioExtractionError(
            f"ffmpeg failed extracting audio from {video.name}: {detail}"
        )

    if not output.is_file() or output.stat().st_size == 0:
        raise AudioExtractionError(f"ffmpeg produced no output at {output}")

    verify_wav(output, sample_rate=sample_rate, channels=channels)
    logger.info(
        "Extracted audio -> %s (%d Hz, %d ch, %.1f MB)",
        output, sample_rate, channels, output.stat().st_size / (1024 * 1024),
    )
    return output
