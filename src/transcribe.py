"""Speech transcription via faster-whisper.

Uses faster-whisper rather than openai-whisper: it's built on CTranslate2,
giving faster inference and lower memory on both CPU (int8) and Colab GPU —
important since transcription is the most expensive step in this pipeline.
It also exposes word-level timestamps via ``word_timestamps=True``.

The raw Whisper output (native segments + words, untouched) is cached to
``data/transcripts/{video_id}_raw.json`` and is the single source of truth
for alignment and later stages. If it already exists we skip re-transcription
unless ``force=True`` — never waste compute re-running the model silently.
"""
from __future__ import annotations

import json
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)

try:  # import kept lazy-tolerant so the module is importable in tests w/o the dep
    from faster_whisper import WhisperModel
except ImportError:  # pragma: no cover - only reached when deps aren't installed
    WhisperModel = None


class TranscriptionError(RuntimeError):
    """Raised when transcription fails or cannot run."""


def _serialize(info, video_id: str, model_size: str, segments) -> dict:
    """Convert faster-whisper's generator output into a plain JSON-serializable dict.

    ``segments`` is a generator, so this materializes and fully consumes it.
    Word objects are flattened to plain dicts. Text is stored untouched
    (Whisper's output often has leading spaces — keep it as-is).
    """
    seg_list = []
    for i, seg in enumerate(segments):
        words = None
        if seg.words:
            words = [
                {"word": w.word, "start": w.start, "end": w.end}
                for w in seg.words
            ]
        seg_list.append(
            {"id": i, "start": seg.start, "end": seg.end, "text": seg.text,
             "words": words}
        )
    return {
        "video_id": video_id,
        "model_size": model_size,
        "language": info.language,
        "audio_duration": info.duration,
        "segments": seg_list,
    }


def transcribe(
    audio_path: str | Path,
    model_size: str = "small",
    language: str = "en",
    output_dir: str | Path | None = None,
    force: bool = False,
    device: str = "auto",
    compute_type: str = "auto",
) -> Path:
    """Transcribe a WAV to ``data/transcripts/{video_id}_raw.json``.

    Skips (and returns the existing path) if the raw transcript already
    exists, unless ``force=True``. ``video_id`` is derived from the audio
    filename stem (matches Stage 1's ``data/audio/{video_id}.wav``).
    """
    if WhisperModel is None:  # pragma: no cover
        raise TranscriptionError(
            "faster-whisper not installed — run: pip install faster-whisper"
        )

    audio = Path(audio_path)
    if not audio.is_file():
        raise TranscriptionError(f"Audio file not found: {audio}")
    video_id = audio.stem

    out_dir = Path(output_dir) if output_dir else Path("data/transcripts")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_id}_raw.json"

    if out_path.is_file() and not force:
        logger.info(
            "Raw transcript already exists, skipping transcription: %s "
            "(use force=True to re-run)", out_path,
        )
        return out_path

    logger.info(
        "Transcribing %s with %s model (language=%s, device=%s) — this can take a while...",
        audio.name, model_size, language, device,
    )
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    segments, info = model.transcribe(
        str(audio), language=language, word_timestamps=True
    )
    raw = _serialize(info, video_id, model_size, segments)

    with open(out_path, "w") as f:
        json.dump(raw, f, indent=2)
    n_words = sum(
        len(s.get("words") or []) for s in raw["segments"]
    )
    logger.info(
        "Transcribed %s: %d whisper segments, %d words -> %s",
        video_id, len(raw["segments"]), n_words, out_path,
    )
    return out_path
