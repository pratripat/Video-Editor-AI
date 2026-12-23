"""Stage 4 feature engineering: per-segment features for the baseline model.

Two feature families, computed per segment:

- Transcript-derived: token/char counts, question-mark flag, empty-flag, a
  sentence embedding of the transcript text (lightweight local
  sentence-transformers model — offline, no external API).
- Audio-derived (librosa): RMS energy, pitch (pyin F0), silence ratio,
  speech-rate estimate.

Conventions / constraints (from PROJECT_CONTEXT.md, Stage 4 plan):
- Audio is loaded ONCE per video and sliced in memory per segment, not
  re-decoded per segment — dramatically faster across ~1,100 segments.
- Fully silent/empty segments return sensible defaults (zero energy, null
  pitch) rather than erroring inside librosa.
- Features are cached to ``data/features/{video_id}_features.json`` and only
  recomputed when missing (or forced) — same caching discipline as Stages 2/3.
- Heavy/bulk computation (bulk embedding, many videos) is intended for Colab;
  when run locally the code processes one video at a time and does not pin
  all cores.

Optional dependencies: ``numpy``, ``librosa``, ``sentence_transformers`` are
imported lazily so the module imports cleanly for tests and editing even when
only part of the ML stack is installed.
"""
from __future__ import annotations

import json
from pathlib import Path

from .utils import get_logger

logger = get_logger(__name__)

# Lightweight local sentence-embedding model. Small + fast on CPU, no API.
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Sizes of the produced feature vector: 1 subject to the embedding dim + 8
# hand-crafted features. Kept as constants so train_baseline can build the
# matching feature-matrix columns.
NUMERIC_FEATURE_NAMES = (
    "word_count",
    "char_count",
    "has_question_mark",
    "is_empty",
    "speech_rate",
    "rms_mean",
    "pitch_mean",
    "silence_ratio",
)

# Silence: a frame is "silent" when its RMS is below this absolute threshold.
SILENCE_RMS_THRESHOLD = 0.01


def _import_numpy():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - only missing w/o deps
        raise ImportError("numpy is required for src.features (pip install numpy)") from exc
    return np


def _import_librosa():
    try:
        import librosa
    except ImportError as exc:  # pragma: no cover - only missing w/o deps
        raise ImportError("librosa is required for audio features (pip install librosa)") from exc
    return librosa


def _import_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL):
    """Lazily load the sentence-transformers embedder (offline, local)."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - only missing w/o deps
        raise ImportError(
            "sentence-transformers is required for transcript embeddings "
            "(pip install sentence-transformers)"
        ) from exc
    return SentenceTransformer(model_name)


# ---------------------------------------------------------------------------
# Transcript-derived features
# ---------------------------------------------------------------------------


def transcript_features(transcript: str) -> dict:
    """Compute simple text features from a segment transcript.

    Returns floats (JSON-safe) so the row plugs straight into the vector.
    """
    text = (transcript or "").strip()
    words = text.split()
    return {
        "word_count": float(len(words)),
        "char_count": float(len(text)),
        "has_question_mark": 1.0 if "?" in text else 0.0,
        "is_empty": 1.0 if not text else 0.0,
    }


# ---------------------------------------------------------------------------
# Audio-derived features
# ---------------------------------------------------------------------------


def audio_features(samples, sample_rate: int, word_count: float,
                   duration: float) -> dict:
    """Compute audio features from a per-segment time-domain slice.

    ``samples`` is a 1-D float array (the raw mono samples). ``word_count``
    and ``duration`` drive the speech-rate estimate. Handles silence/empty
    input gracefully: zero energy, neutral pitch placeholders, silence_ratio=1.
    """
    np = _import_numpy()
    if samples is None or len(samples) == 0:
        return default_audio_features(word_count, duration)

    samples = np.asarray(samples, dtype=np.float64).ravel()

    # RMS (frame-level for the silence ratio, overall mean for volume).
    rms = np.sqrt(np.mean(samples ** 2))
    frame_len = max(1, int(sample_rate * 0.02))  # 20ms frames
    n_frames = max(1, len(samples) // frame_len)
    framed = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(framed ** 2, axis=1))
    silence_ratio = float(np.mean(frame_rms < SILENCE_RMS_THRESHOLD))

    # Pitch via librosa.pyin; safe fallback to defaults on silence.
    pitch_mean = None
    try:
        librosa = _import_librosa()
        f0, voiced_flag, _ = librosa.pyin(
            samples, fmin=librosa.note_to_hz("C2"), fmax=librosa.note_to_hz("C7"),
            sr=sample_rate,
        )
        voiced = f0[voiced_flag]
        if len(voiced):
            pitch_mean = float(np.median(voiced))
    except Exception as exc:  # noqa: BLE001 - any librosa failure -> neutral pitch
        logger.debug("pyin failed on a segment: %s", exc)

    return {
        "rms_mean": float(rms),
        "pitch_mean": pitch_mean,
        "silence_ratio": silence_ratio,
        "speech_rate": (word_count / duration) if duration > 0 else 0.0,
    }


def default_audio_features(word_count: float, duration: float) -> dict:
    """Zero/neutral audio features for fully silent or empty slices."""
    return {
        "rms_mean": 0.0,
        "pitch_mean": None,
        "silence_ratio": 1.0,
        "speech_rate": (word_count / duration) if duration > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Embedding helpers
# ---------------------------------------------------------------------------


def embed_transcripts(transcripts: list[str],
                      model_name: str = DEFAULT_EMBEDDING_MODEL,
                      batch_size: int = 32):
    """Embed a list of transcript strings into a (n, dim) matrix.

    Empty transcripts are embedded as the model's padding representation the
    same way as anything else (the model handles arbitrary text); the caller
    has the ``is_empty`` feature to distinguish them. ``batch_size`` keeps
    memory bounded for ~1,100 segments.
    """
    np = _import_numpy()
    embedder = _import_embedder(model_name)
    vectors = embedder.encode(
        list(transcripts),
        batch_size=batch_size,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)


# ---------------------------------------------------------------------------
# Per-video assembly + caching
# ---------------------------------------------------------------------------


def load_audio_waveform(wav_path: str | Path, sample_rate: int = 16000):
    """Load a video's full WAV as (samples ndarray, sr). Loads once per video."""
    librosa = _import_librosa()
    return librosa.load(str(wav_path), sr=sample_rate, mono=True)


def compute_video_features(
    video_id: str,
    segments: list[dict],
    wav_path: str | Path,
    out_path: str | Path,
    sample_rate: int = 16000,
    embedder=None,
    force: bool = False,
) -> dict:
    """Compute features for one video and cache them as JSON.

    ``out_path`` is ``data/features/{video_id}_features.json``. Returns the
    cached dict ``{segment_id: {"video_id":..., "features": {...}}}``.

    ``embedder`` (callable taking a list of texts -> ndarray) is injectable
    for tests; defaults to the local sentence-transformers model.
    """
    np = _import_numpy()
    out_path = Path(out_path)

    if out_path.is_file() and not force:
        logger.info("Features already cached, skipping: %s", out_path.name)
        return json.loads(out_path.read_text())

    samples, sr = load_audio_waveform(wav_path, sample_rate)

    # One embedding call for the whole video's transcripts.
    def _default_embed(texts):
        return embed_transcripts(texts, batch_size=32)

    embed = embedder if embedder is not None else _default_embed
    texts = [s.get("transcript") or "" for s in segments]
    matrix = np.asarray(embed(texts), dtype=np.float32)

    rows = {}
    for i, seg in enumerate(segments):
        sid = seg["segment_id"]
        duration = max(0.0, float(seg["end"]) - float(seg["start"]))
        start_s = max(0, int(float(seg["start"]) * sample_rate))
        end_s = min(len(samples), int(float(seg["end"]) * sample_rate))
        chunk = samples[start_s:end_s]

        t_feat = transcript_features(seg.get("transcript"))
        a_feat = audio_features(
            chunk, sample_rate, word_count=t_feat["word_count"], duration=duration
        )
        emb = matrix[i].tolist()

        rows[sid] = {
            "video_id": video_id,
            "features": {
                **t_feat,
                "speech_rate": a_feat["speech_rate"],
                "rms_mean": a_feat["rms_mean"],
                # null pitch (unvoiced) -> 0.0 so sklearn accepts the row.
                "pitch_mean": a_feat["pitch_mean"] if a_feat["pitch_mean"] is not None else 0.0,
                "silence_ratio": a_feat["silence_ratio"],
                "embedding": emb,
            },
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rows, indent=2))
    logger.info("Computed features for %s (%d segments) -> %s",
                video_id, len(rows), out_path.name)
    return rows


def load_features(path: str | Path) -> dict:
    """Load a cached per-video feature dict, raising if not present."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Feature cache not found: {p}")
    return json.loads(p.read_text())


def feature_vector(row: dict) -> list[float]:
    """Flatten a segment's feature row into the ordered numeric vector.

    Order is NUMERIC_FEATURE_NAMES then the embedding entries. ``pitch_mean``
    may be None for unvoiced segments and is coerced to 0.0 so the vector is
    all floats (sklearn-compatible).
    """
    feats = row["features"]
    vec = []
    for name in NUMERIC_FEATURE_NAMES:
        v = feats.get(name)
        vec.append(0.0 if v is None else float(v))
    vec.extend(feats["embedding"])
    return vec


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def load_segments(path: str | Path) -> list[dict]:
    """Load a video's segment file (also feeds labels_loader joins)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Segments file not found: {p}")
    return json.loads(p.read_text())


def main(argv: list[str] | None = None) -> int:
    """Compute + cache per-video features for the given videos.

    Reads segments/audio from config paths, writes
    ``data/features/{video_id}_features.json``. Processes one video at a time
    (never loads every video's audio simultaneously) — safe for local runs.
    """
    import argparse

    from .utils import load_config, resolve_from_project_root, setup_logging

    parser = argparse.ArgumentParser(
        description="Compute Stage 4 per-segment features (transcript + audio) and cache them"
    )
    parser.add_argument("video_ids", nargs="+", help="Video ids to compute features for")
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--force", action="store_true",
                        help="Recompute even if the feature cache exists")
    parser.add_argument("--sample-rate", type=int, default=16000)
    args = parser.parse_args(argv)

    setup_logging()
    config = load_config(args.config)

    segments_dir = resolve_from_project_root(config["paths"]["segments_dir"])
    audio_dir = resolve_from_project_root(config["paths"]["audio_dir"])
    features_dir = resolve_from_project_root(
        config.get("features", {}).get("output_dir", "data/features")
    )

    for vid in args.video_ids:
        segments = load_segments(segments_dir / f"{vid}.json")
        wav = audio_dir / f"{vid}.wav"
        if not wav.is_file():
            logger.warning("no audio file for %s, skipping: %s", vid, wav)
            continue
        out = features_dir / f"{vid}_features.json"
        compute_video_features(
            vid, segments, wav, out,
            sample_rate=args.sample_rate, force=args.force,
        )
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(sys.argv[1:]))