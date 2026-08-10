# Project Context — AI-Powered YouTube Video Editor

**Purpose of this file:** This is a living context document for AI coding agents working on this repo. Read this fully before writing any code. It explains the end goal, architecture, and — critically — what NOT to build yet. Update the "Current Status" section at the end of each work session.

---

## What This Project Is

An ML-heavy system that takes a long/raw video recording and automatically produces a high-quality first-pass YouTube edit. The owner (a CS student building an ML/AI engineering portfolio) will eventually use this to edit his own YouTube videos, so the system is designed to learn from real human editing decisions over time.

**This is explicitly an ML project first, an application second.** The point is to build and understand real machine learning components — multimodal feature extraction, temporal modeling, segment scoring — not to wrap an LLM API and call it a day. Do not shortcut ML components with a single LLM call unless a stage explicitly says to use a pretrained model as a frozen feature extractor.

## End-State Vision

Given an instruction like:

> "Turn this 2-hour recording into an 8-minute high-energy YouTube video. Remove dead air, keep interesting technical explanations, emphasize surprising moments, add captions, use relevant B-roll, and create a strong hook."

...the system analyzes video, audio, and transcript; scores segments for "interestingness"; detects dead air with context-awareness (not just silence-stripping); generates captions, zooms, and B-roll suggestions; and produces an editable first-pass edit via FFmpeg. The user reviews and adjusts rather than trusting the output blindly.

## Full Pipeline (target, not MVP)

```
RAW VIDEO
→ Audio/Video preprocessing
→ Speech transcription
→ Video segmentation
→ Multimodal feature extraction (audio / text / video)
→ Temporal understanding (Transformer over segment sequence)
→ Segment interestingness scoring
→ Dead-air detection (context-aware)
→ Editing decisions
→ Captions
→ Zooms/emphasis
→ B-roll retrieval (embedding-based, not keyword matching)
→ Hook generation
→ Final edited video (FFmpeg)
```

## Development Stages (build in this order — do not skip ahead)

1. **Video processing foundation** — ingest, audio extraction, naive temporal segmentation, FFmpeg editing primitives. *(current stage)*
2. **Speech understanding** — Whisper transcription with timestamps, aligned to timeline.
3. **Dataset creation tooling** — a labeling interface/script to mark segments KEEP/CUT, storing video_id, start, end, transcript, features, label.
4. **Baseline model** — Logistic Regression / Random Forest / XGBoost on hand-crafted features (audio stats, transcript embeddings, silence duration, motion, scene changes, speech rate). This is the benchmark every later model must beat.
5. **Multimodal fusion model** — combine text + audio + video representations from pretrained frozen encoders; simple fusion first, temporal Transformer later.
6. **Dead-air detection** — separate model distinguishing intentional pauses from unwanted dead air (context matters — a pause before a punchline is not dead air).
7. **Automatic captions** — word/phrase-level, using Stage 2 timestamps.
8. **Automatic zooms/emphasis** — detect emphasis via voice intensity, pitch, semantics, facial movement.
9. **Semantic B-roll retrieval** — embedding-based retrieval against a personal B-roll library, not keyword hardcoding.
10. **Hook generation** — rank candidate hook moments by surprise/emotion/novelty/information density.
11. **Personalized editing** — continuously improve the model from the owner's actual (raw segment, AI prediction, human decision, final edit) tuples.

## Non-Negotiable Engineering Principles

1. Build incrementally — get each stage working and validated before starting the next.
2. Do not generate the whole application at once, even if capable of it.
3. Keep preprocessing, ML inference, and video editing as separate, independently testable modules.
4. Maintain a baseline model before introducing deep learning — no architecture is "obviously" better without a number proving it.
5. Do not use deep learning, embeddings, or a fancier model where a simpler one is sufficient. Prefer measurable improvement over sophistication.
6. Track metrics for every model change (precision/recall/F1/ROC-AUC/segment accuracy/temporal IoU as applicable).
7. No premature infrastructure — local filesystem is fine until there's an actual reason for Postgres/Redis/object storage.
8. Do not train large models from scratch. Use pretrained encoders as frozen feature extractors; train only small heads/fusion layers on top.
9. The project must remain runnable and demonstrable at every stage — no long stretches where nothing works end-to-end.

## Tech Stack

- **ML/Backend:** Python, PyTorch, Hugging Face Transformers, OpenCV, FFmpeg, librosa, NumPy, FastAPI (API layer added after pipeline is proven — not from day one)
- **Frontend:** Next.js, React, Tailwind CSS (not needed until much later)
- **Later infra (not yet):** PostgreSQL, Redis, background workers, object storage
- **Compute:** Google Colab GPU for now. HPC access via a professor connection is a possibility for later stages (multimodal fusion / temporal Transformer training) once there's a concrete compute bottleneck to justify the ask — not needed for Stage 1–4.

## Data Situation

No original labeled dataset yet. Bootstrapping with raw/uncut footage sourced from other creators (for personal pipeline development and experimentation only — not for redistribution or any public-facing demo). This unblocks Stages 1–5 (generic keep/cut modeling). Stage 11 (personalization) requires the owner's own filmed and edited footage, which will come later once he's actively producing videos.

## Current Status

**Stage:** 1 — Video Processing Foundation, first implementation complete.

**Working (validated):**
- `src/ingest.py` — ffprobe metadata extraction (duration, fps, resolution, codec, file size) with fail-fast validation.
- `src/audio_extract.py` — FFmpeg → **mono 16 kHz WAV** (`pcm_s16le`), verified post-extraction by reading the WAV header; clean `NoAudioTrackError` for videos without audio.
- `src/segment.py` — naive fixed-interval segmentation (default 8 s via `configs/config.yaml`), load-bearing segment schema `{video_id, segment_id (zero-padded), start, end}`, remainder kept without overshooting, gap-free boundaries guaranteed (single-pass boundary computation + `validate_segments` checker).
- `src/pipeline.py` — orchestration + CLI (`python -m src.pipeline <video>`), also importable for Colab (`run_pipeline`).
- `tests/test_pipeline.py` — 22 passing tests: segmentation math (evenly divisible / remainder / very short / fractional), mocked ffprobe/ffmpeg ingest+audio tests, plus a real end-to-end integration test against a generated video.
- Validated on 3 generated samples: `sample_65s` (65 s → 9 segments, remainder segment `[64, 65]`), `sample_16s` (16 s → 2 exact segments), `sample_noaudio` (clean error). WAVs confirmed 16000 Hz / 1 ch / s16le by both the `wave` module and ffprobe.

**Decisions locked in (carried from before + this session):**
- Python-only pipeline for now (scripts/notebooks), FastAPI deferred until the pipeline works end-to-end.
- Fixed-interval segmentation for Stage 1 (not scene-detection yet — deliberate later upgrade).
- Audio extracted at 16 kHz mono WAV specifically because Whisper (Stage 2) expects it.
- Subprocess + stdlib for ffprobe/ffmpeg (no `ffmpeg-python` dependency); only runtime dep is PyYAML (config parsing).

**Not yet decided / open questions for next session:**
- Exact segment length for fixed-interval segmentation (8 s set in config; tune once transcription is in place and boundaries can be transcript-aware).
- Validation against the owner's real raw videos — the 3 generated samples above proved the pipeline, but 1–2 real files in `data/raw/` still need a run-through (`data/raw/`, `data/audio/`, `*.mp4`, `*.wav` are gitignored).
- Whisper setup and transcript-aligned segmentation is the next stage (Stage 2), not started.

*(Update this section after every work session so the next agent invocation has accurate state.)*
