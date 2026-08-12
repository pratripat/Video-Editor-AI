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

1. **Video processing foundation** — ingest, audio extraction, naive temporal segmentation, FFmpeg editing primitives. *(complete)*
2. **Speech understanding** — Whisper transcription with timestamps, aligned to timeline. *(complete)*
3. **Dataset creation tooling** — LLM weak-labeling (Gemini) for fast coverage + a small hand-labeled eval set to check it against. *(current stage)*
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

**Stage:** 3 — Dataset Creation, weak labels done, hand-labeling pending.

**Stage 1 — complete and validated on real data.** `src/ingest.py`, `src/audio_extract.py`, `src/segment.py`, `src/pipeline.py` (CLI orchestration) all working. 22/22 tests pass. Validated end-to-end on two real downloaded videos: a 168s 60fps AV1/webm file and a 785s 60fps h264/mkv file. Correct metadata, verified 16kHz/mono/pcm_s16le WAV audio, gap-free/non-overlapping/full-coverage segments with correct remainder handling.

**Stage 2 — complete and validated on real data.** `src/transcribe.py` (faster-whisper, `small` model, word-level timestamps cached, raw output never silently re-generated), `src/align.py` (re-buckets Whisper's native chunks onto the fixed segment boundaries by time overlap, splits chunks that span a boundary). 38/38 tests pass. Both real videos transcribed and aligned on CPU (~7 min for the 785s video). Confirmed working on real edge cases: empty transcript on a genuine dead-air segment (`P_Og8f8xvyg` `[24.0, 32.0]`) and on a tail remainder segment. **Known accepted limitation surfaced on real data:** fixed 8s boundaries cut mid-sentence (e.g. `eKmgUG1JFGE` segment 1 truncates "...writing a book about playdate devel..."). Flagged as the concrete case for revisiting transcript-aware segmentation later — not fixed now, intentionally.

**Fixed segment schema (superset — each stage adds fields, never removes):**
```json
{"video_id": "vid001", "segment_id": "vid001_0007", "start": 42.0, "end": 52.0, "transcript": "..."}
```
Stored at `data/segments/{video_id}.json`. Audio at `data/audio/{video_id}.wav`. Raw Whisper output cached separately at `data/transcripts/{video_id}_raw.json`.

**Stage 3 — tools complete and validated; both videos weak-labeled on real data.** `src/weak_label.py` (Gemini weak labeling, one API call per full video — video uploaded via Files API + full transcript + segment boundaries in the prompt, so segments are judged in whole-video context), `src/hand_label.py` (terminal tool for the owner's manual eval-labeling session), `src/label_agreement.py` (weak-vs-hand agreement, confusion, and weak-confidence-vs-correctness). 77/77 tests pass (API fully mocked for validation/retry/limits/caching; sampling + save/resume tested).

Design decisions locked in: one Gemini call per full video (whole-video context, far cheaper than per-segment calls); weak labels and hand labels stored in separate files, never merged; hand-labeled eval set ~40 segments per video (~80 total), labeled manually by the owner; the number worth reporting is the **agreement rate between Gemini weak labels and hand labels** — it quantifies how much to trust weak labels before training Stage 4's baseline on them. Explicitly not the deployed system — weak labels bootstrap Stage 4/5 training, they don't replace the ML pipeline.

- **Weak-labeling ran on both real videos (model `gemini-3.5-flash`, API key from `.env`):**
  - `eKmgUG1JFGE`: 22/22 segments — 21 KEEP, 1 CUT. Schema-validated.
  - `P_Og8f8xvyg`: 99/99 segments — 81 KEEP, 18 CUT. Schema-validated.
  - Raw API responses cached to `data/labels/{video_id}_raw_response.json`; validated output to `data/labels/{video_id}_weak.json`.
  - Notes: `gemini-2.5-flash` is retired — switched to `gemini-3.5-flash` in config. File upload + processing for the 785s video took several minutes but completed; the 168s video was fast.
- **Hand-labeling ready for the owner** (this step is the human's job): sampling verified on real data — `eKmgUG1JFGE` → all 22 segments (incl. dead-air tail `[168.0, 168.268]`); `P_Og8f8xvyg` → 40 of 99 (incl. dead-air `[24.0, 32.0]`). Commands: `python3 -m src.hand_label eKmgUG1JFGE` and `python3 -m src.hand_label P_Og8f8xvyg` (k=KEEP, c=CUT, s=skip, q=quit+saves; saves after every label, resumes). Preview the sample first with `--list`.
- **Agreement report** runs once hand labels exist: `python3 -m src.label_agreement eKmgUG1JFGE P_Og8f8xvyg` → outputs `data/labels/agreement_report.json` (agreement rate, confusion matrix, mean weak confidence where agreed vs disagreed). This number decides how much Stage 4 trusts the weak-labeled training set.
- **Secrets handling:** API key lives in `.env` (gitignored). Run with `set -a; source .env; set +a` before Python commands that need it.
- Stage 1/2 status unchanged (complete + validated on real data, 38 tests rolled into the 77 above).

**Not yet decided / open questions for next session:**
- Whether Gemini's weak confidence correlates with correctness (answer arrives once hand labels exist and `label_agreement` runs — the report includes mean confidence for agreed vs disagreed segments).
- Stage 4 baseline feature/model choices (audio stats, transcript embeddings, silence duration, motion, scene changes, speech rate; LogReg/RF/XGB; metrics).
- Gemini API video length/size limits — not yet hit with current 2 test videos (168s, 785s), but will need a chunking strategy once videos get longer. Stage 3 code is written to make this swappable later, not solved now.
- Exact segment length / transcript-aware segmentation — still deferred, now with a concrete real example motivating it.
- Where additional sample videos will be sourced from as the project scales past 2 test files.

*(Update this section after every work session so the next agent invocation has accurate state.)*
