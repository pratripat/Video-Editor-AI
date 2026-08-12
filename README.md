# AI Video Editor 🎬

An AI-powered video editing system designed to turn raw, long-form recordings into polished YouTube-ready videos.

The system analyzes **video, audio, and speech** to understand which moments are worth keeping and automatically generates a first-pass edit.

## 🚀 Vision

The long-term goal is to build an editor that understands **why** a part of a video should be kept, removed, emphasized, or enhanced — rather than relying on simple rules like cutting every silent section.

The system will eventually be able to:

* 🎯 Identify interesting and important moments
* ✂️ Remove unnecessary sections and dead air
* 📝 Generate timed captions
* 🔍 Add automatic zooms and emphasis
* 🎥 Retrieve relevant B-roll
* 🪝 Generate strong YouTube hooks
* 🧠 Learn the creator's personal editing style
* 🎞️ Produce an editable first-pass video

## 🧠 ML Approach

The core of the project is a **multimodal temporal understanding system**.

It will combine information from:

```text
Video ──┐
        │
Audio ──┼──> Multimodal Model ──> Editing Decisions
        │
Text  ──┘
```

The initial ML task is **segment interestingness prediction** — determining whether a temporal segment of a video should be kept or removed.

As the project evolves, this will expand into temporal modeling, event detection, personalized editing, and multimodal retrieval.

## 🛠️ Tech Stack

### ML / Backend

* Python
* PyTorch
* Hugging Face Transformers
* OpenCV
* FFmpeg
* librosa
* FastAPI

### Frontend

* Next.js
* React
* Tailwind CSS

Additional infrastructure will be introduced as the project grows.

## 🗺️ Roadmap

### Phase 1 — Video Pipeline

* [ ] Video ingestion
* [ ] Audio extraction
* [ ] Frame extraction
* [ ] Video segmentation
* [ ] FFmpeg editing pipeline

### Phase 2 — Speech Understanding

* [ ] Speech transcription
* [ ] Timestamp alignment
* [ ] Transcript processing

### Phase 3 — First ML Model

* [ ] Build segment dataset
* [ ] Human labeling pipeline
* [ ] Baseline interestingness model
* [ ] Model evaluation

### Phase 4 — Multimodal Editing

* [ ] Audio features
* [ ] Video features
* [ ] Text embeddings
* [ ] Multimodal fusion
* [ ] Temporal modeling

### Phase 5 — AI Editing Features

* [ ] Dead-air detection
* [ ] Automatic captions
* [ ] Automatic zooms
* [ ] B-roll retrieval
* [ ] Hook generation

### Phase 6 — Personalization

* [ ] Learn from editing decisions
* [ ] Model creator-specific editing style
* [ ] Personalized editing recommendations

## 🎯 Long-Term Goal

Build an AI editor that can take a raw recording and produce something close to:

> **"Edit this video in my usual YouTube style."**

while keeping the creator in control through an interactive editing timeline.

---

**Status:** 🚧 Early development

---

## Getting Started — Stage 1 (video processing foundation)

Stage 1 turns a raw video into three artifacts later stages build on:

1. **Metadata** — duration, fps, resolution, codec, file size (via `ffprobe`)
2. **Audio** — mono 16 kHz WAV, deliberately in the exact format Whisper expects
3. **Segments** — a naive fixed-interval segment list (`data/segments/{video_id}.json`)

### Requirements

- Python 3.10+ with `pip install -r requirements.txt`
- FFmpeg + ffprobe on PATH
- `faster-whisper` (only needed for the `--transcribe` step; CPU works, GPU faster)

### Run end-to-end

```bash
# Stage 1 only (fast, no GPU/model needed):
python -m src.pipeline data/raw/my_video.mp4

# Stage 1 + Stage 2 (Whisper transcription, aligned onto segments):
python -m src.pipeline data/raw/my_video.mp4 --transcribe

# Re-transcribe even if a cached raw transcript exists:
python -m src.pipeline data/raw/my_video.mp4 --transcribe --force-transcribe

# or in a Colab cell / script:
from src.pipeline import run_pipeline
summary = run_pipeline("data/raw/my_video.mp4", transcribe=True)
```

Outputs land in `data/audio/` (WAV), `data/segments/` (JSON), and — with
`--transcribe` — `data/transcripts/{video_id}_raw.json` (Whisper's native
output, cached). The segment file accumulates fields: Stage 2 adds a
`transcript` field (empty string for silent/dead-air segments — a valid,
expected case). A video with no audio track fails with a clear error. No scene
detection or transcript-aware segmentation yet — deliberate later upgrades.

### Tests

```bash
python -m pytest
```

38 tests cover segmentation math (evenly divisible / remainder / very short /
fractional durations), metadata extraction, 16 kHz mono WAV verification,
transcript→segment alignment (word-midpoint bucketing, boundary-spanning
chunks, silence → empty string), and transcription caching. Ingest/audio tests
mock ffprobe/ffmpeg and the Whisper model; one integration test generates a real
video and runs the full pipeline (auto-skips if ffmpeg is missing).

### Repo layout

```
src/ingest.py         ffprobe metadata extraction
src/audio_extract.py  ffmpeg -> mono 16 kHz WAV
src/segment.py        fixed-interval segmentation (pure math)
src/transcribe.py     faster-whisper transcription + raw transcript cache
src/align.py          align Whisper chunks onto fixed segments (by word midpoint)
src/pipeline.py       orchestration + CLI (--transcribe flag)
src/utils.py          path/config/logging helpers
configs/config.yaml   pipeline config (incl. whisper model size/language)
tests/                test suite
```

