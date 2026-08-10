The end goal:

Upload a raw recording → AI understands the video → recommends/cuts segments → adds captions/B-roll/zoom → exports a YouTube-ready first draft.

0. First, define V1

Don't start with everything.

Your V1 should only do this:

Raw video
   ↓
Extract audio
   ↓
Transcribe + timestamps
   ↓
Split into segments
   ↓
Score every segment for "interestingness"
   ↓
Remove low-value/dead segments
   ↓
Generate captions
   ↓
Export edited video

If you can get this working end-to-end, you already have a legit project.

Then we progressively add the crazy stuff.

Phase 1 — Build the boring infrastructure
Step 1: Pick your stack

I'd use:

Python

PyTorch
OpenCV
FFmpeg
FastAPI
Transformers
librosa
NumPy

Frontend

Next.js
React
Tailwind

Storage

Local filesystem initially
PostgreSQL later
Redis/Celery later if processing becomes asynchronous

Architecture:

                    React / Next.js
                         │
                         ↓
                     FastAPI
                         │
          ┌──────────────┼──────────────┐
          ↓              ↓              ↓
       Video          ML Pipeline      DB
      Processing          │
                          ↓
                       FFmpeg

Don't build the frontend first.

Phase 2 — Video ingestion
Step 2: Upload a video

Your API:

POST /videos

takes:

video.mp4

and creates:

projects/
    project_001/
        raw.mp4
        audio.wav
        frames/
        transcript.json
        segments.json
        output.mp4

For now, completely forget ML.

Get this working:

Upload
 ↓
Save
 ↓
Process
 ↓
Download
Phase 3 — Extract audio + frames
Step 3: Build your preprocessing pipeline

From:

raw.mp4

extract:

Audio
audio.wav

Use FFmpeg.

Video frames

Don't extract every frame.

For a 30 FPS video, that's insane storage.

Start with:

1 frame / second

So:

video
 ↓
frame_0001.jpg
frame_0002.jpg
frame_0003.jpg
...

Later you'll dynamically sample based on motion.

Phase 4 — Speech transcription
Step 4: Add Whisper

Use a Whisper-family model to generate:

{
  "text": "Transformers completely changed NLP.",
  "start": 124.3,
  "end": 127.1
}

Your full transcript becomes:

00:00 → 00:05
"Today we're going to..."

00:05 → 00:11
"Before transformers..."

...

12:04 → 12:09
"This completely changed NLP."

This timestamp information is extremely important.

Your editor ultimately operates on:

START TIME
END TIME
ACTION
Phase 5 — Segment the video
Step 5: Turn the video into candidate segments

Start with something simple.

Split into:

5–10 second chunks

Example:

Segment 001
00:00–00:08

Segment 002
00:08–00:17

Segment 003
00:17–00:26

For every segment store:

{
    "start": 8.0,
    "end": 17.0,
    "transcript": "...",
    "frames": [...],
    "audio": "..."
}

Now you've created the fundamental unit of your ML system.

Phase 6 — Build your first ML model

This is where the project actually starts getting interesting.

Step 6: Define the target

You need:

How good/interesting is this segment?

Start with a simple score:

0 = definitely cut
1 = keep

Eventually:

0.00 ─────────────── 1.00
boring              amazing

But you need training data.

Phase 7 — Create your own dataset

This is probably the most important part of the project.

Since you're going to make YouTube videos, use your own editing decisions as labels.

Take one raw recording.

Manually edit it.

Suppose:

RAW

00:00 ───── 00:10 KEEP
00:10 ───── 00:25 CUT
00:25 ───── 00:42 KEEP
00:42 ───── 00:50 CUT

Generate:

segment_001 → 1
segment_002 → 0
segment_003 → 1
segment_004 → 0

Do this across multiple videos.

Eventually:

10 videos
↓
1000s of segments
↓
your editing decisions
↓
training dataset

This is way more valuable than downloading some random dataset.

Because you're training:

"What would Pratyush keep in a YouTube video?"

rather than:

"What does some generic dataset consider interesting?"

Phase 8 — Build a baseline

Don't immediately train a multimodal transformer.

Start stupidly simple.

For each segment calculate:

Audio features
RMS energy
pitch
speech rate
silence duration
volume
Text features
sentence length
sentiment
keyword frequency
embedding
Video features
motion
scene changes
brightness
face count

Then:

features
   ↓
XGBoost / LightGBM
   ↓
keep / cut

This baseline gives you something to beat.

Phase 9 — Upgrade to a multimodal model

Now we get to the cool ML part.

For each segment:

                    Segment
                       │
       ┌───────────────┼────────────────┐
       ↓               ↓                ↓
      Text           Audio            Video
       │               │                │
   Text encoder    Audio encoder    Video encoder
       │               │                │
       └───────────────┼────────────────┘
                       ↓
                  Concatenate
                       ↓
                Temporal Transformer
                       ↓
                Interestingness
                   prediction

You don't need to train the encoders from scratch.

Use pretrained representations.

Your model learns:

How these modalities interact when deciding whether a segment should remain in a video.

That's much more interesting.

Phase 10 — Make the model temporal

This is a major upgrade.

A segment isn't interesting in isolation.

Consider:

Segment A:
"I spent three hours training..."

Segment B:
"...and the model finally..."

Segment C:
"...achieved 94% accuracy."

Individually, B might look boring.

Together they're meaningful.

So instead of:

segment → score

use:

segment₁
segment₂
segment₃
segment₄
   ↓
Temporal Transformer
   ↓
scores

Now the model understands context.

Phase 11 — Detect dead air

Create a second classifier.

Input:

audio + transcript + video

Output:

NORMAL SPEECH
SHORT PAUSE
DEAD AIR

But don't just delete silence.

Your model should learn context.

For example:

"So I trained the model..."

[2 second pause]

"...and holy shit."

That pause might actually be valuable.

Eventually your system predicts:

keep_probability = 0.91
Phase 12 — Build the editing engine

Now your ML model outputs something like:

[
    {
        "start": 0,
        "end": 8,
        "action": "keep"
    },
    {
        "start": 8,
        "end": 14,
        "action": "cut"
    },
    {
        "start": 14,
        "end": 26,
        "action": "keep"
    }
]

Feed that to FFmpeg.

Your pipeline:

RAW VIDEO
    ↓
ML decisions
    ↓
EDIT DECISION JSON
    ↓
FFmpeg
    ↓
EDITED VIDEO

At this point:

🎉 V1 IS DONE.

You have an AI editor.

Phase 13 — Automatic captions

Now add subtitles.

You already have Whisper timestamps.

Convert:

00:04.2 → 00:06.8
"this completely changed everything"

into subtitles.

But make them YouTube-style.

Instead of a giant paragraph:

this completely changed everything

generate:

THIS COMPLETELY
CHANGED
EVERYTHING

with word-level timing.

Phase 14 — Add your first "holy shit" feature
Automatic zooms.

Create a classifier that predicts:

normal
emphasis
high emphasis

Features:

voice amplitude
pitch
speech rate
facial movement
semantic importance

Then:

high emphasis
      ↓
crop 100%
      ↓
crop 110%
      ↓
crop 100%

Now your raw footage automatically gets dynamic zooms.

Phase 15 — B-roll retrieval

This is another serious ML component.

Build a B-roll library:

broll/
    transformer.mp4
    python.mp4
    gpu.mp4
    coding.mp4
    neural_network.mp4
    laptop.mp4

Generate embeddings for each clip.

Then:

Transcript:
"GPUs massively accelerate neural network training."

                ↓

        Text embedding

                ↓

       Vector similarity

                ↓

neural_network.mp4
gpu.mp4
training.mp4

Pick the best one.

Now your editor can automatically insert B-roll.

Phase 16 — Hook generation

This should become one of the most important features.

Analyze the entire video.

Find:

Top 10 most interesting moments

Then rank them by:

surprise
information density
emotion
novelty
curiosity

Generate:

Hook 1
Hook 2
Hook 3

For example:

[0:03]
"I thought this model was completely broken."

      ↓

[MAIN VIDEO]

      ↓

"Here's what actually happened..."

Now you're building something specifically useful for YouTube.

Phase 17 — Learn YOUR editing style

This is where I'd eventually take the project.

Store:

raw segment
+
your decision
+
your final edit

Your model gradually learns:

YOUR editing style

Maybe you prefer:

fast cuts
lots of zooms
technical explanations
fewer memes
certain caption styles
certain pacing

The model learns those preferences.

Eventually:

"Make this video in my usual style."

And your pipeline does it.

Phase 18 — Build the UI

Only now should you spend serious time on the frontend.

Something like:

┌───────────────────────────────────────────┐
│ AI VIDEO EDITOR                           │
├───────────────────────────────────────────┤
│                                           │
│       [ VIDEO PREVIEW ]                   │
│                                           │
├───────────────────────────────────────────┤
│ 00:00 ──────── 05:00 ──────── 10:00       │
│                                           │
│ ████░░████████░░████░░██████████          │
│                                           │
├───────────────────────────────────────────┤
│ AI Suggestions                            │
│                                           │
│ 🔥 02:14  High-interest moment            │
│ ✂️ 03:01  Remove dead air                 │
│ 🔍 04:23  Add zoom                        │
│ 🎥 05:12  Suggested B-roll               │
└───────────────────────────────────────────┘

Crucially: don't make it fully automatic.

Let the user approve/reject suggestions.

That makes the system much more useful.

Phase 19 — Measure it properly

This is what turns the project from a cool demo into a serious ML project.

You need metrics.

For segment selection:

Precision
Recall
F1
ROC-AUC

But also evaluate actual editing quality.

For example:

Compression ratio
Original: 60 min
AI edit: 12 min
Human agreement
AI vs human editor
Temporal IoU

Compare AI-selected intervals against manually selected intervals.

And eventually:

How much editing time did the AI save?

That's arguably your most important product metric.

The roadmap I'd actually follow

Don't build all 18 steps sequentially without stopping.

Build these milestones:

🚀 Milestone 1
Video
 ↓
Whisper
 ↓
segments
 ↓
simple scoring
 ↓
FFmpeg
 ↓
edited video

Goal: 1 working video.

🚀 Milestone 2
Audio + Text + Video
        ↓
Multimodal model
        ↓
Interestingness prediction

Goal: beat your baseline.

🚀 Milestone 3
+ dead air
+ captions
+ automatic cuts

Goal: actually use it for your videos.

🚀 Milestone 4
+ zooms
+ B-roll
+ hook generation

Goal: "holy shit" demo.

🚀 Milestone 5
+ feedback from your edits
        ↓
personalized editing model

Goal: AI learns your editing style.

One very important thing

Do not start by building the UI.

And don't start by training a giant transformer.

Your first week should basically be:

Day 1
FFmpeg + video processing

Day 2
Whisper + timestamps

Day 3
Segment generation

Day 4
Manual labeling tool

Day 5
First baseline model

Day 6
FFmpeg editing pipeline

Day 7
Generate your first AI-edited video
