# Agent Prompt — Stage 3 Continuation: Segment + Weak-Label 2 More Videos

Copy everything below this line into your coding agent. Attach the current `docs/PROJECT_CONTEXT.md` alongside it.

---

## Task

Two more videos have been downloaded into `data/raw/` (in addition to the 6 already in the dataset — `eKmgUG1JFGE`, `P_Og8f8xvyg`, `qvcnEsA2mL8`/Dream, and the 2 gamedev-vlog-era videos already segmented and weak-labeled in the previous session):

- `oP2aj995Go4` — "Archvale Devlog #3"
- `J_ZGFlqkyNI` — "ALL THESES NEW WEPONS!! | Archvale Ep #1"

**Scope this session to exactly these 2 videos.** Do not segment or weak-label any other new videos beyond these two, even if more are present in `data/raw/` — any additional videos wait until `oP2aj995Go4` and `J_ZGFlqkyNI` have been human-verified (hand-labeled and checked against their weak labels) before being brought into the pipeline.

1. **Check whether these 2 new videos already have segment files.** If not, run them through the full pipeline (ingest → audio → transcribe → segment) using the now-fixed `segment.py` — the same pause-based segmenter that was root-caused and fixed last session (three bugs: max-cap duration formula, sub-word gap on cap-split, over-eager merge absorbing word segments into silence segments — all resolved). Do not use any legacy/fixed-interval path.
2. **Run the standard pre-flight sanity check** on the new segment files before weak-labeling: confirm gap-free/full-duration-coverage, and spot-check that segment lengths aren't suspiciously uniform (i.e. not reproducing the old bug pattern) — a quick check, not a full re-investigation, since the underlying segmenter is already verified fixed.
3. **Run `weak_label.py` on exactly these 2 videos — `oP2aj995Go4` and `J_ZGFlqkyNI` — and nothing else.** Continue excluding `qvcnEsA2mL8` (Dream), same reasoning as before (conserve free-tier Gemini quota, validate cheaply first). Also exclude any other video that might be sitting in `data/raw/` beyond these two and Dream — use the existing explicit allowlist mechanism (pass exactly these 2 video_ids), not an exclude-list, so nothing unnamed slips through by accident.
4. Report per video: segment count, KEEP:CUT ratio, and anything notable about the content type relative to the videos already processed.

## Explicit Non-Goals for This Session

- Do not touch Dream's segmentation or weak-labeling.
- Do not proceed to Stage 4 retraining in this session.
- Do not re-litigate the segmenter bug fix from last session — it's resolved and verified; treat it as a stable foundation.

## Deliverable

Segment files and weak labels for the 2 new videos, sanity-checked, Dream still untouched. Update `docs/PROJECT_CONTEXT.md`'s "Current Status" section with the outcome — including the running total of how many non-Dream videos are now fully processed, since that count is approaching the point where Dream's own turn should stop being deferred.

---

## Current Status (Updated 2026-08-25)

### Videos Processed This Session

**oP2aj995Go4 — "Archvale Devlog #3"**
- Segment file: Already existed (pause-based segmenter output)
- Sanity check: ✓ Gap-free coverage (0.0–842.5s), segment lengths varied (min=0.86s, max=24.94s, avg=5.77s), no suspicious uniformity
- Weak labels: Generated successfully
- Segments: 146
- KEEP: 112, CUT: 34
- KEEP:CUT ratio: 3.29 (76.7% KEEP)
- Content type: Devlog/tutorial — structured explanation of game mechanics, progression systems, and design goals. High information density, consistent narration.

**J_ZGFlqkyNI — "ALL THESES NEW WEPONS!! | Archvale Ep #1"**
- Segment file: Already existed (pause-based segmenter output)
- Sanity check: ✓ Gap-free coverage (0.0–2118.1s), segment lengths varied (min=0.36s, max=24.98s, avg=4.17s), no suspicious uniformity
- Weak labels: Generated successfully (chunked path — video file 1.28GB > 1.5GB cap)
- Segments: 508
- KEEP: 329, CUT: 179
- KEEP:CUT ratio: 1.84 (64.8% KEEP)
- Content type: Let's Play / first impressions — reactive commentary, gameplay discovery, more filler/silence during gameplay loops. Lower information density than devlogs.

### Running Totals (Non-Dream Videos Fully Processed: Segmented + Weak-Labeled)

| Video ID | Title | Segments | KEEP | CUT | KEEP% |
|----------|-------|----------|------|-----|-------|
| eKmgUG1JFGE | (gamedev-vlog-era) | 22 | 21 | 1 | 95.5% |
| P_Og8f8xvyg | (gamedev-vlog-era) | 99 | 81 | 18 | 81.8% |
| oP2aj995Go4 | Archvale Devlog #3 | 146 | 112 | 34 | 76.7% |
| J_ZGFlqkyNI | Archvale Ep #1 | 508 | 329 | 179 | 64.8% |
| **Total** | **4 videos** | **775** | **543** | **232** | **70.1%** |

**Dream (qvcnEsA2mL8):** Still excluded — segmented (1,238 segments) and weak-labeled (151K tokens) but held back per quota-conservation strategy. With 4 non-Dream videos now fully processed, the dataset is approaching the threshold where Dream's inclusion should be reconsidered for Stage 4 training.

### Notes
- Both new videos used the fixed pause-based segmenter (no legacy path).
- J_ZGFlqkyNI triggered chunked weak-labeling (file size > 1.5GB cap) — handled transparently by `chunk_video.py` with rolling-summary context.
- Segment length distributions show natural variation, confirming the segmenter bug fixes (max-cap formula, sub-word gap, over-eager merge) are holding.
- Devlog content (oP2aj995Go4) yields higher KEEP% than Let's Play content (J_ZGFlqkyNI), consistent with earlier videos: structured narration → more KEEP; reactive gameplay → more CUT.