# Demonstration Video Script (3–5 Minutes)

> **Target format**: Loom or unlisted YouTube screen recording (1080p, microphone audio).  
> **Terminal layout**: Open two side-by-side windows (or a split terminal in VS Code):
> - **Left pane**: Project root (`C:\Users\HP\Downloads\visitor-counter\visitor-counter`) with `.venv\Scripts\activate` active.
> - **Right pane**: Output / file viewer (`RESULTS.md`, `config.json`, `out/events.jsonl`, and Windows Explorer open on `out\logs\` to preview face crops).

---

## Pre-Recording Setup (Before Clicking Record)

```powershell
cd C:\Users\HP\Downloads\visitor-counter\visitor-counter
.venv\Scripts\activate
python --version
```

---

## Segment 1 (0:00 – 0:30): Project Introduction & Original Architecture

**On screen**: Show `README.md` / `vcount/` structure in VS Code.

**Talking points**:
- "Hi, this is my submission for the Katomaran Technologies AI/ML Visitor Counter Hackathon."
- "The system counts unique visitors in video files and RTSP streams on CPU-only hardware using YOLOv8n-face for 5-landmark face detection, an IoU tracker, InsightFace `w600k_mbf` ArcFace embeddings, and SQLite + JSONL event persistence."
- "In the original codebase, profiling showed several major bottlenecks: `Detector.detect()` recreated `ort.InferenceSession` on every processed frame (51.5% of runtime), `ORT_PARALLEL` oversubscribed 12×12 threads, `PREFETCH_FRAMES=48` buffered up to 1.7 GB of 4K frames causing 4.6–7.7 s per-frame latency, `store.save_frame()` wrote full-resolution PNGs on every event, and `Gallery.add()` failed to cap per-ID embeddings."

---

## Segment 2 (0:30 – 1:15): Optimizations Implemented

**On screen**: Briefly show `config.json` and `git diff --stat main..optimization`.

```powershell
git diff --stat main..optimization
type config.json
```

**Talking points**:
- "Without replacing or modifying the original model weights, we implemented six targeted optimizations:"
  1. "Reused one `ort.InferenceSession` with `ORT_SEQUENTIAL` and `num_threads=6` matching our 6 physical cores."
  2. "Preallocated the normalized detector tensor, filtered detections in logit space before `exp()`, and ran mirror fallback on the already-resized frame only when tracks exist or every 3rd empty cycle."
  3. "Reduced `PREFETCH_FRAMES` to `2` and used `VideoCapture.grab()` on skipped video frames."
  4. "Added `pre_quality()` short-circuiting before face warping/Laplacian and fixed `Gallery.add()` in-place."
  5. "Removed undocumented full-frame PNG dumps and made `Store.add_event()` write face crops atomically before committing SQLite rows so `--kill-after` crash recovery is safe."

---

## Segment 3 (1:15 – 2:30): Running the Visitor Counter, Events, Crops & Database

**On screen**: Run `run.py` in the left pane, then inspect outputs and open `out\logs\` crops in Explorer.

```powershell
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
type out\events.jsonl
python -c "import sqlite3; db=sqlite3.connect('out/visitors.db'); print('FACES:', db.execute('SELECT face_id, created_video_s FROM faces').fetchall()); print('EVENTS:', db.execute('SELECT face_id, event, video_time_s, crop FROM events').fetchall())"
powershell -Command "Get-Content out\events.log -Tail 12"
```

**Talking points**:
- "On the 60-second `2688×1520` recording (`record_20250620_190324.mp4`), processing finishes in ~38–41 seconds (~37–39 fps, faster than real time) and detects 3 unique visitors with 6 matched entry/exit events."
- "Every event has its JSONL record in `out/events.jsonl`, matching SQLite row in `out/visitors.db`, `out/events.log` trace, and saved JPEG face crop in `out/logs/entries/` and `out/logs/exits/`."

---

## Segment 4 (2:30 – 3:45): Final Evaluation Scorecard & Baseline Comparison

**On screen**: Run `eval.py --baseline` and show `RESULTS.md`.

```powershell
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baselines/baseline_190324.json
```

**Talking points**:
- "Comparing against the preserved unmodified baseline (`7.59 fps`, `7652.9 ms` p50 latency, `817.8 CPU-s`, `906 MB` peak RAM):"
  - "`record_20250620_190324.mp4`: **37.39 fps** (**4.93× speedup**), p50 latency **98.7 ms** (-98.7%), CPU **271.4 s** (-66.8%), peak RAM **337 MB** (-62.8%), **6/6 baseline events matched**."
  - "`video_sample1.mp4` (4K): **36.96 fps** (**3.61× speedup**), peak RAM dropped from **1703 MB to 574 MB**, **12/12 baseline events matched**."
  - "`record_20250620_183903.mp4`: **36.54 fps** (**4.78× speedup**), **12/12 baseline events matched**."

---

## Segment 5 (3:45 – 4:30): Crash Recovery, Unit Tests & Limitations

**On screen**: Run `--kill-after` and `pytest -v`.

```powershell
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_kill/ --kill-after 5
pytest -v
```

**Talking points**:
- "`eval.py --kill-after 5` terminates `run.py` mid-run immediately after a DB write, verifies crop/DB/JSONL integrity, reruns into the same directory, and passes all checks."
- "`pytest -v` passes all 7 unit and mocked-RTSP `LiveSource` tests."
- "Known limitations: live RTSP reconnection is verified with mocked captures rather than a physical camera stream, and `eval.py --repeat N` requires `ffmpeg` on `PATH`."
- "Thank you!"

---

## How to Record on Windows

1. **Loom (Recommended for instant link sharing)**: Install/open Loom Desktop, select **Screen + Mic** (Full Screen or VS Code + Explorer window), record following segments 1–5, and copy the share URL.
2. **Windows Xbox Game Bar / Snipping Tool / OBS Studio (Local MP4 → YouTube)**:
   - Press `Win + G` (Xbox Game Bar) or use **OBS Studio** (`Display Capture` at 1920×1080, 30 fps) to save an `.mp4`, then upload to YouTube as **Unlisted**.
