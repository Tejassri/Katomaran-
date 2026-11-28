# Visitor Counter

Counts unique visitors in a video file or a live RTSP stream by their faces, and logs when each one enters and leaves.

Each frame goes through: face detection (YOLOv8n-face, with 5 landmarks) → tracking → ArcFace embedding (InsightFace `w600k_mbf`) → matching against known faces, or registering a new one → entry and exit events. Everything runs on the CPU with ONNX Runtime and OpenCV.

## Architecture

### Original Architecture
- `run.py` loads `config.json`, opens the source (`VideoSource` or `LiveSource`), initializes `Store`, loads `Detector` and `Embedder`, and executes `Pipeline.process()` inside a `Prefetcher(depth=48)` loop.
- **Bottlenecks in the original pipeline**:
  1. `Detector.detect()` created a new `ort.InferenceSession` from disk on every processed frame.
  2. `vcount/models.py` configured `ORT_PARALLEL` with `intra_op_num_threads = logical_cores` and `inter_op_num_threads = logical_cores`, causing thread oversubscription on CPU.
  3. `Prefetcher` buffered up to 48 full-resolution frames ahead, inflating peak RAM (up to 1,703 MB on 4K) and per-frame latency (4.6–7.7 s).
  4. `Pipeline.process()` ran `store.save_frame()` to write undocumented full-resolution PNGs on entry/exit events.
  5. Empty frames unconditionally triggered a full-frame BGR copy/flip and second detector pass.
  6. `Pipeline._recognise()` ran Umeyama SVD alignment, `cv2.warpAffine`, and Laplacian sharpness before checking cheap quality bounds (`det.score`, `det.size`, `frontalness`).
  7. `Gallery.add()` rebound a local slice (`lst = lst[:1] + lst[2:]`) instead of mutating the per-ID embedding list, allowing embeddings to grow past `max_per_id`.
  8. `Store.add_event()` committed SQLite rows before `Store.flush()` wrote JPEG crops, leaving a crash window on `SIGKILL`/`TerminateProcess`.

### Optimized Architecture
- **Single-session sequential CPU inference** ([vcount/models.py](vcount/models.py), [vcount/detector.py](vcount/detector.py)): `Detector` reuses one pre-initialized `ort.InferenceSession` with `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, and `intra_op_num_threads=6` (`min(6, os.cpu_count())` when `num_threads=0`).
- **Preallocated detector preprocessing & vectorized postprocessing** ([vcount/detector.py](vcount/detector.py)): Reuses a preallocated `(1, 3, H, W)` normalized blob buffer (converting only the active resized region), pre-filters detections in logit space before `exp()`, passes NumPy arrays directly to `cv2.dnn.NMSBoxes`, and skips NMS on single-box outputs.
- **Low-latency smart mirror fallback** ([vcount/detector.py](vcount/detector.py), [vcount/pipeline.py](vcount/pipeline.py)): Flips the already-resized `640×362` image rather than copying/resizing the full-resolution frame, and runs mirror fallback when tracks are active or every 3rd empty detection cycle.
- **Skip-aware video decoding & low-memory prefetch** ([vcount/source.py](vcount/source.py), [vcount/pipeline.py](vcount/pipeline.py)): `PREFETCH_FRAMES=2` caps memory and drops p50 latency below ~100 ms; for `VideoSource` with `detection_frame_skip > 1`, skipped frames use `VideoCapture.grab()` without BGR conversion while keeping `frames_read` and `frames_processed` intact.
- **Pre-alignment quality short-circuit & bounded gallery** ([vcount/align.py](vcount/align.py), [vcount/recognition.py](vcount/recognition.py), [vcount/tracker.py](vcount/tracker.py)): `pre_quality()` rejects small, low-confidence, or non-frontal faces before `align_face()` and `sharpness()`; `Gallery.add()` caps per-ID embeddings in-place (`del lst[1]`) and caches per-ID matrices; `Tracker.update()` avoids O(N) object scans.
- **Crash-safe persistence** ([vcount/store.py](vcount/store.py)): Face crops are JPEG-encoded and atomically replaced (`os.replace`) **before** SQLite `commit()`, and `_reconcile_jsonl()` recovers both `events.jsonl` and `events.log` from committed database rows after an unclean kill. Undocumented `save_frame()` PNG writes are removed from the hot path.

## System Requirements & Test Hardware

- **Python**: 3.12 (tested on Python 3.12.10; 3.11+ compatible)
- **Execution**: CPU-only (`onnxruntime` `CPUExecutionProvider`)
- **Test Hardware**:
  - **CPU**: AMD Ryzen 5 8645HS w/ Radeon 760M Graphics (6 physical cores / 12 logical processors, ~4.29 GHz)
  - **GPU**: Integrated Radeon 760M present on chip, **unused** (CPU-only execution)
  - **RAM**: 15.23 GB physical memory
  - **OS**: Windows

## Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py    # downloads into models/ and checks sha256
```

Pinned dependencies ([requirements.txt](requirements.txt)): `numpy==2.3.5`, `onnx==1.23.2`, `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `psutil==7.2.2`, `pytest==9.1.1`.

Model weights (unchanged original ONNX files in `models/`):
- `models/yolov8n-face.onnx` (12,337,649 bytes)
- `models/w600k_mbf.onnx` (13,616,099 bytes)

## Videos

Open https://drive.google.com/drive/folders/1ItGjsE9Txn2nJzQ8VAMUNOMkwaDMzCw8 and download the 23 videos in its **Video Datasets** folder (22 `record_20250620_*.mp4` recordings and `video_sample1.mp4`) into `data/`. Video files are git-ignored.

## Run

### Video File Input

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

### Live RTSP Stream Input

```bash
python run.py --source rtsp://user:password@camera-ip:554/stream --config config.json --out out_rtsp/
```

`--source` takes a video file or an `rtsp://` URL; `--out` is the output directory.

- A file is processed to the end, then the program exits with code 0.
- A live stream runs until Ctrl+C or SIGTERM.
- If a live stream drops, it is reconnected.
- Ctrl+C or SIGTERM stops cleanly at any time: pending events are written and `metrics.json` is saved.
- Running again into an existing output directory continues it: known faces are loaded from `visitors.db`, so a returning visitor keeps their `face_id`.

Speed figures for each run (FPS and per-frame latency) are written to `out/metrics.json`.

## Scorecard (`eval.py`)

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
```

Compare against a saved baseline and test crash recovery:

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baselines/baseline_190324.json
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_kill/ --kill-after 5
```

Unit tests:

```bash
pytest -v
```

| Row | What it reports |
| --- | --- |
| Speed | Frames per second, as a multiple of real time, and the first and last tenth of the run. With `--baseline`, the speedup over the baseline. |
| Latency | Per frame, from read to processed: typical (p50), p95 and worst case. |
| CPU | CPU-seconds used, and the average number of cores busy. |
| Memory | Peak resident memory, and growth from early in the run to the end. |
| Output check | Every entry has an exit, and every event has its face crop (present and decodable), its database row and its `events.log` line. With `--baseline`, whether the events still match the baseline's. |

## Configuration (`config.json`)

Verified final configuration:

```json
{
  "num_threads": 6,
  "detection_frame_skip": 2,
  "det_input_size": 640,
  "det_conf": 0.5,
  "min_face_px": 32,
  "track_max_age_s": 1.0,
  "exit_grace_s": 2.0,
  "registration_min_quality": 0.5,
  "match_threshold": 0.4,
  "models": {
    "detector": "models/yolov8n-face.onnx",
    "recognizer": "models/w600k_mbf.onnx"
  }
}
```

| Key | Meaning |
| --- | --- |
| `detection_frame_skip` | Run detection on every N-th frame (`2` preserves 100% baseline events; `3+` degrades IoU tracking). |
| `det_input_size` | Detector input size in pixels; a multiple of 32. |
| `det_conf` | Minimum detector confidence. |
| `min_face_px` | Faces whose shorter side is smaller than this are ignored. |
| `track_max_age_s` | Seconds a track is kept without a matching detection. |
| `match_threshold` | Cosine similarity at or above which a face matches a known visitor. |
| `registration_min_quality` | Crop quality threshold (0–1). Quality is the lowest of detector score, face size, sharpness and frontalness. |
| `exit_grace_s` | Grace period for exits, in seconds. |
| `num_threads` | CPU threads for ONNX Runtime (`6` aligns with physical cores; `0` auto-selects `min(6, cpu_count)`). |
| `models` | Paths to the detector and recogniser ONNX files, relative to `config.json`. |

## Performance Summary

Measured on `AMD Ryzen 5 8645HS` (CPU-only, `eval.py --baseline`):

- `record_20250620_190324.mp4`: **7.59 fps → 37.39 fps** (**4.93×** speedup, `1.49×` real time), p50 latency **7652.9 ms → 98.7 ms**, CPU **817.8 s → 271.4 s**, peak RAM **906 MB → 337 MB**, **6/6** baseline events matched.
- `video_sample1.mp4` (4K): **10.25 fps → 36.96 fps** (**3.61×** speedup, `1.23×` real time), p50 latency **4633.0 ms → 81.5 ms**, CPU **104.8 s → 55.0 s**, peak RAM **1703 MB → 574 MB**, **12/12** baseline events matched.
- `record_20250620_183903.mp4`: **7.65 fps → 36.54 fps** (**4.78×** speedup, `1.46×` real time), p50 latency **7490.6 ms → 102.8 ms**, CPU **860.9 s → 308.9 s**, peak RAM **895 MB → 337 MB**, **12/12** baseline events matched.

See [RESULTS.md](RESULTS.md) for full benchmarks, ablation tables, and crash-recovery checks.

## Output (`--out` directory)

```
events.jsonl            one JSON object per event
events.log              human-readable log: tracking, embedding, recognition, registration, entry, exit
visitors.db             SQLite: faces and events
metrics.json            speed figures, written at shutdown
logs/entries/YYYY-MM-DD/<face_id>_entry_<video_time_s>.jpg
logs/exits/YYYY-MM-DD/<face_id>_exit_<video_time_s>.jpg
```

Sample output text logs (`events.jsonl`, `events.log`, `metrics.json`) from `record_20250620_190324.mp4` are included in `sample_output/`; face crop JPEGs (`logs/`) and biometric SQLite embeddings (`visitors.db`) are generated locally on run and excluded from Git via `.gitignore` for privacy.

## Assumptions & Known Limitations

- `eval.py --repeat N` requires `ffmpeg` on `PATH` (`ffmpeg` is not installed in the test environment, so `--repeat` was not executed).
- RTSP stream reconnection logic in `vcount/source.py` was preserved intact, but live RTSP input was not benchmarked against a live camera stream in this offline test environment.
- `detection_frame_skip=2` and `INTER_AREA` downscaling are retained because `skip>=3` or `INTER_LINEAR`/`pyrDown` dropped small faces (`~40 px`) and altered event matching.

## Code

```
run.py                  command line, signals, metrics.json
eval.py                 the scorecard
tests/test_vcount.py    unit and crash-recovery tests
vcount/source.py        video file and live stream input
vcount/models.py        model loading and thread settings
vcount/detector.py      YOLOv8n-face detector
vcount/align.py         face crops for the recogniser, and crop quality
vcount/recognition.py   ArcFace embeddings and the face gallery
vcount/tracker.py       IoU tracker
vcount/visits.py        entry and exit logic
vcount/pipeline.py      the per-frame pipeline and the frame loop
vcount/store.py         database, events.jsonl, events.log and crops
```

## Model Licences

- `w600k_mbf.onnx` (InsightFace `buffalo_s`): InsightFace's pretrained models are available for **non-commercial research purposes only**. See https://github.com/deepinsight/insightface#license.
- `yolov8n-face.onnx`: YOLOv8-face by derronqi (https://github.com/derronqi/yolov8-face), GPL-3.0, built on Ultralytics YOLOv8 (AGPL-3.0). The ONNX export comes from https://github.com/hpc203/yolov8-face-landmarks-opencv-dnn.

This project is a part of a hackathon run by https://katomaran.com
