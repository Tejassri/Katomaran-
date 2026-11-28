# Visitor Counter Optimization Results

## Hardware & Environment

- **CPU**: AMD Ryzen 5 8645HS w/ Radeon 760M Graphics (6 physical cores, 12 logical processors, ~4.29 GHz)
- **GPU**: Integrated Radeon 760M (unused; all inference runs CPU-only via `CPUExecutionProvider`)
- **RAM**: 15.23 GB physical memory
- **OS**: Windows
- **Python**: 3.12.10 (`.venv`)
- **Packages**: `numpy==2.3.5`, `onnx==1.23.2`, `onnxruntime==1.31.1`, `opencv-python-headless==4.14.0.94`, `psutil==7.2.2`, `pytest==9.1.1`
- **Model Weights**: Unchanged original ONNX models (`models/yolov8n-face.onnx`, `models/w600k_mbf.onnx`)

---

## Final Configuration (`config.json`)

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

---

## Baseline vs. Final Performance Comparison

### 1. Primary Documented Video: `data/record_20250620_190324.mp4`
*(2688×1520, 25.03 fps, 1502 frames, 60.0 s)*

| Metric | Original Repository | Final Optimized Version | Change |
| --- | --- | --- | --- |
| Total processing time (`wall_s_end_to_end`) | 199.2 s | 41.26 s | **-79.3%** (4.83× faster wall) |
| FPS | 7.59 fps (0.30× RT) | 37.39 fps (1.49× RT) | **4.93×** |
| First tenth / Last tenth FPS | 7.96 / 6.75 fps (-15%) | 38.78 / 39.39 fps (+2%) | Steady throughput |
| Per-frame latency (p50 / p95 / max) | 7652.9 / 8091.8 / 8320.6 ms | 98.7 / 148.7 / 255.5 ms | **-98.7%** p50 |
| CPU utilization | 817.8 CPU-s (4.11 cores, 34.2%) | 271.4 CPU-s (6.58 cores, 54.8%) | **-66.8%** CPU-seconds |
| RAM usage (peak / growth) | 906 MB (-6.8 MB) | 337 MB (+0.4 MB) | **-62.8%** peak RAM |
| Entry events | 3 | 3 | Exact match |
| Exit events | 3 | 3 | Exact match |
| Unique visitors | 3 | 3 | Exact match |
| Evaluation score (`eval.py`) | PASS (6 events, 3 visitors) | PASS (6/6 baseline events matched) | Output unchanged |

### 2. 4K Crowd Video: `data/video_sample1.mp4`
*(3840×2160, 29.97 fps, 240 frames, 8.0 s)*

| Metric | Original Repository | Final Optimized Version | Change |
| --- | --- | --- | --- |
| Total processing time (`wall_s_end_to_end`) | 24.69 s | 7.83 s | **-68.3%** |
| FPS | 10.25 fps (0.34× RT) | 36.96 fps (1.23× RT) | **3.61×** |
| Per-frame latency (p50 / p95 / max) | 4633.0 / 5284.4 / 5377.1 ms | 81.5 / 123.5 / 134.1 ms | **-98.2%** p50 |
| CPU utilization | 104.8 CPU-s (4.24 cores, 35.4%) | 55.0 CPU-s (7.03 cores, 58.6%) | **-47.5%** CPU-seconds |
| RAM usage (peak / growth) | 1703 MB (-776.4 MB) | 574 MB (+3.6 MB) | **-66.3%** peak RAM |
| Entry events | 6 | 6 | Exact match |
| Exit events | 6 | 6 | Exact match |
| Unique visitors | 6 | 6 | Exact match |
| Evaluation score (`eval.py`) | PASS (12 events, 6 visitors) | PASS (12/12 baseline events matched) | Output unchanged |

### 3. Multi-Visitor Video: `data/record_20250620_183903.mp4`
*(2688×1520, 25.03 fps, 1502 frames, 60.0 s)*

| Metric | Original Repository | Final Optimized Version | Change |
| --- | --- | --- | --- |
| Total processing time (`wall_s_end_to_end`) | 197.75 s | 42.25 s | **-78.6%** |
| FPS | 7.65 fps (0.31× RT) | 36.54 fps (1.46× RT) | **4.78×** |
| Per-frame latency (p50 / p95 / max) | 7490.6 / 8225.1 / 8912.4 ms | 102.8 / 141.2 / 174.8 ms | **-98.6%** p50 |
| CPU utilization | 860.9 CPU-s (4.35 cores, 36.3%) | 308.9 CPU-s (7.31 cores, 60.9%) | **-64.1%** CPU-seconds |
| RAM usage (peak / growth) | 895 MB (-6.0 MB) | 337 MB (+1.3 MB) | **-62.3%** peak RAM |
| Entry events | 6 | 6 | Exact match |
| Exit events | 6 | 6 | Exact match |
| Unique visitors | 6 | 6 | Exact match |
| Evaluation score (`eval.py`) | PASS (12 events, 6 visitors) | PASS (12/12 baseline events matched) | Output unchanged |

---

## Profiling & Configuration Ablation

### Baseline Bottleneck Profile (`video_sample1.mp4`)
- `detector.detect`: **80.4%** of wall time (`21.57 s`, `179.73 ms/call`), of which `ort.InferenceSession` creation per frame consumed **51.5%** (`13.83 s`, `115.22 ms/call`).
- `source.read`: **16.9%** (`4.53 s`).
- `store.save_frame` (full-frame PNGs): **10.4%** (`2.78 s`, `309.14 ms/call`).
- `pipeline._recognise`: **5.6%** (`1.50 s`, 1,527 `align_face` + `sharpness` calls for only 15 `embedder.embed` calls).

### Thread & Execution Mode Micro-benchmark (`bench_ort.py`)
| Mode / Threads | YOLOv8n-face Latency (CPU) | ArcFace Latency (CPU) |
| --- | --- | --- |
| `ORT_PARALLEL` 12 intra / 12 inter | 76.68 ms (812.5 ms CPU) | 20.97 ms (227.1 ms CPU) |
| `ORT_SEQUENTIAL` 12 intra / 1 inter | 34.07 ms (359.4 ms CPU) | 8.48 ms (87.0 ms CPU) |
| `ORT_SEQUENTIAL` 8 intra / 1 inter | 28.01 ms (218.2 ms CPU) | 7.26 ms (53.6 ms CPU) |
| `ORT_SEQUENTIAL` 6 intra / 1 inter | 31.99 ms (199.5 ms CPU) | 5.83 ms (36.7 ms CPU) |
| `ORT_SEQUENTIAL` 4 intra / 1 inter | 36.65 ms (142.7 ms CPU) | 6.23 ms (27.1 ms CPU) |

End-to-end `eval.py` thread sweep on `record_20250620_190324.mp4` and `video_sample1.mp4`:
- `num_threads=8` (`0` before final cap): `40.41 fps` / `324.0 CPU-s` (`190324`), `38.20 fps` / `64.6 CPU-s` (`sample1`)
- `num_threads=6` (**selected**): `38.96 fps` / `266.6 CPU-s` (`190324`), `38.44 fps` / `53.2 CPU-s` (`sample1`) — best balance of throughput, worst-case latency, and physical-core efficiency
- `num_threads=4`: `37.48 fps` / `193.2 CPU-s` (`190324`), `36.76 fps` / `42.5 CPU-s` (`sample1`)

### Resize, Frame Skip & Mirror Ablations
| Variant | `video_sample1` FPS / Match | `190324` FPS / Match | `183903` FPS / Match |
| --- | --- | --- | --- |
| `INTER_AREA`, `skip=2`, `mirror=smart` | 31.02 fps / **12/12** | 36.24 fps / **6/6** | 32.07 fps / **12/12** |
| `INTER_AREA`, `skip=2`, `mirror=off` | 32.41 fps / 12/12 | 41.93 fps / 6/6 | 37.29 fps / 12/12 |
| `pyrDown+INTER_AREA`, `skip=2`, `mirror=smart` | 30.89 fps / 4/12 (missed visitor) | 35.73 fps / 5/6 | 31.93 fps / 8/12 |
| `INTER_LINEAR`, `skip=2`, `mirror=smart` | 33.58 fps / 4/12 (missed visitor) | 36.37 fps / 6/6 | 33.69 fps / 10/12 |
| `INTER_AREA`, `skip=3`, `mirror=smart` | 38.18 fps / 5/12 | 50.69 fps / 3/6 | 45.89 fps / 4/12 |
| `INTER_AREA`, `skip=4`, `mirror=smart` | 45.88 fps / 2/12 | 60.28 fps / 2/6 | 55.62 fps / 1/12 |

Additional mirror validation across 6 more recordings (`184049`, `184302`, `184807`, `190425`, `190828`, `191230`):
- `mirror=off` failed 1 event timing on `record_20250620_184807.mp4` (`17/18` matched).
- `mirror=smart` matched **100%** of events across all 6 additional videos (`4/4`, `2/2`, `18/18`, `4/4`, `4/4`, `4/4`) — **66/66 events matched across all 9 tested videos**.

---

## Optimization Techniques Implemented

1. **Session Reuse & Thread Tuning** (`vcount/models.py`, `vcount/detector.py`): Eliminated per-frame `ort.InferenceSession` creation; switched to `ORT_SEQUENTIAL`, `inter_op_num_threads=1`, `ORT_ENABLE_ALL`, `num_threads=6`.
2. **Preallocated Normalized Detector Buffer & Logit Prefilter** (`vcount/detector.py`): Preallocated `(1, 3, 640, 640)` tensor padded with `114/255`, converting only the active resized frame region; filtered cells in logit space before `exp()`; passed NumPy arrays directly to `cv2.dnn.NMSBoxes`.
3. **Smart Mirror Fallback** (`vcount/detector.py`, `vcount/pipeline.py`): Horizontally flips the already-resized `640×362` image only when tracks are active or every 3rd empty detection cycle (within the 0.25 s event tolerance).
4. **Skip-Aware Decode & Memory Reduction** (`vcount/source.py`, `vcount/pipeline.py`): Reduced `PREFETCH_FRAMES` from `48` to `2`; used `VideoCapture.grab()` without BGR conversion on skipped `VideoSource` frames; removed undocumented full-frame `save_frame()` PNG writes.
5. **Pre-Alignment Quality Short-Circuit & Bounded Gallery** (`vcount/align.py`, `vcount/recognition.py`, `vcount/tracker.py`): Checked `det.score`, `det.size`, and scalar `frontalness` prior to Umeyama SVD + `cv2.warpAffine` + `cv2.Laplacian`; fixed `Gallery.add()` to drop old embeddings in-place (`del lst[1]`) and cached per-ID matrices; indexed `Tracker.update()` sets.
6. **Atomic Crash-Consistent Event Logging** (`vcount/store.py`): Encodes and atomically writes JPEG face crops (`os.replace`) **before** committing to `visitors.db`, and reconciles both `events.jsonl` and `events.log` on restart.

---

## Verification Status Summary

### Verified
- **Dataset verification**: All 23 `.mp4` videos in `data/` opened and decoded via OpenCV (`22 × 2688×1520 @ 25.03 fps`, `1 × 3840×2160 @ 29.97 fps`).
- **Baseline & final optimized scorecards**: Measured via `eval.py --baseline` on `record_20250620_190324.mp4` (`4.93×` speedup), `video_sample1.mp4` (`3.61×` speedup), and `record_20250620_183903.mp4` (`4.78×` speedup).
- **CPU & RAM measurements**: CPU-seconds cut by `47.5%–66.8%`; peak RSS memory cut by `62.3%–66.3%`; p50 latency cut by `98.2%–98.7%`.
- **Event correctness, crops, DB & JSONL**: `eval.py` output check `PASS` (`100%` baseline event match across all 3 baseline videos; `66/66` events matched across 9 tested videos; byte-identical `events.jsonl` in `sample_output/`).
- **Crash recovery (`eval.py --kill-after`)**: Passed on `video_sample1.mp4` (`--kill-after 1`), `record_20250620_190324.mp4` (`--kill-after 5`), and `record_20250620_184807.mp4` (`--kill-after 3`).
- **Unit & mocked RTSP `LiveSource` tests (`pytest -v`)**: 7/7 passed, including simulated `LiveSource` reconnection, monotonic PTS across stream drops, resource cleanup, and `Pipeline`/`run` survivability (clearly simulated with `_FakeCapture`, **not** a live camera stream).

### Not Yet Verified
- **Live RTSP performance against an actual camera**: No live `rtsp://` stream is available in this environment, so live camera throughput and network latency have not been benchmarked.
- **FFmpeg repeated evaluation (`eval.py --repeat N`)**: `ffmpeg` is not on `PATH` (`shutil.which("ffmpeg") == None`). Automated installation attempts via `winget` (`Gyan.FFmpeg` and `Gyan.FFmpeg.Essentials`) timed out downloading from `github.com/GyanD/codexffmpeg/releases` (`InternetOpenUrl() failed: 0x80072ee2`).
  - **Manual install on Windows**: Download the FFmpeg release build from https://www.gyan.dev/ffmpeg/builds/ (or retry `winget install -e --id Gyan.FFmpeg.Essentials`), extract `bin\ffmpeg.exe` to e.g. `C:\ffmpeg\bin`, add `C:\ffmpeg\bin` to user `PATH`, open a new terminal, verify `ffmpeg -version`, then run:
    ```bash
    python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_repeat3/ --repeat 3 --baseline baselines/baseline_190324.json
    ```

### Remaining Submission Requirement
- **Mandatory Loom or YouTube demonstration video**: Not yet recorded or uploaded. See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) and the walkthrough plan below.

---

## Demonstration Video Plan (Mandatory Review Deliverable)

*Note: No video has been recorded or uploaded automatically.* See [DEMO_SCRIPT.md](DEMO_SCRIPT.md) for the full 3–5 minute presenter script, terminal commands, and Windows recording instructions:

1. **Setup & Environment**: Show `python --version` (`3.12.10`), `.venv` activation, `models/` (`yolov8n-face.onnx`, `w600k_mbf.onnx`), and `config.json`.
2. **Run Visitor Counter**: Execute `python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/`.
3. **Inspect Generated Outputs**: Show `out/events.jsonl`, `out/events.log`, saved JPEG crops in `out/logs/entries/` and `out/logs/exits/`, and SQLite rows in `out/visitors.db`.
4. **Run Evaluation Scorecard & Baseline Comparison**: Execute `python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baselines/baseline_190324.json` showing the `4.93×` speedup and `6/6` matching events.
5. **Run Crash Recovery & Tests**: Execute `python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_kill/ --kill-after 5` and `pytest -v`.
