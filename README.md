# GUARDEx Vision — Conveyor Intelligence System

## Project Overview

GUARDEx Vision is a lightweight, CPU-friendly real-time conveyor belt monitoring system built with Python, OpenCV, NumPy, and Streamlit for fixed CCTV-style or webcam feeds. It counts unique objects crossing a virtual line, tracks individual objects with persistent IDs, estimates per-object speeds using real elapsed timestamps, and measures conveyor belt speed independently via sparse Lucas-Kanade optical flow.

## Features

- **Foreground Object Detection ([detector.py](file:///d:/AntiGravity%20Projects/Guardex_CyberCam/detector.py))**: MOG2 background subtraction with shadow removal, Gaussian noise blur, morphological opening/closing, configurable detection ROI, minimum contour area filtering, sudden lighting-jump recovery, and background-adaptation freeze when the belt stops.
- **Multi-Object Tracking & Counting ([tracker.py](file:///d:/AntiGravity%20Projects/Guardex_CyberCam/tracker.py))**: 1-to-1 centroid + area-consistency matching, tentative confirmation (`min_hits`), temporary disappearance tolerance (`max_disappeared`), virtual line crossing with hysteresis deadband (`deadband_px`) to prevent jitter double-counts, and directional tracking (`total_count`, `forward_count`, `reverse_count`).
- **Timestamp-Based Object Speed ([speed_estimator.py](file:///d:/AntiGravity%20Projects/Guardex_CyberCam/speed_estimator.py))**: Computes displacement over real elapsed timestamps (`time.perf_counter()`), smooths noisy deltas with EMA, supports optional pixel-to-metre calibration, and separates camera-relative speed from belt-relative speed.
- **Independent Belt Speed ([belt_analyzer.py](file:///d:/AntiGravity%20Projects/Guardex_CyberCam/belt_analyzer.py))**: Sparse Lucas-Kanade optical flow with forward-backward consistency checks on a separate belt-only ROI, excluding foreground object masks so belt measurements never rely on object tracking. Detects temporary stops and flags `LOW CONFIDENCE` when surface texture is insufficient.
- **Two User Interfaces**:
  - **Streamlit Industrial Dashboard ([dashboard.py](file:///d:/AntiGravity%20Projects/Guardex_CyberCam/dashboard.py))**: Dark monitoring UI (`GUARDEx Vision — Conveyor Monitoring`) with Start/Stop camera controls, live annotated feed, KPI cards, tracked object speed table, object & belt speed history charts, and live ROI/calibration sidebar controls.
  - **Standalone OpenCV Window ([main.py](file:///d:/AntiGravity%20Projects/Guardex_CyberCam/main.py))**: Low-overhead CLI/desktop window supporting live webcams and video files.

## Architecture

```text
Guardex_CyberCam/
├── main.py             # Standalone OpenCV CLI + shared ConveyorWorker & _step_pipeline
├── dashboard.py        # Streamlit monitoring UI (isolated from camera/CV thread)
├── config.py           # Dataclass configs (camera, detector, tracker, line, speed, belt, calibration)
├── detector.py         # MOG2 background subtraction & contour extraction
├── tracker.py          # Centroid tracking & hysteresis virtual line counting
├── speed_estimator.py  # Timestamp-based per-object camera & belt-relative speed
├── belt_analyzer.py    # Independent Lucas-Kanade optical flow belt analyzer
├── requirements.txt    # Runtime and test dependencies
├── assets/             # Calibration aids / static assets
├── recordings/         # Local test clips (ignored by git except .gitkeep)
├── output/             # Local exported outputs (ignored by git except .gitkeep)
└── tests/              # Pytest unit, dashboard, and scenario integration tests
```

## Hardware Requirements

- **Camera**: Fixed USB webcam or CCTV video stream (tested on `Chicony USB2.0 Camera` at index `0`, `1280x720`).
- **Compute**: Standard x86_64 CPU (Windows 10/11). No NVIDIA GPU or CUDA toolkit is required; all algorithms are CPU-friendly OpenCV/NumPy operations.

## Installation

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running Instructions

> Run only one camera interface at a time when using a physical webcam, as Windows grants exclusive webcam access to a single process.

### 1. Streamlit Industrial Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

### 2. Standalone OpenCV Window

Live webcam index `0`:

```powershell
.\.venv\Scripts\python.exe main.py
```

With custom detection ROI, belt-only optical flow ROI, and calibration:

```powershell
.\.venv\Scripts\python.exe main.py --roi 100 80 1080 500 --belt-roi 100 580 1080 110 --px-per-meter 450
```

On a recorded video file:

```powershell
.\.venv\Scripts\python.exe main.py --video recordings/sample.mp4
```

Press `q`, `Q`, or `ESC` to close the OpenCV window cleanly.

## Calibration Instructions

1. Place a flat object or ruler of known physical length `L` (in metres) directly on the conveyor belt surface in the camera's field of view.
2. Measure its pixel span `P` along the conveyor plane in the captured frame (at your target resolution, e.g. `1280x720` or `640x480`).
3. Compute `pixels_per_meter = P / L`.
4. Enable **Pixel-to-Metre Calibration** in the Streamlit sidebar (or pass `--px-per-meter <value>` to `main.py`).
5. Without calibration, the system outputs `px/s` and explicitly marks `m/s` as `Uncalibrated`.

## Testing Instructions

Run the full automated unit, dashboard, and scenario test suite:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Smoke-test live webcam index `0` from the CLI:

```powershell
.\.venv\Scripts\python.exe main.py --frames 25
```

## Known Limitations

- **Fixed Camera Assumption**: Camera vibration, panning, or autofocus breathing introduces false foreground blobs and corrupts optical flow.
- **Belt Texture Requirement**: A static webcam pointed at a plain wall or a completely uniform solid-color belt cannot produce reliable conveyor belt motion; `BeltAnalyzer` explicitly reports `Unavailable` (`LOW CONFIDENCE`) rather than fabricating speed or substituting object speed.
- **No Perspective Homography**: Single-scalar `pixels_per_meter` assumes an approximately overhead camera view; steep camera angles introduce perspective scale error across the belt width.
- **Touching & Occluded Objects**: Contour segmentation merges touching objects into a single bounding box, and centroid tracking without appearance features can drop or swap IDs under prolonged occlusion.
- **USB 2.0 Frame Rate**: On USB 2.0 webcams (such as the tested `Chicony USB2.0 Camera`), `1280x720` capture measured ~`10 FPS`; switch to `--width 640 --height 480` (or `640 x 480` in the dashboard) if higher FPS is needed for fast objects.

---

## Submission Summary

This project implements a modular, CPU-first conveyor monitoring pipeline for Guardex AI without heavy deep learning models. Background subtraction (`MOG2`) and morphological contour filtering extract moving items; centroid matching with size tie-breaking and disappearance tolerance maintains stable IDs; a hysteresis virtual line counts each confirmed object once while distinguishing opposite-direction motion; timestamped displacement separates camera-relative from belt-relative object speeds; and sparse Lucas-Kanade optical flow on a separate masked belt ROI independently tracks belt speed and stops. Both a standalone OpenCV interface and a dark industrial Streamlit dashboard are provided and verified with automated tests and live webcam capture.

## 1–2 Minute Demo Recording Plan

1. **0:00–0:20 — System Overview & Dashboard Launch**: Show the project folder structure briefly, launch `streamlit run dashboard.py`, and click **Start Camera** to display `GUARDEx Vision — Conveyor Monitoring` with live FPS and status indicators.
2. **0:20–0:45 — Detection, Tracking & Counting**: Pass 2–3 objects across the virtual counting line at varied spacing (and one in the reverse direction) to demonstrate persistent IDs, hysteresis counting (`Total Passed`, `Fwd`/`Rev`), and the tracked object speed table.
3. **0:45–1:10 — Speed & Calibration**: Toggle **Pixel-to-Metre Calibration** in the sidebar to show the live transition from `px/s` (`Uncalibrated`) to `m/s`, and highlight the object & belt speed history charts.
4. **1:10–1:35 — Belt Optical Flow & Belt Stop / Confidence**: Switch input to a recorded textured conveyor clip (or textured scrolling surface) showing independent **Belt Speed**, pause playback/surface to show `STOPPED` detection, and point to a blank surface to show honest `Unavailable (LOW CONFIDENCE)` handling.
5. **1:35–1:55 — Standalone OpenCV Mode & Wrap-Up**: Click **Stop Camera**, launch `python main.py` briefly to show the standalone OpenCV live window, press `Q` to exit cleanly, and summarize key limitations.
