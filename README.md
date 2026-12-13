# Guardex Conveyor Intelligence System

Lightweight, CPU-friendly real-time conveyor monitoring system built with Python, OpenCV, NumPy, and Streamlit for fixed CCTV/webcam monitoring.

## Project Structure

```text
Guardex_CyberCam/
├── main.py             # Standalone OpenCV interface + shared ConveyorWorker pipeline
├── dashboard.py        # Streamlit industrial monitoring dashboard (GUARDEx Vision)
├── config.py           # Camera, ROI, tracker, line, speed, belt-flow, and calibration configs
├── detector.py         # MOG2 background subtraction, morphology, and contour detection
├── tracker.py          # Centroid-based tracking with unique IDs and virtual line counting
├── speed_estimator.py  # Timestamp-based camera-relative & belt-relative object speeds
├── belt_analyzer.py    # Independent Lucas-Kanade optical flow conveyor belt speed & stop detection
├── requirements.txt    # Python dependencies
├── assets/             # Calibration targets / diagrams / static assets
├── recordings/         # Saved test clips or conveyor recordings
├── output/             # Exported metrics or annotated video outputs
└── tests/              # Unit, dashboard, and synthetic integration tests
```

## Setup

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Launching the Two Interfaces

> Do not run both interfaces against the same physical webcam simultaneously, as Windows camera drivers grant exclusive access to a single process at a time.

### 1. Streamlit Industrial Dashboard

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard.py
```

Features:
- Start/Stop camera controls and live annotated feed (`GUARDEx Vision — Conveyor Monitoring`).
- KPI cards for total objects passed, independent belt speed, measured FPS, and camera status.
- Tracked object speed table (`px/s`, calibrated `m/s`, and belt-relative speed) and speed history charts.
- Sidebar controls for physical calibration (`pixels_per_meter`), Detection ROI, Belt-Only Optical Flow ROI, minimum object area, and counting line rules.

### 2. Standalone OpenCV Live Window

Live webcam index `0`:

```powershell
.\.venv\Scripts\python.exe main.py
```

With custom detection ROI, belt-only ROI, and physical calibration:

```powershell
.\.venv\Scripts\python.exe main.py --roi 100 80 1080 500 --belt-roi 100 580 1080 110 --px-per-meter 450
```

On a recorded video file:

```powershell
.\.venv\Scripts\python.exe main.py --video recordings/sample.mp4
```

Press `q`, `Q`, or `ESC` to close the OpenCV window cleanly.

## Running Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Assumptions & Limitations

- **Fixed Camera**: Background subtraction assumes a stationary camera; camera shake or panning causes false foreground blobs and invalid optical flow.
- **Physical Calibration**: Speeds are reported in `px/s` unless `pixels_per_meter` is calibrated on the conveyor plane. Perspective distortion from angled cameras is not homography-corrected.
- **Belt Optical Flow Texture Requirement**: A normal stationary webcam background cannot simulate moving belt speed. `BeltAnalyzer` requires visible texture (belt ribs, seams, markings, rollers) inside the belt-only ROI; on featureless surfaces it reports `Unavailable` (`LOW CONFIDENCE`) rather than fabricating speed or substituting object speed.
- **Occlusions & Touching Objects**: Contour-based detection merges touching items into one blob, and heavy occlusions longer than `max_disappeared` frames retire the track ID.
