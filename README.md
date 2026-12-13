# Guardex Conveyor Intelligence System

Lightweight, CPU-friendly real-time conveyor monitoring system built with Python and OpenCV for fixed CCTV/webcam monitoring.

## Project Structure

```text
Guardex_CyberCam/
├── main.py             # Entry point integrating detection, tracking, counting, speeds & belt flow
├── config.py           # Camera, ROI, tracker, line, speed, belt-flow, and calibration configs
├── detector.py         # MOG2 background subtraction, morphology, and contour detection
├── tracker.py          # Centroid-based tracking with unique IDs and virtual line counting
├── speed_estimator.py  # Timestamp-based camera-relative & belt-relative object speeds
├── belt_analyzer.py    # Independent Lucas-Kanade optical flow conveyor belt speed & stop detection
├── dashboard.py        # Streamlit industrial monitoring dashboard (pending)
├── requirements.txt    # Python dependencies
├── assets/             # Calibration targets / diagrams / static assets
├── recordings/         # Saved test clips or conveyor recordings
├── output/             # Exported metrics or annotated video outputs
└── tests/              # Unit & synthetic integration tests
```

## Setup

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Running the Core Pipeline

Run on live webcam index `0`:

```powershell
.\.venv\Scripts\python.exe main.py
```

Run with custom detection ROI, separate belt-only optical-flow ROI, and physical calibration:

```powershell
.\.venv\Scripts\python.exe main.py --roi 100 80 1080 500 --belt-roi 100 580 1080 110 --px-per-meter 450
```

Run on a recorded video file:

```powershell
.\.venv\Scripts\python.exe main.py --video recordings/sample.mp4
```

Press `q`, `Q`, or `ESC` to close the display window cleanly.

## Assumptions & Limitations

- **Fixed Camera**: Background subtraction assumes a stationary camera; camera shake or panning causes false foreground blobs and invalid optical flow.
- **Physical Calibration**: Speeds are reported in `px/s` unless `--px-per-meter` (`CalibrationConfig.pixels_per_meter`) is calibrated on the conveyor plane. Perspective distortion from angled cameras is not homography-corrected.
- **Belt Optical Flow Texture Requirement**: A normal stationary webcam background cannot simulate moving belt speed. `BeltAnalyzer` requires visible texture (belt ribs, seams, markings, rollers) inside the belt-only ROI; on featureless surfaces it flags `LOW CONFIDENCE` rather than fabricating speed or substituting object speed.
- **Occlusions & Touching Objects**: Centroid tracking + contour extraction assumes objects remain reasonably separated; touching boxes can merge into one contour, and heavy occlusions longer than `max_disappeared` frames will retire the track ID.
- **Pending**: Streamlit monitoring dashboard ([dashboard.py](file:///d:/AntiGravity%20Projects/Guardex_CyberCam/dashboard.py)).
