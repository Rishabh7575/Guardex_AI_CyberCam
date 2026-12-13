<<<<<<< HEAD
# Guardex Conveyor Intelligence System

Lightweight, CPU-friendly real-time conveyor monitoring system built with Python and OpenCV for fixed CCTV/webcam monitoring.

## Project Structure

```text
Guardex_CyberCam/
├── main.py             # Entry point (Stage 1: environment check + webcam preview with FPS)
├── config.py           # Camera, calibration, and system configuration
├── detector.py         # Stage 2: Background subtraction + contour detection (placeholder)
├── tracker.py          # Stage 3: Centroid tracking + virtual line counting (placeholder)
├── speed_estimator.py  # Stage 4: Timestamp-based per-object speed (placeholder)
├── belt_analyzer.py    # Stage 5: Lucas-Kanade optical flow belt speed (placeholder)
├── dashboard.py        # Stage 6: Streamlit monitoring dashboard (placeholder)
├── requirements.txt    # Python dependencies
├── assets/             # Calibration targets / diagrams / static assets
├── recordings/         # Saved test clips or conveyor recordings
├── output/             # Exported metrics or annotated video outputs
└── tests/              # Unit & smoke tests
```

## Setup

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Stage 1: Webcam & Environment Verification

Run the live webcam preview with real-time FPS overlay:

```powershell
.\.venv\Scripts\python.exe main.py
```

Optional flags:
- `--camera 0` : Webcam device index (default `0`).
- `--width 1280 --height 720` : Requested capture resolution (try `--width 640 --height 480` if USB 2.0 bandwidth limits FPS).
- `--headless --frames 15` : Non-GUI smoke check to verify frame capture and FPS.

Press `q` or `ESC` to close the preview window.

## Observed Stage 1 Environment & Hardware Notes

- **Python / Packages**: Python `3.13.7`, OpenCV `4.11.0`, NumPy `2.4.2`, Streamlit `1.53.1`.
- **Camera**: `Chicony USB2.0 Camera` accessed at index `0` via `CAP_DSHOW` at `1280x720`.
- **CUDA / GPU**: Not currently available to Python/OpenCV (`OpenCV CUDA: 0 devices`, `PyTorch 2.10.0+cpu` with `CUDA available: False`, `nvidia-smi` missing, and `Win32_VideoController` reports `Intel(R) UHD Graphics` OK alongside `Microsoft Basic Display Adapter` in `Error` state — indicating the NVIDIA GPU driver/CUDA stack is not currently active in Windows). The lightweight CPU OpenCV pipeline runs on CPU without requiring CUDA.
=======
# Guardex_AI_CyberCam
>>>>>>> 2d6de302afb02b5ef6cedc608b5c255e85e245bd
