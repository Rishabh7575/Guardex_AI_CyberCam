"""Guardex Conveyor Intelligence System - Stage 1 Entry Point.

Stage 1 responsibilities:
1. Inspect Python environment, OpenCV, and CUDA availability.
2. Verify webcam access (default index 0).
3. Run a lightweight live webcam preview with timestamp-based FPS display.

Object detection, tracking, optical flow, and dashboard integration will be
wired in sequentially after the webcam check succeeds.
"""

import argparse
import platform
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from config import CameraConfig, SystemConfig


def check_environment() -> Dict[str, object]:
    """Collect Python, OpenCV, NumPy, and CUDA availability details."""
    info: Dict[str, object] = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "opencv_cuda_devices": 0,
        "torch_installed": False,
        "torch_version": None,
        "torch_cuda_available": False,
        "torch_cuda_device_count": 0,
        "cuda_device_name": None,
    }

    # Check if OpenCV was built with CUDA support (standard pip wheels are CPU-only).
    if hasattr(cv2, "cuda") and hasattr(cv2.cuda, "getCudaEnabledDeviceCount"):
        try:
            info["opencv_cuda_devices"] = int(cv2.cuda.getCudaEnabledDeviceCount())
        except cv2.error:
            info["opencv_cuda_devices"] = 0

    # Check PyTorch CUDA availability without requiring PyTorch to be installed.
    try:
        import torch  # type: ignore

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        cuda_ok = bool(torch.cuda.is_available())
        info["torch_cuda_available"] = cuda_ok
        info["torch_cuda_device_count"] = int(torch.cuda.device_count()) if cuda_ok else 0
        if cuda_ok and info["torch_cuda_device_count"] > 0:
            info["cuda_device_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass

    return info


def open_webcam(
    camera_cfg: CameraConfig,
) -> Tuple[Optional[cv2.VideoCapture], str]:
    """Attempt to open the configured webcam index using Windows-friendly backends."""
    backends = [
        ("CAP_DSHOW", cv2.CAP_DSHOW),
        ("CAP_MSMF", cv2.CAP_MSMF),
        ("CAP_ANY", cv2.CAP_ANY),
    ]

    for backend_name, backend_flag in backends:
        cap = cv2.VideoCapture(camera_cfg.source_index, backend_flag)
        if not cap.isOpened():
            cap.release()
            continue

        if camera_cfg.frame_width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, camera_cfg.frame_width)
        if camera_cfg.frame_height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, camera_cfg.frame_height)

        # Verify at least one actual frame can be grabbed before declaring success.
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            return cap, backend_name

        cap.release()

    return None, "NONE"


def draw_preview_overlay(
    frame: np.ndarray,
    fps: float,
    camera_index: int,
    backend_name: str,
) -> np.ndarray:
    """Render measured FPS and camera metadata onto a copy of the frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    lines = [
        f"Guardex Conveyor System | Stage 1 Preview",
        f"Camera {camera_index} ({backend_name}) | {w}x{h} | FPS: {fps:.1f}",
        "Press 'q' or ESC to quit",
    ]

    # Semi-transparent dark banner for readability across lighting conditions.
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (540, 92), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0, annotated)

    y = 32
    for idx, text in enumerate(lines):
        color = (0, 230, 140) if idx == 1 else (235, 235, 235)
        cv2.putText(
            annotated,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2 if idx < 2 else 1,
            cv2.LINE_AA,
        )
        y += 24

    return annotated


def run_webcam_preview(
    camera_cfg: CameraConfig,
    headless: bool = False,
    max_frames: Optional[int] = None,
) -> bool:
    """Run live webcam preview with timestamp-based FPS measurement.

    Returns True if frames were captured successfully, False otherwise.
    """
    cap, backend_name = open_webcam(camera_cfg)
    if cap is None:
        print(
            f"[ERROR] Could not open or read from webcam index {camera_cfg.source_index}."
        )
        return False

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(
        f"[OK] Webcam index {camera_cfg.source_index} opened via {backend_name} "
        f"({actual_w}x{actual_h})."
    )

    prev_ts = time.perf_counter()
    smoothed_fps = 0.0
    frame_count = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Failed to read frame from webcam; stopping preview.")
                break

            now_ts = time.perf_counter()
            dt = now_ts - prev_ts
            prev_ts = now_ts

            if dt > 0:
                instant_fps = 1.0 / dt
                smoothed_fps = (
                    instant_fps
                    if smoothed_fps == 0.0
                    else (0.2 * instant_fps + 0.8 * smoothed_fps)
                )

            frame_count += 1

            if not headless:
                annotated = draw_preview_overlay(
                    frame, smoothed_fps, camera_cfg.source_index, backend_name
                )
                cv2.imshow(camera_cfg.window_title, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # 'q' or ESC
                    break

            if max_frames is not None and frame_count >= max_frames:
                break
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()

    print(
        f"[INFO] Captured {frame_count} frame(s). Last measured FPS: {smoothed_fps:.1f}"
    )
    return frame_count > 0


def print_environment_report(info: Dict[str, object]) -> None:
    """Print a clear summary of Python, OpenCV, and CUDA checks."""
    print("=== Guardex Environment Diagnostics ===")
    print(f"Python       : {info['python_version']} ({info['platform']})")
    print(f"OpenCV       : {info['opencv_version']}")
    print(f"NumPy        : {info['numpy_version']}")
    print(f"OpenCV CUDA  : {info['opencv_cuda_devices']} device(s)")
    if info["torch_installed"]:
        print(
            f"PyTorch      : {info['torch_version']} | "
            f"CUDA available: {info['torch_cuda_available']} "
            f"(devices: {info['torch_cuda_device_count']})"
        )
        if info["cuda_device_name"]:
            print(f"CUDA GPU     : {info['cuda_device_name']}")
    else:
        print("PyTorch      : Not installed (CPU OpenCV pipeline does not require it)")
    print("=======================================")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guardex Conveyor Intelligence System - Stage 1 Webcam Test"
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam device index (default: 0)"
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="Requested frame width (default: 1280)"
    )
    parser.add_argument(
        "--height", type=int, default=720, help="Requested frame height (default: 720)"
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Capture frames without opening a GUI window (for smoke testing)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to capture before exiting",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = SystemConfig(
        camera=CameraConfig(
            source_index=args.camera,
            frame_width=args.width,
            frame_height=args.height,
        )
    )

    env_info = check_environment()
    print_environment_report(env_info)

    success = run_webcam_preview(
        cfg.camera, headless=args.headless, max_frames=args.frames
    )
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
