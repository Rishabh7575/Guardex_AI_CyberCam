"""Guardex Conveyor Intelligence System - Main Entry Point.

Integrates the full CPU-friendly computer vision pipeline:
1. Foreground detection (MOG2 + morphology + contours) in detector.py
2. Centroid tracking + virtual line counting in tracker.py
3. Timestamp-based individual object speed in speed_estimator.py
4. Independent optical-flow belt analysis in belt_analyzer.py
"""

import argparse
from collections import deque
import platform
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np

from belt_analyzer import BeltAnalyzer, BeltMotion
from config import (
    BeltConfig,
    CalibrationConfig,
    CameraConfig,
    DetectorConfig,
    SpeedConfig,
    SystemConfig,
    TrackerConfig,
    VisualLineConfig,
)
from detector import Detection, ForegroundDetector
from speed_estimator import ObjectSpeed, ObjectSpeedEstimator
from tracker import CentroidTracker, Track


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


def compute_visual_line(
    roi: Tuple[int, int, int, int],
    line_cfg: VisualLineConfig,
) -> Tuple[Tuple[int, int], Tuple[int, int]]:
    """Compute endpoints for the visual-only virtual counting line inside the ROI."""
    rx, ry, rw, rh = roi
    ratio = max(0.05, min(0.95, float(line_cfg.position_ratio)))

    if line_cfg.orientation == "horizontal":
        y = int(round(ry + rh * ratio))
        return (rx, y), (rx + rw, y)

    # Default vertical line across the conveyor belt.
    x = int(round(rx + rw * ratio))
    return (x, ry), (x, ry + rh)


def draw_detection_overlay(
    frame: np.ndarray,
    detections: List[Detection],
    roi: Tuple[int, int, int, int],
    line_pts: Tuple[Tuple[int, int], Tuple[int, int]],
    fps: float,
    camera_index: int,
    backend_name: str,
) -> np.ndarray:
    """Render ROI, visual counting line, detections, centroids, object count, and FPS."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    rx, ry, rw, rh = roi

    # Draw conveyor ROI boundary when a sub-frame ROI is active.
    if (rx, ry, rw, rh) != (0, 0, w, h):
        cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2)
        cv2.putText(
            annotated,
            "Conveyor ROI",
            (rx + 6, max(20, ry - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 190, 0),
            2,
            cv2.LINE_AA,
        )

    # Draw clearly visible virtual counting line (visual reference only in Stage 2).
    p1, p2 = line_pts
    cv2.line(annotated, p1, p2, (0, 220, 255), 3, cv2.LINE_AA)
    label_pos = (min(w - 230, p1[0] + 8), max(24, p1[1] + 24))
    cv2.putText(
        annotated,
        "Counting Line (Visual)",
        label_pos,
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )

    # Draw bounding boxes and centroid markers for each detected object.
    for det in detections:
        bx, by, bw, bh = det.bbox
        cx, cy = det.centroid
        cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (40, 220, 90), 2)
        cv2.circle(annotated, (cx, cy), 5, (0, 60, 255), -1)
        cv2.circle(annotated, (cx, cy), 7, (255, 255, 255), 1)

    # Top-left status HUD.
    hud_lines = [
        f"Guardex Conveyor | Stage 2 Detection",
        f"Cam {camera_index} ({backend_name}) | {w}x{h} | FPS: {fps:.1f}",
        f"Detected Objects: {len(detections)} | Press 'Q' or ESC to quit",
    ]
    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (540, 94), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0, annotated)

    y = 32
    for idx, text in enumerate(hud_lines):
        if idx == 1:
            color = (0, 230, 140)
        elif idx == 2:
            color = (0, 220, 255)
        else:
            color = (235, 235, 235)
        cv2.putText(
            annotated,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.56,
            color,
            2 if idx < 2 else 1,
            cv2.LINE_AA,
        )
        y += 24

    return annotated


def run_detection_loop(
    cfg: SystemConfig,
    headless: bool = False,
    max_frames: Optional[int] = None,
    show_mask: bool = False,
) -> bool:
    """Run live webcam capture with Stage 2 background subtraction & contour detection."""
    cap, backend_name = open_webcam(cfg.camera)
    if cap is None:
        print(
            f"[ERROR] Could not open or read from webcam index {cfg.camera.source_index}."
        )
        return False

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(
        f"[OK] Webcam index {cfg.camera.source_index} opened via {backend_name} "
        f"({actual_w}x{actual_h})."
    )

    detector = ForegroundDetector(cfg.detector)
    prev_ts = time.perf_counter()
    smoothed_fps = 0.0
    frame_count = 0
    max_objects_seen = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("[WARN] Failed to read frame from webcam; stopping loop.")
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

            detections, fg_mask = detector.detect(frame)
            roi = detector.resolve_roi(frame.shape)
            line_pts = compute_visual_line(roi, cfg.visual_line)

            frame_count += 1
            max_objects_seen = max(max_objects_seen, len(detections))

            if not headless:
                annotated = draw_detection_overlay(
                    frame,
                    detections,
                    roi,
                    line_pts,
                    smoothed_fps,
                    cfg.camera.source_index,
                    backend_name,
                )
                cv2.imshow(cfg.camera.window_title, annotated)
                if show_mask:
                    cv2.imshow("Foreground Mask (MOG2)", fg_mask)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # 'q', 'Q', or ESC
                    break
                if cv2.getWindowProperty(cfg.camera.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if max_frames is not None and frame_count >= max_frames:
                break
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()

    print(
        f"[INFO] Processed {frame_count} frame(s). "
        f"Last FPS: {smoothed_fps:.1f} | Peak detections in a frame: {max_objects_seen}"
    )
    return frame_count > 0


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
                if key in (ord("q"), ord("Q"), 27):  # 'q', 'Q', or ESC
                    break
                if cv2.getWindowProperty(camera_cfg.window_title, cv2.WND_PROP_VISIBLE) < 1:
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


def open_video_source(
    camera_cfg: CameraConfig,
) -> Tuple[Optional[cv2.VideoCapture], str]:
    """Open either a configured video file or the webcam device."""
    if camera_cfg.video_path:
        cap = cv2.VideoCapture(camera_cfg.video_path)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                return cap, "VIDEO_FILE"
        cap.release()
        return None, "NONE"
    return open_webcam(camera_cfg)


def draw_pipeline_overlay(
    frame: np.ndarray,
    tracks: List[Track],
    speeds: Dict[int, ObjectSpeed],
    belt_motion: BeltMotion,
    det_roi: Tuple[int, int, int, int],
    line_pts: Tuple[Tuple[int, int], Tuple[int, int]],
    total_count: int,
    forward_count: int,
    reverse_count: int,
    fps: float,
    source_label: str,
    pixels_per_meter: Optional[float],
) -> np.ndarray:
    """Render ROIs, optical flow points, counting line, tracks, speeds, and HUD."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    calibrated = pixels_per_meter is not None and pixels_per_meter > 0.0

    # Draw detection ROI when smaller than the full frame.
    rx, ry, rw, rh = det_roi
    if (rx, ry, rw, rh) != (0, 0, w, h):
        cv2.rectangle(annotated, (rx, ry), (rx + rw, ry + rh), (255, 190, 0), 2)
        cv2.putText(
            annotated,
            "Detection ROI",
            (rx + 6, max(20, ry - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 190, 0),
            2,
            cv2.LINE_AA,
        )

    # Draw separate belt-only ROI and tracked Lucas-Kanade points.
    bx, by, bw, bh = belt_motion.roi
    cv2.rectangle(annotated, (bx, by), (bx + bw, by + bh), (210, 90, 230), 2)
    cv2.putText(
        annotated,
        "Belt ROI (Optical Flow)",
        (bx + 6, max(20, by - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (210, 90, 230),
        1,
        cv2.LINE_AA,
    )
    if belt_motion.points_curr is not None:
        for pt in belt_motion.points_curr:
            px, py = int(round(pt[0])), int(round(pt[1]))
            cv2.circle(annotated, (px, py), 2, (0, 255, 180), -1)

    # Draw virtual counting line.
    p1, p2 = line_pts
    cv2.line(annotated, p1, p2, (0, 220, 255), 3, cv2.LINE_AA)
    cv2.putText(
        annotated,
        f"Counting Line | Passed: {total_count}",
        (min(w - 260, p1[0] + 8), max(24, p1[1] + 24)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )

    # Draw confirmed tracks, persistent IDs, centroids, and individual speeds.
    for track in tracks:
        tx, ty, tw, th = track.bbox
        cx, cy = int(round(track.centroid[0])), int(round(track.centroid[1]))
        box_color = (40, 220, 90) if track.disappeared == 0 else (0, 165, 255)
        cv2.rectangle(annotated, (tx, ty), (tx + tw, ty + th), box_color, 2)
        cv2.circle(annotated, (cx, cy), 4, (0, 60, 255), -1)

        sp = speeds.get(track.track_id)
        if sp is None:
            speed_txt = "..."
        elif calibrated and sp.camera_speed_m_s is not None:
            if sp.belt_relative_speed_m_s is not None:
                speed_txt = (
                    f"cam {sp.camera_speed_m_s:.2f}m/s | rel {sp.belt_relative_speed_m_s:.2f}m/s"
                )
            else:
                speed_txt = f"cam {sp.camera_speed_m_s:.2f}m/s | rel n/a"
        else:
            if sp.belt_relative_speed_px_s is not None:
                speed_txt = (
                    f"cam {sp.camera_speed_px_s:.0f}px/s | rel {sp.belt_relative_speed_px_s:.0f}px/s"
                )
            else:
                speed_txt = f"cam {sp.camera_speed_px_s:.0f}px/s | rel n/a"

        label = f"ID {track.track_id} | {speed_txt}"
        cv2.putText(
            annotated,
            label,
            (tx, max(18, ty - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            box_color,
            2,
            cv2.LINE_AA,
        )

    # Format belt status banner cleanly without inventing numbers when unconfident.
    if not belt_motion.confident:
        belt_line = f"Belt: N/A ({belt_motion.status_text}, pts={belt_motion.tracked_points})"
        belt_color = (0, 165, 255)
    elif calibrated and belt_motion.speed_m_s is not None:
        belt_line = (
            f"Belt: {belt_motion.speed_m_s:.2f} m/s ({belt_motion.status_text}, "
            f"pts={belt_motion.tracked_points})"
        )
        belt_color = (0, 230, 140) if not belt_motion.belt_stopped else (0, 200, 255)
    else:
        belt_line = (
            f"Belt: {belt_motion.speed_px_s:.1f} px/s ({belt_motion.status_text}, "
            f"pts={belt_motion.tracked_points})"
        )
        belt_color = (0, 230, 140) if not belt_motion.belt_stopped else (0, 200, 255)

    cal_line = (
        f"Calibration: {pixels_per_meter:.1f} px/m"
        if calibrated
        else "Calibration: UNCALIBRATED (px/s only)"
    )

    visible_count = sum(1 for t in tracks if t.disappeared == 0)
    hud_lines = [
        (f"Guardex Conveyor | {source_label} | {w}x{h} | FPS: {fps:.1f}", (235, 235, 235)),
        (
            f"Active: {visible_count} | Passed: {total_count} "
            f"(Fwd: {forward_count}, Rev: {reverse_count})",
            (0, 220, 255),
        ),
        (belt_line, belt_color),
        (f"{cal_line} | Q/ESC to quit", (200, 200, 200)),
    ]

    overlay = annotated.copy()
    cv2.rectangle(overlay, (10, 10), (650, 118), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.68, annotated, 0.32, 0, annotated)

    y = 32
    for text, color in hud_lines:
        cv2.putText(
            annotated,
            text,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            color,
            2,
            cv2.LINE_AA,
        )
        y += 24

    return annotated


def _step_pipeline(
    frame: np.ndarray,
    now_ts: float,
    belt_stopped: bool,
    cfg: SystemConfig,
    detector: ForegroundDetector,
    tracker: CentroidTracker,
    speed_estimator: ObjectSpeedEstimator,
    belt_analyzer: BeltAnalyzer,
) -> Tuple[
    List[Track],
    Dict[int, ObjectSpeed],
    BeltMotion,
    Tuple[int, int, int, int],
    Tuple[Tuple[int, int], Tuple[int, int]],
    np.ndarray,
]:
    """Run one frame through detection, belt optical flow, tracking, and speed."""
    detections, fg_mask = detector.detect(frame, belt_stopped=belt_stopped)
    det_roi = detector.resolve_roi(frame.shape)
    line_pts = compute_visual_line(det_roi, cfg.visual_line)

    # Belt optical flow runs independently of object tracking.
    belt_motion = belt_analyzer.update(
        frame,
        now_ts,
        fg_mask=fg_mask,
        detection_roi=det_roi,
    )
    tracks = tracker.update(
        detections, line_pts=line_pts, belt_stopped=belt_motion.belt_stopped
    )
    speeds = speed_estimator.update(
        tracks,
        now_ts,
        belt_velocity_px_s=belt_motion.velocity_px_s,
        belt_confident=belt_motion.confident,
    )
    return tracks, speeds, belt_motion, det_roi, line_pts, fg_mask


def _create_pipeline_modules(
    cfg: SystemConfig,
) -> Tuple[ForegroundDetector, CentroidTracker, ObjectSpeedEstimator, BeltAnalyzer]:
    """Instantiate the four core CV pipeline stages from SystemConfig."""
    return (
        ForegroundDetector(cfg.detector),
        CentroidTracker(cfg.tracker, cfg.visual_line),
        ObjectSpeedEstimator(cfg.speed, cfg.calibration),
        BeltAnalyzer(cfg.belt, cfg.calibration),
    )


class ConveyorWorker:
    """Thread-safe background camera & CV pipeline runner for UI consumers.

    Keeps OpenCV capture and all CV calculations off the UI thread, guarantees
    single-owner webcam access, and retains only bounded telemetry history.
    """

    def __init__(self, cfg: SystemConfig, max_history: int = 120) -> None:
        self.cfg = cfg
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None

        self._status = "IDLE"
        self._error: Optional[str] = None
        self._source_label = "Not started"
        self._frame_rgb: Optional[np.ndarray] = None
        self._fps = 0.0
        self._frame_count = 0
        self._total_count = 0
        self._forward_count = 0
        self._reverse_count = 0
        self._belt_motion: Optional[BeltMotion] = None
        self._object_rows: List[Dict[str, Any]] = []
        self._obj_history: Deque[Dict[str, Any]] = deque(maxlen=max_history)
        self._belt_history: Deque[Dict[str, Any]] = deque(maxlen=max_history)

        self._detector, self._tracker, self._speed_estimator, self._belt_analyzer = (
            _create_pipeline_modules(self.cfg)
        )

    def start(self, cfg: Optional[SystemConfig] = None) -> bool:
        """Open video source and start background processing if not already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return True
            if cfg is not None:
                self.cfg = cfg

            cap, backend_name = open_video_source(self.cfg.camera)
            if cap is None:
                target = (
                    self.cfg.camera.video_path
                    or f"webcam index {self.cfg.camera.source_index}"
                )
                self._status = "ERROR"
                self._error = (
                    f"Unable to open {target}. Verify device connection and ensure "
                    "no other process holds the camera."
                )
                self._frame_rgb = None
                return False

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            self._cap = cap
            self._source_label = (
                f"Video ({actual_w}x{actual_h})"
                if self.cfg.camera.video_path
                else f"Cam {self.cfg.camera.source_index} ({backend_name}, {actual_w}x{actual_h})"
            )

            self._detector, self._tracker, self._speed_estimator, self._belt_analyzer = (
                _create_pipeline_modules(self.cfg)
            )
            self._status = "RUNNING"
            self._error = None
            self._fps = 0.0
            self._frame_count = 0
            self._total_count = 0
            self._forward_count = 0
            self._reverse_count = 0
            self._belt_motion = None
            self._object_rows = []
            self._obj_history.clear()
            self._belt_history.clear()

            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, daemon=True)
            self._thread.start()
            return True

    def stop(self) -> None:
        """Stop background processing and release the camera cleanly."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.5)
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            if self._status == "RUNNING":
                self._status = "IDLE"
            self._thread = None

    def update_live_settings(
        self,
        pixels_per_meter: Optional[float],
        det_roi: Optional[Tuple[int, int, int, int]],
        belt_roi: Optional[Tuple[int, int, int, int]],
        min_contour_area: float,
        line_orientation: str,
        line_direction: str,
    ) -> None:
        """Apply calibration, ROI, and line changes safely without reopening camera."""
        with self._lock:
            self.cfg.calibration.pixels_per_meter = pixels_per_meter
            self.cfg.detector.roi = det_roi
            self.cfg.detector.min_contour_area = float(min_contour_area)
            self.cfg.belt.roi = belt_roi
            self.cfg.visual_line.orientation = line_orientation
            self.cfg.visual_line.direction = line_direction

    def get_snapshot(self) -> Dict[str, Any]:
        """Return a thread-safe copy of latest rendered frame and pipeline telemetry."""
        with self._lock:
            return {
                "status": self._status,
                "error": self._error,
                "source_label": self._source_label,
                "frame_rgb": self._frame_rgb,
                "fps": self._fps,
                "frame_count": self._frame_count,
                "total_count": self._total_count,
                "forward_count": self._forward_count,
                "reverse_count": self._reverse_count,
                "belt_motion": self._belt_motion,
                "object_rows": list(self._object_rows),
                "obj_history": list(self._obj_history),
                "belt_history": list(self._belt_history),
                "pixels_per_meter": self.cfg.calibration.pixels_per_meter,
            }

    def _run_loop(self) -> None:
        prev_ts = time.perf_counter()
        smoothed_fps = 0.0
        belt_stopped = False

        try:
            while not self._stop_event.is_set():
                cap = self._cap
                if cap is None:
                    break
                try:
                    ok, frame = cap.read()
                except cv2.error:
                    ok, frame = False, None

                if not ok or frame is None:
                    with self._lock:
                        if self.cfg.camera.video_path:
                            self._status = "IDLE"
                            self._error = "Video playback reached end of file."
                        else:
                            self._status = "DISCONNECTED"
                            self._error = "Camera disconnected or stopped delivering frames."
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

                with self._lock:
                    ppm = self.cfg.calibration.pixels_per_meter
                    tracks, speeds, belt_motion, det_roi, line_pts, _ = _step_pipeline(
                        frame=frame,
                        now_ts=now_ts,
                        belt_stopped=belt_stopped,
                        cfg=self.cfg,
                        detector=self._detector,
                        tracker=self._tracker,
                        speed_estimator=self._speed_estimator,
                        belt_analyzer=self._belt_analyzer,
                    )
                    belt_stopped = belt_motion.belt_stopped

                    annotated_bgr = draw_pipeline_overlay(
                        frame=frame,
                        tracks=tracks,
                        speeds=speeds,
                        belt_motion=belt_motion,
                        det_roi=det_roi,
                        line_pts=line_pts,
                        total_count=self._tracker.total_count,
                        forward_count=self._tracker.forward_count,
                        reverse_count=self._tracker.reverse_count,
                        fps=smoothed_fps,
                        source_label=self._source_label,
                        pixels_per_meter=ppm,
                    )
                    frame_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

                    calibrated = ppm is not None and ppm > 0.0
                    rows: List[Dict[str, Any]] = []
                    visible_cam_speeds: List[float] = []
                    for tr in tracks:
                        sp = speeds.get(tr.track_id)
                        cam_px = sp.camera_speed_px_s if sp else None
                        cam_ms = sp.camera_speed_m_s if sp else None
                        rel_px = sp.belt_relative_speed_px_s if sp else None
                        rel_ms = sp.belt_relative_speed_m_s if sp else None
                        if tr.disappeared == 0 and cam_px is not None:
                            visible_cam_speeds.append(
                                cam_ms if (calibrated and cam_ms is not None) else cam_px
                            )
                        rows.append(
                            {
                                "ID": tr.track_id,
                                "State": "Visible" if tr.disappeared == 0 else "Occluded",
                                "Camera Speed (px/s)": None if cam_px is None else round(cam_px, 1),
                                "Camera Speed (m/s)": None if cam_ms is None else round(cam_ms, 3),
                                "Belt-Relative (px/s)": None if rel_px is None else round(rel_px, 1),
                                "Belt-Relative (m/s)": None if rel_ms is None else round(rel_ms, 3),
                                "Counted": "Yes" if tr.counted else "No",
                            }
                        )

                    self._frame_count += 1
                    self._fps = smoothed_fps
                    self._frame_rgb = frame_rgb
                    self._total_count = self._tracker.total_count
                    self._forward_count = self._tracker.forward_count
                    self._reverse_count = self._tracker.reverse_count
                    self._belt_motion = belt_motion
                    self._object_rows = rows

                    # Append only real observations; leave unavailable values as None.
                    t_label = round(now_ts, 2)
                    self._obj_history.append(
                        {
                            "t": t_label,
                            "value": (
                                round(sum(visible_cam_speeds) / len(visible_cam_speeds), 2)
                                if visible_cam_speeds
                                else None
                            ),
                        }
                    )
                    belt_val: Optional[float] = None
                    if belt_motion.confident:
                        if calibrated and belt_motion.speed_m_s is not None:
                            belt_val = round(belt_motion.speed_m_s, 3)
                        else:
                            belt_val = round(belt_motion.speed_px_s, 2)
                    self._belt_history.append({"t": t_label, "value": belt_val})
        finally:
            with self._lock:
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None


def run_conveyor_pipeline(
    cfg: SystemConfig,
    headless: bool = False,
    max_frames: Optional[int] = None,
    show_mask: bool = False,
) -> bool:
    """Run the full detection, tracking, counting, speed, and belt-flow pipeline."""
    cap, backend_name = open_video_source(cfg.camera)
    if cap is None:
        target = cfg.camera.video_path or f"webcam index {cfg.camera.source_index}"
        print(f"[ERROR] Could not open or read from {target}.")
        return False

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_label = (
        "Video"
        if cfg.camera.video_path
        else f"Cam {cfg.camera.source_index} ({backend_name})"
    )
    print(f"[OK] {source_label} opened ({actual_w}x{actual_h}).")

    detector, tracker, speed_estimator, belt_analyzer = _create_pipeline_modules(cfg)

    prev_ts = time.perf_counter()
    smoothed_fps = 0.0
    frame_count = 0
    belt_stopped = False

    try:
        while True:
            try:
                ok, frame = cap.read()
            except cv2.error:
                ok, frame = False, None
            if not ok or frame is None:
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

            tracks, speeds, belt_motion, det_roi, line_pts, fg_mask = _step_pipeline(
                frame=frame,
                now_ts=now_ts,
                belt_stopped=belt_stopped,
                cfg=cfg,
                detector=detector,
                tracker=tracker,
                speed_estimator=speed_estimator,
                belt_analyzer=belt_analyzer,
            )
            belt_stopped = belt_motion.belt_stopped

            frame_count += 1

            if not headless:
                annotated = draw_pipeline_overlay(
                    frame=frame,
                    tracks=tracks,
                    speeds=speeds,
                    belt_motion=belt_motion,
                    det_roi=det_roi,
                    line_pts=line_pts,
                    total_count=tracker.total_count,
                    forward_count=tracker.forward_count,
                    reverse_count=tracker.reverse_count,
                    fps=smoothed_fps,
                    source_label=source_label,
                    pixels_per_meter=cfg.calibration.pixels_per_meter,
                )
                cv2.imshow(cfg.camera.window_title, annotated)
                if show_mask:
                    cv2.imshow("Foreground Mask (MOG2)", fg_mask)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(cfg.camera.window_title, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if max_frames is not None and frame_count >= max_frames:
                break
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()

    print(
        f"[INFO] Processed {frame_count} frame(s) | Last FPS: {smoothed_fps:.1f} | "
        f"Total Passed: {tracker.total_count} "
        f"(Fwd: {tracker.forward_count}, Rev: {tracker.reverse_count})"
    )
    return frame_count > 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Guardex Conveyor Intelligence System"
    )
    parser.add_argument(
        "--camera", type=int, default=0, help="Webcam device index (default: 0)"
    )
    parser.add_argument(
        "--video", type=str, default=None, help="Optional path to a video file"
    )
    parser.add_argument(
        "--width", type=int, default=1280, help="Requested frame width (default: 1280)"
    )
    parser.add_argument(
        "--height", type=int, default=720, help="Requested frame height (default: 720)"
    )
    parser.add_argument(
        "--roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Optional detection ROI rectangle in pixels: X Y W H",
    )
    parser.add_argument(
        "--belt-roi",
        type=int,
        nargs=4,
        metavar=("X", "Y", "W", "H"),
        default=None,
        help="Optional belt-only optical flow ROI in pixels: X Y W H",
    )
    parser.add_argument(
        "--min-area",
        type=float,
        default=800.0,
        help="Minimum contour area in px^2 (default: 800)",
    )
    parser.add_argument(
        "--line-orientation",
        choices=("vertical", "horizontal"),
        default="vertical",
        help="Counting line orientation (default: vertical)",
    )
    parser.add_argument(
        "--direction",
        choices=("any", "neg_to_pos", "pos_to_neg"),
        default="any",
        help="Allowed crossing direction for total count (default: any)",
    )
    parser.add_argument(
        "--px-per-meter",
        type=float,
        default=None,
        help="Physical scale calibration in pixels per meter (optional)",
    )
    parser.add_argument(
        "--show-mask",
        action="store_true",
        help="Also show the MOG2 binary foreground mask window",
    )
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Run Stage 1 raw webcam preview only",
    )
    parser.add_argument(
        "--detect-only",
        action="store_true",
        help="Run Stage 2 detection-only overlay without tracking/counting/speed",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Process frames without opening a GUI window (for smoke testing)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cfg = SystemConfig(
        camera=CameraConfig(
            source_index=args.camera,
            video_path=args.video,
            frame_width=args.width,
            frame_height=args.height,
        ),
        detector=DetectorConfig(
            roi=tuple(args.roi) if args.roi is not None else None,
            min_contour_area=args.min_area,
        ),
        tracker=TrackerConfig(),
        visual_line=VisualLineConfig(
            orientation=args.line_orientation,
            direction=args.direction,
        ),
        speed=SpeedConfig(),
        belt=BeltConfig(
            roi=tuple(args.belt_roi) if args.belt_roi is not None else None,
        ),
        calibration=CalibrationConfig(pixels_per_meter=args.px_per_meter),
    )

    env_info = check_environment()
    print_environment_report(env_info)

    if args.preview_only:
        success = run_webcam_preview(
            cfg.camera, headless=args.headless, max_frames=args.frames
        )
    elif args.detect_only:
        success = run_detection_loop(
            cfg,
            headless=args.headless,
            max_frames=args.frames,
            show_mask=args.show_mask,
        )
    else:
        success = run_conveyor_pipeline(
            cfg,
            headless=args.headless,
            max_frames=args.frames,
            show_mask=args.show_mask,
        )
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
