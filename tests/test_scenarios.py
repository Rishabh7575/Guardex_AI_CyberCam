"""End-to-end scenario tests covering conveyor edge cases and camera failures."""

import time
from unittest.mock import patch

import cv2
import numpy as np

from belt_analyzer import BeltAnalyzer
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
from main import ConveyorWorker, _step_pipeline
from speed_estimator import ObjectSpeedEstimator
from tests.test_belt_analyzer import _make_textured_belt_frame
from tracker import CentroidTracker


def test_uneven_and_closely_spaced_objects_keep_stable_ids():
    tracker = CentroidTracker(
        TrackerConfig(max_match_distance=35.0, max_disappeared=5, min_hits=2),
        VisualLineConfig(deadband_px=5.0, direction="any"),
    )
    line = ((180, 0), (180, 200))

    # Two closely spaced objects of different sizes (areas 900 vs 2500) plus a third
    # unevenly spaced object trailing far behind.
    for step in range(18):
        x_a = 40 + step * 10
        x_b = 75 + step * 10  # only 35 px ahead/behind on x, different y & size
        dets = [
            Detection(bbox=(x_a, 50, 30, 30), centroid=(x_a + 15, 65), area=900.0),
            Detection(bbox=(x_b, 85, 50, 50), centroid=(x_b + 25, 110), area=2500.0),
        ]
        if step >= 8:
            x_c = 10 + (step - 8) * 15  # uneven spacing & faster arrival, ends at centroid 161 < 180
            dets.append(
                Detection(bbox=(x_c, 55, 32, 32), centroid=(x_c + 16, 71), area=1024.0)
            )
        tracks = tracker.update(dets, line_pts=line)

    assert len({t.track_id for t in tracks}) == 3
    assert tracker.total_count == 2  # objects A and B crossed x=180; C is still approaching


def test_belt_stop_freezes_detector_and_preserves_track_ids():
    cfg = SystemConfig(
        detector=DetectorConfig(
            roi=(0, 30, 320, 85),
            min_contour_area=350.0,
            warmup_frames=18,
            learning_rate=0.002,
            learning_rate_stopped=0.0,
        ),
        tracker=TrackerConfig(max_match_distance=45.0, max_disappeared=10, min_hits=2),
        visual_line=VisualLineConfig(orientation="vertical", deadband_px=6.0),
        speed=SpeedConfig(window_seconds=0.2, ema_alpha=0.5, jitter_floor_px=2.0),
        belt=BeltConfig(
            roi=(0, 120, 320, 55),
            belt_direction=(1.0, 0.0),
            stop_speed_thresh_px_s=8.0,
            stop_hold_frames=3,
        ),
        calibration=CalibrationConfig(pixels_per_meter=None),
    )
    detector = ForegroundDetector(cfg.detector)
    tracker = CentroidTracker(cfg.tracker, cfg.visual_line)
    speed_est = ObjectSpeedEstimator(cfg.speed, cfg.calibration)
    belt_analyzer = BeltAnalyzer(cfg.belt, cfg.calibration)

    # Warmup
    offset = 0
    belt_stopped = False
    ts = 0.0
    for _ in range(20):
        offset += 4
        ts += 0.1
        frame, _ = _make_textured_belt_frame(offset_x=offset)
        _, _, bm, _, _, _ = _step_pipeline(
            frame, ts, belt_stopped, cfg, detector, tracker, speed_est, belt_analyzer
        )
        belt_stopped = bm.belt_stopped

    # Object moves onto belt before belt pauses
    box_x = 60
    for _ in range(6):
        offset += 4
        box_x += 4
        ts += 0.1
        frame, _ = _make_textured_belt_frame(offset_x=offset)
        cv2.rectangle(frame, (box_x, 55), (box_x + 36, 95), (245, 245, 245), -1)
        tracks, _, bm, _, _, _ = _step_pipeline(
            frame, ts, belt_stopped, cfg, detector, tracker, speed_est, belt_analyzer
        )
        belt_stopped = bm.belt_stopped

    assert len(tracks) == 1
    initial_id = tracks[0].track_id

    # Belt stops for 25 frames: box stays at box_x
    for _ in range(25):
        ts += 0.1
        frame, _ = _make_textured_belt_frame(offset_x=offset)
        cv2.rectangle(frame, (box_x, 55), (box_x + 36, 95), (245, 245, 245), -1)
        tracks, speeds, bm, _, _, _ = _step_pipeline(
            frame, ts, belt_stopped, cfg, detector, tracker, speed_est, belt_analyzer
        )
        belt_stopped = bm.belt_stopped

    assert bm.belt_stopped is True
    assert bm.speed_px_s == 0.0
    assert len(tracks) == 1
    assert tracks[0].track_id == initial_id
    assert speeds[initial_id].camera_speed_px_s == 0.0


def test_lighting_variation_gradual_and_sudden_step():
    detector = ForegroundDetector(
        DetectorConfig(
            min_contour_area=300.0,
            warmup_frames=15,
            learning_rate=0.02,
            lighting_jump_ratio=0.50,
            lighting_recovery_frames=8,
            lighting_recovery_lr=0.35,
        )
    )

    def _frame(level: int, box_x: int | None = None) -> np.ndarray:
        img = np.full((180, 320, 3), level, dtype=np.uint8)
        if box_x is not None:
            img[65:105, box_x : box_x + 36] = 240
        return img

    for _ in range(20):
        detector.detect(_frame(70))

    # Gradual brightness shift from 70 -> 95 over 15 frames on empty belt
    for lvl in range(70, 96, 2):
        dets, _ = detector.detect(_frame(lvl))
    assert dets == []

    # Sudden jump from 95 -> 165 (lights turned up)
    dets_jump, _ = detector.detect(_frame(165))
    assert dets_jump == []
    for _ in range(10):
        dets_post, _ = detector.detect(_frame(165))
    assert dets_post == []

    # Real moving object still detected after lighting recovery
    dets_obj, _ = detector.detect(_frame(165, box_x=130))
    assert len(dets_obj) == 1


def test_camera_disconnection_sets_status_and_releases_capture():
    class _FakeDisconnectedCap:
        def __init__(self) -> None:
            self.calls = 0
            self.released = False

        def get(self, prop: int) -> float:
            return 640.0 if prop == cv2.CAP_PROP_FRAME_WIDTH else 480.0

        def read(self):
            self.calls += 1
            if self.calls <= 3:
                return True, np.zeros((480, 640, 3), dtype=np.uint8)
            raise cv2.error("Simulated USB webcam unplug")

        def release(self) -> None:
            self.released = True

    fake_cap = _FakeDisconnectedCap()
    worker = ConveyorWorker(SystemConfig(camera=CameraConfig(source_index=0)))

    with patch("main.open_video_source", return_value=(fake_cap, "CAP_DSHOW")):
        assert worker.start() is True
        deadline = time.time() + 3.0
        while time.time() < deadline:
            snap = worker.get_snapshot()
            if snap["status"] == "DISCONNECTED":
                break
            time.sleep(0.05)

    worker.stop()
    snap = worker.get_snapshot()
    assert snap["status"] == "DISCONNECTED"
    assert snap["error"] is not None
    assert fake_cap.released is True
