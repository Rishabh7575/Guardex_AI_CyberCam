"""Unit tests for BeltAnalyzer optical flow and end-to-end synthetic pipeline."""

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
from main import run_conveyor_pipeline


def _make_textured_belt_frame(
    offset_x: int,
    width: int = 320,
    height: int = 180,
    object_x: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic textured conveyor belt scrolling horizontally + optional object mask."""
    rng = np.random.default_rng(42)
    # Deterministic high-contrast speckle pattern wider than frame so we can slice-scroll it.
    tile = rng.integers(55, 115, size=(height, width * 3), dtype=np.uint8)
    # Add clear vertical belt cleats / ribs every 32 px for strong corner features.
    for col in range(0, tile.shape[1], 32):
        tile[:, col : col + 4] = 175
    tile[::24, :] = np.clip(tile[::24, :].astype(np.int16) + 25, 0, 255).astype(np.uint8)

    start = (tile.shape[1] - width - (offset_x % width)) % (tile.shape[1] - width)
    gray_slice = tile[:, start : start + width]
    frame = cv2.cvtColor(gray_slice, cv2.COLOR_GRAY2BGR)
    fg_mask = np.zeros((height, width), dtype=np.uint8)

    if object_x is not None:
        cv2.rectangle(frame, (object_x, 40), (object_x + 42, 165), (235, 235, 235), -1)
        cv2.rectangle(fg_mask, (object_x, 40), (object_x + 42, 165), 255, -1)

    return frame, fg_mask


def test_belt_analyzer_estimates_belt_speed_and_detects_stop():
    analyzer = BeltAnalyzer(
        BeltConfig(
            roi=(0, 120, 320, 60),
            belt_direction=(1.0, 0.0),
            ema_alpha=0.5,
            stop_speed_thresh_px_s=8.0,
            stop_hold_frames=3,
        ),
        CalibrationConfig(pixels_per_meter=100.0),
    )

    # Scroll belt at +5 px per 0.1s = 50 px/s (0.5 m/s) while an object moves differently (+15 px/frame).
    offset = 0
    last_motion = None
    for idx in range(10):
        offset += 5
        frame, fg_mask = _make_textured_belt_frame(offset_x=offset, object_x=30 + idx * 15)
        last_motion = analyzer.update(frame, timestamp_s=idx * 0.1, fg_mask=fg_mask)

    assert last_motion is not None
    assert last_motion.confident is True
    assert last_motion.belt_stopped is False
    assert 35.0 <= last_motion.speed_px_s <= 65.0
    assert last_motion.speed_m_s is not None

    # Temporary belt stop: same offset for several frames -> STOPPED
    for extra in range(1, 10):
        frame, fg_mask = _make_textured_belt_frame(offset_x=offset, object_x=175)
        last_motion = analyzer.update(
            frame, timestamp_s=(10 + extra) * 0.1, fg_mask=fg_mask
        )

    assert last_motion.confident is True
    assert last_motion.belt_stopped is True
    assert last_motion.speed_px_s == 0.0


def test_belt_analyzer_flags_low_confidence_on_featureless_surface():
    analyzer = BeltAnalyzer(BeltConfig(roi=(0, 120, 320, 60)))
    blank = np.full((180, 320, 3), 120, dtype=np.uint8)

    m1 = analyzer.update(blank, timestamp_s=0.0)
    m2 = analyzer.update(blank, timestamp_s=0.1)
    assert m1.confident is False
    assert m2.confident is False
    assert "LOW CONFIDENCE" in m2.status_text


def test_full_pipeline_on_synthetic_video_file(tmp_path, capsys):
    video_path = tmp_path / "synthetic_conveyor.avi"
    w, h = 320, 180
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        15.0,
        (w, h),
    )
    assert writer.isOpened()

    # 20 empty warmup frames + 2 objects crossing center line x=160
    offset = 0
    for _ in range(22):
        offset += 4
        frame, _ = _make_textured_belt_frame(offset_x=offset)
        writer.write(frame)

    for step in range(36):
        offset += 4
        frame, _ = _make_textured_belt_frame(offset_x=offset)
        x1 = 20 + step * 8
        if x1 + 36 < w:
            cv2.rectangle(frame, (x1, 55), (x1 + 36, 95), (240, 240, 240), -1)
        if step >= 10:
            x2 = 20 + (step - 10) * 8
            if x2 + 36 < w:
                cv2.rectangle(frame, (x2, 55), (x2 + 36, 95), (20, 20, 20), -1)
        writer.write(frame)

    writer.release()

    cfg = SystemConfig(
        camera=CameraConfig(video_path=str(video_path)),
        detector=DetectorConfig(
            roi=(0, 35, 320, 80),
            min_contour_area=400.0,
            warmup_frames=18,
            learning_rate=0.001,
        ),
        tracker=TrackerConfig(max_match_distance=50.0, min_hits=2),
        visual_line=VisualLineConfig(orientation="vertical", deadband_px=6.0),
        speed=SpeedConfig(window_seconds=0.15),
        belt=BeltConfig(roi=(0, 120, 320, 55)),
        calibration=CalibrationConfig(pixels_per_meter=None),
    )

    ok = run_conveyor_pipeline(cfg, headless=True)
    assert ok is True
    captured = capsys.readouterr()
    assert "Total Passed: 2" in captured.out
