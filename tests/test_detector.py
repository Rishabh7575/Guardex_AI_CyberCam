"""Unit tests for Stage 2 ForegroundDetector and main overlay rendering."""

import numpy as np

from config import DetectorConfig, VisualLineConfig
from detector import ForegroundDetector
from main import compute_visual_line, draw_detection_overlay


def _make_conveyor_frame(
    width: int = 320,
    height: int = 180,
    bg_level: int = 80,
    boxes: list | None = None,
) -> np.ndarray:
    """Create a synthetic conveyor frame with optional rectangular objects."""
    frame = np.full((height, width, 3), bg_level, dtype=np.uint8)
    frame[:, ::20] = bg_level + 6
    if boxes:
        for (x, y, w, h, color) in boxes:
            frame[y : y + h, x : x + w] = color
    return frame


def test_empty_background_produces_no_detections():
    detector = ForegroundDetector(DetectorConfig(min_contour_area=300))
    for _ in range(25):
        dets, mask = detector.detect(_make_conveyor_frame())
    assert dets == []
    assert mask.shape == (180, 320)
    assert np.count_nonzero(mask) == 0


def test_single_moving_object_detected_with_accurate_centroid():
    detector = ForegroundDetector(DetectorConfig(min_contour_area=300))
    for _ in range(25):
        detector.detect(_make_conveyor_frame())

    # Move a single 40x30 box across the frame.
    dets = []
    for x in range(40, 140, 10):
        frame = _make_conveyor_frame(boxes=[(x, 75, 40, 30, (220, 220, 220))])
        dets, _ = detector.detect(frame)

    assert len(dets) == 1
    cx, cy = dets[0].centroid
    # Last box was at x=130..170, y=75..105 -> centroid ~ (150, 90)
    assert 145 <= cx <= 155
    assert 85 <= cy <= 95


def test_multiple_moving_objects_and_different_sizes():
    detector = ForegroundDetector(DetectorConfig(min_contour_area=300))
    for _ in range(25):
        detector.detect(_make_conveyor_frame())

    # Small valid box (25x25 = 625 px^2), large valid box (60x50 = 3000 px^2),
    # and tiny noise speck (8x8 = 64 px^2) that must be filtered out.
    dets = []
    for step in range(8):
        x1 = 30 + step * 8
        x2 = 160 + step * 8
        frame = _make_conveyor_frame(
            boxes=[
                (x1, 40, 25, 25, (210, 210, 210)),
                (x2, 95, 60, 50, (230, 190, 130)),
                (100, 20, 8, 8, (250, 250, 250)),
            ]
        )
        dets, _ = detector.detect(frame)

    assert len(dets) == 2
    areas = sorted(d.area for d in dets)
    assert areas[0] < areas[1]
    assert areas[0] >= 300


def test_objects_moving_at_different_speeds():
    detector = ForegroundDetector(
        DetectorConfig(min_contour_area=300, learning_rate=0.001)
    )
    for _ in range(25):
        detector.detect(_make_conveyor_frame())

    # Slow object (+2 px/frame) and fast object (+14 px/frame).
    dets = []
    for step in range(10):
        slow_x = 30 + step * 2
        fast_x = 120 + step * 14
        frame = _make_conveyor_frame(
            boxes=[
                (slow_x, 35, 34, 34, (220, 220, 220)),
                (fast_x, 110, 34, 34, (220, 220, 220)),
            ]
        )
        dets, _ = detector.detect(frame)

    assert len(dets) == 2


def test_conveyor_roi_ignores_outside_objects():
    detector = ForegroundDetector(
        DetectorConfig(roi=(40, 60, 240, 90), min_contour_area=300)
    )
    for _ in range(25):
        detector.detect(_make_conveyor_frame())

    frame = _make_conveyor_frame(
        boxes=[
            (100, 80, 40, 40, (220, 220, 220)),  # Inside ROI
            (100, 10, 40, 35, (230, 230, 230)),  # Outside ROI (above)
        ]
    )
    dets, _ = detector.detect(frame)
    assert len(dets) == 1
    cx, cy = dets[0].centroid
    assert 115 <= cx <= 125
    assert 95 <= cy <= 105


def test_visual_counting_line_and_overlay():
    frame = _make_conveyor_frame()
    roi = (20, 20, 280, 140)
    line_pts = compute_visual_line(roi, VisualLineConfig(orientation="vertical"))
    assert line_pts == ((160, 20), (160, 160))

    out = draw_detection_overlay(
        frame,
        detections=[],
        roi=roi,
        line_pts=line_pts,
        fps=15.0,
        camera_index=0,
        backend_name="CAP_DSHOW",
    )
    assert out.shape == frame.shape
