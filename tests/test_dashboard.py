"""Tests for ConveyorWorker and the Streamlit GUARDEx Vision dashboard."""

import time

import cv2
from streamlit.testing.v1 import AppTest

from config import (
    BeltConfig,
    CameraConfig,
    DetectorConfig,
    SystemConfig,
    TrackerConfig,
    VisualLineConfig,
)
from main import ConveyorWorker
from tests.test_belt_analyzer import _make_textured_belt_frame


def _write_synthetic_video(path) -> str:
    w, h = 320, 180
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (w, h)
    )
    assert writer.isOpened()

    offset = 0
    for _ in range(20):
        offset += 4
        frame, _ = _make_textured_belt_frame(offset_x=offset)
        writer.write(frame)

    for step in range(36):
        offset += 4
        frame, _ = _make_textured_belt_frame(offset_x=offset)
        x1 = 20 + step * 8
        if x1 + 36 < w:
            cv2.rectangle(frame, (x1, 55), (x1 + 36, 95), (240, 240, 240), -1)
        writer.write(frame)

    writer.release()
    return str(path)


def test_conveyor_worker_processes_video_and_stops_cleanly(tmp_path):
    video_path = _write_synthetic_video(tmp_path / "worker_test.avi")
    cfg = SystemConfig(
        camera=CameraConfig(video_path=video_path),
        detector=DetectorConfig(
            roi=(0, 35, 320, 80),
            min_contour_area=400.0,
            warmup_frames=15,
            learning_rate=0.001,
        ),
        tracker=TrackerConfig(max_match_distance=50.0, min_hits=2),
        visual_line=VisualLineConfig(orientation="vertical", deadband_px=6.0),
        belt=BeltConfig(roi=(0, 120, 320, 55)),
    )

    worker = ConveyorWorker(cfg, max_history=20)
    assert worker.start() is True

    # Wait briefly for background thread to process frames through the video.
    deadline = time.time() + 5.0
    while time.time() < deadline:
        snap = worker.get_snapshot()
        if snap["frame_count"] >= 45 or snap["status"] != "RUNNING":
            break
        time.sleep(0.05)

    worker.stop()
    snap = worker.get_snapshot()
    assert snap["frame_count"] >= 40
    assert snap["frame_rgb"] is not None
    assert snap["total_count"] == 1
    assert len(snap["belt_history"]) <= 20


def test_conveyor_worker_handles_invalid_source_gracefully():
    worker = ConveyorWorker(
        SystemConfig(camera=CameraConfig(video_path="nonexistent_missing_video.mp4"))
    )
    assert worker.start() is False
    snap = worker.get_snapshot()
    assert snap["status"] == "ERROR"
    assert snap["error"] is not None


def test_streamlit_dashboard_renders_and_runs_video_source(tmp_path):
    video_path = _write_synthetic_video(tmp_path / "ui_test.avi")

    at = AppTest.from_file("dashboard.py", default_timeout=15)
    at.run()
    assert not at.exception

    # Switch sidebar Input Source to Video File and enter synthetic video path.
    at.sidebar.radio[0].set_value("Video File").run()
    assert not at.exception
    at.sidebar.text_input[0].set_value(video_path).run()
    assert not at.exception

    # Start Camera
    start_btn = [b for b in at.button if b.label == "Start Camera"][0]
    start_btn.click().run()
    assert not at.exception

    # Allow worker thread to process some frames, then re-run fragment/page and stop.
    time.sleep(0.6)
    at.run()
    assert not at.exception

    stop_btn = [b for b in at.button if b.label == "Stop Camera"][0]
    stop_btn.click().run()
    assert not at.exception
