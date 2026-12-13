"""Unit tests for timestamp-based ObjectSpeedEstimator."""

from config import CalibrationConfig, SpeedConfig
from speed_estimator import ObjectSpeedEstimator
from tracker import Track


def test_timestamp_speed_and_calibration():
    est = ObjectSpeedEstimator(
        SpeedConfig(window_seconds=0.25, ema_alpha=1.0, jitter_floor_px=1.0),
        CalibrationConfig(pixels_per_meter=100.0),
    )

    # Object moves at +200 px/s horizontally (2.0 m/s), belt moves at +150 px/s.
    # Camera-relative speed = 200 px/s (2.0 m/s); belt-relative speed = 50 px/s (0.5 m/s).
    for i in range(6):
        ts = i * 0.1
        track = Track(
            track_id=1,
            bbox=(int(i * 20), 50, 30, 30),
            centroid=(float(i * 20), 65.0),
            confirmed=True,
        )
        speeds = est.update(
            [track],
            timestamp_s=ts,
            belt_velocity_px_s=(150.0, 0.0),
            belt_confident=True,
        )

    sp = speeds[1]
    assert abs(sp.camera_speed_px_s - 200.0) < 1e-3
    assert sp.camera_speed_m_s is not None and abs(sp.camera_speed_m_s - 2.0) < 1e-3
    assert sp.belt_relative_speed_px_s is not None
    assert abs(sp.belt_relative_speed_px_s - 50.0) < 1e-3
    assert sp.belt_relative_speed_m_s is not None
    assert abs(sp.belt_relative_speed_m_s - 0.5) < 1e-3


def test_uncalibrated_and_low_belt_confidence_leave_derived_fields_none():
    est = ObjectSpeedEstimator(
        SpeedConfig(window_seconds=0.2, ema_alpha=1.0, jitter_floor_px=1.0),
        CalibrationConfig(pixels_per_meter=None),
    )

    for i in range(4):
        track = Track(
            track_id=7,
            bbox=(10, 10, 20, 20),
            centroid=(float(10 + i * 10), 20.0),
            confirmed=True,
        )
        speeds = est.update(
            [track],
            timestamp_s=i * 0.1,
            belt_velocity_px_s=(999.0, 0.0),
            belt_confident=False,
        )

    sp = speeds[7]
    assert abs(sp.camera_speed_px_s - 100.0) < 1e-3
    assert sp.camera_speed_m_s is None
    assert sp.belt_relative_speed_px_s is None
    assert sp.belt_relative_speed_m_s is None


def test_stationary_jitter_clamps_to_zero():
    est = ObjectSpeedEstimator(
        SpeedConfig(window_seconds=0.2, ema_alpha=1.0, jitter_floor_px=2.5),
    )
    for i, x in enumerate([50.0, 50.5, 49.8, 50.2]):
        track = Track(track_id=3, bbox=(35, 35, 30, 30), centroid=(x, 50.0), confirmed=True)
        speeds = est.update([track], timestamp_s=i * 0.1)

    assert speeds[3].camera_speed_px_s == 0.0
