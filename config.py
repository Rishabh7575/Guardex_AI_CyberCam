"""Project configuration for the Guardex Conveyor Intelligence System.

All geometric coordinates (ROIs, counting line) are in full-frame pixel units.
Physical m/s outputs require setting `calibration.pixels_per_meter`.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class CameraConfig:
    """Webcam / video source settings."""

    source_index: int = 0
    video_path: Optional[str] = None
    frame_width: Optional[int] = 1280
    frame_height: Optional[int] = 720
    window_title: str = "Guardex Conveyor Intelligence"


@dataclass
class DetectorConfig:
    """Settings for MOG2 background subtraction and contour filtering."""

    # Optional conveyor Region of Interest as (x, y, width, height) in pixels.
    # When None, the full camera frame is used.
    roi: Optional[Tuple[int, int, int, int]] = None

    # MOG2 background model parameters.
    history: int = 300
    var_threshold: float = 25.0
    detect_shadows: bool = True

    # Faster adaptation during warmup; freeze (0.0) when belt is confirmed stopped.
    warmup_frames: int = 20
    warmup_learning_rate: float = 0.05
    learning_rate: float = 0.002
    learning_rate_stopped: float = 0.0

    # Sudden global lighting-shift recovery guard.
    lighting_jump_ratio: float = 0.55
    lighting_recovery_frames: int = 10
    lighting_recovery_lr: float = 0.30

    # Noise reduction and morphological kernel sizes (pixels).
    blur_kernel_size: int = 5
    morph_open_size: int = 5
    morph_close_size: int = 7

    # Contour area bounds in square pixels.
    min_contour_area: float = 800.0
    max_contour_area: Optional[float] = None


@dataclass
class TrackerConfig:
    """Settings for centroid-based multi-object tracking."""

    # Maximum Euclidean distance (px) to match a track with a detection.
    max_match_distance: float = 80.0

    # Frames a track survives without a detection before removal.
    max_disappeared: int = 15

    # Consecutive matched frames needed before a track is confirmed/countable.
    min_hits: int = 2


@dataclass
class VisualLineConfig:
    """Virtual counting line placement and crossing rules."""

    # Normalized position across the ROI width (vertical) or height (horizontal).
    position_ratio: float = 0.5
    orientation: str = "vertical"

    # Hysteresis band (px) on either side of the line to avoid jitter double-counts.
    deadband_px: float = 8.0

    # Allowed counting direction: "any", "neg_to_pos", or "pos_to_neg".
    direction: str = "any"


@dataclass
class SpeedConfig:
    """Settings for timestamp-based per-object speed estimation."""

    # Elapsed time window (seconds) used to smooth displacement/dt.
    window_seconds: float = 0.30
    history_seconds: float = 2.0
    ema_alpha: float = 0.35

    # Movements smaller than this (px) over the window snap to 0.0 px/s.
    jitter_floor_px: float = 2.0


@dataclass
class BeltConfig:
    """Settings for independent optical-flow conveyor belt speed estimation."""

    # Separate belt-only ROI as (x, y, width, height) in pixels.
    # If None, defaults to a dedicated strip along the bottom of the detection ROI.
    roi: Optional[Tuple[int, int, int, int]] = None

    # Expected belt direction unit vector (dx, dy), e.g. (1.0, 0.0) for left->right.
    # If None, uses overall 2D median flow magnitude instead of directional projection.
    belt_direction: Optional[Tuple[float, float]] = None

    # Lucas-Kanade sparse optical flow parameters.
    max_corners: int = 60
    quality_level: float = 0.04
    min_feature_distance: int = 10
    min_valid_points: int = 5
    lk_win_size: int = 15
    lk_max_level: int = 2
    reinit_interval_frames: int = 15

    # Dilation (px) around foreground object masks so flow never samples objects.
    fg_exclusion_pad_px: int = 10

    # Flow smoothing and temporary stop detection.
    ema_alpha: float = 0.30
    stop_speed_thresh_px_s: float = 8.0
    stop_hold_frames: int = 4


@dataclass
class CalibrationConfig:
    """Optional physical scale calibration."""

    # Number of pixels corresponding to 1.0 meter on the conveyor plane.
    # None until physically calibrated with a known reference object.
    pixels_per_meter: Optional[float] = None


@dataclass
class SystemConfig:
    """Top-level system configuration."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    visual_line: VisualLineConfig = field(default_factory=VisualLineConfig)
    speed: SpeedConfig = field(default_factory=SpeedConfig)
    belt: BeltConfig = field(default_factory=BeltConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
