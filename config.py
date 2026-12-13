"""Project configuration for the Guardex Conveyor Intelligence System.

Stage 1 defines camera and preview settings. Parameters for detection,
tracking, counting, speed estimation, and optical flow will be populated
as each module is implemented and validated.
"""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class CameraConfig:
    """Webcam / video source settings."""

    source_index: int = 0
    frame_width: Optional[int] = 1280
    frame_height: Optional[int] = 720
    window_title: str = "Guardex Conveyor Intelligence - Webcam Preview"


@dataclass
class CalibrationConfig:
    """Optional physical scale calibration (used in later stages)."""

    # Number of pixels corresponding to 1.0 meter on the conveyor plane.
    # None until physically calibrated with a known reference object.
    pixels_per_meter: Optional[float] = None


@dataclass
class SystemConfig:
    """Top-level system configuration."""

    camera: CameraConfig = None  # type: ignore[assignment]
    calibration: CalibrationConfig = None  # type: ignore[assignment]
    roi: Optional[Tuple[int, int, int, int]] = None

    def __post_init__(self) -> None:
        if self.camera is None:
            self.camera = CameraConfig()
        if self.calibration is None:
            self.calibration = CalibrationConfig()
