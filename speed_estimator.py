"""Timestamp-based per-object speed estimation module (Stage 4).

Responsibilities:
- Measure each object's displacement over real elapsed timestamps (never fixed FPS).
- Smooth noisy centroid deltas with an exponential moving average.
- Convert px/s to m/s only when `pixels_per_meter` calibration is provided.
- Separate camera-relative object speed from belt-relative object speed.
"""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Dict, List, Optional, Tuple

from config import CalibrationConfig, SpeedConfig
from tracker import Track


@dataclass
class ObjectSpeed:
    """Speed estimates for a single tracked object."""

    track_id: int
    velocity_px_s: Tuple[float, float]
    camera_speed_px_s: float
    camera_speed_m_s: Optional[float]
    belt_relative_speed_px_s: Optional[float]
    belt_relative_speed_m_s: Optional[float]


class ObjectSpeedEstimator:
    """Estimates individual tracked object speeds from centroid timestamps."""

    def __init__(
        self,
        speed_config: Optional[SpeedConfig] = None,
        calibration: Optional[CalibrationConfig] = None,
    ) -> None:
        self.speed_config = speed_config or SpeedConfig()
        self.calibration = calibration or CalibrationConfig()

        # Per-track (timestamp_s, cx, cy) history and smoothed velocity.
        self._history: Dict[int, Deque[Tuple[float, float, float]]] = {}
        self._smoothed_vel: Dict[int, Tuple[float, float]] = {}

    def update(
        self,
        tracks: List[Track],
        timestamp_s: float,
        belt_velocity_px_s: Optional[Tuple[float, float]] = None,
        belt_confident: bool = False,
    ) -> Dict[int, ObjectSpeed]:
        """Update speed estimates for all confirmed tracks at `timestamp_s`."""
        active_ids = {t.track_id for t in tracks}
        self._prune_removed_tracks(active_ids)

        ppm = self.calibration.pixels_per_meter
        calibrated = ppm is not None and ppm > 0.0

        results: Dict[int, ObjectSpeed] = {}
        for track in tracks:
            tid = track.track_id
            hist = self._history.setdefault(tid, deque())

            # Only record fresh centroid samples when the object is visibly matched.
            if track.disappeared == 0:
                hist.append((timestamp_s, track.centroid[0], track.centroid[1]))

            cutoff = timestamp_s - self.speed_config.history_seconds
            while len(hist) > 2 and hist[0][0] < cutoff:
                hist.popleft()

            vel = self._estimate_velocity(tid, hist)
            cam_speed_px = math.hypot(vel[0], vel[1])
            cam_speed_m = (cam_speed_px / ppm) if calibrated else None

            rel_speed_px: Optional[float] = None
            rel_speed_m: Optional[float] = None
            if belt_confident and belt_velocity_px_s is not None:
                rel_vx = vel[0] - belt_velocity_px_s[0]
                rel_vy = vel[1] - belt_velocity_px_s[1]
                rel_speed_px = math.hypot(rel_vx, rel_vy)
                if calibrated:
                    rel_speed_m = rel_speed_px / ppm

            results[tid] = ObjectSpeed(
                track_id=tid,
                velocity_px_s=vel,
                camera_speed_px_s=cam_speed_px,
                camera_speed_m_s=cam_speed_m,
                belt_relative_speed_px_s=rel_speed_px,
                belt_relative_speed_m_s=rel_speed_m,
            )

        return results

    def _estimate_velocity(
        self,
        track_id: int,
        hist: Deque[Tuple[float, float, float]],
    ) -> Tuple[float, float]:
        if len(hist) < 2:
            return self._smoothed_vel.get(track_id, (0.0, 0.0))

        latest_t, latest_x, latest_y = hist[-1]
        target_t = latest_t - self.speed_config.window_seconds

        # Pick the sample closest to `window_seconds` ago while keeping dt >= 0.05s.
        ref = hist[0]
        for sample in hist:
            if sample[0] <= target_t:
                ref = sample
            else:
                break

        dt = latest_t - ref[0]
        if dt < 0.05:
            return self._smoothed_vel.get(track_id, (0.0, 0.0))

        dx = latest_x - ref[1]
        dy = latest_y - ref[2]

        if math.hypot(dx, dy) < self.speed_config.jitter_floor_px:
            inst_vx, inst_vy = 0.0, 0.0
        else:
            inst_vx = dx / dt
            inst_vy = dy / dt

        if track_id not in self._smoothed_vel:
            smoothed = (inst_vx, inst_vy)
        else:
            prev_vx, prev_vy = self._smoothed_vel[track_id]
            a = self.speed_config.ema_alpha
            smoothed = (a * inst_vx + (1.0 - a) * prev_vx, a * inst_vy + (1.0 - a) * prev_vy)
            if inst_vx == 0.0 and inst_vy == 0.0 and math.hypot(*smoothed) < 0.25:
                smoothed = (0.0, 0.0)

        self._smoothed_vel[track_id] = smoothed
        return smoothed

    def _prune_removed_tracks(self, active_ids: set) -> None:
        stale = [tid for tid in self._history if tid not in active_ids]
        for tid in stale:
            del self._history[tid]
            self._smoothed_vel.pop(tid, None)
