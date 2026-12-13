"""Independent conveyor belt speed estimator using Lucas-Kanade optical flow (Stage 5).

Responsibilities:
- Operate on a separate configurable belt-only ROI.
- Exclude foreground object masks so belt speed never depends on object tracking.
- Estimate belt velocity using real frame timestamps.
- Detect temporary belt stops and flag low-confidence optical flow (e.g. textureless surfaces).
"""

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import cv2
import numpy as np

from config import BeltConfig, CalibrationConfig


@dataclass
class BeltMotion:
    """Output of a single belt optical-flow update."""

    velocity_px_s: Tuple[float, float]
    speed_px_s: float
    speed_m_s: Optional[float]
    belt_stopped: bool
    confident: bool
    tracked_points: int
    status_text: str
    roi: Tuple[int, int, int, int]
    points_prev: Optional[np.ndarray] = None
    points_curr: Optional[np.ndarray] = None


class BeltAnalyzer:
    """Estimates conveyor belt speed independently via sparse Lucas-Kanade optical flow."""

    def __init__(
        self,
        belt_config: Optional[BeltConfig] = None,
        calibration: Optional[CalibrationConfig] = None,
    ) -> None:
        self.config = belt_config or BeltConfig()
        self.calibration = calibration or CalibrationConfig()

        pad = max(0, int(self.config.fg_exclusion_pad_px))
        ksize = pad * 2 + 1 if pad > 0 else 1
        self._fg_pad_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (ksize, ksize)
        )

        self._prev_gray: Optional[np.ndarray] = None
        self._prev_pts: Optional[np.ndarray] = None
        self._prev_ts: Optional[float] = None
        self._prev_roi: Optional[Tuple[int, int, int, int]] = None

        self._smoothed_vel: Tuple[float, float] = (0.0, 0.0)
        self._stop_streak = 0
        self._frame_count = 0

    def resolve_belt_roi(
        self,
        frame_shape: Tuple[int, ...],
        detection_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> Tuple[int, int, int, int]:
        """Return a valid (x, y, w, h) belt-only ROI clamped to the frame."""
        frame_h, frame_w = frame_shape[:2]

        if self.config.roi is not None:
            rx, ry, rw, rh = self.config.roi
        elif detection_roi is not None:
            dx, dy, dw, dh = detection_roi
            strip_h = max(32, int(round(dh * 0.20)))
            rx = dx
            ry = dy + max(0, dh - strip_h)
            rw = dw
            rh = strip_h
        else:
            strip_h = max(32, int(round(frame_h * 0.20)))
            rx = 0
            ry = max(0, frame_h - strip_h)
            rw = frame_w
            rh = strip_h

        x1 = max(0, min(int(rx), frame_w - 1))
        y1 = max(0, min(int(ry), frame_h - 1))
        x2 = max(x1 + 1, min(int(rx + rw), frame_w))
        y2 = max(y1 + 1, min(int(ry + rh), frame_h))
        return x1, y1, x2 - x1, y2 - y1

    def update(
        self,
        frame: np.ndarray,
        timestamp_s: float,
        fg_mask: Optional[np.ndarray] = None,
        detection_roi: Optional[Tuple[int, int, int, int]] = None,
    ) -> BeltMotion:
        """Compute belt velocity from consecutive frames inside the belt-only ROI."""
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        self._frame_count += 1
        roi = self.resolve_belt_roi(frame.shape, detection_roi=detection_roi)
        rx, ry, rw, rh = roi

        patch = frame[ry : ry + rh, rx : rx + rw]
        curr_gray = (
            cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) if patch.ndim == 3 else patch.copy()
        )

        # Build a mask excluding any moving foreground objects inside the belt ROI.
        belt_mask = self._build_belt_mask(curr_gray.shape, roi, fg_mask)

        # Reset state if this is the first frame or if ROI dimensions changed.
        if self._prev_gray is None or self._prev_roi != roi or self._prev_ts is None:
            self._prev_gray = curr_gray
            self._prev_roi = roi
            self._prev_ts = timestamp_s
            self._prev_pts = self._detect_features(curr_gray, belt_mask)
            return BeltMotion(
                velocity_px_s=(0.0, 0.0),
                speed_px_s=0.0,
                speed_m_s=None,
                belt_stopped=False,
                confident=False,
                tracked_points=0 if self._prev_pts is None else len(self._prev_pts),
                status_text="INITIALIZING",
                roi=roi,
            )

        dt = timestamp_s - self._prev_ts
        if dt <= 1e-6:
            return self._low_confidence_result(roi, 0, "LOW CONFIDENCE (invalid dt)")

        if self._prev_pts is None or len(self._prev_pts) < self.config.min_valid_points:
            self._prev_pts = self._detect_features(self._prev_gray, belt_mask)

        if self._prev_pts is None or len(self._prev_pts) < self.config.min_valid_points:
            self._prev_gray = curr_gray
            self._prev_ts = timestamp_s
            self._prev_pts = self._detect_features(curr_gray, belt_mask)
            return self._low_confidence_result(
                roi,
                0 if self._prev_pts is None else len(self._prev_pts),
                "LOW CONFIDENCE (no belt texture)",
            )

        win = max(5, int(self.config.lk_win_size))
        lk_params = dict(
            winSize=(win, win),
            maxLevel=int(self.config.lk_max_level),
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        next_pts, fwd_status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, curr_gray, self._prev_pts, None, **lk_params
        )
        if next_pts is None or fwd_status is None:
            self._prev_gray = curr_gray
            self._prev_ts = timestamp_s
            self._prev_pts = self._detect_features(curr_gray, belt_mask)
            return self._low_confidence_result(roi, 0, "LOW CONFIDENCE (flow failed)")

        # Forward-backward check filters out drifting corners on low-texture areas.
        back_pts, bwd_status, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, self._prev_gray, next_pts, None, **lk_params
        )

        valid_prev = []
        valid_curr = []
        for idx in range(len(self._prev_pts)):
            if fwd_status[idx][0] != 1:
                continue
            if back_pts is None or bwd_status is None or bwd_status[idx][0] != 1:
                continue

            px0, py0 = self._prev_pts[idx][0]
            px1, py1 = next_pts[idx][0]
            bx0, by0 = back_pts[idx][0]
            if math.hypot(px0 - bx0, py0 - by0) > 2.0:
                continue

            ix1, iy1 = int(round(px1)), int(round(py1))
            if not (0 <= ix1 < rw and 0 <= iy1 < rh):
                continue
            if belt_mask is not None and belt_mask[iy1, ix1] == 0:
                continue

            valid_prev.append((px0, py0))
            valid_curr.append((px1, py1))

        valid_count = len(valid_curr)
        self._prev_gray = curr_gray
        self._prev_ts = timestamp_s

        if valid_count < self.config.min_valid_points:
            self._prev_pts = self._detect_features(curr_gray, belt_mask)
            return self._low_confidence_result(
                roi, valid_count, "LOW CONFIDENCE (few belt points)"
            )

        prev_arr = np.array(valid_prev, dtype=np.float32)
        curr_arr = np.array(valid_curr, dtype=np.float32)
        displacements = curr_arr - prev_arr

        # Median flow rejects isolated outlier points.
        med_dx = float(np.median(displacements[:, 0]))
        med_dy = float(np.median(displacements[:, 1]))
        inst_vx = med_dx / dt
        inst_vy = med_dy / dt

        a = self.config.ema_alpha
        vx = a * inst_vx + (1.0 - a) * self._smoothed_vel[0]
        vy = a * inst_vy + (1.0 - a) * self._smoothed_vel[1]
        self._smoothed_vel = (vx, vy)

        speed_px_s = self._project_speed(vx, vy)
        if speed_px_s < self.config.stop_speed_thresh_px_s:
            self._stop_streak += 1
        else:
            self._stop_streak = 0

        belt_stopped = self._stop_streak >= self.config.stop_hold_frames
        if belt_stopped:
            speed_px_s = 0.0
            status_text = "STOPPED"
        else:
            status_text = "MOVING"

        ppm = self.calibration.pixels_per_meter
        speed_m_s = (speed_px_s / ppm) if (ppm is not None and ppm > 0.0) else None

        # Periodically replenish features so new belt texture entering the ROI is tracked.
        if (
            self._frame_count % max(1, self.config.reinit_interval_frames) == 0
            or valid_count < max(self.config.min_valid_points + 2, self.config.max_corners // 3)
        ):
            self._prev_pts = self._detect_features(curr_gray, belt_mask)
        else:
            self._prev_pts = curr_arr.reshape(-1, 1, 2)

        # Shift point coordinates to full-frame space for optional overlay drawing.
        pts_prev_full = prev_arr + np.array([rx, ry], dtype=np.float32)
        pts_curr_full = curr_arr + np.array([rx, ry], dtype=np.float32)

        return BeltMotion(
            velocity_px_s=(vx, vy),
            speed_px_s=speed_px_s,
            speed_m_s=speed_m_s,
            belt_stopped=belt_stopped,
            confident=True,
            tracked_points=valid_count,
            status_text=status_text,
            roi=roi,
            points_prev=pts_prev_full,
            points_curr=pts_curr_full,
        )

    def _project_speed(self, vx: float, vy: float) -> float:
        if self.config.belt_direction is None:
            return math.hypot(vx, vy)
        dx, dy = self.config.belt_direction
        norm = math.hypot(dx, dy)
        if norm == 0.0:
            return math.hypot(vx, vy)
        return abs((vx * dx + vy * dy) / norm)

    def _build_belt_mask(
        self,
        patch_shape: Tuple[int, int],
        roi: Tuple[int, int, int, int],
        fg_mask: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        if fg_mask is None:
            return None
        rx, ry, rw, rh = roi
        fg_crop = fg_mask[ry : ry + rh, rx : rx + rw]
        if fg_crop.shape != patch_shape:
            return None
        if self.config.fg_exclusion_pad_px > 0:
            fg_crop = cv2.dilate(fg_crop, self._fg_pad_kernel)
        belt_mask = np.full(patch_shape, 255, dtype=np.uint8)
        belt_mask[fg_crop > 0] = 0
        return belt_mask

    def _detect_features(
        self, gray: np.ndarray, mask: Optional[np.ndarray]
    ) -> Optional[np.ndarray]:
        return cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.config.max_corners,
            qualityLevel=self.config.quality_level,
            minDistance=self.config.min_feature_distance,
            mask=mask,
        )

    def _low_confidence_result(
        self,
        roi: Tuple[int, int, int, int],
        tracked_points: int,
        status_text: str,
    ) -> BeltMotion:
        self._stop_streak = 0
        return BeltMotion(
            velocity_px_s=(0.0, 0.0),
            speed_px_s=0.0,
            speed_m_s=None,
            belt_stopped=False,
            confident=False,
            tracked_points=tracked_points,
            status_text=status_text,
            roi=roi,
        )
