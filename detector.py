"""Foreground object detection module (Stage 2).

Uses lightweight CPU-friendly OpenCV operations:
- Optional conveyor ROI cropping
- Gaussian blur for sensor noise suppression
- MOG2 background subtraction with shadow removal
- Morphological opening and closing
- External contour extraction with minimum area filtering
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from config import DetectorConfig


@dataclass
class Detection:
    """A single detected foreground object in full-frame coordinates."""

    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    centroid: Tuple[int, int]  # (cx, cy)
    area: float


class ForegroundDetector:
    """Detects moving foreground objects on a conveyor belt using MOG2."""

    def __init__(self, config: Optional[DetectorConfig] = None) -> None:
        self.config = config or DetectorConfig()

        # MOG2 builds a per-pixel Gaussian mixture background model.
        # detectShadows=True lets us separate soft cast shadows (gray=127)
        # from actual objects (white=255).
        self._bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=self.config.history,
            varThreshold=self.config.var_threshold,
            detectShadows=self.config.detect_shadows,
        )

        # Build structuring elements once instead of every frame.
        open_size = max(1, int(self.config.morph_open_size))
        close_size = max(1, int(self.config.morph_close_size))
        self._open_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_size, open_size)
        )
        self._close_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_size, close_size)
        )

        self._frame_count = 0
        self._recovery_remaining = 0

    def resolve_roi(self, frame_shape: Tuple[int, ...]) -> Tuple[int, int, int, int]:
        """Return a valid (x, y, w, h) ROI clamped inside the given frame shape."""
        frame_h, frame_w = frame_shape[:2]
        if self.config.roi is None:
            return 0, 0, frame_w, frame_h

        rx, ry, rw, rh = self.config.roi
        x1 = max(0, min(int(rx), frame_w - 1))
        y1 = max(0, min(int(ry), frame_h - 1))
        x2 = max(x1 + 1, min(int(rx + rw), frame_w))
        y2 = max(y1 + 1, min(int(ry + rh), frame_h))
        return x1, y1, x2 - x1, y2 - y1

    def detect(
        self, frame: np.ndarray, belt_stopped: bool = False
    ) -> Tuple[List[Detection], np.ndarray]:
        """Detect foreground objects in a BGR or grayscale frame.

        Args:
            frame: Input BGR or grayscale image.
            belt_stopped: When True (after warmup), freezes MOG2 background
                adaptation so stationary objects on a paused belt stay visible.

        Returns:
            detections: List of Detection objects in full-frame coordinates.
            full_mask: Binary foreground mask (uint8, values 0 or 255) matching
                the input frame dimensions.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Input frame is empty.")

        self._frame_count += 1
        frame_h, frame_w = frame.shape[:2]
        roi_x, roi_y, roi_w, roi_h = self.resolve_roi(frame.shape)
        roi_patch = frame[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w]

        # Convert to grayscale and blur slightly so camera grain does not trigger false blobs.
        if roi_patch.ndim == 3:
            gray = cv2.cvtColor(roi_patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = roi_patch

        k = int(self.config.blur_kernel_size)
        if k > 1:
            if k % 2 == 0:
                k += 1  # GaussianBlur requires an odd kernel size.
            gray = cv2.GaussianBlur(gray, (k, k), 0)

        # Adapt quickly during initial warmup or lighting recovery; freeze on belt stops.
        if self._recovery_remaining > 0:
            lr = self.config.lighting_recovery_lr
            self._recovery_remaining -= 1
        elif self._frame_count <= self.config.warmup_frames:
            lr = self.config.warmup_learning_rate
        elif belt_stopped:
            lr = self.config.learning_rate_stopped
        else:
            lr = self.config.learning_rate

        raw_mask = self._bg_subtractor.apply(gray, learningRate=lr)

        # Keep only strong foreground (255), dropping MOG2 shadow pixels (127).
        _, fg_mask = cv2.threshold(raw_mask, 200, 255, cv2.THRESH_BINARY)

        # Guard against sudden global lighting jumps (e.g., room lights switched on/off).
        fg_ratio = float(np.count_nonzero(fg_mask)) / float(fg_mask.size)
        if (
            self._frame_count > self.config.warmup_frames
            and fg_ratio >= self.config.lighting_jump_ratio
        ):
            self._recovery_remaining = self.config.lighting_recovery_frames
            self._bg_subtractor.apply(gray, learningRate=self.config.lighting_recovery_lr)
            return [], np.zeros((frame_h, frame_w), dtype=np.uint8)

        # Opening removes isolated noise specks; closing bridges small internal gaps.
        cleaned = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._open_kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self._close_kernel)

        contours, _ = cv2.findContours(
            cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        detections: List[Detection] = []
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < self.config.min_contour_area:
                continue
            if (
                self.config.max_contour_area is not None
                and area > self.config.max_contour_area
            ):
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)

            # Compute centroid from contour moments; fall back to box center if degenerate.
            moments = cv2.moments(cnt)
            if moments["m00"] > 0:
                local_cx = moments["m10"] / moments["m00"]
                local_cy = moments["m01"] / moments["m00"]
            else:
                local_cx = bx + bw / 2.0
                local_cy = by + bh / 2.0

            detections.append(
                Detection(
                    bbox=(bx + roi_x, by + roi_y, bw, bh),
                    centroid=(int(round(local_cx + roi_x)), int(round(local_cy + roi_y))),
                    area=area,
                )
            )

        full_mask = np.zeros((frame_h, frame_w), dtype=np.uint8)
        full_mask[roi_y : roi_y + roi_h, roi_x : roi_x + roi_w] = cleaned
        return detections, full_mask
