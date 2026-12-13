"""Centroid-based multi-object tracker and virtual line counter (Stage 3).

Responsibilities:
- Assign persistent unique integer IDs to detected objects across frames.
- Handle temporary detection loss and prune stale tracks after a timeout.
- Count each confirmed track at most once when crossing the virtual line,
  with hysteresis deadband and opposite-direction awareness.
"""

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

from config import TrackerConfig, VisualLineConfig
from detector import Detection


@dataclass
class Track:
    """State of a single tracked conveyor object."""

    track_id: int
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    area: float = 0.0
    hits: int = 1
    disappeared: int = 0
    confirmed: bool = False
    counted: bool = False
    forward_counted: bool = False
    reverse_counted: bool = False
    last_side: int = 0  # -1, 0 (deadband), or +1 relative to counting line
    last_crossing_direction: Optional[str] = None


def signed_distance_to_line(
    point: Tuple[float, float],
    line_start: Tuple[int, int],
    line_end: Tuple[int, int],
) -> float:
    """Return signed perpendicular pixel distance from point to directed line."""
    px, py = point
    x1, y1 = line_start
    x2, y2 = line_end
    dx = float(x2 - x1)
    dy = float(y2 - y1)
    line_len = math.hypot(dx, dy)
    if line_len == 0.0:
        return 0.0
    return (dx * (py - y1) - dy * (px - x1)) / line_len


class CentroidTracker:
    """Tracks objects by centroid proximity and counts virtual line crossings."""

    def __init__(
        self,
        tracker_config: Optional[TrackerConfig] = None,
        line_config: Optional[VisualLineConfig] = None,
    ) -> None:
        self.tracker_config = tracker_config or TrackerConfig()
        self.line_config = line_config or VisualLineConfig()

        self._next_id = 1
        self._tracks: Dict[int, Track] = {}

        self.total_count = 0
        self.forward_count = 0  # neg_to_pos
        self.reverse_count = 0  # pos_to_neg

    @property
    def active_tracks(self) -> List[Track]:
        """Return confirmed, currently visible (disappeared == 0) tracks."""
        return [
            t for t in self._tracks.values() if t.confirmed and t.disappeared == 0
        ]

    @property
    def all_tracks(self) -> List[Track]:
        """Return all confirmed tracks (including temporarily occluded ones)."""
        return [t for t in self._tracks.values() if t.confirmed]

    def update(
        self,
        detections: List[Detection],
        line_pts: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None,
        belt_stopped: bool = False,
    ) -> List[Track]:
        """Match incoming detections to existing tracks and update line counts.

        Returns the list of confirmed tracks (sorted by track_id).
        """
        max_miss = (
            self.tracker_config.max_disappeared * 2
            if belt_stopped
            else self.tracker_config.max_disappeared
        )

        if not self._tracks:
            for det in detections:
                self._register(det, line_pts)
            return self._sorted_confirmed()

        if not detections:
            self._mark_all_unmatched(max_miss)
            return self._sorted_confirmed()

        track_ids = list(self._tracks.keys())
        candidate_pairs: List[Tuple[float, int, int]] = []

        # Build pairwise matching costs (centroid distance + light area tie-breaker).
        for t_idx, tid in enumerate(track_ids):
            track = self._tracks[tid]
            tx, ty = track.centroid
            for d_idx, det in enumerate(detections):
                dx, dy = det.centroid
                dist = math.hypot(dx - tx, dy - ty)
                if dist <= self.tracker_config.max_match_distance:
                    max_area = max(track.area, det.area, 1.0)
                    area_penalty = 20.0 * abs(det.area - track.area) / max_area
                    candidate_pairs.append((dist + area_penalty, t_idx, d_idx))

        # Sort lowest-cost pairs first so each track and detection matches at most once.
        candidate_pairs.sort(key=lambda item: item[0])

        matched_tracks = set()
        matched_dets = set()
        for _, t_idx, d_idx in candidate_pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

            tid = track_ids[t_idx]
            det = detections[d_idx]
            track = self._tracks[tid]
            track.bbox = det.bbox
            track.centroid = (float(det.centroid[0]), float(det.centroid[1]))
            track.area = det.area
            track.hits += 1
            track.disappeared = 0
            if track.hits >= self.tracker_config.min_hits:
                track.confirmed = True

            if line_pts is not None:
                self._update_line_crossing(track, line_pts)

        # Age unmatched tracks and prune any that exceeded the timeout.
        for t_idx, tid in enumerate(track_ids):
            if t_idx not in matched_tracks:
                self._tracks[tid].disappeared += 1
                if self._tracks[tid].disappeared > max_miss:
                    del self._tracks[tid]

        # Register remaining unmatched detections as new tentative tracks.
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                self._register(det, line_pts)

        return self._sorted_confirmed()

    def _register(
        self,
        det: Detection,
        line_pts: Optional[Tuple[Tuple[int, int], Tuple[int, int]]],
    ) -> None:
        confirmed = self.tracker_config.min_hits <= 1
        track = Track(
            track_id=self._next_id,
            bbox=det.bbox,
            centroid=(float(det.centroid[0]), float(det.centroid[1])),
            area=det.area,
            hits=1,
            disappeared=0,
            confirmed=confirmed,
        )
        self._next_id += 1

        if line_pts is not None:
            track.last_side = self._classify_side(track.centroid, line_pts)

        self._tracks[track.track_id] = track

    def _mark_all_unmatched(self, max_miss: int) -> None:
        stale_ids = []
        for tid, track in self._tracks.items():
            track.disappeared += 1
            if track.disappeared > max_miss:
                stale_ids.append(tid)
        for tid in stale_ids:
            del self._tracks[tid]

    def _classify_side(
        self,
        centroid: Tuple[float, float],
        line_pts: Tuple[Tuple[int, int], Tuple[int, int]],
    ) -> int:
        dist = signed_distance_to_line(centroid, line_pts[0], line_pts[1])
        band = self.line_config.deadband_px
        if dist > band:
            return 1
        if dist < -band:
            return -1
        return 0

    def _update_line_crossing(
        self,
        track: Track,
        line_pts: Tuple[Tuple[int, int], Tuple[int, int]],
    ) -> None:
        side = self._classify_side(track.centroid, line_pts)
        if side == 0:
            return

        # Record the starting side before the track is ready to count.
        if track.last_side == 0:
            track.last_side = side
            return

        if not track.confirmed:
            return

        if side != track.last_side:
            crossing_dir = "neg_to_pos" if track.last_side == -1 else "pos_to_neg"
            track.last_crossing_direction = crossing_dir
            track.last_side = side

            if crossing_dir == "neg_to_pos" and not track.forward_counted:
                self.forward_count += 1
                track.forward_counted = True
            elif crossing_dir == "pos_to_neg" and not track.reverse_counted:
                self.reverse_count += 1
                track.reverse_counted = True

            allowed = self.line_config.direction
            if not track.counted and (allowed == "any" or allowed == crossing_dir):
                self.total_count += 1
                track.counted = True

    def _sorted_confirmed(self) -> List[Track]:
        return sorted(self.all_tracks, key=lambda t: t.track_id)
