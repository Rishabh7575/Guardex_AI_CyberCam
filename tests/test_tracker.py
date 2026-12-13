"""Unit tests for CentroidTracker and virtual line counting."""

from config import TrackerConfig, VisualLineConfig
from detector import Detection
from tracker import CentroidTracker


def _det(cx: float, cy: float, size: int = 30) -> Detection:
    x = int(round(cx - size / 2))
    y = int(round(cy - size / 2))
    return Detection(bbox=(x, y, size, size), centroid=(int(cx), int(cy)), area=float(size * size))


def test_persistent_ids_and_temporary_disappearance():
    tracker = CentroidTracker(
        TrackerConfig(max_match_distance=40.0, max_disappeared=3, min_hits=2)
    )

    # Frame 1 & 2: two objects establish unique IDs
    t1 = tracker.update([_det(50, 100), _det(200, 100)])
    assert len(t1) == 0  # tentative until min_hits=2
    t2 = tracker.update([_det(60, 100), _det(210, 100)])
    assert [t.track_id for t in t2] == [1, 2]

    # Frame 3 & 4: object 1 temporarily disappears for 2 frames (< max_disappeared=3)
    t3 = tracker.update([_det(220, 100)])
    assert [t.track_id for t in t3] == [1, 2]
    t4 = tracker.update([_det(230, 100)])
    assert [t.track_id for t in t4] == [1, 2]

    # Frame 5: object 1 reappears within match distance -> keeps ID 1 (no duplicate ID)
    t5 = tracker.update([_det(75, 100), _det(240, 100)])
    assert [t.track_id for t in t5] == [1, 2]
    assert t5[0].disappeared == 0

    # Object 1 vanishes longer than max_disappeared=3 -> pruned
    for step in range(4):
        tracks = tracker.update([_det(250 + step * 5, 100)])
    assert [t.track_id for t in tracks] == [2]


def test_line_counting_no_duplicates_and_jitter_protection():
    line = ((150, 0), (150, 200))
    tracker = CentroidTracker(
        TrackerConfig(max_match_distance=50.0, max_disappeared=5, min_hits=2),
        VisualLineConfig(deadband_px=8.0, direction="any"),
    )

    # Object approaches from left, jitters right on the line, moves right, then reverses
    xs = [100, 125, 145, 152, 147, 154, 175, 195, 165, 130]
    for x in xs:
        tracker.update([_det(x, 100)], line_pts=line)

    assert tracker.total_count == 1
    assert tracker.reverse_count == 1  # pos_to_neg (left->right)
    assert tracker.forward_count == 1  # neg_to_pos (reversed right->left)


def test_opposite_direction_filtering():
    line = ((150, 0), (150, 200))
    tracker = CentroidTracker(
        TrackerConfig(max_match_distance=50.0, max_disappeared=5, min_hits=2),
        VisualLineConfig(deadband_px=8.0, direction="pos_to_neg"),  # left -> right only
    )

    # Object 1 moves left -> right (pos_to_neg, allowed)
    for x in [100, 130, 170, 200]:
        tracker.update([_det(x, 80)], line_pts=line)

    # Object 2 moves right -> left (neg_to_pos, opposite direction)
    for x in [210, 180, 130, 100]:
        tracker.update([_det(x, 140)], line_pts=line)

    assert tracker.total_count == 1
    assert tracker.reverse_count == 1
    assert tracker.forward_count == 1
