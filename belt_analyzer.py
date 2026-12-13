"""Independent conveyor belt speed estimator via Lucas-Kanade optical flow (Stage 5).

Planned approach:
- Sparse Lucas-Kanade optical flow on textured belt regions outside object masks.
- Belt motion and belt-stop detection independent of object tracking.
"""


class BeltAnalyzer:
    """Placeholder until foreground/object modules are verified."""

    def __init__(self) -> None:
        raise NotImplementedError(
            "BeltAnalyzer will be implemented after earlier pipeline stages."
        )
