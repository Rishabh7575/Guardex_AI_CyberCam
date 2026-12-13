"""GUARDEx Vision — Conveyor Monitoring Dashboard (Streamlit UI).

Keeps all video capture and CV processing isolated inside `ConveyorWorker`
(defined in main.py) and updates only the live telemetry fragment while running.
"""

from typing import Any, Dict, Optional, Tuple

import pandas as pd
import streamlit as st

from config import (
    BeltConfig,
    CalibrationConfig,
    CameraConfig,
    DetectorConfig,
    SpeedConfig,
    SystemConfig,
    TrackerConfig,
    VisualLineConfig,
)
from main import ConveyorWorker


st.set_page_config(
    page_title="GUARDEx Vision — Conveyor Monitoring",
    layout="wide",
    initial_sidebar_state="expanded",
)

INDUSTRIAL_CSS = """
<style>
    .stApp {
        background-color: #0b0f14;
        color: #e5e7eb;
    }
    section[data-testid="stSidebar"] {
        background-color: #10161e;
        border-right: 1px solid #1f2937;
    }
    .guardex-header {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        color: #f3f4f6;
        margin-bottom: 0.15rem;
    }
    .guardex-sub {
        font-size: 0.9rem;
        color: #9ca3af;
        margin-bottom: 1rem;
    }
    .kpi-card {
        background-color: #121821;
        border: 1px solid #243040;
        border-radius: 6px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.5rem;
    }
    .kpi-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #9ca3af;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        font-size: 1.45rem;
        font-weight: 700;
        color: #f9fafb;
    }
    .kpi-note {
        font-size: 0.78rem;
        margin-top: 0.2rem;
    }
    .status-ok { color: #22c55e; }
    .status-warn { color: #eab308; }
    .status-err { color: #ef4444; }
    .status-muted { color: #9ca3af; }
    .banner-box {
        border-radius: 6px;
        padding: 0.65rem 0.9rem;
        margin-bottom: 0.85rem;
        font-size: 0.9rem;
        border: 1px solid;
    }
    .banner-ok {
        background-color: rgba(34, 197, 94, 0.10);
        border-color: #22c55e;
        color: #bbf7d0;
    }
    .banner-warn {
        background-color: rgba(234, 179, 8, 0.12);
        border-color: #eab308;
        color: #fef08a;
    }
    .banner-err {
        background-color: rgba(239, 68, 68, 0.12);
        border-color: #ef4444;
        color: #fecaca;
    }
</style>
"""


def _get_worker() -> ConveyorWorker:
    """Return the session-scoped ConveyorWorker without opening duplicate cameras."""
    if "conveyor_worker" not in st.session_state:
        st.session_state["conveyor_worker"] = ConveyorWorker(SystemConfig())
    return st.session_state["conveyor_worker"]


def _render_kpi(label: str, value: str, note: str, tone: str = "muted") -> None:
    tone_cls = {
        "ok": "status-ok",
        "warn": "status-warn",
        "err": "status-err",
        "muted": "status-muted",
    }.get(tone, "status-muted")
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note {tone_cls}">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar(worker: ConveyorWorker) -> Tuple[SystemConfig, bool]:
    """Render source, calibration, ROI, and line settings in the sidebar."""
    st.sidebar.markdown("### Source & Camera")
    source_mode = st.sidebar.radio(
        "Input Source", ("Webcam", "Video File"), horizontal=True
    )

    camera_idx = 0
    video_path: Optional[str] = None
    if source_mode == "Webcam":
        camera_idx = int(
            st.sidebar.number_input("Webcam Index", min_value=0, max_value=10, value=0, step=1)
        )
    else:
        video_path = st.sidebar.text_input(
            "Video File Path", value="", placeholder="recordings/conveyor.mp4"
        ).strip() or None

    res_choice = st.sidebar.selectbox(
        "Capture Resolution", ("1280 x 720", "640 x 480"), index=0
    )
    frame_w, frame_h = (1280, 720) if res_choice.startswith("1280") else (640, 480)

    st.sidebar.markdown("### Calibration")
    cal_enabled = st.sidebar.checkbox("Enable Pixel-to-Metre Calibration", value=False)
    ppm_val = st.sidebar.number_input(
        "Pixels per Metre",
        min_value=1.0,
        max_value=20000.0,
        value=400.0,
        step=10.0,
        disabled=not cal_enabled,
    )
    pixels_per_meter = float(ppm_val) if cal_enabled else None

    st.sidebar.markdown("### Conveyor & Belt ROIs")
    use_det_roi = st.sidebar.checkbox("Custom Detection ROI", value=False)
    det_roi: Optional[Tuple[int, int, int, int]] = None
    if use_det_roi:
        c1, c2 = st.sidebar.columns(2)
        dx = int(c1.number_input("Det X", min_value=0, max_value=frame_w - 10, value=80, step=10))
        dy = int(c2.number_input("Det Y", min_value=0, max_value=frame_h - 10, value=60, step=10))
        dw = int(c1.number_input("Det W", min_value=40, max_value=frame_w, value=min(1000, frame_w - 80), step=10))
        dh = int(c2.number_input("Det H", min_value=40, max_value=frame_h, value=min(480, frame_h - 60), step=10))
        det_roi = (dx, dy, dw, dh)

    use_belt_roi = st.sidebar.checkbox("Custom Belt-Only ROI (Optical Flow)", value=False)
    belt_roi: Optional[Tuple[int, int, int, int]] = None
    if use_belt_roi:
        b1, b2 = st.sidebar.columns(2)
        bx = int(b1.number_input("Belt X", min_value=0, max_value=frame_w - 10, value=80, step=10))
        by = int(b2.number_input("Belt Y", min_value=0, max_value=frame_h - 10, value=max(0, frame_h - 150), step=10))
        bw = int(b1.number_input("Belt W", min_value=40, max_value=frame_w, value=min(1000, frame_w - 80), step=10))
        bh = int(b2.number_input("Belt H", min_value=32, max_value=frame_h, value=110, step=10))
        belt_roi = (bx, by, bw, bh)

    st.sidebar.markdown("### Detection & Line Rules")
    min_area = float(
        st.sidebar.number_input(
            "Min Object Area (px^2)", min_value=50.0, max_value=100000.0, value=800.0, step=50.0
        )
    )
    line_orientation = st.sidebar.selectbox("Counting Line", ("vertical", "horizontal"))
    line_direction = st.sidebar.selectbox(
        "Count Direction", ("any", "pos_to_neg", "neg_to_pos")
    )

    cfg = SystemConfig(
        camera=CameraConfig(
            source_index=camera_idx,
            video_path=video_path,
            frame_width=frame_w,
            frame_height=frame_h,
        ),
        detector=DetectorConfig(roi=det_roi, min_contour_area=min_area),
        tracker=TrackerConfig(),
        visual_line=VisualLineConfig(
            orientation=line_orientation, direction=line_direction
        ),
        speed=SpeedConfig(),
        belt=BeltConfig(roi=belt_roi),
        calibration=CalibrationConfig(pixels_per_meter=pixels_per_meter),
    )

    worker.update_live_settings(
        pixels_per_meter=pixels_per_meter,
        det_roi=det_roi,
        belt_roi=belt_roi,
        min_contour_area=min_area,
        line_orientation=line_orientation,
        line_direction=line_direction,
    )

    missing_video = source_mode == "Video File" and video_path is None
    return cfg, missing_video


def _format_object_table(snap: Dict[str, Any]) -> pd.DataFrame:
    rows = snap["object_rows"]
    calibrated = snap["pixels_per_meter"] is not None and snap["pixels_per_meter"] > 0
    belt_motion = snap["belt_motion"]
    belt_ok = belt_motion is not None and belt_motion.confident

    formatted = []
    for row in rows:
        cam_px = row["Camera Speed (px/s)"]
        cam_ms = row["Camera Speed (m/s)"]
        rel_px = row["Belt-Relative (px/s)"]
        rel_ms = row["Belt-Relative (m/s)"]

        formatted.append(
            {
                "ID": row["ID"],
                "State": row["State"],
                "Cam Speed (px/s)": "Unavailable" if cam_px is None else f"{cam_px:.1f}",
                "Cam Speed (m/s)": (
                    "Uncalibrated"
                    if not calibrated
                    else ("Unavailable" if cam_ms is None else f"{cam_ms:.3f}")
                ),
                "Belt-Rel Speed (px/s)": (
                    "Unavailable" if (not belt_ok or rel_px is None) else f"{rel_px:.1f}"
                ),
                "Belt-Rel Speed (m/s)": (
                    "Uncalibrated"
                    if not calibrated
                    else ("Unavailable" if (not belt_ok or rel_ms is None) else f"{rel_ms:.3f}")
                ),
                "Counted": row["Counted"],
            }
        )
    return pd.DataFrame(formatted)


def _render_live_telemetry(worker: ConveyorWorker) -> None:
    snap = worker.get_snapshot()
    status = snap["status"]
    error = snap["error"]
    belt_motion = snap["belt_motion"]
    ppm = snap["pixels_per_meter"]
    calibrated = ppm is not None and ppm > 0.0
    has_frames = snap["frame_count"] > 0

    # System / warning banner
    if status in ("ERROR", "DISCONNECTED"):
        st.markdown(
            f'<div class="banner-box banner-err"><strong>CAMERA {status}:</strong> '
            f'{error or "Camera stream unavailable."}</div>',
            unsafe_allow_html=True,
        )
    elif status == "IDLE":
        msg = error or "Camera is stopped. Click Start Camera to begin monitoring."
        st.markdown(
            f'<div class="banner-box banner-warn"><strong>IDLE:</strong> {msg}</div>',
            unsafe_allow_html=True,
        )
    else:
        warnings = []
        if not calibrated:
            warnings.append("Physical calibration not set (reporting px/s only).")
        if belt_motion is not None and not belt_motion.confident:
            warnings.append(
                f"Belt speed unavailable ({belt_motion.status_text}). Visible belt texture is required."
            )
        elif belt_motion is not None and belt_motion.belt_stopped:
            warnings.append("Conveyor belt appears stopped.")

        if warnings:
            st.markdown(
                f'<div class="banner-box banner-warn"><strong>ACTIVE WITH WARNINGS:</strong> '
                f'{" ".join(warnings)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="banner-box banner-ok"><strong>SYSTEM NOMINAL:</strong> '
                'Camera, tracking, and belt optical flow active.</div>',
                unsafe_allow_html=True,
            )

    # Top KPI row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        if has_frames:
            _render_kpi(
                "Total Objects Passed",
                str(snap["total_count"]),
                f"Fwd: {snap['forward_count']} | Rev: {snap['reverse_count']}",
                tone="ok",
            )
        else:
            _render_kpi("Total Objects Passed", "Unavailable", "Waiting for stream", tone="muted")

    with k2:
        if status != "RUNNING" or belt_motion is None:
            _render_kpi("Conveyor Belt Speed", "Unavailable", "Camera not running", tone="muted")
        elif not belt_motion.confident:
            _render_kpi(
                "Conveyor Belt Speed",
                "Unavailable",
                f"{belt_motion.status_text} (pts={belt_motion.tracked_points})",
                tone="warn",
            )
        elif calibrated and belt_motion.speed_m_s is not None:
            _render_kpi(
                "Conveyor Belt Speed",
                f"{belt_motion.speed_m_s:.2f} m/s",
                f"{belt_motion.status_text} | {belt_motion.speed_px_s:.1f} px/s",
                tone="warn" if belt_motion.belt_stopped else "ok",
            )
        else:
            _render_kpi(
                "Conveyor Belt Speed",
                f"{belt_motion.speed_px_s:.1f} px/s",
                f"{belt_motion.status_text} | Uncalibrated (m/s N/A)",
                tone="warn",
            )

    with k3:
        if status == "RUNNING" and snap["fps"] > 0.0:
            _render_kpi(
                "Measured FPS",
                f"{snap['fps']:.1f}",
                snap["source_label"],
                tone="ok",
            )
        elif status in ("ERROR", "DISCONNECTED"):
            _render_kpi("Measured FPS", "Unavailable", status, tone="err")
        else:
            _render_kpi("Measured FPS", "Unavailable", "Stream stopped", tone="muted")

    with k4:
        cam_tone = {
            "RUNNING": "ok",
            "IDLE": "warn",
            "DISCONNECTED": "err",
            "ERROR": "err",
        }.get(status, "muted")
        cal_text = f"Calibrated: {ppm:.1f} px/m" if calibrated else "Uncalibrated (px/s)"
        _render_kpi("Camera Status", status, cal_text, tone=cam_tone)

    # Main content: live feed + individual object speeds table
    feed_col, table_col = st.columns([3, 2])
    with feed_col:
        st.markdown("#### Live Conveyor Feed")
        if snap["frame_rgb"] is not None:
            st.image(snap["frame_rgb"], channels="RGB", use_container_width=True)
        else:
            st.info("No live frame available. Press Start Camera to open the feed.")

    with table_col:
        st.markdown("#### Tracked Object Speeds")
        if snap["object_rows"]:
            df_objs = _format_object_table(snap)
            st.dataframe(df_objs, use_container_width=True, hide_index=True)
        else:
            st.info("No active tracked objects in frame.")

    # Speed history charts
    c_obj, c_belt = st.columns(2)
    unit = "m/s" if calibrated else "px/s"

    with c_obj:
        st.markdown(f"#### Object Speed History ({unit})")
        obj_pts = [p for p in snap["obj_history"] if p["value"] is not None]
        if obj_pts:
            df_obj_hist = pd.DataFrame(obj_pts).rename(columns={"value": f"Mean Object Speed ({unit})"})
            st.line_chart(df_obj_hist, x="t", y=f"Mean Object Speed ({unit})", height=220)
        else:
            st.caption("Unavailable — no moving tracked object speed readings recorded yet.")

    with c_belt:
        st.markdown(f"#### Belt Speed History ({unit})")
        belt_pts = [p for p in snap["belt_history"] if p["value"] is not None]
        if belt_pts:
            df_belt_hist = pd.DataFrame(belt_pts).rename(columns={"value": f"Belt Speed ({unit})"})
            st.line_chart(df_belt_hist, x="t", y=f"Belt Speed ({unit})", height=220)
        else:
            st.caption("Unavailable — no confident belt optical-flow readings recorded yet.")


def main() -> None:
    st.markdown(INDUSTRIAL_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="guardex-header">GUARDEx Vision — Conveyor Monitoring</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="guardex-sub">CPU-friendly real-time object counting, tracking, '
        'timestamp speed estimation, and independent optical-flow belt monitoring</div>',
        unsafe_allow_html=True,
    )

    worker = _get_worker()
    cfg, missing_video = _render_sidebar(worker)

    btn1, btn2, _ = st.columns([1, 1, 4])
    start_clicked = btn1.button("Start Camera", type="primary", use_container_width=True)
    stop_clicked = btn2.button("Stop Camera", use_container_width=True)

    if start_clicked:
        if missing_video:
            st.error("Provide a valid video file path or switch Input Source to Webcam.")
        else:
            # Always release any previous session cleanly before starting.
            worker.stop()
            worker.start(cfg)

    if stop_clicked:
        worker.stop()

    current_status = worker.get_snapshot()["status"]
    st.session_state["was_running"] = current_status == "RUNNING"
    refresh_interval = 0.25 if current_status == "RUNNING" else None

    @st.fragment(run_every=refresh_interval)
    def live_section() -> None:
        latest_status = worker.get_snapshot()["status"]
        if latest_status != "RUNNING" and st.session_state.get("was_running"):
            st.session_state["was_running"] = False
            st.rerun()
        _render_live_telemetry(worker)

    live_section()


if __name__ == "__main__":
    main()
