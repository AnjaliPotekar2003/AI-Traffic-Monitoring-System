"""Page 6: Camera Calibration & Calibrated Vehicle Speed Estimation."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATASET_VIDEOS_DIR
from dashboard.charts import VEHICLE_COLOR_MAP, make_speed_gauge, style_figure
from database.db_manager import DatabaseManager
from modules.speed_estimator import UNCALIBRATED_MESSAGE
from utils.calibration import CalibrationData, PerspectiveCalibrator, validate_calibration_inputs
from utils.preprocessing import bgr_to_rgb


def _extract_first_frame(video_path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        ok, frame = cap.read()
        return frame if ok else None
    finally:
        cap.release()


def render(db: DatabaseManager, calibrator: PerspectiveCalibrator) -> None:
    st.title("⚡ Camera-Calibrated Vehicle Speed Estimation")

    with st.expander("📘 Camera Calibration Methodology & Instructions", expanded=not calibrator.is_calibrated):
        st.markdown(
            """
            Real-world vehicle speed **cannot** be measured accurately from raw pixel distances because
            perspective foreshortening changes pixels-per-metre with distance from the camera.

            **How to calibrate:**
            1. Load a reference frame from your traffic camera/video below to check its pixel dimensions.
            2. Identify 4 corner points on the flat road surface forming a rectangle in real life:
               **P1 (Top-Left)**, **P2 (Top-Right)**, **P3 (Bottom-Right)**, **P4 (Bottom-Left)**.
            3. Enter the known real-world width (`P1→P2`) and length (`P1→P4`) in **metres**.
            4. Click **Apply Calibration**. OpenCV computes a homography matrix (`cv2.getPerspectiveTransform`),
               and vehicle speeds are computed using the bottom-center tyre contact point:
               `Speed (km/h) = (Distance in metres / Elapsed seconds) × 3.6`.
            """
        )

    if not calibrator.is_calibrated:
        st.warning(UNCALIBRATED_MESSAGE)
    else:
        cd = calibrator.calibration_data
        st.success(
            f"Camera Calibration Active — Road Zone: {cd.real_width_m:.1f} m × {cd.real_length_m:.1f} m"
        )

    st.subheader("1. Camera Reference Calibration")
    sample_videos = sorted(
        [p for p in DATASET_VIDEOS_DIR.glob("*.*") if p.suffix.lower() in (".mp4", ".avi", ".mov")]
    )
    ref_choice = st.selectbox(
        "Preview Calibration Quadrilateral on Sample Video Frame",
        ["None (Use 1280×720 Coordinate Guide)"] + [p.name for p in sample_videos],
    )
    uploaded_ref = st.file_uploader("Or Upload Reference Video/Image Frame", type=["jpg", "jpeg", "png", "mp4"])

    preview_frame: np.ndarray | None = None
    if uploaded_ref is not None:
        if uploaded_ref.name.lower().endswith(".mp4"):
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(uploaded_ref.read())
                tmp_path = Path(tmp.name)
            preview_frame = _extract_first_frame(tmp_path)
            tmp_path.unlink(missing_ok=True)
        else:
            file_bytes = np.asarray(bytearray(uploaded_ref.read()), dtype=np.uint8)
            preview_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif ref_choice != "None (Use 1280×720 Coordinate Guide)":
        preview_frame = _extract_first_frame(DATASET_VIDEOS_DIR / ref_choice)

    if preview_frame is None:
        preview_frame = np.full((720, 1280, 3), 38, dtype=np.uint8)
        cv2.putText(
            preview_frame,
            "1280x720 Calibration Guide Canvas (Upload a frame for visual alignment)",
            (180, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (190, 190, 190),
            2,
        )

    fh, fw = preview_frame.shape[:2]
    st.caption(f"Reference Frame Dimensions: **{fw} × {fh} px**")

    default_pts = (
        calibrator.calibration_data.image_points
        if calibrator.is_calibrated and calibrator.calibration_data
        else [
            (round(fw * 0.30), round(fh * 0.45)),
            (round(fw * 0.70), round(fh * 0.45)),
            (round(fw * 0.85), round(fh * 0.85)),
            (round(fw * 0.15), round(fh * 0.85)),
        ]
    )

    col_pts, col_vis = st.columns([1.0, 1.3])
    with col_pts:
        p1x = st.number_input("P1 (Top-Left) X", 0, fw, int(default_pts[0][0]))
        p1y = st.number_input("P1 (Top-Left) Y", 0, fh, int(default_pts[0][1]))
        p2x = st.number_input("P2 (Top-Right) X", 0, fw, int(default_pts[1][0]))
        p2y = st.number_input("P2 (Top-Right) Y", 0, fh, int(default_pts[1][1]))
        p3x = st.number_input("P3 (Bottom-Right) X", 0, fw, int(default_pts[2][0]))
        p3y = st.number_input("P3 (Bottom-Right) Y", 0, fh, int(default_pts[2][1]))
        p4x = st.number_input("P4 (Bottom-Left) X", 0, fw, int(default_pts[3][0]))
        p4y = st.number_input("P4 (Bottom-Left) Y", 0, fh, int(default_pts[3][1]))

        real_w = st.number_input("Real-World Road Width (metres)", min_value=0.5, max_value=200.0, value=12.0, step=0.5)
        real_l = st.number_input("Real-World Road Length (metres)", min_value=0.5, max_value=500.0, value=30.0, step=1.0)

        b1, b2 = st.columns(2)
        if b1.button("✅ Apply Calibration", type="primary", use_container_width=True):
            pts = [(float(p1x), float(p1y)), (float(p2x), float(p2y)), (float(p3x), float(p3y)), (float(p4x), float(p4y))]
            ok, msg = validate_calibration_inputs(pts, real_w, real_l)
            if ok:
                calibrator.set_calibration(
                    CalibrationData(
                        image_points=pts,
                        real_width_m=float(real_w),
                        real_length_m=float(real_l),
                        frame_width=fw,
                        frame_height=fh,
                    )
                )
                st.success("Perspective calibration saved for video/webcam speed estimation.")
                st.rerun()
            else:
                st.error(msg)

        if b2.button("🗑️ Clear Calibration", use_container_width=True):
            calibrator.clear()
            st.info("Calibration cleared.")
            st.rerun()

    with col_vis:
        vis = preview_frame.copy()
        pts_int = np.array([(p1x, p1y), (p2x, p2y), (p3x, p3y), (p4x, p4y)], dtype=np.int32)
        cv2.polylines(vis, [pts_int.reshape((-1, 1, 2))], True, (255, 0, 255), 3)
        for idx, (px, py) in enumerate(pts_int, start=1):
            cv2.circle(vis, (int(px), int(py)), 6, (0, 255, 255), -1)
            cv2.putText(vis, f"P{idx}", (int(px) + 8, int(py) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        st.image(bgr_to_rgb(vis), caption="Calibration Quadrilateral Preview", use_container_width=True)

    st.divider()
    st.subheader("2. Session Speed Measurements")
    sessions = db.get_all_sessions()
    if not sessions:
        st.info("No processed sessions found in the database yet.")
        return

    sess_map = {
        f"Session #{s['session_id']} — {s['video_filename']}": s["session_id"]
        for s in sessions
    }
    sel_sess = st.selectbox("Select Session for Speed Analysis", list(sess_map.keys()))
    sid = sess_map[sel_sess]
    speed_rows = db.get_speed_measurements(sid)

    if not speed_rows:
        st.warning(UNCALIBRATED_MESSAGE + " (No calibrated speed records stored for this session.)")
        return

    df_spd = pd.DataFrame(speed_rows)
    per_vehicle = (
        df_spd.groupby(["track_id", "class_name"])["speed_kmh"]
        .agg(avg_speed_kmh="mean", max_speed_kmh="max", samples="count")
        .reset_index()
    )
    per_vehicle["avg_speed_kmh"] = per_vehicle["avg_speed_kmh"].round(2)
    per_vehicle["max_speed_kmh"] = per_vehicle["max_speed_kmh"].round(2)

    avg_val = float(df_spd["speed_kmh"].mean())
    max_val = float(df_spd["speed_kmh"].max())

    g1, g2, m3 = st.columns([1.0, 1.0, 0.8])
    with g1:
        st.plotly_chart(make_speed_gauge(avg_val, title="Average Speed"), use_container_width=True)
    with g2:
        st.plotly_chart(make_speed_gauge(max_val, title="Peak Speed"), use_container_width=True)
    with m3:
        st.metric("Measured Vehicles", len(per_vehicle))
        st.metric("Total Samples", len(df_spd))

    c_left, c_right = st.columns(2)
    with c_left:
        fig = px.bar(
            per_vehicle,
            x="track_id",
            y="avg_speed_kmh",
            color="class_name",
            color_discrete_map=VEHICLE_COLOR_MAP,
            text_auto=True,
            title="Average Estimated Speed per Tracked Vehicle (km/h)",
            labels={"track_id": "Vehicle ID", "avg_speed_kmh": "Avg Speed (km/h)"},
        )
        st.plotly_chart(style_figure(fig, height=340), use_container_width=True)

    with c_right:
        fig_box = px.box(
            df_spd,
            x="class_name",
            y="speed_kmh",
            color="class_name",
            color_discrete_map=VEHICLE_COLOR_MAP,
            points="all",
            title="Speed Spread by Vehicle Category (km/h)",
            labels={"class_name": "Category", "speed_kmh": "Speed (km/h)"},
        )
        st.plotly_chart(style_figure(fig_box, height=340), use_container_width=True)

    st.dataframe(per_vehicle, use_container_width=True, hide_index=True)
