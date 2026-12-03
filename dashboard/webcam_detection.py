"""Page 4: Live Camera (Webcam) Detection, Tracking & Counting."""

from __future__ import annotations

import time

import cv2
import pandas as pd
import streamlit as st

from config import SystemConfig
from database.db_manager import DatabaseManager
from modules.video_processor import TrafficPipeline
from utils.calibration import PerspectiveCalibrator
from utils.preprocessing import bgr_to_rgb


def render(cfg: SystemConfig, db: DatabaseManager, calibrator: PerspectiveCalibrator) -> None:
    st.title("📹 Live Camera Vehicle Detection")
    st.write("Run real-time YOLO11n + ByteTrack vehicle detection, counting, and density estimation from a connected webcam.")

    c1, c2, c3 = st.columns([1, 1, 1])
    with c1:
        camera_index = st.selectbox("Camera Index", [0, 1, 2], index=0)
    with c2:
        start_btn = st.button("▶️ Start Webcam", type="primary", use_container_width=True)
    with c3:
        stop_btn = st.button("⏹️ Stop Webcam", use_container_width=True)

    if stop_btn:
        st.session_state["webcam_active"] = False
    if start_btn:
        st.session_state["webcam_active"] = True

    if not st.session_state.get("webcam_active", False):
        st.info("Select your camera index and click **Start Webcam** to begin live monitoring.")
        return

    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        st.error(f"Unable to access camera index {camera_index}. Ensure a webcam is connected and not in use by another app.")
        st.session_state["webcam_active"] = False
        return

    frame_slot = st.empty()
    metrics_slot = st.empty()

    session_id = db.create_session(
        source_type="webcam",
        video_filename=f"webcam_{camera_index}",
        calibrated=calibrator.is_calibrated,
    )

    pipeline: TrafficPipeline | None = None
    frame_idx = 0
    start_ts = time.perf_counter()

    try:
        while st.session_state.get("webcam_active", False):
            ret, frame = cap.read()
            if not ret or frame is None:
                st.warning("Camera stream ended or failed to read a frame.")
                break

            frame_idx += 1
            if cfg.frame_skip > 1 and (frame_idx - 1) % cfg.frame_skip != 0:
                continue

            if pipeline is None:
                h, w = frame.shape[:2]
                pipeline = TrafficPipeline(
                    frame_width=w,
                    frame_height=h,
                    config=cfg,
                    calibrator=calibrator,
                )
                pipeline.perf_monitor.start()

            elapsed_sec = time.perf_counter() - start_ts
            annotated, live_state = pipeline.process_frame(
                frame, frame_index=frame_idx, timestamp_sec=elapsed_sec
            )
            frame_slot.image(bgr_to_rgb(annotated), channels="RGB", use_container_width=True)

            with metrics_slot.container():
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Live FPS", f"{live_state['fps']:.1f}")
                m2.metric("Active Vehicles", live_state["active_vehicles"])
                m3.metric("Total Counted", live_state["total_counted"])
                m4.metric("Density", live_state["density_level"])
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Category": list(live_state["category_counts"].keys()),
                            "Count": list(live_state["category_counts"].values()),
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
    finally:
        cap.release()
        if pipeline is not None:
            dur = time.perf_counter() - start_ts
            pipeline.finalize_and_save(
                db=db,
                session_id=session_id,
                total_frames=frame_idx,
                duration_sec=dur,
            )
            st.session_state["last_session_id"] = session_id
            st.success(f"Webcam session #{session_id} stopped cleanly and saved to database.")
