"""Page 1: Home Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.charts import make_category_chart, make_fps_gauge, style_figure
from database.db_manager import DatabaseManager
from utils.calibration import PerspectiveCalibrator


def render(db: DatabaseManager, calibrator: PerspectiveCalibrator) -> None:
    st.title("AI-Based Intelligent Traffic Monitoring & Vehicle Analytics System")
    st.markdown(
        """
        **ECE Academic Major Project** powered by **YOLO11n**, **ByteTrack**, **OpenCV**, **SQLite**,
        and **ONNX Runtime / PyTorch CPU**. Detects, classifies, tracks, and counts vehicles,
        monitors lane density and traffic flow, and estimates calibrated speeds.
        """
    )

    overview = db.get_global_overview()
    sessions = db.get_all_sessions()

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Vehicles Detected", overview["total_detected"])
    col2.metric("Vehicles Counted", overview["total_counted"])
    col3.metric("Current Density", overview["latest_density"])
    avg_spd = overview["avg_speed_kmh"]
    col4.metric(
        "Average Speed",
        f"{avg_spd:.1f} km/h" if avg_spd is not None else "Calib. Required",
    )
    col5.metric("Avg Processing FPS", f"{overview['mean_fps']:.2f}")
    col6.metric("Total Proc. Time", f"{overview['total_processing_sec']:.1f} s")

    if not calibrator.is_calibrated and avg_spd is None:
        st.info(
            "Speed estimation is currently uncalibrated. Open **⚡ Speed Estimation** "
            "to calibrate camera reference points in metres."
        )

    st.divider()
    left, mid, right = st.columns([1.2, 0.9, 1.3])

    with left:
        st.subheader("Vehicle Category Share")
        cat_dist = overview["category_distribution"]
        if cat_dist:
            view_mode = st.radio(
                "Chart Style",
                ["Bar", "Donut"],
                horizontal=True,
                key="home_cat_style",
                label_visibility="collapsed",
            )
            fig = make_category_chart(
                cat_dist,
                chart_type=view_mode,
                title="Counted Vehicles (All Sessions)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No counted vehicle records yet. Process a video or webcam feed to populate analytics.")

    with mid:
        st.subheader("System Throughput")
        st.plotly_chart(
            make_fps_gauge(overview["mean_fps"], title="Mean CPU Speed"),
            use_container_width=True,
        )
        st.caption(f"Total recorded sessions: **{overview['total_sessions']}**")

    with right:
        st.subheader("Session Activity Trend")
        if sessions:
            df_trend = pd.DataFrame(sessions).sort_values("session_id")
            fig_trend = px.bar(
                df_trend.tail(10),
                x="session_id",
                y=["total_detected_vehicles", "total_counted_vehicles"],
                barmode="group",
                title="Detected vs. Counted (Last 10 Sessions)",
                labels={"session_id": "Session #", "value": "Vehicles", "variable": "Metric"},
            )
            st.plotly_chart(style_figure(fig_trend, height=340), use_container_width=True)
        else:
            st.info("No sessions recorded yet.")

    st.subheader("Recent Processing Sessions")
    if sessions:
        df_sess = pd.DataFrame(sessions)[
            [
                "session_id",
                "created_at",
                "source_type",
                "video_filename",
                "total_detected_vehicles",
                "total_counted_vehicles",
                "avg_fps",
                "processing_duration_sec",
            ]
        ]
        df_sess.columns = [
            "Session",
            "Timestamp",
            "Source",
            "Filename",
            "Detected",
            "Counted",
            "FPS",
            "Duration (s)",
        ]
        st.dataframe(df_sess.head(10), use_container_width=True, hide_index=True)
    else:
        st.info("Use Image Detection, Video Detection, or Live Camera Detection to create your first session.")
