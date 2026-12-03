"""Page 1: Home Dashboard."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.db_manager import DatabaseManager
from utils.calibration import PerspectiveCalibrator


def render(db: DatabaseManager, calibrator: PerspectiveCalibrator) -> None:
    st.title("AI-Based Intelligent Traffic Monitoring & Vehicle Analytics System")
    st.markdown(
        """
        **ECE Academic Major Project** powered by **YOLO11n**, **ByteTrack**, **OpenCV**, **SQLite**,
        and **CPU-Optimized PyTorch / ONNX Runtime**. Automatically detects, classifies, tracks,
        and counts vehicles, estimates traffic density and flow rates, and measures calibrated real-world vehicle speeds.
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
            "Speed estimation is currently uncalibrated. Navigate to **Speed Estimation** "
            "to calibrate camera reference points in metres."
        )

    st.divider()
    left, right = st.columns([1.1, 1.3])

    with left:
        st.subheader("Vehicle Category Distribution")
        cat_dist = overview["category_distribution"]
        if cat_dist:
            df_cat = pd.DataFrame(
                {"Category": list(cat_dist.keys()), "Count": list(cat_dist.values())}
            )
            fig = px.bar(
                df_cat,
                x="Category",
                y="Count",
                color="Category",
                text_auto=True,
                title="Counted Vehicles by Category (All Sessions)",
            )
            fig.update_layout(showlegend=False, height=360)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("No counted vehicle records yet. Process a video or webcam feed to populate analytics.")

    with right:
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
            st.info("No processing sessions recorded yet. Use Image Detection, Video Detection, or Live Camera Detection.")
