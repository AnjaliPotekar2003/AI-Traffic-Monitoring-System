"""Page 7: Interactive Traffic Analytics (Plotly)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.db_manager import DatabaseManager
from modules.speed_estimator import UNCALIBRATED_MESSAGE
from modules.traffic_density import THRESHOLD_DISCLAIMER
from modules.traffic_flow import TrafficFlowAnalyzer


def render(db: DatabaseManager) -> None:
    st.title("📊 Traffic Flow & Congestion Analytics")

    sessions = db.get_all_sessions()
    if not sessions:
        st.info("Process at least one traffic video or webcam session to inspect analytics.")
        return

    sess_map = {
        f"Session #{s['session_id']} — {s['video_filename']} ({s['created_at']})": s
        for s in sessions
    }
    selected_label = st.selectbox("Select Session to Analyze", list(sess_map.keys()))
    sess = sess_map[selected_label]
    sid = sess["session_id"]

    counting_rows = db.get_counting_records(sid)
    density_rows = db.get_density_records(sid)
    speed_rows = db.get_speed_measurements(sid)
    flow = TrafficFlowAnalyzer.analyze_events(
        counting_events=counting_rows,
        duration_sec=max(float(sess.get("processing_duration_sec") or 1.0), 1.0),
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Flow Rate (veh/min)", f"{flow['vehicles_per_minute']:.2f}")
    k2.metric("Projected (veh/hr)", f"{flow['vehicles_per_hour']:.1f}")
    k3.metric("Incoming / Outgoing", f"{flow['incoming_total']} / {flow['outgoing_total']}")
    k4.metric(
        "Peak Movement Window",
        flow["peak_period"]["time_window"] if flow["peak_period"] else "N/A",
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Vehicle Category Distribution")
        cat_df = pd.DataFrame(
            {
                "Category": list(flow["category_distribution"].keys()),
                "Count": list(flow["category_distribution"].values()),
            }
        )
        fig_cat = px.pie(cat_df, names="Category", values="Count", hole=0.4, title="Category Share")
        st.plotly_chart(fig_cat, use_container_width=True)

    with c2:
        st.subheader("Incoming vs Outgoing Traffic")
        dir_df = pd.DataFrame(
            {"Direction": ["Incoming", "Outgoing"], "Vehicles": [flow["incoming_total"], flow["outgoing_total"]]}
        )
        fig_dir = px.bar(dir_df, x="Direction", y="Vehicles", color="Direction", text_auto=True)
        st.plotly_chart(fig_dir, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Traffic Flow Over Time")
        df_flow = TrafficFlowAnalyzer.to_dataframe(flow["flow_timeline"])
        if not df_flow.empty:
            fig_flow = px.line(
                df_flow,
                x="time_window",
                y=["total_vehicles", "incoming", "outgoing"],
                markers=True,
                title="Vehicles Crossing per Time Window",
            )
            st.plotly_chart(fig_flow, use_container_width=True)
        else:
            st.info("No crossing timestamps recorded.")

    with c4:
        st.subheader("Traffic Density Over Time")
        if density_rows:
            df_den = pd.DataFrame(density_rows)
            overall_den = df_den[df_den["region_name"] == "Overall"]
            if overall_den.empty:
                overall_den = df_den
            fig_den = px.area(
                overall_den,
                x="timestamp_sec",
                y="vehicle_count",
                title="Unique Vehicles in Frame Over Time",
                labels={"timestamp_sec": "Time (s)", "vehicle_count": "Vehicles"},
            )
            st.plotly_chart(fig_den, use_container_width=True)
            st.caption(THRESHOLD_DISCLAIMER)
        else:
            st.info("No density samples recorded.")

    st.subheader("Speed Distribution (Calibrated Sessions Only)")
    if speed_rows:
        df_spd = pd.DataFrame(speed_rows)
        fig_spd = px.histogram(
            df_spd,
            x="speed_kmh",
            color="class_name",
            nbins=20,
            title="Estimated Vehicle Speed Distribution (km/h)",
        )
        st.plotly_chart(fig_spd, use_container_width=True)
    else:
        st.info(UNCALIBRATED_MESSAGE)

    st.subheader("Historical Session Comparison")
    df_hist = pd.DataFrame(sessions)
    if len(df_hist) >= 1:
        fig_hist = px.bar(
            df_hist,
            x="session_id",
            y=["total_detected_vehicles", "total_counted_vehicles"],
            barmode="group",
            title="Detected vs Counted Vehicles Across Sessions",
            labels={"session_id": "Session ID", "value": "Vehicle Count"},
        )
        st.plotly_chart(fig_hist, use_container_width=True)
