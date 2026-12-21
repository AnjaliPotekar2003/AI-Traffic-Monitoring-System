"""Page 7: Interactive Traffic Analytics (Plotly)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.charts import (
    DENSITY_COLOR_MAP,
    DIRECTION_COLOR_MAP,
    VEHICLE_COLOR_MAP,
    make_category_chart,
    make_density_timeline,
    make_fps_gauge,
    style_figure,
)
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

    top_c1, top_c2 = st.columns([2.2, 1.0])
    sess_map = {
        f"Session #{s['session_id']} — {s['video_filename']} ({s['created_at']})": s
        for s in sessions
    }
    with top_c1:
        selected_label = st.selectbox("Select Session to Analyze", list(sess_map.keys()))
    with top_c2:
        bucket_sec = st.select_slider(
            "Flow Time Window (sec)",
            options=[5, 10, 15, 30, 60],
            value=10,
        )

    sess = sess_map[selected_label]
    sid = sess["session_id"]

    counting_rows = db.get_counting_records(sid)
    density_rows = db.get_density_records(sid)
    speed_rows = db.get_speed_measurements(sid)
    flow = TrafficFlowAnalyzer.analyze_events(
        counting_events=counting_rows,
        duration_sec=max(float(sess.get("processing_duration_sec") or 1.0), 1.0),
        bucket_sec=float(bucket_sec),
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Flow Rate (veh/min)", f"{flow['vehicles_per_minute']:.2f}")
    k2.metric("Projected (veh/hr)", f"{flow['vehicles_per_hour']:.1f}")
    k3.metric("Incoming / Outgoing", f"{flow['incoming_total']} / {flow['outgoing_total']}")
    k4.metric(
        "Peak Movement Window",
        flow["peak_period"]["time_window"] if flow["peak_period"] else "N/A",
    )

    tab_flow, tab_density, tab_speed, tab_compare = st.tabs(
        ["🚗 Flow & Categories", "🟩 Congestion Density", "⚡ Speed Insights", "📈 Session Comparison"]
    )

    with tab_flow:
        c1, c2 = st.columns(2)
        with c1:
            cat_style = st.radio(
                "Category View",
                ["Donut", "Bar"],
                horizontal=True,
                key="analytics_cat_view",
            )
            st.plotly_chart(
                make_category_chart(
                    flow["category_distribution"],
                    chart_type=cat_style,
                    title="Vehicle Category Share",
                ),
                use_container_width=True,
            )

        with c2:
            dir_df = pd.DataFrame(
                {
                    "Direction": ["Incoming", "Outgoing"],
                    "Vehicles": [flow["incoming_total"], flow["outgoing_total"]],
                }
            )
            fig_dir = px.bar(
                dir_df,
                x="Direction",
                y="Vehicles",
                color="Direction",
                color_discrete_map=DIRECTION_COLOR_MAP,
                text_auto=True,
                title="Incoming vs Outgoing Traffic",
            )
            st.plotly_chart(style_figure(fig_dir, height=340), use_container_width=True)

        df_flow = TrafficFlowAnalyzer.to_dataframe(flow["flow_timeline"])
        if not df_flow.empty:
            fig_flow = px.area(
                df_flow,
                x="time_window",
                y=["incoming", "outgoing"],
                markers=True,
                color_discrete_map=DIRECTION_COLOR_MAP,
                title=f"Traffic Flow Timeline ({bucket_sec}s Windows)",
                labels={"time_window": "Window", "value": "Crossings", "variable": "Direction"},
            )
            st.plotly_chart(style_figure(fig_flow, height=340), use_container_width=True)
        else:
            st.info("No crossing timestamps recorded for this session.")

    with tab_density:
        if density_rows:
            show_zones = st.checkbox("Show Individual Road Zones", value=True)
            d1, d2 = st.columns([1.6, 1.0])
            with d1:
                st.plotly_chart(
                    make_density_timeline(density_rows, show_regions=show_zones),
                    use_container_width=True,
                )
            with d2:
                df_den = pd.DataFrame(density_rows)
                overall_den = df_den[df_den["region_name"] == "Overall"]
                if overall_den.empty:
                    overall_den = df_den
                lvl_counts = overall_den["density_level"].value_counts().reset_index()
                lvl_counts.columns = ["Level", "Samples"]
                fig_lvl = px.pie(
                    lvl_counts,
                    names="Level",
                    values="Samples",
                    hole=0.45,
                    color="Level",
                    color_discrete_map=DENSITY_COLOR_MAP,
                    title="Congestion Level Breakdown",
                )
                st.plotly_chart(style_figure(fig_lvl, height=350), use_container_width=True)
            st.caption(THRESHOLD_DISCLAIMER)
        else:
            st.info("No density samples recorded.")

    with tab_speed:
        if speed_rows:
            df_spd = pd.DataFrame(speed_rows)
            s1, s2 = st.columns(2)
            with s1:
                fig_spd = px.histogram(
                    df_spd,
                    x="speed_kmh",
                    color="class_name",
                    color_discrete_map=VEHICLE_COLOR_MAP,
                    nbins=20,
                    title="Estimated Vehicle Speed Distribution (km/h)",
                )
                st.plotly_chart(style_figure(fig_spd, height=340), use_container_width=True)
            with s2:
                fig_sc = px.scatter(
                    df_spd,
                    x="timestamp_sec",
                    y="speed_kmh",
                    color="class_name",
                    color_discrete_map=VEHICLE_COLOR_MAP,
                    hover_data=["track_id"],
                    title="Speed Over Time per Vehicle",
                )
                st.plotly_chart(style_figure(fig_sc, height=340), use_container_width=True)
        else:
            st.info(UNCALIBRATED_MESSAGE)

    with tab_compare:
        df_hist = pd.DataFrame(sessions).sort_values("session_id")
        c_h1, c_h2 = st.columns([1.5, 1.0])
        with c_h1:
            fig_hist = px.bar(
                df_hist,
                x="session_id",
                y=["total_detected_vehicles", "total_counted_vehicles"],
                barmode="group",
                title="Detected vs Counted Vehicles Across Sessions",
                labels={"session_id": "Session ID", "value": "Vehicle Count"},
            )
            st.plotly_chart(style_figure(fig_hist, height=340), use_container_width=True)
        with c_h2:
            st.plotly_chart(
                make_fps_gauge(float(sess.get("avg_fps") or 0.0), title=f"Session #{sid} Throughput"),
                use_container_width=True,
            )
