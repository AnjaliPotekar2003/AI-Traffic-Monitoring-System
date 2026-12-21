"""Page 5: Vehicle Tracking and Line-Based Counting Inspection."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.charts import DIRECTION_COLOR_MAP, VEHICLE_COLOR_MAP, style_figure
from database.db_manager import DatabaseManager


def render(db: DatabaseManager) -> None:
    st.title("🧭 Vehicle Tracking & Virtual Line Counting")

    sessions = db.get_all_sessions()
    if not sessions:
        st.info("No tracking sessions recorded yet. Run Video Detection or Live Camera Detection first.")
        return

    session_map = {
        f"Session #{s['session_id']} — {s['video_filename']} ({s['created_at']})": s["session_id"]
        for s in sessions
    }
    selected_label = st.selectbox("Select Processing Session", list(session_map.keys()))
    session_id = session_map[selected_label]

    tracking_rows = db.get_tracking_records(session_id)
    counting_rows = db.get_counting_records(session_id)

    all_cats = sorted({r["class_name"] for r in tracking_rows} | {r["class_name"] for r in counting_rows})
    if all_cats:
        selected_cats = st.multiselect(
            "Filter by Vehicle Category",
            options=all_cats,
            default=all_cats,
        )
        tracking_rows = [r for r in tracking_rows if r["class_name"] in selected_cats]
        counting_rows = [r for r in counting_rows if r["class_name"] in selected_cats]

    incoming = sum(1 for r in counting_rows if r["direction"] == "Incoming")
    outgoing = sum(1 for r in counting_rows if r["direction"] == "Outgoing")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Unique Tracked IDs", len(tracking_rows))
    c2.metric("Total Counted Crossings", len(counting_rows))
    c3.metric("Incoming Vehicles", incoming)
    c4.metric("Outgoing Vehicles", outgoing)

    st.divider()
    left, right = st.columns([1.0, 1.2])

    with left:
        st.subheader("Category-wise Counting Summary")
        if counting_rows:
            df_cnt = pd.DataFrame(counting_rows)
            cat_df = df_cnt.groupby(["class_name", "direction"]).size().reset_index(name="Count")
            fig = px.bar(
                cat_df,
                x="class_name",
                y="Count",
                color="direction",
                color_discrete_map=DIRECTION_COLOR_MAP,
                barmode="group",
                text_auto=True,
                title="Incoming vs Outgoing by Vehicle Category",
            )
            st.plotly_chart(style_figure(fig, height=340), use_container_width=True)
        else:
            st.warning("No virtual line crossings recorded in this session.")

    with right:
        st.subheader("Vehicle Presence Timeline (ByteTrack Persistence)")
        if tracking_rows:
            df_tl = pd.DataFrame(tracking_rows).copy()
            df_tl["duration_sec"] = (df_tl["last_seen_sec"] - df_tl["first_seen_sec"]).clip(lower=0.1).round(2)
            df_tl["Vehicle"] = df_tl.apply(lambda r: f"ID {r['track_id']} ({r['class_name']})", axis=1)
            fig_tl = px.bar(
                df_tl.head(25),
                base="first_seen_sec",
                x="duration_sec",
                y="Vehicle",
                color="class_name",
                color_discrete_map=VEHICLE_COLOR_MAP,
                orientation="h",
                hover_data=["first_seen_sec", "last_seen_sec", "frames_tracked"],
                title="Tracked Vehicle Dwell Time in Scene (First → Last Seen)",
                labels={"duration_sec": "Time in Frame (s)", "first_seen_sec": "Entry (s)"},
            )
            fig_tl.update_yaxes(autorange="reversed")
            st.plotly_chart(style_figure(fig_tl, height=340), use_container_width=True)
        else:
            st.info("No tracked vehicles recorded in this session.")

    c_log1, c_log2 = st.columns(2)
    with c_log1:
        st.subheader("Line Crossing Event Log (Duplicate-Protected)")
        if counting_rows:
            df_events = pd.DataFrame(counting_rows)[
                ["track_id", "class_name", "direction", "timestamp_sec", "frame_index", "line_name"]
            ]
            st.dataframe(df_events, use_container_width=True, hide_index=True)
        else:
            st.info("No crossing events recorded.")

    with c_log2:
        st.subheader("Tracked Vehicle Registry (ByteTrack IDs)")
        if tracking_rows:
            df_track = pd.DataFrame(tracking_rows)[
                ["track_id", "class_name", "first_seen_sec", "last_seen_sec", "frames_tracked"]
            ]
            df_track["duration_sec"] = (df_track["last_seen_sec"] - df_track["first_seen_sec"]).round(2)
            st.dataframe(df_track, use_container_width=True, hide_index=True)
