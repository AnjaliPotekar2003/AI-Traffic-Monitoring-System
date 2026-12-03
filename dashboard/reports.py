"""Page 8: Session Reports, Performance Evaluation & CSV/Video Export."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from config import REPORTS_DIR
from database.db_manager import DatabaseManager
from utils.performance import compute_counting_accuracy, evaluate_detection_metrics


def render(db: DatabaseManager) -> None:
    st.title("📄 Reports, Performance Evaluation & Export")

    sessions = db.get_all_sessions()
    if not sessions:
        st.info("No sessions available yet. Run Video Detection or Live Camera Detection first.")
        return

    sess_map = {
        f"Session #{s['session_id']} — {s['video_filename']} ({s['created_at']})": s
        for s in sessions
    }
    selected_label = st.selectbox("Select Processing Session", list(sess_map.keys()))
    sess = sess_map[selected_label]
    sid = sess["session_id"]

    analytics = db.get_traffic_analytics(sid)
    counting_rows = db.get_counting_records(sid)
    tracking_rows = db.get_tracking_records(sid)
    speed_rows = db.get_speed_measurements(sid)
    density_rows = db.get_density_records(sid)

    st.subheader("1. Session Performance & Traffic Summary")
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Total Frames", sess["total_frames"])
    s2.metric("Processing Time", f"{sess['processing_duration_sec']:.2f} s")
    s3.metric("Overall FPS", f"{sess['avg_fps']:.2f}")
    s4.metric("Avg Inference", f"{sess['avg_inference_ms']:.1f} ms")
    s5.metric("Counted Vehicles", sess["total_counted_vehicles"])

    if analytics:
        st.json(analytics)

    st.subheader("2. Performance Evaluation (Accuracy & Detection Metrics)")
    eval_col1, eval_col2 = st.columns(2)
    with eval_col1:
        manual_gt = st.number_input(
            "Manually Verified Ground-Truth Vehicle Count",
            min_value=0,
            max_value=100000,
            value=0,
            help="Enter manual ground-truth crossing count to calculate counting accuracy.",
        )
        if manual_gt > 0:
            acc = compute_counting_accuracy(int(sess["total_counted_vehicles"]), int(manual_gt))
            st.success(
                f"Counting Accuracy: **{acc['counting_accuracy_percent']}%** "
                f"(Predicted: {acc['predicted_count']}, Ground Truth: {acc['ground_truth_count']}, "
                f"Abs Error: {acc['absolute_error']})"
            )
        else:
            st.caption("Enter a positive ground-truth count to compute counting accuracy.")

    with eval_col2:
        gt_yaml = st.text_input("Optional Annotated Dataset YAML Path (for mAP/Precision/Recall)", value="")
        if st.button("Evaluate Precision / Recall / mAP"):
            metrics = evaluate_detection_metrics("models/yolo11n.pt", gt_yaml.strip() or None)
            if metrics["available"]:
                st.json(metrics)
            else:
                st.warning(metrics["message"])

    st.subheader("3. Export CSV & Annotated Video")
    if st.button("Generate CSV Report Files in outputs/reports/"):
        exported = db.export_session_csv(sid, REPORTS_DIR)
        st.success(f"Exported {len(exported)} CSV files to `{REPORTS_DIR}`.")

    c_dl1, c_dl2, c_dl3, c_dl4 = st.columns(4)
    for col, (name, rows) in zip(
        (c_dl1, c_dl2, c_dl3, c_dl4),
        [
            ("counting", counting_rows),
            ("tracking", tracking_rows),
            ("speed", speed_rows),
            ("density", density_rows),
        ],
    ):
        df = pd.DataFrame(rows)
        col.download_button(
            label=f"⬇️ {name.title()} CSV",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name=f"session_{sid}_{name}.csv",
            mime="text/csv",
            use_container_width=True,
        )

    out_vid = sess.get("output_video_path")
    if out_vid and Path(out_vid).exists():
        with open(out_vid, "rb") as vf:
            st.download_button(
                label="⬇️ Download Processed Output Video",
                data=vf.read(),
                file_name=Path(out_vid).name,
                mime="video/mp4",
            )

    st.subheader("4. Historical Session Records")
    st.dataframe(pd.DataFrame(sessions), use_container_width=True, hide_index=True)
