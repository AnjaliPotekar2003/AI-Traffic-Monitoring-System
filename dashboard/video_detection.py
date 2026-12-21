"""Page 3: Video Detection, Tracking, Counting, Density & Speed Processing."""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATASET_VIDEOS_DIR, SystemConfig
from dashboard.charts import (
    DIRECTION_COLOR_MAP,
    make_category_chart,
    make_density_timeline,
    style_figure,
)
from database.db_manager import DatabaseManager
from modules.video_processor import process_video_file
from utils.calibration import PerspectiveCalibrator
from utils.preprocessing import bgr_to_rgb, get_video_metadata


def render(cfg: SystemConfig, db: DatabaseManager, calibrator: PerspectiveCalibrator) -> None:
    st.title("🎬 Video Detection & Traffic Analytics")
    st.write(
        "Upload a traffic video (`MP4`, `AVI`, `MOV`) or choose a sample video. "
        "Frames are streamed sequentially to prevent excessive RAM usage."
    )

    sample_videos = sorted(
        [p for p in DATASET_VIDEOS_DIR.glob("*.*") if p.suffix.lower() in (".mp4", ".avi", ".mov")]
    )
    sample_names = ["None (Upload my own)"] + [p.name for p in sample_videos]

    col_up, col_sample = st.columns([1.4, 1.0])
    with col_up:
        uploaded_video = st.file_uploader("Upload Traffic Video", type=["mp4", "avi", "mov"])
    with col_sample:
        chosen_sample = st.selectbox("Or Choose Sample Video", sample_names)

    c_opt1, c_opt2, c_opt3 = st.columns(3)
    with c_opt1:
        draw_regions = st.checkbox("Overlay Density Regions", value=True)
    with c_opt2:
        draw_trajectories = st.checkbox("Overlay Trajectories", value=True)
    with c_opt3:
        max_frames_limit = st.number_input(
            "Max Frames (0 = Full Video)",
            min_value=0,
            max_value=50000,
            value=0,
            step=50,
            help="Useful for quick CPU previews on long videos.",
        )

    video_path: Path | None = None
    temp_file_path: Path | None = None

    if uploaded_video is not None:
        suffix = Path(uploaded_video.name).suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_video.read())
            temp_file_path = Path(tmp.name)
        video_path = temp_file_path
        display_name = uploaded_video.name
    elif chosen_sample != "None (Upload my own)":
        video_path = DATASET_VIDEOS_DIR / chosen_sample
        display_name = chosen_sample
    else:
        st.info("Upload or select a video file to start CPU-based processing.")
        return

    try:
        meta = get_video_metadata(video_path)
        st.caption(
            f"**Selected:** `{display_name}` | **Resolution:** {meta.width}x{meta.height} | "
            f"**FPS:** {meta.fps:.1f} | **Frames:** {meta.frame_count} | **Duration:** {meta.duration_sec:.1f}s"
        )
    except Exception as exc:
        st.error(f"Could not read video metadata: {exc}")
        return

    if st.button("🚀 Start Video Processing", type="primary"):
        progress_bar = st.progress(0, text="Initializing YOLO11n + ByteTrack pipeline...")
        col_vid, col_stats = st.columns([1.7, 1.0])
        frame_slot = col_vid.empty()
        stats_slot = col_stats.empty()

        def on_frame_callback(annotated_bgr, live_state, frame_idx: int, total_frames: int) -> None:
            # Refresh Streamlit UI periodically so preview stays responsive
            if frame_idx == 1 or frame_idx % 3 == 0 or frame_idx == total_frames:
                frame_slot.image(bgr_to_rgb(annotated_bgr), channels="RGB", use_container_width=True)
                with stats_slot.container():
                    st.metric("Processing FPS", f"{live_state['fps']:.2f}")
                    st.metric("Total Counted", live_state["total_counted"])
                    st.metric("Traffic Density", live_state["density_level"])
                    st.write(f"IN: **{live_state['incoming_count']}** | OUT: **{live_state['outgoing_count']}**")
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
            if total_frames > 0:
                pct = min(100, int((frame_idx / total_frames) * 100))
                progress_bar.progress(pct, text=f"Processing frame {frame_idx}/{total_frames}...")

        with st.spinner("Processing video on CPU..."):
            result = process_video_file(
                video_path=video_path,
                config=cfg,
                calibrator=calibrator,
                db=db,
                output_filename=f"annotated_{Path(display_name).stem}.mp4",
                max_frames=int(max_frames_limit) if max_frames_limit > 0 else None,
                draw_regions=draw_regions,
                draw_trajectories=draw_trajectories,
                on_frame=on_frame_callback,
            )

        progress_bar.progress(100, text="Video processing completed and saved to SQLite!")
        st.session_state["last_session_id"] = result.session_id

        st.success(
            f"Session #{result.session_id} saved! Tracked **{result.unique_vehicles_tracked}** unique vehicles, "
            f"Counted **{result.counting_summary['total_counted']}** crossings at **{result.performance_summary['overall_fps']:.2f} FPS**."
        )

        if not result.speed_summary["calibrated"]:
            st.warning(result.speed_summary["status_message"])

        # Post-run interactive visual summary
        st.subheader("Session Visual Summary")
        v1, v2, v3 = st.columns(3)
        with v1:
            st.plotly_chart(
                make_category_chart(
                    result.counting_summary["category_counts"],
                    chart_type="Donut",
                    title="Counted Categories",
                ),
                use_container_width=True,
            )
        with v2:
            df_dir = pd.DataFrame(
                {
                    "Direction": ["Incoming", "Outgoing"],
                    "Count": [
                        result.counting_summary["incoming_count"],
                        result.counting_summary["outgoing_count"],
                    ],
                }
            )
            fig_dir = px.bar(
                df_dir,
                x="Direction",
                y="Count",
                color="Direction",
                color_discrete_map=DIRECTION_COLOR_MAP,
                text_auto=True,
                title="Directional Crossings",
            )
            st.plotly_chart(style_figure(fig_dir, height=340), use_container_width=True)
        with v3:
            density_rows = db.get_density_records(result.session_id)
            if density_rows:
                st.plotly_chart(
                    make_density_timeline(density_rows, show_regions=False),
                    use_container_width=True,
                )

        out_video = result.output_video_path
        if out_video and Path(out_video).exists():
            with open(out_video, "rb") as vf:
                st.download_button(
                    label="⬇️ Download Annotated Video (MP4)",
                    data=vf.read(),
                    file_name=Path(out_video).name,
                    mime="video/mp4",
                )

        if temp_file_path and temp_file_path.exists():
            temp_file_path.unlink(missing_ok=True)
