"""Page 9: Side-by-Side Comparison, CPU Benchmark & Matplotlib Data Explorer."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import streamlit as st

from config import DATASET_VIDEOS_DIR
from dashboard.charts import style_figure
from database.db_manager import DatabaseManager
from modules.traffic_flow import TrafficFlowAnalyzer
from utils.benchmark_store import load_benchmarks, run_live_cpu_benchmark
from utils.matplotlib_plots import (
    figure_to_png_bytes,
    plot_benchmark_comparison_mpl,
    plot_category_bar_mpl,
    plot_correlation_heatmap_mpl,
    plot_density_series_mpl,
    plot_dwell_histogram_mpl,
)


def _render_session_comparison_tab(db: DatabaseManager) -> None:
    st.subheader("Side-by-Side Processing Session Comparison")
    sessions = db.get_all_sessions()
    if len(sessions) < 2:
        st.info(
            "Process at least **2** video or webcam sessions (e.g., at different resolutions or frame-skip settings) "
            "to compare them side by side."
        )
        if sessions:
            st.dataframe(pd.DataFrame(sessions), use_container_width=True, hide_index=True)
        return

    sess_labels = {
        f"Session #{s['session_id']} — {s['video_filename']} ({s['created_at']})": s
        for s in sessions
    }
    labels = list(sess_labels.keys())

    c_sel1, c_sel2 = st.columns(2)
    with c_sel1:
        lbl_a = st.selectbox("Baseline Session (A)", labels, index=min(1, len(labels) - 1))
    with c_sel2:
        lbl_b = st.selectbox("Comparison Session (B)", labels, index=0)

    sa = sess_labels[lbl_a]
    sb = sess_labels[lbl_b]

    fa = TrafficFlowAnalyzer.analyze_events(
        db.get_counting_records(sa["session_id"]),
        duration_sec=max(float(sa.get("processing_duration_sec") or 1.0), 1.0),
    )
    fb = TrafficFlowAnalyzer.analyze_events(
        db.get_counting_records(sb["session_id"]),
        duration_sec=max(float(sb.get("processing_duration_sec") or 1.0), 1.0),
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric(
        "Counted Vehicles (B)",
        sb["total_counted_vehicles"],
        delta=int(sb["total_counted_vehicles"] - sa["total_counted_vehicles"]),
    )
    m2.metric(
        "Detected IDs (B)",
        sb["total_detected_vehicles"],
        delta=int(sb["total_detected_vehicles"] - sa["total_detected_vehicles"]),
    )
    m3.metric(
        "Overall FPS (B)",
        f"{sb['avg_fps']:.2f}",
        delta=f"{sb['avg_fps'] - sa['avg_fps']:+.2f}",
    )
    m4.metric(
        "Avg Inference ms (B)",
        f"{sb['avg_inference_ms']:.1f}",
        delta=f"{sb['avg_inference_ms'] - sa['avg_inference_ms']:+.1f} ms",
        delta_color="inverse",
    )
    m5.metric(
        "Flow Rate veh/min (B)",
        f"{fb['vehicles_per_minute']:.1f}",
        delta=f"{fb['vehicles_per_minute'] - fa['vehicles_per_minute']:+.1f}",
    )

    comp_df = pd.DataFrame(
        [
            {
                "Metric": "Overall FPS",
                f"Session #{sa['session_id']}": float(sa["avg_fps"] or 0),
                f"Session #{sb['session_id']}": float(sb["avg_fps"] or 0),
            },
            {
                "Metric": "Detected Vehicles",
                f"Session #{sa['session_id']}": int(sa["total_detected_vehicles"] or 0),
                f"Session #{sb['session_id']}": int(sb["total_detected_vehicles"] or 0),
            },
            {
                "Metric": "Counted Crossings",
                f"Session #{sa['session_id']}": int(sa["total_counted_vehicles"] or 0),
                f"Session #{sb['session_id']}": int(sb["total_counted_vehicles"] or 0),
            },
            {
                "Metric": "Flow Rate (veh/min)",
                f"Session #{sa['session_id']}": float(fa["vehicles_per_minute"]),
                f"Session #{sb['session_id']}": float(fb["vehicles_per_minute"]),
            },
        ]
    )
    col_a, col_b = st.columns([1.3, 1.0])
    with col_a:
        fig_comp = px.bar(
            comp_df,
            x="Metric",
            y=[f"Session #{sa['session_id']}", f"Session #{sb['session_id']}"],
            barmode="group",
            text_auto=True,
            title="Session A vs. Session B Metrics",
        )
        st.plotly_chart(style_figure(fig_comp, height=360), use_container_width=True)

    with col_b:
        # Category distribution comparison across both sessions
        cat_rows = []
        for cat, cnt in fa["category_distribution"].items():
            cat_rows.append({"Session": f"Session #{sa['session_id']}", "Category": cat, "Count": cnt})
        for cat, cnt in fb["category_distribution"].items():
            cat_rows.append({"Session": f"Session #{sb['session_id']}", "Category": cat, "Count": cnt})
        fig_cat = px.bar(
            pd.DataFrame(cat_rows),
            x="Category",
            y="Count",
            color="Session",
            barmode="group",
            text_auto=True,
            title="Category Distribution Comparison",
        )
        st.plotly_chart(style_figure(fig_cat, height=360), use_container_width=True)


def _render_benchmark_tab() -> None:
    st.subheader("CPU Performance Benchmark: PyTorch CPU vs. ONNX Runtime CPU")
    st.write(
        "Compare inference latency, end-to-end throughput (FPS), processing duration, and RAM usage "
        "on your CPU-only laptop without any NVIDIA GPU."
    )

    sample_videos = sorted(
        [p for p in DATASET_VIDEOS_DIR.glob("*.*") if p.suffix.lower() in (".mp4", ".avi", ".mov")]
    )
    with st.expander("🚀 Run a New Live CPU Benchmark", expanded=False):
        if not sample_videos:
            st.warning("No sample video found in `datasets/videos/` to benchmark.")
        else:
            b_col1, b_col2, b_col3 = st.columns(3)
            with b_col1:
                chosen_vid = st.selectbox("Benchmark Video", [p.name for p in sample_videos])
            with b_col2:
                bench_skip = st.selectbox("Frame Skip", [1, 2, 3], index=0)
            with b_col3:
                bench_frames = st.slider("Frames to Benchmark", 20, 120, 60, step=10)

            if st.button("Run Live Benchmark Now", type="primary"):
                with st.spinner("Running live CPU benchmark..."):
                    outcome = run_live_cpu_benchmark(
                        video_path=DATASET_VIDEOS_DIR / chosen_vid,
                        img_size=416,
                        frame_skip=int(bench_skip),
                        max_frames=int(bench_frames),
                    )
                for note in outcome["notes"]:
                    st.info(note)
                st.success(f"Recorded {len(outcome['added'])} new benchmark run(s)!")

    rows = load_benchmarks()
    df_bench = pd.DataFrame(rows)

    # Highlight speedup between baseline PyTorch and ONNX Runtime if both present
    pt_rows = df_bench[df_bench["backend"] == "PyTorch CPU"]
    onnx_rows = df_bench[df_bench["backend"] == "ONNX Runtime CPU"]
    if not pt_rows.empty and not onnx_rows.empty:
        pt_fps = float(pt_rows.iloc[0]["overall_fps"])
        onnx_fps = float(onnx_rows.iloc[-1]["overall_fps"])
        pt_ms = float(pt_rows.iloc[0]["avg_inference_ms"])
        onnx_ms = float(onnx_rows.iloc[-1]["avg_inference_ms"])
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("PyTorch CPU", f"{pt_fps:.2f} FPS", f"{pt_ms:.1f} ms/frame")
        k2.metric("ONNX Runtime CPU", f"{onnx_fps:.2f} FPS", f"{onnx_ms:.1f} ms/frame")
        k3.metric("Throughput Speedup", f"{(onnx_fps / max(pt_fps, 0.01)):.2f}x")
        k4.metric("Latency Reduction", f"{((pt_ms - onnx_ms) / max(pt_ms, 0.01)) * 100:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        fig_lat = px.bar(
            df_bench,
            x="label",
            y="avg_inference_ms",
            color="backend",
            text_auto=".1f",
            title="Average Inference Latency (ms/frame — Lower is Better)",
            labels={"label": "Configuration", "avg_inference_ms": "Latency (ms)"},
        )
        st.plotly_chart(style_figure(fig_lat, height=350), use_container_width=True)
    with c2:
        fig_fps = px.bar(
            df_bench,
            x="label",
            y="overall_fps",
            color="backend",
            text_auto=".2f",
            title="Overall Processing Throughput (FPS — Higher is Better)",
            labels={"label": "Configuration", "overall_fps": "FPS"},
        )
        st.plotly_chart(style_figure(fig_fps, height=350), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig_ram = px.scatter(
            df_bench,
            x="peak_process_ram_mb",
            y="overall_fps",
            size="frames_processed",
            color="backend",
            hover_name="label",
            title="FPS vs. Peak RAM Footprint",
            labels={"peak_process_ram_mb": "Peak Process RAM (MB)", "overall_fps": "Overall FPS"},
        )
        st.plotly_chart(style_figure(fig_ram, height=330), use_container_width=True)
    with c4:
        st.markdown("**Publication-Ready Benchmark Figure (Matplotlib 300 DPI)**")
        fig_mpl = plot_benchmark_comparison_mpl(rows, academic_light=True, show_grid=True)
        st.pyplot(fig_mpl, use_container_width=True)
        st.download_button(
            "⬇️ Download Benchmark Chart (PNG, 300 DPI)",
            data=figure_to_png_bytes(fig_mpl),
            file_name="cpu_benchmark_comparison.png",
            mime="image/png",
        )
        plt.close(fig_mpl)

    st.dataframe(df_bench, use_container_width=True, hide_index=True)


def _render_matplotlib_explorer_tab(db: DatabaseManager) -> None:
    st.subheader("Interactive Data Exploration Using Matplotlib")
    st.write(
        "Explore SQLite traffic data visually with **Matplotlib** and export clean **300 DPI PNG** "
        "figures for your ECE major project report and presentation slides."
    )

    sessions = db.get_all_sessions()
    if not sessions:
        st.info("No sessions recorded in SQLite yet. Process a video or run CLI video detection first.")
        return

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns([1.4, 1.2, 1.0])
    sess_map = {
        f"Session #{s['session_id']} — {s['video_filename']}": s["session_id"]
        for s in sessions
    }
    with c_ctrl1:
        sel_sess_lbl = st.selectbox("Select Session", list(sess_map.keys()), key="mpl_sess")
        sid = sess_map[sel_sess_lbl]
    with c_ctrl2:
        plot_choice = st.selectbox(
            "Matplotlib Plot Type",
            [
                "Category & Direction Bar Chart",
                "Traffic Density Time-Series",
                "Vehicle Dwell Duration Histogram",
                "Session Metrics Correlation Heatmap",
                "CPU Benchmark Comparison",
            ],
        )
    with c_ctrl3:
        theme_mode = st.radio("Figure Theme", ["Academic Light", "Dark"], horizontal=True)
        academic_light = theme_mode == "Academic Light"

    opt1, opt2, opt3 = st.columns(3)
    with opt1:
        show_grid = st.checkbox("Show Gridlines", value=True)
    with opt2:
        annotate_vals = st.checkbox("Annotate Bar Values", value=True)
    with opt3:
        hist_bins = st.slider("Histogram Bins", 5, 30, 12)

    counting_rows = db.get_counting_records(sid)
    density_rows = db.get_density_records(sid)
    tracking_rows = db.get_tracking_records(sid)

    if plot_choice == "Category & Direction Bar Chart":
        fig = plot_category_bar_mpl(
            counting_rows, academic_light=academic_light, show_grid=show_grid, annotate_values=annotate_vals
        )
        df_explore = pd.DataFrame(counting_rows)
    elif plot_choice == "Traffic Density Time-Series":
        fig = plot_density_series_mpl(
            density_rows, academic_light=academic_light, show_grid=show_grid
        )
        df_explore = pd.DataFrame(density_rows)
    elif plot_choice == "Vehicle Dwell Duration Histogram":
        fig = plot_dwell_histogram_mpl(
            tracking_rows, bins=hist_bins, academic_light=academic_light, show_grid=show_grid
        )
        df_explore = pd.DataFrame(tracking_rows)
    elif plot_choice == "Session Metrics Correlation Heatmap":
        df_explore = pd.DataFrame(sessions)
        cols = [
            "total_frames",
            "processing_duration_sec",
            "avg_fps",
            "avg_inference_ms",
            "total_detected_vehicles",
            "total_counted_vehicles",
        ]
        avail = [c for c in cols if c in df_explore.columns]
        fig = plot_correlation_heatmap_mpl(df_explore[avail], academic_light=academic_light)
    else:
        bench_rows = load_benchmarks()
        df_explore = pd.DataFrame(bench_rows)
        fig = plot_benchmark_comparison_mpl(
            bench_rows, academic_light=academic_light, show_grid=show_grid
        )

    col_fig, col_stats = st.columns([1.5, 1.0])
    with col_fig:
        st.pyplot(fig, use_container_width=True)
        st.download_button(
            label="⬇️ Download High-Res Figure (300 DPI PNG)",
            data=figure_to_png_bytes(fig, dpi=300),
            file_name=f"matplotlib_{plot_choice.lower().replace(' ', '_')}_s{sid}.png",
            mime="image/png",
        )
        plt.close(fig)
    with col_stats:
        st.markdown("**Descriptive Statistics (`df.describe()`)**")
        if not df_explore.empty:
            num_df = df_explore.select_dtypes(include="number")
            if not num_df.empty:
                st.dataframe(num_df.describe().round(2), use_container_width=True)
            else:
                st.info("No numeric columns to summarize.")
            with st.expander("Preview Raw Table Rows"):
                st.dataframe(df_explore.head(20), use_container_width=True, hide_index=True)
        else:
            st.info("No records found for this selection.")


def render(db: DatabaseManager) -> None:
    st.title("🔬 Comparison, Benchmark & Matplotlib Explorer")
    st.write(
        "Compare processed sessions side by side, benchmark CPU backends (PyTorch vs. ONNX Runtime), "
        "and explore stored traffic data using Matplotlib."
    )

    tab1, tab2, tab3 = st.tabs(
        ["⚖️ Session Comparison", "⚡ CPU Benchmark", "📈 Matplotlib Data Explorer"]
    )
    with tab1:
        _render_session_comparison_tab(db)
    with tab2:
        _render_benchmark_tab()
    with tab3:
        _render_matplotlib_explorer_tab(db)
