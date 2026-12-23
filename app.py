"""Main Streamlit entry point for the AI-Based Intelligent Traffic Monitoring System."""

from __future__ import annotations

import streamlit as st

from config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_DENSITY_LOW_MAX,
    DEFAULT_DENSITY_MEDIUM_MAX,
    DEFAULT_FRAME_SKIP,
    DEFAULT_IMG_SIZE,
    DEFAULT_LINE_ORIENTATION,
    DEFAULT_LINE_POSITION_RATIO,
    DEFAULT_MODEL_PATH,
    DEFAULT_NUM_REGIONS,
    DEFAULT_ONNX_PATH,
    SUPPORTED_IMG_SIZES,
    SystemConfig,
    ensure_directories,
)
from dashboard import (
    analytics,
    benchmark_explorer,
    home,
    image_detection,
    reports,
    speed_analysis,
    tracking,
    video_detection,
    webcam_detection,
)
from database.db_manager import DatabaseManager
from modules.detector import is_torch_available
from utils.calibration import PerspectiveCalibrator
from utils.performance import get_system_resource_usage


st.set_page_config(
    page_title="AI Traffic Monitoring & Vehicle Analytics",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_session_state() -> None:
    ensure_directories()
    if "db" not in st.session_state:
        st.session_state["db"] = DatabaseManager()
    if "calibrator" not in st.session_state:
        st.session_state["calibrator"] = PerspectiveCalibrator()
    if "last_session_id" not in st.session_state:
        sessions = st.session_state["db"].get_all_sessions()
        st.session_state["last_session_id"] = sessions[0]["session_id"] if sessions else None
    if "webcam_active" not in st.session_state:
        st.session_state["webcam_active"] = False


def _render_sidebar() -> tuple[str, SystemConfig]:
    st.sidebar.title("🚦 Traffic AI System")
    st.sidebar.caption("YOLO11n + ByteTrack | CPU Mode")

    pages = {
        "🏠 Home Dashboard": "home",
        "🖼️ Image Detection": "image",
        "🎬 Video Detection": "video",
        "📹 Live Camera Detection": "webcam",
        "🧭 Vehicle Tracking & Counting": "tracking",
        "⚡ Speed Estimation": "speed",
        "📊 Traffic Analytics": "analytics",
        "🔬 Benchmark & Data Explorer": "explorer",
        "📄 Reports & Export": "reports",
    }
    selected_label = st.sidebar.radio("Navigation", list(pages.keys()))

    st.sidebar.divider()
    st.sidebar.subheader("CPU & Model Settings")

    torch_ok = st.session_state.get("torch_ok")
    if torch_ok is None:
        torch_ok = is_torch_available()
        st.session_state["torch_ok"] = torch_ok

    model_options = {}
    if DEFAULT_ONNX_PATH.exists():
        model_options["YOLO11n (ONNX Runtime CPU — Recommended)"] = DEFAULT_ONNX_PATH
    if torch_ok or not model_options:
        model_options["YOLO11n (PyTorch CPU)"] = DEFAULT_MODEL_PATH

    if not torch_ok:
        st.sidebar.info(
            "Windows Application Control blocked PyTorch `shm.dll`; using Microsoft-signed "
            "ONNX Runtime CPU (`yolo11n.onnx`), which is faster and PyTorch-free."
        )

    chosen_model_label = st.sidebar.selectbox("Model Backend", list(model_options.keys()))
    model_path = model_options[chosen_model_label]

    custom_weights = st.sidebar.text_input(
        "Optional Custom Weights (.pt path)",
        value="",
        help="Leave blank to use pretrained YOLO11n COCO weights.",
    )
    if custom_weights.strip():
        from pathlib import Path

        cand = Path(custom_weights.strip())
        if cand.exists():
            model_path = cand
        else:
            st.sidebar.warning("Custom weights path not found; using default model.")

    img_size = st.sidebar.select_slider(
        "Inference Resolution",
        options=list(SUPPORTED_IMG_SIZES),
        value=DEFAULT_IMG_SIZE,
        help="416x416 is recommended for faster CPU inference; 640x640 improves small-object recall.",
    )
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.15,
        max_value=0.90,
        value=DEFAULT_CONF_THRESHOLD,
        step=0.05,
    )
    frame_skip = st.sidebar.slider(
        "Video Frame Skip",
        min_value=1,
        max_value=5,
        value=DEFAULT_FRAME_SKIP,
        help="1 = process every frame, 2 = process every 2nd frame for higher CPU throughput.",
    )

    with st.sidebar.expander("Counting & Density Settings", expanded=False):
        line_orientation = st.selectbox(
            "Counting Line Orientation",
            ["horizontal", "vertical"],
            index=0 if DEFAULT_LINE_ORIENTATION == "horizontal" else 1,
        )
        line_pos = st.slider(
            "Counting Line Position",
            min_value=0.15,
            max_value=0.85,
            value=DEFAULT_LINE_POSITION_RATIO,
            step=0.05,
        )
        num_regions = st.slider("Road Density Regions", 1, 4, DEFAULT_NUM_REGIONS)
        low_max = st.number_input("LOW Density Max Vehicles", min_value=1, max_value=30, value=DEFAULT_DENSITY_LOW_MAX)
        med_max = st.number_input("MEDIUM Density Max Vehicles", min_value=low_max, max_value=60, value=max(DEFAULT_DENSITY_MEDIUM_MAX, low_max))

    st.sidebar.divider()
    res_usage = get_system_resource_usage()
    calibrator: PerspectiveCalibrator = st.session_state["calibrator"]
    st.sidebar.caption(
        f"**Device:** CPU | **RAM:** {res_usage['process_ram_mb']:.0f} MB "
        f"({res_usage['system_ram_percent']}% sys)\n\n"
        f"**Calibration:** {'✅ Active' if calibrator.is_calibrated else '⚠️ Required for Speed'}"
    )

    cfg = SystemConfig(
        model_path=model_path,
        use_onnx=str(model_path).endswith(".onnx"),
        img_size=int(img_size),
        conf_threshold=float(conf_threshold),
        frame_skip=int(frame_skip),
        line_orientation=line_orientation,
        line_position_ratio=float(line_pos),
        num_regions=int(num_regions),
        density_low_max=int(low_max),
        density_medium_max=int(med_max),
    )
    return pages[selected_label], cfg


def main() -> None:
    _init_session_state()
    page_key, cfg = _render_sidebar()
    db: DatabaseManager = st.session_state["db"]
    calibrator: PerspectiveCalibrator = st.session_state["calibrator"]

    if page_key == "home":
        home.render(db=db, calibrator=calibrator)
    elif page_key == "image":
        image_detection.render(cfg=cfg)
    elif page_key == "video":
        video_detection.render(cfg=cfg, db=db, calibrator=calibrator)
    elif page_key == "webcam":
        webcam_detection.render(cfg=cfg, db=db, calibrator=calibrator)
    elif page_key == "tracking":
        tracking.render(db=db)
    elif page_key == "speed":
        speed_analysis.render(db=db, calibrator=calibrator)
    elif page_key == "analytics":
        analytics.render(db=db)
    elif page_key == "explorer":
        benchmark_explorer.render(db=db)
    elif page_key == "reports":
        reports.render(db=db)


if __name__ == "__main__":
    main()
