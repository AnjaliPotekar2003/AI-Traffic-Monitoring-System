"""Page 2: Image Detection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from config import DATASET_IMAGES_DIR, PROCESSED_IMAGES_DIR, SystemConfig
from modules.detector import get_cached_detector
from utils.preprocessing import bgr_to_rgb, rgb_to_bgr


def render(cfg: SystemConfig) -> None:
    st.title("🖼️ Vehicle Image Detection (YOLO11n)")
    st.write("Upload a traffic image (`JPG`, `JPEG`, `PNG`) or select a sample dataset image to detect and classify vehicles.")

    sample_images = sorted(
        [p for p in DATASET_IMAGES_DIR.glob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    sample_names = ["None (Upload my own)"] + [p.name for p in sample_images]

    col_up, col_sample = st.columns([1.4, 1.0])
    with col_up:
        uploaded = st.file_uploader("Upload Traffic Image", type=["jpg", "jpeg", "png"])
    with col_sample:
        chosen_sample = st.selectbox("Or Choose Sample Image", sample_names)

    image_bgr: np.ndarray | None = None
    image_name = "uploaded_image.png"

    if uploaded is not None:
        pil_img = Image.open(uploaded).convert("RGB")
        image_bgr = rgb_to_bgr(np.array(pil_img))
        image_name = uploaded.name
    elif chosen_sample != "None (Upload my own)":
        sample_path = DATASET_IMAGES_DIR / chosen_sample
        image_bgr = cv2.imread(str(sample_path))
        image_name = chosen_sample

    if image_bgr is None:
        st.info("Upload or select an image above to run YOLO11n vehicle detection.")
        return

    if st.button("Run Vehicle Detection", type="primary"):
        with st.spinner("Running YOLO11n CPU inference..."):
            detector = get_cached_detector(
                model_path=cfg.model_path,
                torch_threads=cfg.torch_threads,
                conf_threshold=cfg.conf_threshold,
                img_size=cfg.img_size,
            )
            result = detector.detect_frame(image_bgr, annotate=True)

            out_path = PROCESSED_IMAGES_DIR / f"annotated_{Path(image_name).stem}.png"
            cv2.imwrite(str(out_path), result.annotated_image)

        m1, m2, m3 = st.columns(3)
        m1.metric("Total Vehicles Detected", result.total_count)
        m2.metric("Inference Time", f"{result.inference_ms:.1f} ms")
        m3.metric("Resolution", f"{cfg.img_size} x {cfg.img_size}")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Original Image")
            st.image(bgr_to_rgb(image_bgr), use_container_width=True)
        with c2:
            st.subheader("Detected Vehicles")
            st.image(bgr_to_rgb(result.annotated_image), use_container_width=True)

        st.subheader("Class Breakdown & Confidence Scores")
        c_left, c_right = st.columns([1, 1.5])
        with c_left:
            df_counts = pd.DataFrame(
                {
                    "Vehicle Category": list(result.class_counts.keys()),
                    "Count": list(result.class_counts.values()),
                }
            )
            st.dataframe(df_counts, use_container_width=True, hide_index=True)
        with c_right:
            if result.detections:
                det_rows = [
                    {
                        "#": idx + 1,
                        "Category": d.class_name,
                        "Confidence (%)": round(d.confidence * 100, 1),
                        "Bounding Box": str(d.bbox),
                    }
                    for idx, d in enumerate(result.detections)
                ]
                st.dataframe(pd.DataFrame(det_rows), use_container_width=True, hide_index=True)
            else:
                st.warning("No vehicles detected at the current confidence threshold.")

        success, encoded_img = cv2.imencode(".png", result.annotated_image)
        if success:
            st.download_button(
                label="⬇️ Download Processed Image",
                data=encoded_img.tobytes(),
                file_name=out_path.name,
                mime="image/png",
            )
