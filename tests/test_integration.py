"""End-to-end integration tests for the complete traffic monitoring pipeline."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from config import DATASET_IMAGES_DIR, DATASET_VIDEOS_DIR, DEFAULT_MODEL_PATH, SystemConfig
from database.db_manager import DatabaseManager
from modules.detector import VehicleDetector
from modules.traffic_flow import TrafficFlowAnalyzer
from modules.video_processor import process_video_file
from utils.calibration import CalibrationData, PerspectiveCalibrator


def test_end_to_end_image_and_video_pipeline(tmp_path: Path) -> None:
    """Verify full pipeline across detector, ByteTrack, counter, density, speed, and SQLite."""
    # Use sample dataset video if present, otherwise generate a lightweight synthetic test clip
    sample_videos = list(DATASET_VIDEOS_DIR.glob("*.mp4"))
    if sample_videos:
        video_path = sample_videos[0]
    else:
        video_path = tmp_path / "synthetic_traffic.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_path), fourcc, 15.0, (640, 480))
        for idx in range(15):
            frame = np.full((480, 640, 3), 90, dtype=np.uint8)
            cv2.rectangle(frame, (100 + idx * 10, 200), (220 + idx * 10, 290), (40, 40, 40), -1)
            writer.write(frame)
        writer.release()

    db = DatabaseManager(db_path=tmp_path / "integration.db")
    calib = PerspectiveCalibrator(
        CalibrationData(
            image_points=[(100.0, 150.0), (540.0, 150.0), (600.0, 450.0), (40.0, 450.0)],
            real_width_m=10.0,
            real_length_m=25.0,
            frame_width=640,
            frame_height=480,
        )
    )
    cfg = SystemConfig(model_path=DEFAULT_MODEL_PATH, img_size=416, frame_skip=1)
    result = process_video_file(
        video_path=video_path,
        config=cfg,
        calibrator=calib,
        db=db,
        output_filename="integration_test_out.mp4",
        max_frames=20,
    )

    assert result.session_id >= 1
    assert result.processed_frames > 0
    assert result.output_video_path is not None
    assert Path(result.output_video_path).exists()
    assert result.performance_summary["overall_fps"] > 0

    sess = db.get_session(result.session_id)
    assert sess is not None
    assert sess["calibrated"] == 1

    flow = TrafficFlowAnalyzer.analyze_events(
        db.get_counting_records(result.session_id),
        duration_sec=max(result.performance_summary["total_duration_sec"], 1.0),
    )
    assert "vehicles_per_minute" in flow

    # Verify sample image detection on real image files
    sample_imgs = [
        p
        for p in DATASET_IMAGES_DIR.glob("*.*")
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    if sample_imgs:
        det = VehicleDetector(model_path=DEFAULT_MODEL_PATH, img_size=416)
        img_res = det.detect_image_file(sample_imgs[0])
        assert img_res.inference_ms > 0
        assert img_res.total_count >= 1
