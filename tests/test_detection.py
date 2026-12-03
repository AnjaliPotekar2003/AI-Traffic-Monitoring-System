"""Automated tests for Module 1: YOLO11n Vehicle Object Detection."""

from __future__ import annotations

import numpy as np
import pytest

from config import DATASET_IMAGES_DIR, DEFAULT_MODEL_PATH, DEFAULT_ONNX_PATH, VEHICLE_CLASSES
from modules.detector import VehicleDetector
from modules.tracker import VehicleTracker


def test_model_initialization_and_cpu_device() -> None:
    detector = VehicleDetector(model_path=DEFAULT_MODEL_PATH, img_size=416)
    assert detector.device == "cpu"
    assert DEFAULT_MODEL_PATH.exists(), "yolo11n.pt should be auto-downloaded into models/"
    assert set(detector.target_class_ids) == set(VEHICLE_CLASSES.keys())


def test_blank_image_detection_returns_zero_vehicles() -> None:
    detector = VehicleDetector(model_path=DEFAULT_MODEL_PATH, img_size=416)
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    result = detector.detect_frame(blank, annotate=True)
    assert result.total_count == 0
    assert result.detections == []
    assert result.inference_ms > 0
    assert result.annotated_image.shape == blank.shape


def test_class_filtering_respects_target_classes() -> None:
    detector = VehicleDetector(
        model_path=DEFAULT_MODEL_PATH,
        img_size=416,
        target_class_ids=[2],  # Only Cars
    )
    assert detector.target_class_ids == [2]
    blank = np.zeros((416, 416, 3), dtype=np.uint8)
    res = detector.detect_frame(blank, annotate=False)
    assert list(res.class_counts.keys()) == ["Car"]


def test_empty_frame_raises_value_error() -> None:
    detector = VehicleDetector(model_path=DEFAULT_MODEL_PATH, img_size=416)
    with pytest.raises(ValueError):
        detector.detect_frame(np.array([], dtype=np.uint8))


def test_standalone_onnx_runtime_detector_and_tracker() -> None:
    if not DEFAULT_ONNX_PATH.exists():
        pytest.skip("yolo11n.onnx not present")
    detector = VehicleDetector(model_path=DEFAULT_ONNX_PATH, img_size=416, conf_threshold=0.35)
    assert detector.backend_name == "onnxruntime-cpu"
    assert detector.model is None  # Must not require PyTorch

    sample_bus = DATASET_IMAGES_DIR / "sample_bus.jpg"
    if sample_bus.exists():
        res = detector.detect_image_file(sample_bus)
        assert res.total_count >= 1
        assert res.class_counts["Bus"] >= 1

    tracker = VehicleTracker(detector=detector)
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    tracks, inf_ms = tracker.update(img)
    assert tracks == []
    assert inf_ms > 0
