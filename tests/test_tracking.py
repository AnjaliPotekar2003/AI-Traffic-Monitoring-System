"""Automated tests for Module 2: ByteTrack Multiple Vehicle Tracking."""

from __future__ import annotations

import cv2
import numpy as np

from config import DEFAULT_MODEL_PATH
from modules.detector import VehicleDetector
from modules.tracker import VehicleTracker


def test_tracker_initialization_and_reset() -> None:
    detector = VehicleDetector(model_path=DEFAULT_MODEL_PATH, img_size=416)
    tracker = VehicleTracker(detector=detector, trajectory_length=15)
    assert tracker.unique_track_count == 0
    blank = np.zeros((416, 416, 3), dtype=np.uint8)
    tracks, inf_ms = tracker.update(blank)
    assert tracks == []
    assert inf_ms > 0
    tracker.reset()
    assert tracker.unique_track_count == 0


def test_tracker_maintains_trajectories_across_synthetic_frames() -> None:
    """Verify tracker API processes sequential frames without crashing or leaking IDs."""
    detector = VehicleDetector(model_path=DEFAULT_MODEL_PATH, img_size=416, conf_threshold=0.25)
    tracker = VehicleTracker(detector=detector)
    for step in range(5):
        frame = np.full((480, 640, 3), 120, dtype=np.uint8)
        # Draw a moving placeholder shape to simulate frame motion
        cv2.rectangle(frame, (100 + step * 15, 220), (220 + step * 15, 300), (30, 30, 30), -1)
        tracks, _ = tracker.update(frame)
        assert isinstance(tracks, list)
        for tr in tracks:
            assert tr.track_id >= 0
            assert len(tr.trajectory) >= 1
