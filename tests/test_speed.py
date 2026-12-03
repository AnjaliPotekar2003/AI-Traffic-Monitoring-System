"""Automated tests for Module 4: Calibrated Vehicle Speed Estimation."""

from __future__ import annotations

import pytest

from modules.speed_estimator import SpeedEstimator, UNCALIBRATED_MESSAGE
from modules.tracker import TrackedVehicle
from utils.calibration import CalibrationData, PerspectiveCalibrator, validate_calibration_inputs


def _make_vehicle(tid: int, x: float, y: float) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=tid,
        class_id=2,
        class_name="Car",
        confidence=0.9,
        bbox=(int(x - 20), int(y - 40), int(x + 20), int(y)),
        center=(x, y - 20),
        bottom_center=(x, y),
        prev_center=None,
        prev_bottom_center=None,
    )


def test_uncalibrated_speed_estimator_refuses_pixel_speed() -> None:
    estimator = SpeedEstimator()
    assert not estimator.is_calibrated
    assert estimator.status_message == UNCALIBRATED_MESSAGE

    speeds = estimator.update([_make_vehicle(1, 100.0, 200.0)], timestamp_sec=1.0)
    assert speeds[1] is None
    summary = estimator.summary()
    assert summary["calibrated"] is False
    assert summary["average_speed_kmh"] is None
    assert summary["status_message"] == UNCALIBRATED_MESSAGE


def test_calibration_validation_rejects_collinear_points() -> None:
    ok, _ = validate_calibration_inputs(
        [(0, 0), (100, 0), (200, 0), (300, 0)],
        real_width_m=10.0,
        real_length_m=20.0,
    )
    assert not ok


def test_calibrated_speed_calculation_accuracy() -> None:
    # Identity-like rectangular mapping: 400 px width = 20 m, 400 px height = 40 m
    # So 10 px vertically = 1 metre.
    calib = CalibrationData(
        image_points=[(0.0, 0.0), (400.0, 0.0), (400.0, 400.0), (0.0, 400.0)],
        real_width_m=20.0,
        real_length_m=40.0,
    )
    calibrator = PerspectiveCalibrator(calib)
    estimator = SpeedEstimator(calibrator=calibrator, smoothing_window=1, min_time_delta_sec=0.5)

    # Move 100 px down (10 metres) over 1.0 second -> 10 m/s = 36.0 km/h
    estimator.update([_make_vehicle(7, 200.0, 100.0)], timestamp_sec=0.0)
    speeds = estimator.update([_make_vehicle(7, 200.0, 200.0)], timestamp_sec=1.0)

    assert speeds[7] is not None
    assert speeds[7] == pytest.approx(36.0, abs=0.5)
    summary = estimator.summary()
    assert summary["calibrated"] is True
    assert summary["average_speed_kmh"] == pytest.approx(36.0, abs=0.5)
