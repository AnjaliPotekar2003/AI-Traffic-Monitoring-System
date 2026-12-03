"""Automated tests for Module 5: Traffic Density Estimation."""

from __future__ import annotations

import pytest

from modules.tracker import TrackedVehicle
from modules.traffic_density import TrafficDensityEstimator


def _make_tracked(tid: int, bx: float, by: float) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=tid,
        class_id=2,
        class_name="Car",
        confidence=0.85,
        bbox=(int(bx - 15), int(by - 30), int(bx + 15), int(by)),
        center=(bx, by - 15),
        bottom_center=(bx, by),
        prev_center=None,
        prev_bottom_center=None,
    )


def test_density_classification_levels() -> None:
    est = TrafficDensityEstimator(frame_width=800, frame_height=600, num_regions=2, low_max=2, medium_max=4)
    # Put 2 vehicles in Region 1 (x < 400) and 3 in Region 2 (x >= 400) -> total 5 (HIGH)
    vehicles = [
        _make_tracked(1, 100, 300),
        _make_tracked(2, 200, 350),
        _make_tracked(3, 500, 300),
        _make_tracked(4, 600, 320),
        _make_tracked(5, 700, 340),
    ]
    snap = est.update(vehicles, timestamp_sec=1.0, frame_index=10)
    assert snap.total_unique_vehicles == 5
    assert snap.overall_level == "HIGH"
    assert snap.regions[0].vehicle_count == 2
    assert snap.regions[0].level == "LOW"
    assert snap.regions[1].vehicle_count == 3
    assert snap.regions[1].level == "MEDIUM"


def test_invalid_thresholds_raise() -> None:
    with pytest.raises(ValueError):
        TrafficDensityEstimator(frame_width=640, frame_height=480, low_max=10, medium_max=5)
