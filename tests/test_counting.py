"""Automated tests for Module 3: Virtual Line-Based Vehicle Counting."""

from __future__ import annotations

from modules.tracker import TrackedVehicle
from modules.vehicle_counter import VehicleCounter


def _make_vehicle(tid: int, cls_name: str, prev_y: float, curr_y: float, x: float = 300.0) -> TrackedVehicle:
    return TrackedVehicle(
        track_id=tid,
        class_id=2,
        class_name=cls_name,
        confidence=0.9,
        bbox=(int(x - 20), int(curr_y - 40), int(x + 20), int(curr_y)),
        center=(x, curr_y - 20),
        bottom_center=(x, curr_y),
        prev_center=(x, prev_y - 20),
        prev_bottom_center=(x, prev_y),
        trajectory=[(x, prev_y), (x, curr_y)],
    )


def test_horizontal_line_crossing_and_duplicate_prevention() -> None:
    counter = VehicleCounter(frame_width=640, frame_height=480, orientation="horizontal", position_ratio=0.5)
    # Line is at y = 240
    v1_in = _make_vehicle(1, "Car", prev_y=220, curr_y=250)
    v2_out = _make_vehicle(2, "Truck", prev_y=260, curr_y=230)

    events = counter.update([v1_in, v2_out], timestamp_sec=1.0, frame_index=30)
    assert len(events) == 2
    assert counter.incoming_count == 1
    assert counter.outgoing_count == 1
    assert counter.total_counted == 2
    assert counter.category_counts["Car"] == 1
    assert counter.category_counts["Truck"] == 1

    # Duplicate crossing in same direction for track_id=1 must be ignored
    v1_dup = _make_vehicle(1, "Car", prev_y=235, curr_y=245)
    dup_events = counter.update([v1_dup], timestamp_sec=1.2, frame_index=36)
    assert dup_events == []
    assert counter.total_counted == 2


def test_vertical_line_crossing_direction() -> None:
    counter = VehicleCounter(frame_width=600, frame_height=400, orientation="vertical", position_ratio=0.5)
    # Line at x = 300
    v_ltr = TrackedVehicle(
        track_id=10,
        class_id=5,
        class_name="Bus",
        confidence=0.88,
        bbox=(290, 150, 340, 220),
        center=(315.0, 185.0),
        bottom_center=(315.0, 220.0),
        prev_center=(280.0, 185.0),
        prev_bottom_center=(280.0, 220.0),
        trajectory=[(280.0, 220.0), (315.0, 220.0)],
    )
    events = counter.update([v_ltr], timestamp_sec=2.0, frame_index=60)
    assert len(events) == 1
    assert events[0].direction == "Incoming"
    assert counter.category_counts["Bus"] == 1
