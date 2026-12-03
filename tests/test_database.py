"""Automated tests for Module 7: SQLite Database Operations and CSV Export."""

from __future__ import annotations

from pathlib import Path

from database.db_manager import DatabaseManager


def test_database_schema_crud_dedup_and_csv_export(tmp_path: Path) -> None:
    db_file = tmp_path / "test_traffic.db"
    db = DatabaseManager(db_path=db_file)
    assert db_file.exists()

    session_id = db.create_session(source_type="video", video_filename="sample.mp4", calibrated=True)
    assert session_id >= 1

    # Duplicate counting prevention check
    events = [
        {"track_id": 1, "class_name": "Car", "direction": "Incoming", "timestamp_sec": 1.5, "frame_index": 45},
        {"track_id": 1, "class_name": "Car", "direction": "Incoming", "timestamp_sec": 1.6, "frame_index": 48},
        {"track_id": 2, "class_name": "Bus", "direction": "Outgoing", "timestamp_sec": 2.2, "frame_index": 66},
    ]
    inserted = db.save_counting_events(session_id, events)
    assert inserted == 2
    assert len(db.get_counting_records(session_id)) == 2

    db.save_tracking_records(
        session_id,
        [{"track_id": 1, "class_name": "Car", "first_seen_sec": 0.5, "last_seen_sec": 3.0, "frames_tracked": 50}],
    )
    db.save_speed_measurements(
        session_id,
        [{"track_id": 1, "class_name": "Car", "speed_kmh": 42.5, "timestamp_sec": 1.5}],
    )
    db.save_density_records(
        session_id,
        [{"timestamp_sec": 1.5, "frame_index": 45, "region_name": "Overall", "vehicle_count": 3, "density_level": "LOW"}],
    )
    db.save_traffic_analytics(
        session_id,
        {
            "vehicles_per_minute": 24.0,
            "vehicles_per_hour": 1440.0,
            "incoming_count": 1,
            "outgoing_count": 1,
            "avg_speed_kmh": 42.5,
            "max_speed_kmh": 42.5,
            "dominant_density": "LOW",
            "peak_window": "0-10s",
        },
    )
    db.update_session_summary(
        session_id=session_id,
        total_frames=100,
        processing_duration_sec=5.0,
        avg_fps=20.0,
        avg_inference_ms=45.0,
        total_detected_vehicles=2,
        total_counted_vehicles=2,
    )

    overview = db.get_global_overview()
    assert overview["total_sessions"] == 1
    assert overview["total_counted"] == 2
    assert overview["avg_speed_kmh"] == 42.5

    exports = db.export_session_csv(session_id, tmp_path / "exports")
    assert all(path.exists() for path in exports.values())
