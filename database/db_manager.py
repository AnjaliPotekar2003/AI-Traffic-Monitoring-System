"""Module 7: SQLite Database Manager for Traffic Monitoring & Analytics.

Initializes and manages 6 relational tables:
    1. sessions (Detection sessions)
    2. tracking_records (Vehicle tracking records)
    3. counting_records (Vehicle counting records with duplicate prevention)
    4. speed_measurements (Calibrated vehicle speed records)
    5. density_records (Traffic density records over time)
    6. traffic_analytics (Session-level aggregated analytics)
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from config import DB_PATH


class DatabaseManager:
    """Thread-safe SQLite manager with automatic schema initialization and CSV export."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize_database()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn: Optional[sqlite3.Connection] = None
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON;")
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            if conn is not None:
                conn.rollback()
            raise RuntimeError(f"SQLite database error: {exc}") from exc
        finally:
            if conn is not None:
                conn.close()

    def initialize_database(self) -> None:
        """Create all 6 required tables if they do not already exist."""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            source_type TEXT NOT NULL,
            video_filename TEXT NOT NULL,
            total_frames INTEGER DEFAULT 0,
            processing_duration_sec REAL DEFAULT 0.0,
            avg_fps REAL DEFAULT 0.0,
            avg_inference_ms REAL DEFAULT 0.0,
            total_detected_vehicles INTEGER DEFAULT 0,
            total_counted_vehicles INTEGER DEFAULT 0,
            calibrated INTEGER DEFAULT 0,
            output_video_path TEXT
        );

        CREATE TABLE IF NOT EXISTS tracking_records (
            record_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            track_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            first_seen_sec REAL NOT NULL,
            last_seen_sec REAL NOT NULL,
            frames_tracked INTEGER DEFAULT 1,
            UNIQUE(session_id, track_id),
            FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS counting_records (
            count_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            line_name TEXT NOT NULL DEFAULT 'Main Line',
            track_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            direction TEXT NOT NULL,
            timestamp_sec REAL NOT NULL,
            crossing_timestamp TEXT NOT NULL,
            frame_index INTEGER DEFAULT 0,
            UNIQUE(session_id, line_name, track_id, direction),
            FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS speed_measurements (
            speed_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            track_id INTEGER NOT NULL,
            class_name TEXT NOT NULL,
            speed_kmh REAL NOT NULL,
            timestamp_sec REAL NOT NULL,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS density_records (
            density_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL,
            timestamp_sec REAL NOT NULL,
            frame_index INTEGER NOT NULL,
            region_name TEXT NOT NULL,
            vehicle_count INTEGER NOT NULL,
            density_level TEXT NOT NULL,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS traffic_analytics (
            analytics_id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER NOT NULL UNIQUE,
            vehicles_per_minute REAL DEFAULT 0.0,
            vehicles_per_hour REAL DEFAULT 0.0,
            incoming_count INTEGER DEFAULT 0,
            outgoing_count INTEGER DEFAULT 0,
            avg_speed_kmh REAL,
            max_speed_kmh REAL,
            dominant_density TEXT DEFAULT 'LOW',
            peak_window TEXT,
            FOREIGN KEY(session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        );
        """
        with self._connect() as conn:
            conn.executescript(schema_sql)

    def create_session(
        self,
        source_type: str,
        video_filename: str,
        calibrated: bool = False,
        output_video_path: Optional[str] = None,
    ) -> int:
        """Insert a new processing session and return its ``session_id``."""
        now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO sessions (
                    created_at, source_type, video_filename, calibrated, output_video_path
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (now_iso, source_type, video_filename, 1 if calibrated else 0, output_video_path),
            )
            return int(cur.lastrowid)

    def update_session_summary(
        self,
        session_id: int,
        total_frames: int,
        processing_duration_sec: float,
        avg_fps: float,
        avg_inference_ms: float,
        total_detected_vehicles: int,
        total_counted_vehicles: int,
        output_video_path: Optional[str] = None,
    ) -> None:
        """Update session-level metrics once video or camera processing finishes."""
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE sessions
                SET total_frames = ?,
                    processing_duration_sec = ?,
                    avg_fps = ?,
                    avg_inference_ms = ?,
                    total_detected_vehicles = ?,
                    total_counted_vehicles = ?,
                    output_video_path = COALESCE(?, output_video_path)
                WHERE session_id = ?
                """,
                (
                    int(total_frames),
                    round(float(processing_duration_sec), 3),
                    round(float(avg_fps), 2),
                    round(float(avg_inference_ms), 2),
                    int(total_detected_vehicles),
                    int(total_counted_vehicles),
                    output_video_path,
                    int(session_id),
                ),
            )

    def save_tracking_records(
        self,
        session_id: int,
        records: List[Dict[str, Any]],
    ) -> None:
        """Upsert per-vehicle tracking summaries for a session."""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO tracking_records (
                    session_id, track_id, class_name, first_seen_sec, last_seen_sec, frames_tracked
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id, track_id) DO UPDATE SET
                    last_seen_sec = MAX(tracking_records.last_seen_sec, excluded.last_seen_sec),
                    frames_tracked = MAX(tracking_records.frames_tracked, excluded.frames_tracked)
                """,
                [
                    (
                        int(session_id),
                        int(r["track_id"]),
                        str(r["class_name"]),
                        float(r["first_seen_sec"]),
                        float(r["last_seen_sec"]),
                        int(r.get("frames_tracked", 1)),
                    )
                    for r in records
                ],
            )

    def save_counting_events(
        self,
        session_id: int,
        events: List[Dict[str, Any]],
    ) -> int:
        """Insert crossing events while preventing duplicate counts via UNIQUE index.

        Returns the number of newly inserted counting rows.
        """
        if not events:
            return 0
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        inserted = 0
        with self._connect() as conn:
            for ev in events:
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO counting_records (
                        session_id, line_name, track_id, class_name, direction,
                        timestamp_sec, crossing_timestamp, frame_index
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(session_id),
                        str(ev.get("line_name", "Main Line")),
                        int(ev["track_id"]),
                        str(ev["class_name"]),
                        str(ev["direction"]),
                        float(ev["timestamp_sec"]),
                        str(ev.get("crossing_timestamp", now_str)),
                        int(ev.get("frame_index", 0)),
                    ),
                )
                inserted += cur.rowcount
        return inserted

    def save_speed_measurements(
        self,
        session_id: int,
        measurements: List[Dict[str, Any]],
    ) -> None:
        """Store calibrated vehicle speed measurements."""
        if not measurements:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO speed_measurements (
                    session_id, track_id, class_name, speed_kmh, timestamp_sec
                ) VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        int(session_id),
                        int(m["track_id"]),
                        str(m["class_name"]),
                        float(m["speed_kmh"]),
                        float(m["timestamp_sec"]),
                    )
                    for m in measurements
                ],
            )

    def save_density_records(
        self,
        session_id: int,
        records: List[Dict[str, Any]],
    ) -> None:
        """Store region-level and overall traffic density records."""
        if not records:
            return
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO density_records (
                    session_id, timestamp_sec, frame_index, region_name, vehicle_count, density_level
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        int(session_id),
                        float(r["timestamp_sec"]),
                        int(r["frame_index"]),
                        str(r["region_name"]),
                        int(r["vehicle_count"]),
                        str(r["density_level"]),
                    )
                    for r in records
                ],
            )

    def save_traffic_analytics(
        self,
        session_id: int,
        analytics: Dict[str, Any],
    ) -> None:
        """Insert or update aggregated session analytics."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO traffic_analytics (
                    session_id, vehicles_per_minute, vehicles_per_hour,
                    incoming_count, outgoing_count, avg_speed_kmh, max_speed_kmh,
                    dominant_density, peak_window
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    vehicles_per_minute = excluded.vehicles_per_minute,
                    vehicles_per_hour = excluded.vehicles_per_hour,
                    incoming_count = excluded.incoming_count,
                    outgoing_count = excluded.outgoing_count,
                    avg_speed_kmh = excluded.avg_speed_kmh,
                    max_speed_kmh = excluded.max_speed_kmh,
                    dominant_density = excluded.dominant_density,
                    peak_window = excluded.peak_window
                """,
                (
                    int(session_id),
                    float(analytics.get("vehicles_per_minute", 0.0)),
                    float(analytics.get("vehicles_per_hour", 0.0)),
                    int(analytics.get("incoming_count", 0)),
                    int(analytics.get("outgoing_count", 0)),
                    analytics.get("avg_speed_kmh"),
                    analytics.get("max_speed_kmh"),
                    str(analytics.get("dominant_density", "LOW")),
                    analytics.get("peak_window"),
                ),
            )

    # -----------------------------------------------------------------------
    # Query & Export Helpers
    # -----------------------------------------------------------------------
    def get_all_sessions(self) -> List[Dict[str, Any]]:
        """Return all stored processing sessions newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY session_id DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_session(self, session_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (int(session_id),)
            ).fetchone()
            return dict(row) if row else None

    def get_counting_records(self, session_id: Optional[int] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if session_id is None:
                rows = conn.execute(
                    "SELECT * FROM counting_records ORDER BY session_id DESC, timestamp_sec ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM counting_records WHERE session_id = ? ORDER BY timestamp_sec ASC",
                    (int(session_id),),
                ).fetchall()
            return [dict(r) for r in rows]

    def get_tracking_records(self, session_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM tracking_records WHERE session_id = ? ORDER BY track_id ASC",
                (int(session_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_speed_measurements(self, session_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM speed_measurements WHERE session_id = ? ORDER BY timestamp_sec ASC",
                (int(session_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_density_records(self, session_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM density_records WHERE session_id = ? ORDER BY timestamp_sec ASC",
                (int(session_id),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_traffic_analytics(self, session_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM traffic_analytics WHERE session_id = ?",
                (int(session_id),),
            ).fetchone()
            return dict(row) if row else None

    def get_global_overview(self) -> Dict[str, Any]:
        """Aggregate totals across all stored sessions for the Home Dashboard."""
        with self._connect() as conn:
            sess_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sessions,
                    COALESCE(SUM(total_detected_vehicles), 0) AS total_detected,
                    COALESCE(SUM(total_counted_vehicles), 0) AS total_counted,
                    COALESCE(AVG(NULLIF(avg_fps, 0)), 0.0) AS mean_fps,
                    COALESCE(SUM(processing_duration_sec), 0.0) AS total_processing_sec
                FROM sessions
                """
            ).fetchone()
            cat_rows = conn.execute(
                """
                SELECT class_name, COUNT(*) AS cnt
                FROM counting_records
                GROUP BY class_name
                """
            ).fetchall()
            speed_row = conn.execute(
                "SELECT AVG(speed_kmh) AS avg_speed FROM speed_measurements"
            ).fetchone()
            density_row = conn.execute(
                """
                SELECT density_level FROM density_records
                WHERE region_name = 'Overall'
                ORDER BY density_id DESC LIMIT 1
                """
            ).fetchone()

        return {
            "total_sessions": int(sess_row["total_sessions"]),
            "total_detected": int(sess_row["total_detected"]),
            "total_counted": int(sess_row["total_counted"]),
            "mean_fps": round(float(sess_row["mean_fps"]), 2),
            "total_processing_sec": round(float(sess_row["total_processing_sec"]), 2),
            "category_distribution": {r["class_name"]: int(r["cnt"]) for r in cat_rows},
            "avg_speed_kmh": (
                round(float(speed_row["avg_speed"]), 2)
                if speed_row and speed_row["avg_speed"] is not None
                else None
            ),
            "latest_density": density_row["density_level"] if density_row else "LOW",
        }

    def export_session_csv(self, session_id: int, output_dir: str | Path) -> Dict[str, Path]:
        """Export counting, tracking, speed, and density tables for a session to CSV."""
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        exports: Dict[str, Path] = {}

        tables = {
            "counting": self.get_counting_records(session_id),
            "tracking": self.get_tracking_records(session_id),
            "speed": self.get_speed_measurements(session_id),
            "density": self.get_density_records(session_id),
        }
        for name, rows in tables.items():
            df = pd.DataFrame(rows)
            csv_path = out_dir / f"session_{session_id}_{name}.csv"
            df.to_csv(csv_path, index=False)
            exports[name] = csv_path
        return exports
