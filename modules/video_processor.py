"""Integrated Streaming Video & Live Camera Processing Pipeline.

Connects VehicleDetector, VehicleTracker (ByteTrack), VehicleCounter,
SpeedEstimator, TrafficDensityEstimator, TrafficFlowAnalyzer,
PerformanceMonitor, and DatabaseManager without loading full videos into RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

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
    DEFAULT_TORCH_THREADS,
    PROCESSED_VIDEOS_DIR,
    SystemConfig,
    ensure_directories,
)
from database.db_manager import DatabaseManager
from modules.detector import VehicleDetector, get_cached_detector
from modules.speed_estimator import SpeedEstimator
from modules.tracker import TrackedVehicle, VehicleTracker
from modules.traffic_density import DensitySnapshot, TrafficDensityEstimator
from modules.traffic_flow import TrafficFlowAnalyzer
from modules.vehicle_counter import VehicleCounter
from utils.calibration import PerspectiveCalibrator
from utils.drawing import (
    draw_counting_line,
    draw_density_regions,
    draw_hud_overlay,
    draw_trajectory,
    draw_vehicle_box,
)
from utils.performance import PerformanceMonitor
from utils.preprocessing import create_video_writer, get_video_metadata


@dataclass
class VideoProcessingResult:
    """Complete output returned after processing a video or camera session."""

    session_id: int
    source_name: str
    output_video_path: Optional[str]
    total_frames: int
    processed_frames: int
    counting_summary: Dict[str, Any]
    speed_summary: Dict[str, Any]
    density_summary: Dict[str, Any]
    flow_analysis: Dict[str, Any]
    performance_summary: Dict[str, Any]
    unique_vehicles_tracked: int
    tracking_records: List[Dict[str, Any]]


class TrafficPipeline:
    """Stateful streaming frame-by-frame analytics pipeline for video and webcam."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        config: Optional[SystemConfig] = None,
        calibrator: Optional[PerspectiveCalibrator] = None,
        detector: Optional[VehicleDetector] = None,
    ) -> None:
        self.config = config or SystemConfig()
        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)

        self.detector = detector or get_cached_detector(
            model_path=self.config.model_path,
            torch_threads=self.config.torch_threads,
            conf_threshold=self.config.conf_threshold,
            img_size=self.config.img_size,
        )
        self.detector.update_parameters(
            conf_threshold=self.config.conf_threshold,
            iou_threshold=self.config.iou_threshold,
            img_size=self.config.img_size,
            target_class_ids=self.config.target_class_ids,
        )

        self.tracker = VehicleTracker(
            detector=self.detector,
            tracker_config=self.config.tracker_config,
        )
        self.tracker.reset()

        self.counter = VehicleCounter(
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            orientation=self.config.line_orientation,
            position_ratio=self.config.line_position_ratio,
        )
        self.density_estimator = TrafficDensityEstimator(
            frame_width=self.frame_width,
            frame_height=self.frame_height,
            num_regions=self.config.num_regions,
            low_max=self.config.density_low_max,
            medium_max=self.config.density_medium_max,
        )
        self.calibrator = calibrator or PerspectiveCalibrator()
        self.speed_estimator = SpeedEstimator(
            calibrator=self.calibrator,
            smoothing_window=self.config.speed_smoothing_window,
        )
        self.perf_monitor = PerformanceMonitor()

        # track_id -> metadata for tracking_records table
        self._track_stats: Dict[int, Dict[str, Any]] = {}
        self._density_rows_for_db: List[Dict[str, Any]] = []

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int,
        timestamp_sec: float,
        draw_regions: bool = True,
        draw_trajectories: bool = True,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Process a single BGR frame through tracking, counting, density, and speed."""
        import time

        t_frame_start = time.perf_counter()

        tracked, inf_ms = self.tracker.update(frame)
        self.counter.update(tracked, timestamp_sec=timestamp_sec, frame_index=frame_index)
        density_snap: DensitySnapshot = self.density_estimator.update(
            tracked, timestamp_sec=timestamp_sec, frame_index=frame_index
        )
        speeds = self.speed_estimator.update(tracked, timestamp_sec=timestamp_sec)

        # Accumulate compact per-track summaries (avoids storing per-frame blobs)
        for v in tracked:
            tid = v.track_id
            if tid not in self._track_stats:
                self._track_stats[tid] = {
                    "track_id": tid,
                    "class_name": v.class_name,
                    "first_seen_sec": round(timestamp_sec, 3),
                    "last_seen_sec": round(timestamp_sec, 3),
                    "frames_tracked": 1,
                }
            else:
                st = self._track_stats[tid]
                st["last_seen_sec"] = round(timestamp_sec, 3)
                st["frames_tracked"] += 1

        # Sample density rows periodically (every ~15 processed frames or every frame on short clips)
        self._density_rows_for_db.append(
            {
                "timestamp_sec": round(timestamp_sec, 3),
                "frame_index": frame_index,
                "region_name": "Overall",
                "vehicle_count": density_snap.total_unique_vehicles,
                "density_level": density_snap.overall_level,
            }
        )
        for reg in density_snap.regions:
            self._density_rows_for_db.append(
                {
                    "timestamp_sec": round(timestamp_sec, 3),
                    "frame_index": frame_index,
                    "region_name": reg.name,
                    "vehicle_count": reg.vehicle_count,
                    "density_level": reg.level,
                }
            )

        frame_total_sec = time.perf_counter() - t_frame_start
        self.perf_monitor.record_frame(inference_ms=inf_ms, frame_total_sec=frame_total_sec)

        # Annotate frame
        annotated = frame.copy()
        if draw_regions:
            reg_dicts = [
                {"name": r.name, "bbox": r.bbox, "count": r.vehicle_count, "level": r.level}
                for r in density_snap.regions
            ]
            draw_density_regions(annotated, reg_dicts)

        if self.calibrator.is_calibrated:
            self.calibrator.draw_calibration_region(annotated)

        line_start, line_end = self.counter.get_line_coordinates()
        draw_counting_line(
            annotated,
            line_start,
            line_end,
            incoming_count=self.counter.incoming_count,
            outgoing_count=self.counter.outgoing_count,
            orientation=self.counter.orientation,
        )

        for v in tracked:
            if draw_trajectories and len(v.trajectory) >= 2:
                draw_trajectory(annotated, v.trajectory)
            draw_vehicle_box(
                annotated,
                bbox=v.bbox,
                class_name=v.class_name,
                confidence=v.confidence,
                track_id=v.track_id,
                speed_kmh=speeds.get(v.track_id),
            )

        draw_hud_overlay(
            annotated,
            fps=self.perf_monitor.rolling_fps,
            active_vehicles=len(tracked),
            total_counted=self.counter.total_counted,
            density_level=density_snap.overall_level,
            calibration_status=self.speed_estimator.status_message,
        )

        live_state = {
            "tracked": tracked,
            "fps": round(self.perf_monitor.rolling_fps, 2),
            "inference_ms": inf_ms,
            "active_vehicles": len(tracked),
            "total_counted": self.counter.total_counted,
            "incoming_count": self.counter.incoming_count,
            "outgoing_count": self.counter.outgoing_count,
            "category_counts": dict(self.counter.category_counts),
            "density_level": density_snap.overall_level,
            "speeds": speeds,
        }
        return annotated, live_state

    def finalize_and_save(
        self,
        db: DatabaseManager,
        session_id: int,
        total_frames: int,
        duration_sec: float,
        output_video_path: Optional[str] = None,
    ) -> VideoProcessingResult:
        """Finalize metrics, compute flow analysis, and persist all records to SQLite."""
        self.perf_monitor.stop()
        perf_summary = self.perf_monitor.summary()
        count_summary = self.counter.summary()
        speed_summary = self.speed_estimator.summary()
        density_summary = self.density_estimator.summary()

        event_dicts = [
            {
                "track_id": ev.track_id,
                "class_name": ev.class_name,
                "direction": ev.direction,
                "timestamp_sec": ev.timestamp_sec,
                "frame_index": ev.frame_index,
                "line_name": ev.line_name,
            }
            for ev in self.counter.events
        ]
        flow_analysis = TrafficFlowAnalyzer.analyze_events(
            counting_events=event_dicts,
            duration_sec=max(duration_sec, perf_summary["total_duration_sec"]),
        )

        track_rows = list(self._track_stats.values())
        speed_rows = [
            {
                "track_id": m.track_id,
                "class_name": m.class_name,
                "speed_kmh": m.speed_kmh,
                "timestamp_sec": m.timestamp_sec,
            }
            for m in self.speed_estimator.measurements
        ]

        db.save_tracking_records(session_id, track_rows)
        db.save_counting_events(session_id, event_dicts)
        db.save_speed_measurements(session_id, speed_rows)
        db.save_density_records(session_id, self._density_rows_for_db)
        db.save_traffic_analytics(
            session_id,
            {
                "vehicles_per_minute": flow_analysis["vehicles_per_minute"],
                "vehicles_per_hour": flow_analysis["vehicles_per_hour"],
                "incoming_count": count_summary["incoming_count"],
                "outgoing_count": count_summary["outgoing_count"],
                "avg_speed_kmh": speed_summary.get("average_speed_kmh"),
                "max_speed_kmh": speed_summary.get("max_speed_kmh"),
                "dominant_density": density_summary.get("dominant_level", "LOW"),
                "peak_window": (
                    flow_analysis["peak_period"]["time_window"]
                    if flow_analysis.get("peak_period")
                    else None
                ),
            },
        )
        db.update_session_summary(
            session_id=session_id,
            total_frames=total_frames,
            processing_duration_sec=perf_summary["total_duration_sec"],
            avg_fps=perf_summary["overall_fps"],
            avg_inference_ms=perf_summary["avg_inference_ms"],
            total_detected_vehicles=self.tracker.unique_track_count,
            total_counted_vehicles=self.counter.total_counted,
            output_video_path=output_video_path,
        )

        return VideoProcessingResult(
            session_id=session_id,
            source_name="",
            output_video_path=output_video_path,
            total_frames=total_frames,
            processed_frames=perf_summary["frames_processed"],
            counting_summary=count_summary,
            speed_summary=speed_summary,
            density_summary=density_summary,
            flow_analysis=flow_analysis,
            performance_summary=perf_summary,
            unique_vehicles_tracked=self.tracker.unique_track_count,
            tracking_records=track_rows,
        )


def process_video_file(
    video_path: str | Path,
    config: Optional[SystemConfig] = None,
    calibrator: Optional[PerspectiveCalibrator] = None,
    db: Optional[DatabaseManager] = None,
    output_filename: Optional[str] = None,
    max_frames: Optional[int] = None,
    draw_regions: bool = True,
    draw_trajectories: bool = True,
    on_frame: Optional[Callable[[np.ndarray, Dict[str, Any], int, int], None]] = None,
) -> VideoProcessingResult:
    """Stream-process an entire video file on CPU and save annotated output + DB records."""
    ensure_directories()
    cfg = config or SystemConfig()
    database = db or DatabaseManager()

    meta = get_video_metadata(video_path)
    src_path = Path(video_path)
    out_name = output_filename or f"annotated_{src_path.stem}.mp4"
    out_path = PROCESSED_VIDEOS_DIR / out_name

    session_id = database.create_session(
        source_type="video",
        video_filename=src_path.name,
        calibrated=bool(calibrator and calibrator.is_calibrated),
        output_video_path=str(out_path),
    )

    pipeline = TrafficPipeline(
        frame_width=meta.width,
        frame_height=meta.height,
        config=cfg,
        calibrator=calibrator,
    )

    cap = cv2.VideoCapture(str(src_path))
    if not cap.isOpened():
        raise IOError(f"Failed to open video: {src_path}")

    writer, final_out_path = create_video_writer(
        out_path,
        width=meta.width,
        height=meta.height,
        fps=meta.fps / max(1, cfg.frame_skip),
    )

    frame_idx = 0
    pipeline.perf_monitor.start()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            if max_frames is not None and frame_idx > max_frames:
                break

            if cfg.frame_skip > 1 and (frame_idx - 1) % cfg.frame_skip != 0:
                continue

            timestamp_sec = frame_idx / meta.fps
            annotated, live_state = pipeline.process_frame(
                frame,
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                draw_regions=draw_regions,
                draw_trajectories=draw_trajectories,
            )
            writer.write(annotated)

            if on_frame is not None:
                on_frame(annotated, live_state, frame_idx, meta.frame_count)
    finally:
        cap.release()
        writer.release()

    result = pipeline.finalize_and_save(
        db=database,
        session_id=session_id,
        total_frames=frame_idx,
        duration_sec=frame_idx / meta.fps if meta.fps > 0 else 0.0,
        output_video_path=str(final_out_path),
    )
    result.source_name = src_path.name
    return result
