"""Module 4: Camera-Calibrated Vehicle Speed Estimation.

Uses tracked vehicle bottom-center positions mapped into real-world metres
through an OpenCV homography (`PerspectiveCalibrator`).

Formula:
    Speed (km/h) = (Distance in metres / Time in seconds) * 3.6

IMPORTANT: Never calculates real-world speed directly from arbitrary pixel
distances. When camera calibration is missing, explicitly reports:
    "Speed estimation unavailable - camera calibration required."
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

from config import (
    DEFAULT_SPEED_SMOOTHING_WINDOW,
    MAX_PLAUSIBLE_SPEED_KMH,
    MIN_TIME_DELTA_SEC,
)
from modules.tracker import TrackedVehicle
from utils.calibration import PerspectiveCalibrator


UNCALIBRATED_MESSAGE: str = "Speed estimation unavailable - camera calibration required."


@dataclass(frozen=True)
class SpeedMeasurement:
    """Single smoothed speed measurement for a tracked vehicle."""

    track_id: int
    class_name: str
    speed_kmh: float
    timestamp_sec: float


class SpeedEstimator:
    """Estimates real-world vehicle speeds (km/h) using perspective calibration."""

    def __init__(
        self,
        calibrator: Optional[PerspectiveCalibrator] = None,
        smoothing_window: int = DEFAULT_SPEED_SMOOTHING_WINDOW,
        min_time_delta_sec: float = MIN_TIME_DELTA_SEC,
        max_plausible_speed_kmh: float = MAX_PLAUSIBLE_SPEED_KMH,
    ) -> None:
        self.calibrator = calibrator if calibrator is not None else PerspectiveCalibrator()
        self.smoothing_window = max(1, int(smoothing_window))
        self.min_time_delta_sec = float(min_time_delta_sec)
        self.max_plausible_speed_kmh = float(max_plausible_speed_kmh)

        # track_id -> deque of (timestamp_sec, world_x_m, world_y_m)
        self._world_history: Dict[int, Deque[Tuple[float, float, float]]] = {}
        # track_id -> deque of recent raw speeds (km/h) for moving-average smoothing
        self._speed_window: Dict[int, Deque[float]] = {}
        # track_id -> latest smoothed speed (km/h)
        self._latest_speed: Dict[int, float] = {}
        # Full list of recorded measurements for DB/analytics
        self.measurements: List[SpeedMeasurement] = []

    @property
    def is_calibrated(self) -> bool:
        return self.calibrator.is_calibrated

    @property
    def status_message(self) -> str:
        if self.is_calibrated:
            return "Calibrated (km/h active)"
        return UNCALIBRATED_MESSAGE

    def reset(self) -> None:
        self._world_history.clear()
        self._speed_window.clear()
        self._latest_speed.clear()
        self.measurements.clear()

    def update(
        self,
        tracked_vehicles: List[TrackedVehicle],
        timestamp_sec: float,
    ) -> Dict[int, Optional[float]]:
        """Update vehicle speed estimates for the current frame.

        Returns a mapping ``track_id -> speed_kmh`` (or ``None`` if uncalibrated
        or insufficient elapsed time).
        """
        if not self.is_calibrated:
            return {v.track_id: None for v in tracked_vehicles}

        current_speeds: Dict[int, Optional[float]] = {}
        for vehicle in tracked_vehicles:
            tid = vehicle.track_id
            wx, wy = self.calibrator.pixel_to_world(vehicle.bottom_center)

            if tid not in self._world_history:
                self._world_history[tid] = deque(maxlen=15)
                self._speed_window[tid] = deque(maxlen=self.smoothing_window)

            hist = self._world_history[tid]
            hist.append((float(timestamp_sec), wx, wy))

            # Compare against oldest point in short buffer that satisfies min_time_delta_sec
            ref_point: Optional[Tuple[float, float, float]] = None
            for pt in hist:
                if (timestamp_sec - pt[0]) >= self.min_time_delta_sec:
                    ref_point = pt
                    break

            if ref_point is None:
                current_speeds[tid] = self._latest_speed.get(tid)
                continue

            dt = float(timestamp_sec) - ref_point[0]
            if dt < self.min_time_delta_sec:
                current_speeds[tid] = self._latest_speed.get(tid)
                continue

            dist_m = math.hypot(wx - ref_point[1], wy - ref_point[2])
            raw_speed_kmh = (dist_m / dt) * 3.6

            # Reject physically implausible outliers caused by detector bbox jumps
            if 0.0 <= raw_speed_kmh <= self.max_plausible_speed_kmh:
                self._speed_window[tid].append(raw_speed_kmh)
                smoothed = sum(self._speed_window[tid]) / len(self._speed_window[tid])
                smoothed = round(smoothed, 2)
                self._latest_speed[tid] = smoothed
                current_speeds[tid] = smoothed
                self.measurements.append(
                    SpeedMeasurement(
                        track_id=tid,
                        class_name=vehicle.class_name,
                        speed_kmh=smoothed,
                        timestamp_sec=round(float(timestamp_sec), 3),
                    )
                )
            else:
                current_speeds[tid] = self._latest_speed.get(tid)

        return current_speeds

    def summary(self) -> Dict[str, object]:
        """Return aggregate speed statistics or calibration-required notice."""
        if not self.is_calibrated:
            return {
                "calibrated": False,
                "status_message": UNCALIBRATED_MESSAGE,
                "average_speed_kmh": None,
                "max_speed_kmh": None,
                "measured_vehicles": 0,
            }

        if not self.measurements:
            return {
                "calibrated": True,
                "status_message": "Calibrated - no vehicle speed samples recorded yet.",
                "average_speed_kmh": 0.0,
                "max_speed_kmh": 0.0,
                "measured_vehicles": 0,
            }

        per_vehicle_max: Dict[int, float] = {}
        for m in self.measurements:
            if m.track_id not in per_vehicle_max or m.speed_kmh > per_vehicle_max[m.track_id]:
                per_vehicle_max[m.track_id] = m.speed_kmh

        all_speeds = [m.speed_kmh for m in self.measurements]
        return {
            "calibrated": True,
            "status_message": "Calibrated (km/h active)",
            "average_speed_kmh": round(sum(all_speeds) / len(all_speeds), 2),
            "max_speed_kmh": round(max(all_speeds), 2),
            "measured_vehicles": len(per_vehicle_max),
        }
