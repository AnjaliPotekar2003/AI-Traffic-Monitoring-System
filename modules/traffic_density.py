"""Module 5: Traffic Density Estimation across configurable road regions.

Divides the camera frame into configurable road regions, counts unique
tracked vehicles inside each region, and classifies congestion as LOW,
MEDIUM, or HIGH.

Note: Default thresholds (<=5 LOW, 6..12 MEDIUM, >12 HIGH) are
application-specific heuristics tuned for typical urban multi-lane views,
not universal traffic engineering standards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from config import DEFAULT_DENSITY_LOW_MAX, DEFAULT_DENSITY_MEDIUM_MAX, DEFAULT_NUM_REGIONS
from modules.tracker import TrackedVehicle


THRESHOLD_DISCLAIMER: str = (
    "Traffic density thresholds are application-specific heuristics for typical "
    "camera views rather than universal highway capacity standards."
)


@dataclass
class RegionDensity:
    """Density reading for a single road region on one frame."""

    name: str
    bbox: Tuple[int, int, int, int]
    vehicle_count: int
    level: str


@dataclass
class DensitySnapshot:
    """Frame-level and region-level traffic density measurement."""

    timestamp_sec: float
    frame_index: int
    total_unique_vehicles: int
    overall_level: str
    regions: List[RegionDensity]


class TrafficDensityEstimator:
    """Computes real-time and time-series traffic density across road regions."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        num_regions: int = DEFAULT_NUM_REGIONS,
        low_max: int = DEFAULT_DENSITY_LOW_MAX,
        medium_max: int = DEFAULT_DENSITY_MEDIUM_MAX,
        custom_regions: Optional[List[Tuple[str, Tuple[int, int, int, int]]]] = None,
    ) -> None:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame width and height must be positive.")
        if low_max < 0 or medium_max < low_max:
            raise ValueError("Thresholds must satisfy 0 <= low_max <= medium_max.")

        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.low_max = int(low_max)
        self.medium_max = int(medium_max)
        self.num_regions = max(1, min(4, int(num_regions)))

        if custom_regions:
            self.regions = list(custom_regions)
        else:
            self.regions = self._build_default_regions(self.num_regions)

        self.history: List[DensitySnapshot] = []

    def _build_default_regions(
        self, num_regions: int
    ) -> List[Tuple[str, Tuple[int, int, int, int]]]:
        """Partition the frame vertically into ``num_regions`` road lane bands."""
        regions: List[Tuple[str, Tuple[int, int, int, int]]] = []
        band_w = self.frame_width // num_regions
        for idx in range(num_regions):
            x1 = idx * band_w
            x2 = self.frame_width - 1 if idx == num_regions - 1 else (idx + 1) * band_w
            regions.append((f"Region {idx + 1}", (x1, 0, x2, self.frame_height - 1)))
        return regions

    def classify_density(self, vehicle_count: int) -> str:
        """Classify a vehicle count into LOW, MEDIUM, or HIGH congestion."""
        if vehicle_count <= self.low_max:
            return "LOW"
        if vehicle_count <= self.medium_max:
            return "MEDIUM"
        return "HIGH"

    def reset(self) -> None:
        self.history.clear()

    def update(
        self,
        tracked_vehicles: List[TrackedVehicle],
        timestamp_sec: float,
        frame_index: int,
        record_history: bool = True,
    ) -> DensitySnapshot:
        """Count unique tracked vehicles per region and classify congestion."""
        region_ids: Dict[str, Set[int]] = {name: set() for name, _ in self.regions}
        overall_ids: Set[int] = set()

        for vehicle in tracked_vehicles:
            bx, by = vehicle.bottom_center
            overall_ids.add(vehicle.track_id)
            for name, (x1, y1, x2, y2) in self.regions:
                if x1 <= bx <= x2 and y1 <= by <= y2:
                    region_ids[name].add(vehicle.track_id)
                    break

        region_results: List[RegionDensity] = []
        for name, bbox in self.regions:
            cnt = len(region_ids[name])
            region_results.append(
                RegionDensity(
                    name=name,
                    bbox=bbox,
                    vehicle_count=cnt,
                    level=self.classify_density(cnt),
                )
            )

        total_unique = len(overall_ids)
        overall_level = self.classify_density(total_unique)
        snapshot = DensitySnapshot(
            timestamp_sec=round(float(timestamp_sec), 3),
            frame_index=int(frame_index),
            total_unique_vehicles=total_unique,
            overall_level=overall_level,
            regions=region_results,
        )
        if record_history:
            self.history.append(snapshot)
        return snapshot

    def summary(self) -> Dict[str, object]:
        """Compute aggregate density statistics over the session."""
        if not self.history:
            return {
                "samples": 0,
                "avg_vehicles_per_frame": 0.0,
                "peak_vehicles_per_frame": 0,
                "dominant_level": "LOW",
                "disclaimer": THRESHOLD_DISCLAIMER,
            }

        counts = [s.total_unique_vehicles for s in self.history]
        levels = [s.overall_level for s in self.history]
        dominant = max(set(levels), key=levels.count)
        return {
            "samples": len(self.history),
            "avg_vehicles_per_frame": round(sum(counts) / len(counts), 2),
            "peak_vehicles_per_frame": max(counts),
            "dominant_level": dominant,
            "disclaimer": THRESHOLD_DISCLAIMER,
        }
