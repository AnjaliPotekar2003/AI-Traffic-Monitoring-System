"""Module 3: Virtual Line-Based Intelligent Vehicle Counting.

Supports configurable horizontal or vertical counting lines, directional
crossing detection (Incoming / Outgoing), category-wise counts, and strict
duplicate-count prevention per (line_id, track_id, direction).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from config import VEHICLE_CLASS_NAMES
from modules.tracker import TrackedVehicle


@dataclass(frozen=True)
class CountingEvent:
    """Represents a single verified line-crossing event."""

    track_id: int
    class_name: str
    direction: str  # "Incoming" or "Outgoing"
    timestamp_sec: float
    frame_index: int
    line_name: str = "Main Line"


class VehicleCounter:
    """Counts tracked vehicles crossing a virtual horizontal or vertical line."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        orientation: str = "horizontal",
        position_ratio: float = 0.55,
        line_name: str = "Main Line",
    ) -> None:
        if frame_width <= 0 or frame_height <= 0:
            raise ValueError("Frame width and height must be positive integers.")
        if orientation not in ("horizontal", "vertical"):
            raise ValueError("orientation must be 'horizontal' or 'vertical'.")

        self.frame_width = int(frame_width)
        self.frame_height = int(frame_height)
        self.orientation = orientation
        self.position_ratio = float(min(0.95, max(0.05, position_ratio)))
        self.line_name = line_name

        # Duplicate-count prevention: (line_name, track_id, direction)
        self._counted_keys: Set[Tuple[str, int, str]] = set()
        # Keep last known anchor per track_id in case frame_skip skipped a beat
        self._last_anchor: Dict[int, Tuple[float, float]] = {}

        self.incoming_count: int = 0
        self.outgoing_count: int = 0
        self.category_counts: Dict[str, int] = {name: 0 for name in VEHICLE_CLASS_NAMES}
        self.events: List[CountingEvent] = []

    @property
    def total_counted(self) -> int:
        return self.incoming_count + self.outgoing_count

    def get_line_coordinates(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Return ``((x1, y1), (x2, y2))`` pixel endpoints for the counting line."""
        if self.orientation == "horizontal":
            y = int(round(self.frame_height * self.position_ratio))
            return (0, y), (self.frame_width - 1, y)
        x = int(round(self.frame_width * self.position_ratio))
        return (x, 0), (x, self.frame_height - 1)

    def reset(self) -> None:
        """Reset all counting statistics and duplicate-prevention history."""
        self._counted_keys.clear()
        self._last_anchor.clear()
        self.incoming_count = 0
        self.outgoing_count = 0
        self.category_counts = {name: 0 for name in VEHICLE_CLASS_NAMES}
        self.events.clear()

    def update(
        self,
        tracked_vehicles: List[TrackedVehicle],
        timestamp_sec: float,
        frame_index: int,
    ) -> List[CountingEvent]:
        """Check all tracked vehicles against the virtual counting line.

        Returns the list of new ``CountingEvent`` objects generated on this frame.
        """
        new_events: List[CountingEvent] = []
        (lx1, ly1), _ = self.get_line_coordinates()

        for vehicle in tracked_vehicles:
            tid = vehicle.track_id
            curr_pt = vehicle.bottom_center
            prev_pt = vehicle.prev_bottom_center or self._last_anchor.get(tid)
            self._last_anchor[tid] = curr_pt

            if prev_pt is None:
                continue

            direction: Optional[str] = None
            if self.orientation == "horizontal":
                prev_y = prev_pt[1]
                curr_y = curr_pt[1]
                if prev_y < ly1 <= curr_y:
                    direction = "Incoming"
                elif prev_y > ly1 >= curr_y:
                    direction = "Outgoing"
            else:
                prev_x = prev_pt[0]
                curr_x = curr_pt[0]
                if prev_x < lx1 <= curr_x:
                    direction = "Incoming"
                elif prev_x > lx1 >= curr_x:
                    direction = "Outgoing"

            if direction is None:
                continue

            dedup_key = (self.line_name, tid, direction)
            if dedup_key in self._counted_keys:
                continue

            self._counted_keys.add(dedup_key)
            if direction == "Incoming":
                self.incoming_count += 1
            else:
                self.outgoing_count += 1

            self.category_counts[vehicle.class_name] = (
                self.category_counts.get(vehicle.class_name, 0) + 1
            )

            event = CountingEvent(
                track_id=tid,
                class_name=vehicle.class_name,
                direction=direction,
                timestamp_sec=round(float(timestamp_sec), 3),
                frame_index=int(frame_index),
                line_name=self.line_name,
            )
            self.events.append(event)
            new_events.append(event)

        return new_events

    def summary(self) -> Dict[str, object]:
        """Return a structured summary of vehicle counts."""
        return {
            "total_counted": self.total_counted,
            "incoming_count": self.incoming_count,
            "outgoing_count": self.outgoing_count,
            "category_counts": dict(self.category_counts),
        }
