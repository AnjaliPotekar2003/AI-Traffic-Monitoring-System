"""Module 6: Traffic Flow Analysis & Time-Series Analytics.

Computes crossing rates (vehicles per minute and per hour), directional flow
splits (Incoming vs Outgoing), category-wise distributions, and peak traffic
intervals from session events or stored SQLite records.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Sequence

import pandas as pd

from config import VEHICLE_CLASS_NAMES


class TrafficFlowAnalyzer:
    """Generates traffic flow KPIs and time-bucketed flow analytics."""

    @staticmethod
    def analyze_events(
        counting_events: Sequence[Dict[str, Any]],
        duration_sec: float,
        bucket_sec: float = 10.0,
    ) -> Dict[str, Any]:
        """Analyze line-crossing events into flow rates, distributions, and peak windows."""
        total_crossings = len(counting_events)
        safe_duration = max(float(duration_sec), 1.0)
        vehicles_per_minute = (total_crossings / safe_duration) * 60.0
        vehicles_per_hour = vehicles_per_minute * 60.0

        incoming_total = sum(1 for e in counting_events if e.get("direction") == "Incoming")
        outgoing_total = sum(1 for e in counting_events if e.get("direction") == "Outgoing")

        category_dist: Dict[str, int] = {name: 0 for name in VEHICLE_CLASS_NAMES}
        for ev in counting_events:
            cat = str(ev.get("class_name", "Unknown"))
            category_dist[cat] = category_dist.get(cat, 0) + 1

        # Group events into uniform time buckets for flow-over-time charts
        safe_bucket = max(1.0, float(bucket_sec))
        bucket_counts: Dict[int, Dict[str, int]] = defaultdict(
            lambda: {"total": 0, "Incoming": 0, "Outgoing": 0}
        )
        for ev in counting_events:
            ts = float(ev.get("timestamp_sec", 0.0))
            b_idx = int(ts // safe_bucket)
            bucket_counts[b_idx]["total"] += 1
            direction = str(ev.get("direction", "Incoming"))
            if direction in ("Incoming", "Outgoing"):
                bucket_counts[b_idx][direction] += 1

        max_bucket = max(bucket_counts.keys(), default=0)
        flow_rows: List[Dict[str, Any]] = []
        for idx in range(max_bucket + 1):
            start_s = round(idx * safe_bucket, 1)
            end_s = round((idx + 1) * safe_bucket, 1)
            entry = bucket_counts[idx]
            flow_rows.append(
                {
                    "time_window": f"{start_s:.0f}-{end_s:.0f}s",
                    "start_sec": start_s,
                    "total_vehicles": entry["total"],
                    "incoming": entry["Incoming"],
                    "outgoing": entry["Outgoing"],
                    "flow_rate_per_min": round((entry["total"] / safe_bucket) * 60.0, 2),
                }
            )

        peak_window = None
        if flow_rows:
            peak_row = max(flow_rows, key=lambda r: r["total_vehicles"])
            if peak_row["total_vehicles"] > 0:
                peak_window = {
                    "time_window": peak_row["time_window"],
                    "vehicles": peak_row["total_vehicles"],
                    "flow_rate_per_min": peak_row["flow_rate_per_min"],
                }

        return {
            "total_crossings": total_crossings,
            "duration_sec": round(safe_duration, 2),
            "vehicles_per_minute": round(vehicles_per_minute, 2),
            "vehicles_per_hour": round(vehicles_per_hour, 2),
            "incoming_total": incoming_total,
            "outgoing_total": outgoing_total,
            "category_distribution": category_dist,
            "flow_timeline": flow_rows,
            "peak_period": peak_window,
        }

    @staticmethod
    def to_dataframe(flow_timeline: List[Dict[str, Any]]) -> pd.DataFrame:
        """Convert flow timeline rows into a Pandas DataFrame for Plotly/CSV export."""
        if not flow_timeline:
            return pd.DataFrame(
                columns=[
                    "time_window",
                    "start_sec",
                    "total_vehicles",
                    "incoming",
                    "outgoing",
                    "flow_rate_per_min",
                ]
            )
        return pd.DataFrame(flow_timeline)
