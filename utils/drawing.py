"""OpenCV visualization helpers for bounding boxes, trajectories, lines, and HUD."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from config import CLASS_COLORS_BGR


def get_class_color(class_name: str) -> Tuple[int, int, int]:
    """Return BGR color tuple for a vehicle class."""
    return CLASS_COLORS_BGR.get(class_name, (200, 200, 200))


def draw_vehicle_box(
    frame: np.ndarray,
    bbox: Tuple[int, int, int, int],
    class_name: str,
    confidence: float,
    track_id: Optional[int] = None,
    speed_kmh: Optional[float] = None,
) -> np.ndarray:
    """Draw a vehicle bounding box with class, confidence, optional ID and speed."""
    x1, y1, x2, y2 = [int(v) for v in bbox]
    color = get_class_color(class_name)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    parts: List[str] = []
    if track_id is not None:
        parts.append(f"ID:{track_id}")
    parts.append(f"{class_name} {confidence * 100:.0f}%")
    if speed_kmh is not None:
        parts.append(f"{speed_kmh:.1f} km/h")

    label = " | ".join(parts)
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    label_y1 = max(y1 - th - baseline - 6, 0)
    label_y2 = max(y1, th + baseline + 6)
    cv2.rectangle(frame, (x1, label_y1), (x1 + tw + 8, label_y2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 4, label_y2 - baseline - 2),
        font,
        font_scale,
        (15, 15, 15),
        thickness + 1,
        cv2.LINE_AA,
    )

    # Bottom-center anchor dot for tracking/speed visibility
    bx = int((x1 + x2) * 0.5)
    by = y2
    cv2.circle(frame, (bx, by), 3, color, -1)
    return frame


def draw_trajectory(
    frame: np.ndarray,
    points: Sequence[Tuple[float, float]],
    color: Tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    """Draw movement trajectory trail for a tracked vehicle."""
    if len(points) < 2:
        return frame
    pts = np.array([(int(p[0]), int(p[1])) for p in points], dtype=np.int32)
    cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2, lineType=cv2.LINE_AA)
    return frame


def draw_counting_line(
    frame: np.ndarray,
    start_pt: Tuple[int, int],
    end_pt: Tuple[int, int],
    incoming_count: int,
    outgoing_count: int,
    orientation: str = "horizontal",
) -> np.ndarray:
    """Draw the virtual counting line and live directional count badges."""
    cv2.line(frame, start_pt, end_pt, (0, 215, 255), 3, cv2.LINE_AA)
    mid_x = int((start_pt[0] + end_pt[0]) * 0.5)
    mid_y = int((start_pt[1] + end_pt[1]) * 0.5)
    label = f"IN: {incoming_count} | OUT: {outgoing_count}"
    offset_y = max(mid_y - 12, 22) if orientation == "horizontal" else 30
    offset_x = max(mid_x - 95, 10)
    cv2.rectangle(frame, (offset_x - 4, offset_y - 18), (offset_x + 195, offset_y + 6), (20, 20, 20), -1)
    cv2.putText(
        frame,
        label,
        (offset_x, offset_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 215, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def draw_density_regions(
    frame: np.ndarray,
    regions: Iterable[Dict[str, object]],
    alpha: float = 0.16,
) -> np.ndarray:
    """Overlay road density regions with status colors (LOW/MEDIUM/HIGH)."""
    level_colors = {
        "LOW": (60, 200, 60),
        "MEDIUM": (0, 195, 255),
        "HIGH": (40, 40, 235),
    }
    overlay = frame.copy()
    for reg in regions:
        x1, y1, x2, y2 = reg["bbox"]  # type: ignore[misc]
        level = str(reg.get("level", "LOW"))
        color = level_colors.get(level, (180, 180, 180))
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"{reg['name']}: {reg['count']} ({level})"
        cv2.putText(
            frame,
            text,
            (x1 + 8, y1 + 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)
    return frame


def draw_hud_overlay(
    frame: np.ndarray,
    fps: float,
    active_vehicles: int,
    total_counted: int,
    density_level: str,
    calibration_status: str,
) -> np.ndarray:
    """Draw a compact, legible telemetry HUD in the top-left corner."""
    lines = [
        f"FPS: {fps:.1f} | Active: {active_vehicles} | Counted: {total_counted}",
        f"Traffic Density: {density_level}",
        f"Speed: {calibration_status}",
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.52
    max_tw = max(cv2.getTextSize(line, font, font_scale, 1)[0][0] for line in lines)
    box_w = max(360, max_tw + 24)
    box_h = 22 * len(lines) + 14
    overlay = frame.copy()
    cv2.rectangle(overlay, (8, 8), (8 + box_w, 8 + box_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, dst=frame)

    for idx, text in enumerate(lines):
        y = 28 + idx * 22
        color = (240, 240, 240)
        if "HIGH" in text:
            color = (80, 80, 255)
        elif "calibration required" in text.lower():
            color = (0, 200, 255)
        cv2.putText(
            frame,
            text,
            (16, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            1,
            cv2.LINE_AA,
        )
    return frame
