"""Camera perspective calibration utilities for real-world speed estimation.

Maps 4 user-defined image points (forming a quadrilateral on the road plane)
to known real-world ground dimensions in metres via OpenCV homography
(``cv2.getPerspectiveTransform``). Without valid calibration, real-world speed
must NOT be computed from raw pixel distances.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class CalibrationData:
    """Stores 4 image source points and target real-world road dimensions."""

    image_points: List[Tuple[float, float]]  # TL, TR, BR, BL in image pixels
    real_width_m: float
    real_length_m: float
    frame_width: int = 0
    frame_height: int = 0

    def to_json(self, path: str | Path) -> None:
        """Persist calibration parameters to a JSON file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def from_json(cls, path: str | Path) -> "CalibrationData":
        """Load calibration parameters from a JSON file."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            image_points=[tuple(pt) for pt in raw["image_points"]],
            real_width_m=float(raw["real_width_m"]),
            real_length_m=float(raw["real_length_m"]),
            frame_width=int(raw.get("frame_width", 0)),
            frame_height=int(raw.get("frame_height", 0)),
        )


def validate_calibration_inputs(
    image_points: Sequence[Tuple[float, float]] | List[Tuple[float, float]],
    real_width_m: float,
    real_length_m: float,
) -> Tuple[bool, str]:
    """Validate 4 non-collinear reference points and positive real-world distances."""
    if len(image_points) != 4:
        return False, "Exactly 4 reference points (TL, TR, BR, BL) are required."
    if real_width_m <= 0.0 or real_length_m <= 0.0:
        return False, "Real-world road width and length must be greater than 0 metres."

    pts = np.array(image_points, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False, "Reference points must be finite 2D coordinates."

    # Check polygon area via shoelace formula to ensure points are not collinear/degenerate
    x = pts[:, 0]
    y = pts[:, 1]
    area = 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))
    if area < 100.0:
        return False, "Reference points are collinear or enclose too small an area (<100 px^2)."

    return True, "Calibration parameters valid."


class PerspectiveCalibrator:
    """Transforms image pixel coordinates (bottom-center) into real-world metres."""

    def __init__(self, calibration: Optional[CalibrationData] = None) -> None:
        self._calibration: Optional[CalibrationData] = None
        self._matrix: Optional[np.ndarray] = None
        if calibration is not None:
            self.set_calibration(calibration)

    @property
    def is_calibrated(self) -> bool:
        """Return True only when a valid perspective homography matrix is loaded."""
        return self._matrix is not None and self._calibration is not None

    @property
    def calibration_data(self) -> Optional[CalibrationData]:
        return self._calibration

    def clear(self) -> None:
        """Reset calibration state."""
        self._calibration = None
        self._matrix = None

    def set_calibration(self, calibration: CalibrationData) -> None:
        """Validate and compute the 3x3 perspective transform matrix."""
        ok, msg = validate_calibration_inputs(
            calibration.image_points,
            calibration.real_width_m,
            calibration.real_length_m,
        )
        if not ok:
            raise ValueError(msg)

        src = np.array(calibration.image_points, dtype=np.float32)
        dst = np.array(
            [
                [0.0, 0.0],
                [calibration.real_width_m, 0.0],
                [calibration.real_width_m, calibration.real_length_m],
                [0.0, calibration.real_length_m],
            ],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        if matrix is None or not np.all(np.isfinite(matrix)):
            raise ValueError("Failed to compute a valid perspective transformation matrix.")

        self._calibration = calibration
        self._matrix = matrix

    def pixel_to_world(self, point: Tuple[float, float]) -> Tuple[float, float]:
        """Project a single ``(x, y)`` pixel coordinate onto the calibrated metre plane."""
        if not self.is_calibrated or self._matrix is None:
            raise RuntimeError("Speed estimation unavailable - camera calibration required.")
        pts = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float32)
        transformed = cv2.perspectiveTransform(pts, self._matrix)
        wx, wy = float(transformed[0, 0, 0]), float(transformed[0, 0, 1])
        return (wx, wy)

    def draw_calibration_region(self, frame: np.ndarray) -> np.ndarray:
        """Draw the calibrated quadrilateral overlay on a frame if calibrated."""
        if not self.is_calibrated or self._calibration is None:
            return frame
        pts = np.array(self._calibration.image_points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(frame, [pts], isClosed=True, color=(255, 0, 255), thickness=2, lineType=cv2.LINE_AA)
        for idx, (px, py) in enumerate(self._calibration.image_points, start=1):
            cv2.circle(frame, (int(px), int(py)), 5, (255, 0, 255), -1)
            cv2.putText(
                frame,
                f"P{idx}",
                (int(px) + 6, int(py) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                1,
                cv2.LINE_AA,
            )
        return frame
