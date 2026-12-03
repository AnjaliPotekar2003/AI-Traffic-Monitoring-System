"""Image and video frame preprocessing utilities.

Designed to stream frames sequentially without loading full video files into RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMetadata:
    """Basic metadata extracted from a video file without buffering frames."""

    path: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float


def get_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Read video dimensions, FPS, and frame count safely."""
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    if not cap.isOpened():
        raise IOError(f"Unable to open video file: {path_str}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0.0 or np.isnan(fps):
            fps = 30.0
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration_sec = frame_count / fps if frame_count > 0 else 0.0
        return VideoMetadata(
            path=path_str,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
        )
    finally:
        cap.release()


def resize_frame_max_width(
    frame: np.ndarray,
    max_width: int = 1280,
) -> Tuple[np.ndarray, float]:
    """Resize a frame proportionally if its width exceeds ``max_width``.

    Returns the resized frame and the scale factor applied (``new_w / orig_w``).
    """
    if frame is None or frame.size == 0:
        raise ValueError("Empty frame provided to resize_frame_max_width.")

    h, w = frame.shape[:2]
    if w <= max_width or max_width <= 0:
        return frame, 1.0

    scale = max_width / float(w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return resized, scale


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image/frame to RGB for Streamlit/Pillow display."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def rgb_to_bgr(frame: np.ndarray) -> np.ndarray:
    """Convert an RGB image/frame (e.g. from PIL) to OpenCV BGR."""
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def load_image_bgr(image_path: str | Path) -> np.ndarray:
    """Load an image file from disk in BGR format."""
    path_str = str(image_path)
    image = cv2.imread(path_str)
    if image is None:
        raise IOError(f"Failed to read image from path: {path_str}")
    return image


def get_bottom_center(bbox: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Return the bottom-center (x, y) anchor of a bounding box ``(x1, y1, x2, y2)``.

    The bottom-center corresponds to where a vehicle's tyres touch the road plane,
    which is required for accurate ground-plane homography speed estimation.
    """
    x1, _, x2, y2 = bbox
    return ((x1 + x2) * 0.5, float(y2))


def create_video_writer(
    output_path: str | Path,
    width: int,
    height: int,
    fps: float,
) -> Tuple[cv2.VideoWriter, Path]:
    """Create a browser-friendly MP4 VideoWriter, falling back gracefully on codec."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_fps = fps if fps > 0 else 25.0

    # Use mp4v first on Windows to avoid noisy missing OpenH264 DLL messages
    for codec in ("mp4v", "avc1"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(out_path), fourcc, safe_fps, (width, height))
        if writer.isOpened():
            return writer, out_path
        writer.release()

    raise IOError(f"Could not initialize VideoWriter for {out_path}")
