"""Central configuration for the AI-Based Intelligent Traffic Monitoring System.

Designed for CPU-only execution (AMD Ryzen AI 5 330, 4 cores / 8 threads,
24 GB RAM, no CUDA/NVIDIA GPU). All file paths are resolved relative to the
project root using ``pathlib.Path`` for full Windows and cross-platform support.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Directory & Path Configuration
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent

MODELS_DIR: Path = PROJECT_ROOT / "models"
MODULES_DIR: Path = PROJECT_ROOT / "modules"
DASHBOARD_DIR: Path = PROJECT_ROOT / "dashboard"
DATABASE_DIR: Path = PROJECT_ROOT / "database"
UTILS_DIR: Path = PROJECT_ROOT / "utils"
DATASETS_DIR: Path = PROJECT_ROOT / "datasets"
DATASET_IMAGES_DIR: Path = DATASETS_DIR / "images"
DATASET_VIDEOS_DIR: Path = DATASETS_DIR / "videos"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
PROCESSED_IMAGES_DIR: Path = OUTPUTS_DIR / "processed_images"
PROCESSED_VIDEOS_DIR: Path = OUTPUTS_DIR / "processed_videos"
REPORTS_DIR: Path = OUTPUTS_DIR / "reports"
SCREENSHOTS_DIR: Path = OUTPUTS_DIR / "screenshots"

DEFAULT_MODEL_NAME: str = "yolo11n.pt"
DEFAULT_MODEL_PATH: Path = MODELS_DIR / DEFAULT_MODEL_NAME
DEFAULT_ONNX_PATH: Path = MODELS_DIR / "yolo11n.onnx"
DEFAULT_TRACKER_CONFIG: str = "bytetrack.yaml"
DB_PATH: Path = DATABASE_DIR / "traffic.db"


def ensure_directories() -> None:
    """Create all required runtime directories if they do not exist."""
    for directory in (
        MODELS_DIR,
        DATABASE_DIR,
        DATASET_IMAGES_DIR,
        DATASET_VIDEOS_DIR,
        PROCESSED_IMAGES_DIR,
        PROCESSED_VIDEOS_DIR,
        REPORTS_DIR,
        SCREENSHOTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# COCO Vehicle Class Definitions
# ---------------------------------------------------------------------------
VEHICLE_CLASSES: Dict[int, str] = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

VEHICLE_CLASS_IDS: List[int] = list(VEHICLE_CLASSES.keys())
VEHICLE_CLASS_NAMES: List[str] = list(VEHICLE_CLASSES.values())

# BGR color palette for OpenCV drawing (distinct, high-contrast colors)
CLASS_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "Bicycle": (255, 200, 0),      # Cyan-amber
    "Car": (0, 215, 110),          # Emerald green
    "Motorcycle": (0, 165, 255),   # Vivid orange
    "Bus": (255, 110, 60),         # Royal blue
    "Truck": (60, 60, 240),        # Crimson red
}


# ---------------------------------------------------------------------------
# Hardware & CPU Optimization Settings
# ---------------------------------------------------------------------------
# AMD Ryzen AI 5 330 has 4 physical cores and 8 logical processors.
# Using physical core count (4) avoids OpenMP/MKL hyperthreading contention.
PHYSICAL_CPU_CORES: int = 4
LOGICAL_CPU_THREADS: int = os.cpu_count() or 8
DEFAULT_TORCH_THREADS: int = min(PHYSICAL_CPU_CORES, LOGICAL_CPU_THREADS)
INFERENCE_DEVICE: str = "cpu"

SUPPORTED_IMG_SIZES: Tuple[int, ...] = (416, 640)
DEFAULT_IMG_SIZE: int = 416
DEFAULT_CONF_THRESHOLD: float = 0.35
DEFAULT_IOU_THRESHOLD: float = 0.45
DEFAULT_FRAME_SKIP: int = 1  # 1 = process every frame, 2 = process every 2nd frame


# ---------------------------------------------------------------------------
# Counting, Speed & Density Defaults
# ---------------------------------------------------------------------------
DEFAULT_LINE_ORIENTATION: str = "horizontal"  # "horizontal" or "vertical"
DEFAULT_LINE_POSITION_RATIO: float = 0.55     # 55% down frame height / across width
DEFAULT_TRAJECTORY_LENGTH: int = 30

# Speed estimation smoothing & validation bounds
DEFAULT_SPEED_SMOOTHING_WINDOW: int = 5
MAX_PLAUSIBLE_SPEED_KMH: float = 180.0
MIN_TIME_DELTA_SEC: float = 0.05

# Application-specific default traffic density thresholds (unique vehicles in ROI).
# Note: These are application-specific heuristic thresholds for typical urban
# multi-lane camera views, NOT universal highway engineering standards.
DEFAULT_DENSITY_LOW_MAX: int = 5
DEFAULT_DENSITY_MEDIUM_MAX: int = 12
DEFAULT_NUM_REGIONS: int = 2


@dataclass
class SystemConfig:
    """Mutable runtime configuration passed across detection/analytics pipelines."""

    model_path: Path = DEFAULT_MODEL_PATH
    use_onnx: bool = False
    device: str = INFERENCE_DEVICE
    img_size: int = DEFAULT_IMG_SIZE
    conf_threshold: float = DEFAULT_CONF_THRESHOLD
    iou_threshold: float = DEFAULT_IOU_THRESHOLD
    frame_skip: int = DEFAULT_FRAME_SKIP
    tracker_config: str = DEFAULT_TRACKER_CONFIG
    torch_threads: int = DEFAULT_TORCH_THREADS

    # Counting line settings
    line_orientation: str = DEFAULT_LINE_ORIENTATION
    line_position_ratio: float = DEFAULT_LINE_POSITION_RATIO

    # Density settings (application-specific, not universal standards)
    density_low_max: int = DEFAULT_DENSITY_LOW_MAX
    density_medium_max: int = DEFAULT_DENSITY_MEDIUM_MAX
    num_regions: int = DEFAULT_NUM_REGIONS

    # Speed settings
    speed_smoothing_window: int = DEFAULT_SPEED_SMOOTHING_WINDOW
    target_class_ids: List[int] = field(default_factory=lambda: list(VEHICLE_CLASS_IDS))
