"""CPU optimization, telemetry, and performance evaluation utilities."""

from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, Optional

import cv2
import psutil

from config import DEFAULT_TORCH_THREADS


def configure_cpu_environment(num_threads: int = DEFAULT_TORCH_THREADS) -> Dict[str, Any]:
    """Apply CPU-only PyTorch and OpenCV threading settings.

    Matching ``torch.set_num_threads`` to physical CPU cores (4 on Ryzen AI 5 330)
    reduces thread-pool contention compared to using all hyperthreads.
    """
    safe_threads = max(1, int(num_threads))
    os.environ["OMP_NUM_THREADS"] = str(safe_threads)
    os.environ["MKL_NUM_THREADS"] = str(safe_threads)
    cv2.setNumThreads(safe_threads)

    torch_threads = 0
    cuda_available = False
    try:
        import torch

        torch.set_num_threads(safe_threads)
        try:
            torch.set_num_interop_threads(max(1, min(2, safe_threads // 2)))
        except RuntimeError:
            # Interop threads can only be configured once per Python process.
            pass
        torch_threads = torch.get_num_threads()
        cuda_available = torch.cuda.is_available()
    except (ImportError, OSError):
        # Gracefully continue in ONNX Runtime CPU mode if torch DLLs are blocked.
        pass

    return {
        "torch_num_threads": torch_threads,
        "cv2_num_threads": cv2.getNumThreads(),
        "cuda_available": cuda_available,
    }


def get_system_resource_usage() -> Dict[str, float]:
    """Return current process RAM (MB), system RAM %, and CPU utilization %."""
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    vm = psutil.virtual_memory()
    return {
        "process_ram_mb": round(mem_info.rss / (1024 * 1024), 2),
        "system_ram_percent": round(float(vm.percent), 1),
        "system_ram_available_gb": round(vm.available / (1024 ** 3), 2),
        "cpu_percent": round(float(psutil.cpu_percent(interval=None)), 1),
    }


@dataclass
class PerformanceMonitor:
    """Tracks real-time inference latency, end-to-end processing FPS, and RAM."""

    window_size: int = 30
    _inference_times_ms: Deque[float] = field(default_factory=lambda: deque(maxlen=30))
    _frame_times_sec: Deque[float] = field(default_factory=lambda: deque(maxlen=30))
    _total_frames: int = 0
    _total_inference_ms: float = 0.0
    _start_time: Optional[float] = None
    _end_time: Optional[float] = None
    _peak_ram_mb: float = 0.0

    def __post_init__(self) -> None:
        self._inference_times_ms = deque(maxlen=self.window_size)
        self._frame_times_sec = deque(maxlen=self.window_size)

    def start(self) -> None:
        self._start_time = time.perf_counter()
        self._end_time = None
        # Prime psutil cpu_percent baseline
        psutil.cpu_percent(interval=None)

    def stop(self) -> None:
        self._end_time = time.perf_counter()

    def record_frame(self, inference_ms: float, frame_total_sec: float) -> None:
        self._total_frames += 1
        self._total_inference_ms += inference_ms
        self._inference_times_ms.append(inference_ms)
        if frame_total_sec > 0:
            self._frame_times_sec.append(frame_total_sec)
        ram_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        if ram_mb > self._peak_ram_mb:
            self._peak_ram_mb = ram_mb

    @property
    def rolling_fps(self) -> float:
        if not self._frame_times_sec:
            return 0.0
        avg_sec = sum(self._frame_times_sec) / len(self._frame_times_sec)
        return 1.0 / avg_sec if avg_sec > 0 else 0.0

    @property
    def average_inference_ms(self) -> float:
        if self._total_frames == 0:
            return 0.0
        return self._total_inference_ms / self._total_frames

    @property
    def total_duration_sec(self) -> float:
        if self._start_time is None:
            return 0.0
        end = self._end_time if self._end_time is not None else time.perf_counter()
        return max(0.0, end - self._start_time)

    @property
    def overall_fps(self) -> float:
        dur = self.total_duration_sec
        return self._total_frames / dur if dur > 0 else 0.0

    def summary(self) -> Dict[str, Any]:
        sys_usage = get_system_resource_usage()
        return {
            "frames_processed": self._total_frames,
            "avg_inference_ms": round(self.average_inference_ms, 2),
            "rolling_fps": round(self.rolling_fps, 2),
            "overall_fps": round(self.overall_fps, 2),
            "total_duration_sec": round(self.total_duration_sec, 2),
            "peak_process_ram_mb": round(self._peak_ram_mb, 2),
            "cpu_percent": sys_usage["cpu_percent"],
            "system_ram_percent": sys_usage["system_ram_percent"],
        }


def compute_counting_accuracy(predicted_count: int, ground_truth_count: int) -> Dict[str, Any]:
    """Compute vehicle counting accuracy against manually verified counts."""
    if ground_truth_count <= 0:
        return {
            "available": False,
            "reason": "Ground-truth manual count must be > 0 to compute counting accuracy.",
        }
    abs_error = abs(predicted_count - ground_truth_count)
    accuracy_pct = max(0.0, (1.0 - (abs_error / ground_truth_count)) * 100.0)
    return {
        "available": True,
        "predicted_count": predicted_count,
        "ground_truth_count": ground_truth_count,
        "absolute_error": abs_error,
        "counting_accuracy_percent": round(accuracy_pct, 2),
    }


def evaluate_detection_metrics(
    model_path: str | Path,
    data_yaml_path: Optional[str | Path] = None,
    img_size: int = 416,
) -> Dict[str, Any]:
    """Evaluate Precision, Recall, mAP50, and mAP50-95 on an annotated dataset.

    If ``data_yaml_path`` is missing or does not exist, clearly explains that
    these metrics cannot be calculated reliably without ground-truth annotations.
    """
    if not data_yaml_path or not Path(data_yaml_path).exists():
        return {
            "available": False,
            "precision": None,
            "recall": None,
            "map50": None,
            "map50_95": None,
            "message": (
                "Annotated ground-truth dataset YAML not provided or not found. "
                "Precision, Recall, mAP50, and mAP50-95 cannot be calculated reliably "
                "without ground-truth bounding-box labels."
            ),
        }

    try:
        from ultralytics import YOLO

        model = YOLO(str(model_path))
        metrics = model.val(data=str(data_yaml_path), imgsz=img_size, device="cpu", verbose=False)
        box = metrics.box
        return {
            "available": True,
            "precision": round(float(box.mp), 4),
            "recall": round(float(box.mr), 4),
            "map50": round(float(box.map50), 4),
            "map50_95": round(float(box.map), 4),
            "message": "Evaluated against annotated ground-truth dataset.",
        }
    except (ImportError, OSError) as exc:
        return {
            "available": False,
            "precision": None,
            "recall": None,
            "map50": None,
            "map50_95": None,
            "message": f"Ultralytics/PyTorch evaluation unavailable in this environment: {exc}",
        }
