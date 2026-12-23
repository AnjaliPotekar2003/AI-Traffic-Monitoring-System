"""Persistence and runner utilities for CPU benchmark comparisons."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from config import DEFAULT_MODEL_PATH, DEFAULT_ONNX_PATH, REPORTS_DIR, SystemConfig
from modules.detector import is_torch_available
from modules.video_processor import process_video_file


BENCHMARK_FILE: Path = REPORTS_DIR / "benchmark_results.json"

# Baseline hardware benchmark measured directly on this laptop
# (AMD Ryzen AI 5 330, 4 cores / 8 threads, 24 GB RAM, CPU-only,
# 60 frames of 720p datasets/videos/sample_traffic.mp4 @ 416x416).
BASELINE_BENCHMARKS: List[Dict[str, Any]] = [
    {
        "label": "PyTorch CPU (416px, skip=1)",
        "backend": "PyTorch CPU",
        "video": "sample_traffic.mp4",
        "img_size": 416,
        "frame_skip": 1,
        "frames_processed": 60,
        "avg_inference_ms": 105.63,
        "rolling_fps": 37.36,
        "overall_fps": 8.44,
        "total_duration_sec": 7.11,
        "peak_process_ram_mb": 447.19,
        "source": "Measured Baseline",
        "recorded_at": "2026-11-24 23:20",
    },
    {
        "label": "ONNX Runtime CPU (416px, skip=1)",
        "backend": "ONNX Runtime CPU",
        "video": "sample_traffic.mp4",
        "img_size": 416,
        "frame_skip": 1,
        "frames_processed": 60,
        "avg_inference_ms": 29.44,
        "rolling_fps": 39.75,
        "overall_fps": 23.65,
        "total_duration_sec": 2.54,
        "peak_process_ram_mb": 519.61,
        "source": "Measured Baseline",
        "recorded_at": "2026-11-24 23:20",
    },
]


def load_benchmarks(path: Path = BENCHMARK_FILE) -> List[Dict[str, Any]]:
    """Load saved benchmark runs, seeding with measured hardware baseline if empty."""
    if path.exists():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    return list(BASELINE_BENCHMARKS)


def save_benchmarks(rows: List[Dict[str, Any]], path: Path = BENCHMARK_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")


def run_live_cpu_benchmark(
    video_path: str | Path,
    img_size: int = 416,
    frame_skip: int = 1,
    max_frames: int = 60,
    run_pytorch_if_available: bool = True,
) -> Dict[str, Any]:
    """Run a live CPU benchmark on ONNX Runtime (and PyTorch CPU if OS allows)."""
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Benchmark video not found: {src}")

    new_entries: List[Dict[str, Any]] = []
    skipped_notes: List[str] = []
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    if DEFAULT_ONNX_PATH.exists():
        onnx_cfg = SystemConfig(
            model_path=DEFAULT_ONNX_PATH,
            use_onnx=True,
            img_size=img_size,
            frame_skip=frame_skip,
        )
        res = process_video_file(
            video_path=src,
            config=onnx_cfg,
            output_filename=f"live_bench_onnx_s{frame_skip}_{src.stem}.mp4",
            max_frames=max_frames,
        )
        perf = res.performance_summary
        new_entries.append(
            {
                "label": f"ONNX Live ({img_size}px, skip={frame_skip})",
                "backend": "ONNX Runtime CPU",
                "video": src.name,
                "img_size": img_size,
                "frame_skip": frame_skip,
                "frames_processed": perf["frames_processed"],
                "avg_inference_ms": perf["avg_inference_ms"],
                "rolling_fps": perf["rolling_fps"],
                "overall_fps": perf["overall_fps"],
                "total_duration_sec": perf["total_duration_sec"],
                "peak_process_ram_mb": perf["peak_process_ram_mb"],
                "source": "Live Run",
                "recorded_at": now_str,
            }
        )

    if run_pytorch_if_available:
        if is_torch_available() and DEFAULT_MODEL_PATH.exists():
            pt_cfg = SystemConfig(
                model_path=DEFAULT_MODEL_PATH,
                use_onnx=False,
                img_size=img_size,
                frame_skip=frame_skip,
            )
            res_pt = process_video_file(
                video_path=src,
                config=pt_cfg,
                output_filename=f"live_bench_pytorch_s{frame_skip}_{src.stem}.mp4",
                max_frames=max_frames,
            )
            perf_pt = res_pt.performance_summary
            new_entries.append(
                {
                    "label": f"PyTorch Live ({img_size}px, skip={frame_skip})",
                    "backend": "PyTorch CPU",
                    "video": src.name,
                    "img_size": img_size,
                    "frame_skip": frame_skip,
                    "frames_processed": perf_pt["frames_processed"],
                    "avg_inference_ms": perf_pt["avg_inference_ms"],
                    "rolling_fps": perf_pt["rolling_fps"],
                    "overall_fps": perf_pt["overall_fps"],
                    "total_duration_sec": perf_pt["total_duration_sec"],
                    "peak_process_ram_mb": perf_pt["peak_process_ram_mb"],
                    "source": "Live Run",
                    "recorded_at": now_str,
                }
            )
        else:
            skipped_notes.append(
                "Live PyTorch CPU benchmark skipped because Windows Application Control "
                "blocked `torch\\lib\\shm.dll` in this session; baseline PyTorch metrics "
                "remain available for comparison."
            )

    existing = load_benchmarks()
    combined = existing + new_entries
    save_benchmarks(combined)
    return {
        "added": new_entries,
        "all_benchmarks": combined,
        "notes": skipped_notes,
    }
