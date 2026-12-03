"""CLI entry point for batch video processing, image detection, and CPU/ONNX benchmarking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IMG_SIZE,
    DEFAULT_MODEL_PATH,
    DEFAULT_ONNX_PATH,
    PROCESSED_IMAGES_DIR,
    SystemConfig,
    ensure_directories,
)
from modules.detector import VehicleDetector
from modules.video_processor import process_video_file
from utils.performance import get_system_resource_usage


def benchmark_pytorch_vs_onnx(
    video_path: str | Path,
    img_size: int = 416,
    max_frames: int = 60,
) -> dict:
    """Benchmark PyTorch CPU vs ONNX Runtime CPU on the exact same video and settings."""
    ensure_directories()
    src = Path(video_path)
    if not src.exists():
        raise FileNotFoundError(f"Benchmark video not found: {src}")

    # 1. Run PyTorch CPU benchmark
    pt_cfg = SystemConfig(model_path=DEFAULT_MODEL_PATH, img_size=img_size, frame_skip=1)
    pt_res = process_video_file(
        video_path=src,
        config=pt_cfg,
        output_filename=f"bench_pytorch_{src.stem}.mp4",
        max_frames=max_frames,
    )

    # 2. Export ONNX if not already present
    if not DEFAULT_ONNX_PATH.exists():
        det = VehicleDetector(model_path=DEFAULT_MODEL_PATH, img_size=img_size)
        exported = det.model.export(format="onnx", imgsz=img_size, simplify=True, dynamic=False)
        exported_path = Path(str(exported))
        if exported_path.exists() and exported_path.resolve() != DEFAULT_ONNX_PATH.resolve():
            exported_path.replace(DEFAULT_ONNX_PATH)

    # 3. Run ONNX Runtime CPU benchmark
    onnx_cfg = SystemConfig(model_path=DEFAULT_ONNX_PATH, img_size=img_size, frame_skip=1)
    onnx_res = process_video_file(
        video_path=src,
        config=onnx_cfg,
        output_filename=f"bench_onnx_{src.stem}.mp4",
        max_frames=max_frames,
    )

    return {
        "video": src.name,
        "frames_benchmarked": max_frames,
        "img_size": img_size,
        "pytorch_cpu": pt_res.performance_summary,
        "onnx_runtime_cpu": onnx_res.performance_summary,
        "system_resources": get_system_resource_usage(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-Based Intelligent Traffic Monitoring CLI"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    img_p = sub.add_parser("image", help="Run vehicle detection on an image")
    img_p.add_argument("--input", required=True, help="Input image path")
    img_p.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD)
    img_p.add_argument("--imgsz", type=int, default=DEFAULT_IMG_SIZE)

    vid_p = sub.add_parser("video", help="Run full tracking/counting/density pipeline on a video")
    vid_p.add_argument("--input", required=True, help="Input video path")
    vid_p.add_argument("--conf", type=float, default=DEFAULT_CONF_THRESHOLD)
    vid_p.add_argument("--imgsz", type=int, default=DEFAULT_IMG_SIZE)
    vid_p.add_argument("--skip", type=int, default=1)
    vid_p.add_argument("--max-frames", type=int, default=None)

    bench_p = sub.add_parser("benchmark", help="Benchmark PyTorch CPU vs ONNX Runtime CPU")
    bench_p.add_argument("--input", required=True, help="Input video path")
    bench_p.add_argument("--imgsz", type=int, default=416)
    bench_p.add_argument("--max-frames", type=int, default=60)

    args = parser.parse_args()
    ensure_directories()

    if args.command == "image":
        det = VehicleDetector(conf_threshold=args.conf, img_size=args.imgsz)
        in_path = Path(args.input)
        out_path = PROCESSED_IMAGES_DIR / f"annotated_{in_path.name}"
        res = det.detect_image_file(in_path, output_path=out_path)
        print(
            json.dumps(
                {
                    "total_vehicles": res.total_count,
                    "class_counts": res.class_counts,
                    "inference_ms": res.inference_ms,
                    "output_path": str(out_path),
                },
                indent=2,
            )
        )
    elif args.command == "video":
        cfg = SystemConfig(conf_threshold=args.conf, img_size=args.imgsz, frame_skip=args.skip)
        res = process_video_file(args.input, config=cfg, max_frames=args.max_frames)
        print(
            json.dumps(
                {
                    "session_id": res.session_id,
                    "output_video": res.output_video_path,
                    "counting_summary": res.counting_summary,
                    "speed_summary": res.speed_summary,
                    "density_summary": res.density_summary,
                    "performance_summary": res.performance_summary,
                },
                indent=2,
            )
        )
    elif args.command == "benchmark":
        report = benchmark_pytorch_vs_onnx(
            args.input, img_size=args.imgsz, max_frames=args.max_frames
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
