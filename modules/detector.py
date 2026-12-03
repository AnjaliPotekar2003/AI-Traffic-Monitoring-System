"""Module 1: Vehicle Object Detection using Ultralytics YOLO11n (CPU-optimized).

Detects COCO vehicle classes:
    1: Bicycle
    2: Car
    3: Motorcycle
    5: Bus
    7: Truck
Supports PyTorch CPU via Ultralytics as well as a standalone Microsoft-signed
ONNX Runtime CPU backend (``models/yolo11n.onnx``) so the application works
cleanly even when Windows Application Control blocks unsigned PyTorch DLLs.
"""

from __future__ import annotations

import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from config import (
    DEFAULT_CONF_THRESHOLD,
    DEFAULT_IMG_SIZE,
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_MODEL_PATH,
    DEFAULT_ONNX_PATH,
    DEFAULT_TORCH_THREADS,
    INFERENCE_DEVICE,
    MODELS_DIR,
    VEHICLE_CLASSES,
    VEHICLE_CLASS_IDS,
    ensure_directories,
)
from utils.drawing import draw_vehicle_box
from utils.performance import configure_cpu_environment


@dataclass
class Detection:
    """Single detected vehicle in an image or frame."""

    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_id: int
    class_name: str
    confidence: float
    bottom_center: Tuple[float, float]
    center: Tuple[float, float]


@dataclass
class ImageDetectionResult:
    """Complete detection output for a single image."""

    detections: List[Detection]
    total_count: int
    class_counts: Dict[str, int]
    inference_ms: float
    annotated_image: np.ndarray


def is_torch_available() -> bool:
    """Safely check whether PyTorch + Ultralytics can be imported in this environment."""
    try:
        import torch  # noqa: F401
        from ultralytics import YOLO  # noqa: F401
        return True
    except (ImportError, OSError):
        return False


class _ONNXRuntimeYOLO11:
    """Standalone ONNX Runtime CPU inference wrapper for exported YOLO11 models."""

    def __init__(self, onnx_path: Path, num_threads: int = DEFAULT_TORCH_THREADS) -> None:
        if not onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {onnx_path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, int(num_threads))
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        shape = inp.shape
        self.input_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) else DEFAULT_IMG_SIZE
        self.input_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) else DEFAULT_IMG_SIZE
        self.names: Dict[int, str] = {}

    @staticmethod
    def _letterbox(
        image: np.ndarray,
        new_shape: Tuple[int, int],
    ) -> Tuple[np.ndarray, float, Tuple[float, float]]:
        """Resize and pad image while keeping aspect ratio (YOLO letterbox)."""
        orig_h, orig_w = image.shape[:2]
        target_h, target_w = new_shape
        scale = min(target_w / orig_w, target_h / orig_h)
        unpad_w = int(round(orig_w * scale))
        unpad_h = int(round(orig_h * scale))

        dw = (target_w - unpad_w) / 2.0
        dh = (target_h - unpad_h) / 2.0

        resized = cv2.resize(image, (unpad_w, unpad_h), interpolation=cv2.INTER_LINEAR)
        top = int(round(dh - 0.1))
        bottom = int(round(dh + 0.1))
        left = int(round(dw - 0.1))
        right = int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        # Ensure exact dimensions
        if padded.shape[0] != target_h or padded.shape[1] != target_w:
            padded = cv2.resize(padded, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        return padded, scale, (dw, dh)

    def predict(
        self,
        frame: np.ndarray,
        conf_threshold: float,
        iou_threshold: float,
        target_class_ids: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run ONNX Runtime inference and return ``(xyxy, class_ids, confidences)``."""
        orig_h, orig_w = frame.shape[:2]
        padded, scale, (dw, dh) = self._letterbox(frame, (self.input_h, self.input_w))

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None, ...]  # (1, 3, H, W)

        outputs = self.session.run(None, {self.input_name: tensor})
        preds = outputs[0]
        if preds.ndim == 3:
            preds = preds[0]  # (84, N) or (N, 84)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T  # (N, 4 + num_classes)

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]

        cls_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(cls_ids)), cls_ids]

        mask = confidences >= float(conf_threshold)
        if target_class_ids:
            mask &= np.isin(cls_ids, list(target_class_ids))

        if not np.any(mask):
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=int),
                np.empty((0,), dtype=np.float32),
            )

        boxes_cxcywh = boxes_cxcywh[mask]
        cls_ids = cls_ids[mask]
        confidences = confidences[mask]

        # Convert cx, cy, w, h -> x1, y1, w, h for cv2.dnn.NMSBoxes
        x1 = (boxes_cxcywh[:, 0] - boxes_cxcywh[:, 2] * 0.5 - dw) / scale
        y1 = (boxes_cxcywh[:, 1] - boxes_cxcywh[:, 3] * 0.5 - dh) / scale
        w = boxes_cxcywh[:, 2] / scale
        h = boxes_cxcywh[:, 3] / scale

        x1 = np.clip(x1, 0, orig_w - 1)
        y1 = np.clip(y1, 0, orig_h - 1)
        x2 = np.clip(x1 + w, 0, orig_w - 1)
        y2 = np.clip(y1 + h, 0, orig_h - 1)

        nms_boxes = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            confidences.tolist(),
            float(conf_threshold),
            float(iou_threshold),
        )
        if len(indices) == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=int),
                np.empty((0,), dtype=np.float32),
            )

        keep = np.array(indices).flatten()
        xyxy = np.stack([x1[keep], y1[keep], x2[keep], y2[keep]], axis=1).astype(np.float32)
        return xyxy, cls_ids[keep].astype(int), confidences[keep].astype(np.float32)


class VehicleDetector:
    """CPU-optimized YOLO11n vehicle detector (Ultralytics PyTorch or ONNX Runtime)."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        iou_threshold: float = DEFAULT_IOU_THRESHOLD,
        img_size: int = DEFAULT_IMG_SIZE,
        target_class_ids: Optional[Sequence[int]] = None,
        torch_threads: int = DEFAULT_TORCH_THREADS,
        custom_class_names: Optional[Dict[int, str]] = None,
    ) -> None:
        ensure_directories()
        configure_cpu_environment(torch_threads)

        self.model_path = Path(model_path)
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.img_size = int(img_size)
        self.torch_threads = int(torch_threads)
        self.device = INFERENCE_DEVICE
        self.target_class_ids: List[int] = (
            list(target_class_ids) if target_class_ids is not None else list(VEHICLE_CLASS_IDS)
        )
        self.class_map: Dict[int, str] = (
            dict(custom_class_names) if custom_class_names is not None else dict(VEHICLE_CLASSES)
        )

        self.backend_name: str = "ultralytics-cpu"
        self.fallback_notice: Optional[str] = None
        self.onnx_backend: Optional[_ONNXRuntimeYOLO11] = None
        self.model: Any = None
        self._init_backend()

    def _init_backend(self) -> None:
        # Direct ONNX Runtime path: avoids importing PyTorch completely
        if self.model_path.suffix.lower() == ".onnx":
            self.onnx_backend = _ONNXRuntimeYOLO11(self.model_path, num_threads=self.torch_threads)
            self.backend_name = "onnxruntime-cpu"
            return

        # Try PyTorch / Ultralytics lazily; fall back to ONNX Runtime if blocked by OS policy
        try:
            from ultralytics import YOLO

            self.model = self._load_ultralytics_model(self.model_path, YOLO)
            self.backend_name = "ultralytics-cpu"
        except (ImportError, OSError) as exc:
            if DEFAULT_ONNX_PATH.exists():
                self.onnx_backend = _ONNXRuntimeYOLO11(
                    DEFAULT_ONNX_PATH, num_threads=self.torch_threads
                )
                self.model_path = DEFAULT_ONNX_PATH
                self.backend_name = "onnxruntime-cpu"
                self.fallback_notice = (
                    f"PyTorch DLL load was blocked ({exc}); switched automatically to "
                    f"ONNX Runtime CPU ({DEFAULT_ONNX_PATH.name})."
                )
            else:
                raise RuntimeError(
                    f"Unable to load PyTorch backend ({exc}) and fallback ONNX model "
                    f"was not found at {DEFAULT_ONNX_PATH}."
                ) from exc

    @staticmethod
    def _load_ultralytics_model(model_path: Path, yolo_cls: Any) -> Any:
        """Load YOLO weights, automatically downloading yolo11n.pt into models/ if missing."""
        resolved = Path(model_path)
        if resolved.exists():
            return yolo_cls(str(resolved), task="detect")

        if resolved.suffix == ".pt":
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            model_name = resolved.name
            temp_cwd_candidate = Path.cwd() / model_name
            model = yolo_cls(model_name, task="detect")
            if temp_cwd_candidate.exists() and temp_cwd_candidate.resolve() != resolved.resolve():
                shutil.move(str(temp_cwd_candidate), str(resolved))
                return yolo_cls(str(resolved), task="detect")
            return model

        raise FileNotFoundError(f"Model file not found: {resolved}")

    def update_parameters(
        self,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
        img_size: Optional[int] = None,
        target_class_ids: Optional[Sequence[int]] = None,
    ) -> None:
        """Update inference thresholds dynamically without reloading the model."""
        if conf_threshold is not None:
            self.conf_threshold = float(conf_threshold)
        if iou_threshold is not None:
            self.iou_threshold = float(iou_threshold)
        if img_size is not None:
            self.img_size = int(img_size)
        if target_class_ids is not None:
            self.target_class_ids = list(target_class_ids)

    def _resolve_class_name(self, cls_id: int) -> str:
        if cls_id in self.class_map:
            return self.class_map[cls_id]
        model_names = getattr(self.model, "names", {}) if self.model is not None else {}
        if isinstance(model_names, dict) and cls_id in model_names:
            return str(model_names[cls_id]).title()
        return f"Class_{cls_id}"

    def detect_raw(
        self,
        frame: np.ndarray,
        conf_override: Optional[float] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Run raw detection and return ``(xyxy, cls_ids, confidences, inference_ms)``."""
        if frame is None or frame.size == 0:
            raise ValueError("Cannot run detection on an empty frame.")

        conf_val = float(conf_override) if conf_override is not None else self.conf_threshold
        t0 = time.perf_counter()

        if self.onnx_backend is not None:
            xyxy, cls_arr, conf_arr = self.onnx_backend.predict(
                frame,
                conf_threshold=conf_val,
                iou_threshold=self.iou_threshold,
                target_class_ids=self.target_class_ids,
            )
        else:
            results = self.model.predict(
                source=frame,
                conf=conf_val,
                iou=self.iou_threshold,
                imgsz=self.img_size,
                classes=self.target_class_ids if self.target_class_ids else None,
                device=self.device,
                verbose=False,
            )
            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy = boxes.xyxy.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                conf_arr = boxes.conf.cpu().numpy()
            else:
                xyxy = np.empty((0, 4), dtype=np.float32)
                cls_arr = np.empty((0,), dtype=int)
                conf_arr = np.empty((0,), dtype=np.float32)

        inference_ms = (time.perf_counter() - t0) * 1000.0
        return xyxy, cls_arr, conf_arr, inference_ms

    def detect_frame(
        self,
        frame: np.ndarray,
        annotate: bool = True,
    ) -> ImageDetectionResult:
        """Run CPU vehicle detection on a single BGR image/frame."""
        xyxy_arr, cls_arr, conf_arr, inference_ms = self.detect_raw(frame)

        detections: List[Detection] = []
        class_counts: Dict[str, int] = {
            self._resolve_class_name(cid): 0 for cid in self.target_class_ids
        }
        annotated = frame.copy() if annotate else frame

        for box, cls_id, conf in zip(xyxy_arr, cls_arr, conf_arr):
            if self.target_class_ids and cls_id not in self.target_class_ids:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            cls_name = self._resolve_class_name(int(cls_id))
            conf_val = float(conf)
            bc = ((x1 + x2) * 0.5, float(y2))
            center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)

            det = Detection(
                bbox=(x1, y1, x2, y2),
                class_id=int(cls_id),
                class_name=cls_name,
                confidence=conf_val,
                bottom_center=bc,
                center=center,
            )
            detections.append(det)
            class_counts[cls_name] = class_counts.get(cls_name, 0) + 1

            if annotate:
                draw_vehicle_box(
                    annotated,
                    bbox=(x1, y1, x2, y2),
                    class_name=cls_name,
                    confidence=conf_val,
                )

        if annotate:
            cv2.putText(
                annotated,
                f"Total Vehicles: {len(detections)}",
                (14, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 225, 255),
                2,
                cv2.LINE_AA,
            )

        return ImageDetectionResult(
            detections=detections,
            total_count=len(detections),
            class_counts=class_counts,
            inference_ms=round(inference_ms, 2),
            annotated_image=annotated,
        )

    def detect_image_file(
        self,
        image_path: str | Path,
        output_path: Optional[str | Path] = None,
    ) -> ImageDetectionResult:
        """Load an image from disk, run detection, and optionally save annotated output."""
        img = cv2.imread(str(image_path))
        if img is None:
            raise IOError(f"Unable to load image: {image_path}")

        result = self.detect_frame(img, annotate=True)
        if output_path is not None:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(out), result.annotated_image)
        return result


# Process-level detector cache so we never load duplicate YOLO weights into RAM
_DETECTOR_CACHE: Dict[Tuple[str, int], VehicleDetector] = {}


def get_cached_detector(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    torch_threads: int = DEFAULT_TORCH_THREADS,
    conf_threshold: float = DEFAULT_CONF_THRESHOLD,
    img_size: int = DEFAULT_IMG_SIZE,
) -> VehicleDetector:
    """Return a shared VehicleDetector instance keyed by model path and thread count."""
    key = (str(Path(model_path).resolve()), int(torch_threads))
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = VehicleDetector(
            model_path=model_path,
            conf_threshold=conf_threshold,
            img_size=img_size,
            torch_threads=torch_threads,
        )
    else:
        _DETECTOR_CACHE[key].update_parameters(
            conf_threshold=conf_threshold,
            img_size=img_size,
        )
    return _DETECTOR_CACHE[key]
