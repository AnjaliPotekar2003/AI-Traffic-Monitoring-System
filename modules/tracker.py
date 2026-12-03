"""Module 2: Multiple Vehicle Tracking using ByteTrack.

Uses Ultralytics' built-in ``bytetrack.yaml`` tracker when the PyTorch/Ultralytics
backend is active, and seamlessly switches to a pure NumPy + ``lap`` two-stage
ByteTrack implementation when running on the standalone ONNX Runtime CPU backend.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import lap
import numpy as np

from config import DEFAULT_TORCH_THREADS, DEFAULT_TRACKER_CONFIG, DEFAULT_TRAJECTORY_LENGTH
from modules.detector import VehicleDetector


@dataclass
class TrackedVehicle:
    """Represents a single tracked vehicle in the current frame."""

    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    bottom_center: Tuple[float, float]
    prev_center: Optional[Tuple[float, float]]
    prev_bottom_center: Optional[Tuple[float, float]]
    trajectory: List[Tuple[float, float]] = field(default_factory=list)


@dataclass
class _TrackMemory:
    """Internal rolling state for an active or temporarily occluded track."""

    last_seen_frame: int
    class_id: int
    class_name: str
    last_center: Tuple[float, float]
    last_bottom_center: Tuple[float, float]
    trajectory: Deque[Tuple[float, float]]


@dataclass
class _ByteTracklet:
    """Lightweight state for pure-NumPy/lap ByteTrack association."""

    track_id: int
    bbox: np.ndarray  # [x1, y1, x2, y2]
    velocity: np.ndarray  # [dx, dy, dw, dh]
    class_id: int
    confidence: float
    last_frame: int
    hits: int = 1

    def predict_bbox(self) -> np.ndarray:
        cx = (self.bbox[0] + self.bbox[2]) * 0.5 + self.velocity[0]
        cy = (self.bbox[1] + self.bbox[3]) * 0.5 + self.velocity[1]
        w = max(4.0, (self.bbox[2] - self.bbox[0]) + self.velocity[2])
        h = max(4.0, (self.bbox[3] - self.bbox[1]) + self.velocity[3])
        return np.array([cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32)

    def update(self, new_bbox: np.ndarray, cls_id: int, conf: float, frame_idx: int) -> None:
        old_cx = (self.bbox[0] + self.bbox[2]) * 0.5
        old_cy = (self.bbox[1] + self.bbox[3]) * 0.5
        old_w = self.bbox[2] - self.bbox[0]
        old_h = self.bbox[3] - self.bbox[1]

        new_cx = (new_bbox[0] + new_bbox[2]) * 0.5
        new_cy = (new_bbox[1] + new_bbox[3]) * 0.5
        new_w = new_bbox[2] - new_bbox[0]
        new_h = new_bbox[3] - new_bbox[1]

        dt = max(1, frame_idx - self.last_frame)
        inst_vel = np.array(
            [(new_cx - old_cx) / dt, (new_cy - old_cy) / dt, (new_w - old_w) / dt, (new_h - old_h) / dt],
            dtype=np.float32,
        )
        # Exponential smoothing of velocity for occlusion stability
        self.velocity = 0.6 * self.velocity + 0.4 * inst_vel
        self.bbox = new_bbox.astype(np.float32)
        self.class_id = int(cls_id)
        self.confidence = float(conf)
        self.last_frame = frame_idx
        self.hits += 1


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]

    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = np.maximum(1e-6, area_a + area_b - inter)
    return (inter / union).astype(np.float32)


def _linear_assignment(cost_matrix: np.ndarray, thresh: float) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Solve rectangular linear assignment via ``lap.lapjv``."""
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))

    _, x, y = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=thresh)
    matches: List[Tuple[int, int]] = []
    unmatched_a: List[int] = []
    for row_idx, col_idx in enumerate(x):
        if col_idx >= 0:
            matches.append((row_idx, int(col_idx)))
        else:
            unmatched_a.append(row_idx)
    unmatched_b = [col_idx for col_idx, row_idx in enumerate(y) if row_idx < 0]
    return matches, unmatched_a, unmatched_b


class _PureByteTrack:
    """Two-stage ByteTrack MOT implementation (high-conf + low-conf association)."""

    def __init__(
        self,
        high_thresh: float = 0.35,
        low_thresh: float = 0.10,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self._next_id = 1
        self._tracklets: List[_ByteTracklet] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracklets.clear()

    def update(
        self,
        xyxy: np.ndarray,
        cls_ids: np.ndarray,
        confidences: np.ndarray,
        frame_idx: int,
    ) -> List[Tuple[np.ndarray, int, float, int]]:
        """Associate detections and return ``[(bbox, cls_id, conf, track_id), ...]``."""
        high_mask = confidences >= self.high_thresh
        low_mask = (confidences >= self.low_thresh) & (~high_mask)

        high_boxes, high_cls, high_conf = xyxy[high_mask], cls_ids[high_mask], confidences[high_mask]
        low_boxes, low_cls, low_conf = xyxy[low_mask], cls_ids[low_mask], confidences[low_mask]

        predicted = (
            np.stack([t.predict_bbox() for t in self._tracklets], axis=0)
            if self._tracklets
            else np.empty((0, 4), dtype=np.float32)
        )

        # Stage 1: match existing tracklets with high-confidence detections
        iou_1 = _iou_matrix(predicted, high_boxes)
        matches_1, unmatched_trks, unmatched_high = _linear_assignment(
            1.0 - iou_1, thresh=self.match_thresh
        )
        matched_outputs: List[Tuple[np.ndarray, int, float, int]] = []
        for t_idx, d_idx in matches_1:
            trk = self._tracklets[t_idx]
            trk.update(high_boxes[d_idx], int(high_cls[d_idx]), float(high_conf[d_idx]), frame_idx)
            matched_outputs.append((trk.bbox, trk.class_id, trk.confidence, trk.track_id))

        # Stage 2: match remaining tracklets with low-confidence detections (occlusion recovery)
        rem_trks = [self._tracklets[i] for i in unmatched_trks]
        if rem_trks and len(low_boxes) > 0:
            rem_pred = np.stack([t.predict_bbox() for t in rem_trks], axis=0)
            iou_2 = _iou_matrix(rem_pred, low_boxes)
            matches_2, _, _ = _linear_assignment(1.0 - iou_2, thresh=0.5)
            for rt_idx, d_idx in matches_2:
                trk = rem_trks[rt_idx]
                trk.update(low_boxes[d_idx], int(low_cls[d_idx]), float(low_conf[d_idx]), frame_idx)
                matched_outputs.append((trk.bbox, trk.class_id, trk.confidence, trk.track_id))

        # Initialize new tracklets for unmatched high-confidence detections
        for d_idx in unmatched_high:
            new_trk = _ByteTracklet(
                track_id=self._next_id,
                bbox=high_boxes[d_idx].astype(np.float32),
                velocity=np.zeros(4, dtype=np.float32),
                class_id=int(high_cls[d_idx]),
                confidence=float(high_conf[d_idx]),
                last_frame=frame_idx,
            )
            self._next_id += 1
            self._tracklets.append(new_trk)
            matched_outputs.append((new_trk.bbox, new_trk.class_id, new_trk.confidence, new_trk.track_id))

        # Prune expired tracklets
        self._tracklets = [
            t for t in self._tracklets if (frame_idx - t.last_frame) <= self.track_buffer
        ]
        return matched_outputs


class VehicleTracker:
    """ByteTrack wrapper built around a shared ``VehicleDetector`` instance."""

    def __init__(
        self,
        detector: Optional[VehicleDetector] = None,
        tracker_config: str = DEFAULT_TRACKER_CONFIG,
        trajectory_length: int = DEFAULT_TRAJECTORY_LENGTH,
        max_lost_frames: int = 90,
    ) -> None:
        self.detector = detector if detector is not None else VehicleDetector(
            torch_threads=DEFAULT_TORCH_THREADS
        )
        self.tracker_config = tracker_config
        self.trajectory_length = max(2, int(trajectory_length))
        self.max_lost_frames = max(10, int(max_lost_frames))

        self._frame_index: int = 0
        self._tracks: Dict[int, _TrackMemory] = {}
        self._seen_track_ids: set[int] = set()
        self._pure_bytetrack = _PureByteTrack(
            high_thresh=self.detector.conf_threshold,
            low_thresh=0.10,
            track_buffer=min(60, self.max_lost_frames),
        )

    def reset(self) -> None:
        """Reset tracker state and Ultralytics predictor history for a new video."""
        self._frame_index = 0
        self._tracks.clear()
        self._seen_track_ids.clear()
        self._pure_bytetrack.reset()
        if self.detector.model is not None:
            predictor = getattr(self.detector.model, "predictor", None)
            if predictor is not None and hasattr(predictor, "trackers"):
                predictor.trackers = []

    @property
    def unique_track_count(self) -> int:
        """Total number of unique vehicle IDs observed during this session."""
        return len(self._seen_track_ids)

    def _record_tracked_item(
        self,
        box: np.ndarray,
        cls_id: int,
        conf: float,
        track_id: int,
    ) -> TrackedVehicle:
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        center = ((x1 + x2) * 0.5, (y1 + y2) * 0.5)
        bottom_center = ((x1 + x2) * 0.5, float(y2))
        cls_name = self.detector._resolve_class_name(int(cls_id))

        self._seen_track_ids.add(track_id)

        if track_id in self._tracks:
            mem = self._tracks[track_id]
            prev_center = mem.last_center
            prev_bc = mem.last_bottom_center
            mem.last_seen_frame = self._frame_index
            mem.last_center = center
            mem.last_bottom_center = bottom_center
            mem.trajectory.append(bottom_center)
        else:
            prev_center = None
            prev_bc = None
            traj: Deque[Tuple[float, float]] = deque(maxlen=self.trajectory_length)
            traj.append(bottom_center)
            mem = _TrackMemory(
                last_seen_frame=self._frame_index,
                class_id=int(cls_id),
                class_name=cls_name,
                last_center=center,
                last_bottom_center=bottom_center,
                trajectory=traj,
            )
            self._tracks[track_id] = mem

        return TrackedVehicle(
            track_id=track_id,
            class_id=int(cls_id),
            class_name=cls_name,
            confidence=float(conf),
            bbox=(x1, y1, x2, y2),
            center=center,
            bottom_center=bottom_center,
            prev_center=prev_center,
            prev_bottom_center=prev_bc,
            trajectory=list(mem.trajectory),
        )

    def update(self, frame: np.ndarray) -> Tuple[List[TrackedVehicle], float]:
        """Run YOLO + ByteTrack on the next sequential video frame.

        Returns ``(tracked_vehicles, inference_ms)``.
        """
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame passed to VehicleTracker.update.")

        self._frame_index += 1
        tracked_vehicles: List[TrackedVehicle] = []

        if self.detector.onnx_backend is not None:
            self._pure_bytetrack.high_thresh = self.detector.conf_threshold
            low_floor = min(0.10, self.detector.conf_threshold)
            xyxy, cls_arr, conf_arr, inference_ms = self.detector.detect_raw(
                frame, conf_override=low_floor
            )
            matched = self._pure_bytetrack.update(
                xyxy=xyxy,
                cls_ids=cls_arr,
                confidences=conf_arr,
                frame_idx=self._frame_index,
            )
            for box, cls_id, conf, tid in matched:
                tracked_vehicles.append(self._record_tracked_item(box, cls_id, conf, tid))
        else:
            t0 = time.perf_counter()
            results = self.detector.model.track(
                source=frame,
                persist=True,
                tracker=self.tracker_config,
                conf=self.detector.conf_threshold,
                iou=self.detector.iou_threshold,
                imgsz=self.detector.img_size,
                classes=self.detector.target_class_ids if self.detector.target_class_ids else None,
                device=self.detector.device,
                verbose=False,
            )
            inference_ms = (time.perf_counter() - t0) * 1000.0

            if results and results[0].boxes is not None:
                boxes = results[0].boxes
                xyxy_arr = boxes.xyxy.cpu().numpy()
                cls_arr = boxes.cls.cpu().numpy().astype(int)
                conf_arr = boxes.conf.cpu().numpy()
                ids_arr = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None

                if ids_arr is not None:
                    for box, cls_id, conf, tid in zip(xyxy_arr, cls_arr, conf_arr, ids_arr):
                        if self.detector.target_class_ids and cls_id not in self.detector.target_class_ids:
                            continue
                        tracked_vehicles.append(
                            self._record_tracked_item(box, int(cls_id), float(conf), int(tid))
                        )

        # Prune stale tracks after occlusion timeout to avoid unbounded memory growth
        stale_ids = [
            tid
            for tid, mem in self._tracks.items()
            if (self._frame_index - mem.last_seen_frame) > self.max_lost_frames
        ]
        for tid in stale_ids:
            del self._tracks[tid]

        return tracked_vehicles, round(inference_ms, 2)
