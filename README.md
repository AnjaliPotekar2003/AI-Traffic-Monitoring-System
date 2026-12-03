# AI-Based Intelligent Traffic Monitoring and Vehicle Analytics System Using YOLO Object Detection, ByteTrack and Computer Vision

**Academic Major Project — Electronics and Communication Engineering (ECE)**

---

## 1. Project Abstract

Urban traffic congestion, manual monitoring bottlenecks, and lack of real-time road analytics pose major challenges for modern Intelligent Transportation Systems (ITS). This project presents an end-to-end, CPU-optimized **AI-Based Intelligent Traffic Monitoring and Vehicle Analytics System** built using **Ultralytics YOLO11n**, **ByteTrack**, **OpenCV**, **SQLite**, **Plotly**, and **Streamlit**. Without requiring an NVIDIA GPU or CUDA hardware, the system automatically detects and classifies five key road vehicle categories (Bicycle, Car, Motorcycle, Bus, Truck), assigns persistent tracking IDs across consecutive frames, counts directional vehicle crossings over configurable virtual lines, estimates lane-wise traffic density (`LOW`, `MEDIUM`, `HIGH`), computes traffic flow rates (vehicles/minute and vehicles/hour), and measures real-world vehicle speeds (`km/h`) using OpenCV perspective homography calibration. All telemetry and analytics are persisted in a local SQLite database and visualized through an interactive 8-page Streamlit web dashboard with CSV and video export capabilities.

---

## 2. Introduction

Intelligent Transportation Systems combine signal processing, embedded sensing, computer vision, and machine learning to improve road safety and traffic efficiency. Traditional induction-loop detectors and radar sensors require invasive road installation and high maintenance costs. Camera-based computer vision offers a non-intrusive, scalable alternative capable of extracting multi-dimensional traffic parameters from existing CCTV feeds, recorded videos, or webcams.

---

## 3. Problem Statement

Conventional traffic monitoring relies heavily on manual observation or dedicated hardware sensors that cannot simultaneously classify vehicle categories, track individual trajectories, count directional flows, and estimate density. Furthermore, many modern deep learning vision pipelines assume expensive NVIDIA GPU servers, making them impractical for standard student laptops and low-cost edge deployments. There is a need for an accurate, modular, CPU-efficient traffic analytics system that avoids fabricated metrics (such as uncalibrated pixel-based speeds) and works reliably on standard laptop hardware.

---

## 4. Objectives

1. **Vehicle Detection & Classification:** Detect Bicycles, Cars, Motorcycles, Buses, and Trucks in images, recorded videos, and live webcam streams using pretrained `YOLO11n`.
2. **Multiple Vehicle Tracking:** Assign and maintain unique IDs and movement trajectories using `ByteTrack`.
3. **Intelligent Line Counting:** Implement configurable horizontal and vertical virtual counting lines with directional (`Incoming` / `Outgoing`) classification and duplicate-count prevention.
4. **Calibrated Speed Estimation:** Compute real-world vehicle speeds in `km/h` using OpenCV perspective transformation and bottom-center bounding-box coordinates—explicitly refusing to output fake speeds when calibration is missing.
5. **Traffic Density & Flow Analysis:** Divide road scenes into configurable regions to classify congestion (`LOW`, `MEDIUM`, `HIGH`) and compute time-series traffic flow rates.
6. **Persistent Storage & Dashboard:** Store session telemetry in SQLite with CSV export and present analytics through an 8-page interactive Streamlit dashboard.
7. **CPU Optimization:** Benchmark PyTorch CPU vs. ONNX Runtime CPU on non-GPU hardware.

---

## 5. Proposed System

The proposed system processes video frames sequentially in a streaming pipeline so large videos never overload system RAM:

1. **Input Acquisition:** Accepts static images (`JPG/JPEG/PNG`), recorded videos (`MP4/AVI/MOV`), or live webcam streams.
2. **CPU-Optimized Inference:** Runs `YOLO11n` (`416×416` default or `640×640`) on `device="cpu"` with PyTorch thread count tuned to physical CPU cores (`4` threads on the target AMD Ryzen AI 5 330).
3. **Multi-Object Tracking:** Feeds filtered vehicle detections to ByteTrack (`bytetrack.yaml`) to preserve IDs across frames and brief occlusions.
4. **Analytics Engines:**
   - **Virtual Line Counter** checks segment intersections against the counting line.
   - **Density Estimator** counts unique IDs per road region.
   - **Speed Estimator** projects tyre contact points (`bottom_center`) through a 3×3 homography matrix when calibrated.
   - **Flow Analyzer** computes crossing rates and peak traffic windows.
5. **Persistence & Visualization:** Saves annotated media to `outputs/`, structured records to `database/traffic.db`, and interactive charts to the Streamlit dashboard.

---

## 6. System Architecture

```text
+-------------------+     +-----------------------+     +----------------------+
| Video / Image /   | --> | Preprocessing &       | --> | YOLO11n Detector     |
| Webcam Stream     |     | Frame Skip Controller |     | (PyTorch / ONNX CPU) |
+-------------------+     +-----------------------+     +----------------------+
                                                                   |
                                                                   v
+-------------------+     +-----------------------+     +----------------------+
| Streamlit 8-Page  | <-- | SQLite Database       | <-- | ByteTrack MOT        |
| Web Dashboard     |     | (6 Relational Tables) |     | (Unique IDs & Trails)|
+-------------------+     +-----------------------+     +----------------------+
                                    ^                              |
                                    |                              v
                          +---------+------------------------------+-----------+
                          | Analytics Modules:                                 |
                          | • Virtual Line Counter (IN/OUT + Dedup)            |
                          | • Traffic Density Estimator (LOW/MEDIUM/HIGH)      |
                          | • Calibrated Speed Estimator (Homography km/h)     |
                          | • Traffic Flow Analyzer (veh/min, veh/hr, peaks)   |
                          +----------------------------------------------------+
```

---

## 7. Technologies Used

| Component | Technology / Library | Purpose |
| :--- | :--- | :--- |
| Language | Python 3.11.9 | Core application runtime |
| Object Detection | Ultralytics YOLO11n (`yolo11n.pt`) | Fast single-stage vehicle detection |
| Deep Learning Engine | PyTorch CPU (`torch 2.15.0+cpu`) | CPU tensor execution (no CUDA) |
| Optional Accelerator | ONNX Runtime CPU (`onnxruntime 1.32.0`) | Accelerated CPU graph inference |
| Multi-Object Tracking | ByteTrack (`bytetrack.yaml` + `lap`) | Persistent ID association |
| Computer Vision | OpenCV (`opencv-python 4.11`) | Video I/O, drawing, homography |
| Data Processing | NumPy, Pandas, SciPy | Array math & tabular exports |
| Web Dashboard | Streamlit (`1.67.0`) & Plotly (`7.1.0`) | Interactive UI & charts |
| Database | SQLite (`sqlite3`) | Local relational persistence |
| Telemetry & Testing | `psutil`, `pytest` | CPU/RAM profiling & automated tests |

---

## 8. Hardware Requirements

Verified development and test hardware:
- **Processor:** AMD Ryzen AI 5 330 w/ Radeon 820M (`4` physical cores, `8` logical threads, `2000 MHz` base clock)
- **System RAM:** 24 GB (~23.0 GB usable)
- **Graphics:** Integrated GPU (512 MB VRAM), **No NVIDIA GPU / No CUDA**
- **Storage:** 512 GB SSD (project + dependencies + weights use < 2 GB)

---

## 9. Software Requirements

- **OS:** Windows 10 / 11 (64-bit)
- **IDE:** Visual Studio Code
- **Python:** Python 3.10 or 3.11 (tested on Python 3.11.9)
- **Dependencies:** Listed in [requirements.txt](requirements.txt) (installed with CPU-only PyTorch wheel index)

---

## 10. YOLO Working Methodology

**YOLO11n (You Only Look Once v11 Nano)** is a single-stage anchor-free convolutional object detector:
1. **Input Resizing:** Input frames are letterboxed to `416×416` (default for fast CPU inference) or `640×640`.
2. **Backbone & Neck:** Extracts multi-scale spatial features via C3k2/SPPF blocks and fuses them across feature pyramid levels (P3, P4, P5).
3. **Detection Head:** Predicts bounding-box coordinates `(x1, y1, x2, y2)`, objectness/class probabilities in a single forward pass.
4. **Post-Processing:** Non-Maximum Suppression (NMS) removes overlapping duplicate boxes, and class filtering restricts output strictly to COCO vehicle IDs:
   - `1`: Bicycle
   - `2`: Car
   - `3`: Motorcycle
   - `5`: Bus
   - `7`: Truck

---

## 11. ByteTrack Explanation

**ByteTrack** solves identity loss during brief occlusions or low-confidence frames:
1. Every frame's detections are split into **high-confidence** and **low-confidence** boxes.
2. First association matches high-confidence detections against existing tracklet predictions (from a **Kalman Filter** motion model) using IoU distance solved via the linear assignment algorithm (`lap`).
3. Second association recovers occluded/blurry vehicles by matching remaining tracklets with low-confidence detections instead of discarding them.
4. Unmatched high-confidence detections initialize new unique IDs; stale tracks are pruned after `max_lost_frames` to keep memory bounded.

---

## 12. Vehicle Counting Methodology

In [modules/vehicle_counter.py](modules/vehicle_counter.py):
- A virtual line is placed either horizontally (`y = H × ratio`) or vertically (`x = W × ratio`).
- For each tracked vehicle, its previous and current **bottom-center** tyre-contact coordinates `(x_prev, y_prev) → (x_curr, y_curr)` are compared against the line coordinate:
  - Horizontal: `y_prev < line_y <= y_curr` → **Incoming**; `y_prev > line_y >= y_curr` → **Outgoing**.
  - Vertical: `x_prev < line_x <= x_curr` → **Incoming**; `x_prev > line_x >= x_curr` → **Outgoing**.
- **Duplicate Prevention:** Each crossing inserts `(line_name, track_id, direction)` into an in-memory set and enforces a `UNIQUE(session_id, line_name, track_id, direction)` constraint in SQLite.

---

## 13. Speed Estimation Mathematics

In [modules/speed_estimator.py](modules/speed_estimator.py):
1. Let $\mathbf{p}_1 = (x_1, y_1)$ and $\mathbf{p}_2 = (x_2, y_2)$ be the vehicle's bottom-center pixel positions at timestamps $t_1$ and $t_2$ ($\Delta t = t_2 - t_1 \ge 0.05\text{ s}$).
2. Using the $3 \times 3$ perspective homography matrix $\mathbf{H}$, each image point is mapped to real-world road coordinates $(X, Y)$ in metres:
   $$\begin{bmatrix} sX \\ sY \\ s \end{bmatrix} = \mathbf{H} \begin{bmatrix} x \\ y \\ 1 \end{bmatrix}, \quad (X, Y) = \left(\frac{sX}{s}, \frac{sY}{s}\right)$$
3. Ground displacement in metres is $d = \sqrt{(X_2 - X_1)^2 + (Y_2 - Y_1)^2}$.
4. Speed in $\text{km/h}$ is:
   $$v_{\text{km/h}} = \frac{d}{\Delta t} \times 3.6$$
5. A moving-average window (`window = 5`) smooths bounding-box jitter, and physically implausible spikes ($> 180\text{ km/h}$) are rejected.
6. **Integrity Rule:** If camera calibration is absent, the system **never** reports pixel displacement as `km/h` and explicitly states `"Speed estimation unavailable - camera calibration required."`

---

## 14. Camera Calibration Methodology

In [utils/calibration.py](utils/calibration.py):
1. The user selects 4 non-collinear points on a flat road surface in a reference frame: **P1 (Top-Left)**, **P2 (Top-Right)**, **P3 (Bottom-Right)**, **P4 (Bottom-Left)**.
2. The user enters the true physical rectangle dimensions: **Road Width (m)** and **Road Length (m)**.
3. `cv2.getPerspectiveTransform(src_pts, dst_pts)` computes the projective transformation mapping the trapezoidal camera view onto a metric top-down rectangle `[0, W] × [0, L]`.

---

## 15. Traffic Density Methodology

In [modules/traffic_density.py](modules/traffic_density.py):
- The frame is partitioned into configurable road regions (default: 2 vertical lane bands).
- Unique tracked IDs whose bottom-center points lie within each region are counted.
- Congestion level is classified using configurable thresholds (default: `≤ 5` → **LOW**, `6–12` → **MEDIUM**, `> 12` → **HIGH**).
- *Important Note:* Default thresholds are application-specific heuristics for typical multi-lane camera views rather than universal highway capacity standards (HCM).

---

## 16. Database Design

Implemented in [database/db_manager.py](database/db_manager.py) using SQLite (`database/traffic.db`) with 6 normalized tables:
1. **`sessions`**: Session ID, timestamp, source type (`video`/`webcam`), filename, frame count, duration, FPS, inference time, calibration flag, output video path.
2. **`tracking_records`**: `UNIQUE(session_id, track_id)`, vehicle category, first/last seen timestamps, frames tracked.
3. **`counting_records`**: `UNIQUE(session_id, line_name, track_id, direction)`, crossing timestamp and frame index.
4. **`speed_measurements`**: Calibrated `speed_kmh` samples per `track_id` and timestamp.
5. **`density_records`**: Timestamped region and overall vehicle counts + density level (`LOW`/`MEDIUM`/`HIGH`).
6. **`traffic_analytics`**: Aggregated vehicles/min, vehicles/hr, incoming/outgoing totals, average/max speed, dominant density, peak movement window.

---

## 17. Installation Instructions (Windows / VS Code)

Open a PowerShell terminal in `AI_Traffic_Monitoring/`:

```powershell
# 1. Create and activate Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install CPU-only PyTorch FIRST (prevents downloading CUDA wheels)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 3. Install remaining project dependencies
pip install -r requirements.txt
```

---

## 18. Execution Instructions

### Launch the Streamlit Web Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

### Run CLI Inference or CPU Benchmarks
```powershell
# Image detection
.\.venv\Scripts\python.exe main.py image --input datasets\images\sample_bus.jpg --imgsz 416

# Video detection + tracking + counting + density + SQLite storage
.\.venv\Scripts\python.exe main.py video --input datasets\videos\sample_traffic.mp4 --imgsz 416 --skip 1

# Benchmark PyTorch CPU vs ONNX Runtime CPU on the same video
.\.venv\Scripts\python.exe main.py benchmark --input datasets\videos\sample_traffic.mp4 --imgsz 416 --max-frames 60
```

---

## 19. Testing Methodology

Automated unit and integration tests are located in `tests/`:
- `test_detection.py`: Model initialization, CPU device enforcement, blank image handling, COCO class filtering.
- `test_tracking.py`: ByteTrack initialization, reset, and sequential trajectory persistence.
- `test_counting.py`: Horizontal/vertical crossing direction logic and duplicate-count prevention.
- `test_speed.py`: Uncalibrated refusal check, collinear point rejection, and exact `km/h` homography math check.
- `test_density.py`: Multi-region counting, `LOW/MEDIUM/HIGH` thresholds, and input validation.
- `test_database.py`: Schema creation, CRUD, SQLite deduplication, and CSV export.
- `test_integration.py`: Full end-to-end video + image pipeline with SQLite persistence.

Run all tests:
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/
```

---

## 20. Results and Limitations

### Measured Automated Test Results
- **Test Suite:** `15 passed in 13.18s` (`pytest -v tests/`).

### Measured CPU Benchmark (60 frames of 720p `datasets/videos/sample_traffic.mp4` @ `416×416`, AMD Ryzen AI 5 330, CPU-only)

| Backend | Avg Inference Time (ms/frame) | Overall Throughput (FPS) | Total 60-Frame Time (s) | Peak Process RAM (MB) |
| :--- | :---: | :---: | :---: | :---: |
| **PyTorch CPU (`yolo11n.pt`)** | 105.63 ms | 8.44 FPS | 7.11 s | 447.19 MB |
| **ONNX Runtime CPU (`yolo11n.onnx`)** | **29.44 ms** | **23.65 FPS** | **2.54 s** | 519.61 MB |

*(Note: PyTorch CPU first-run includes initial JIT/MKL kernel warmup; ONNX Runtime CPU achieved ~2.80× higher end-to-end throughput on this CPU.)*

### Known Limitations
- **Detection Accuracy Metrics (Precision, Recall, mAP50, mAP50-95):** Require an annotated ground-truth dataset YAML with bounding-box labels; when annotations are unavailable, the evaluation module explicitly reports that these metrics cannot be calculated reliably.
- **Speed Estimation:** Accuracy depends on careful 4-point planar road calibration; uncalibrated cameras cannot produce real-world `km/h` speeds.
- **Occlusion & Lighting:** Severe nighttime glare, heavy rain, or prolonged complete vehicle occlusion may cause occasional ID switches.
- **CPU Throughput:** Higher resolutions (`640×640`) reduce FPS on CPU; using `416×416` with ONNX Runtime or `frame_skip=2` is recommended for real-time streams.

---

## 21. Future Scope

The modular package architecture (`modules/`, `utils/`, `database/`, `dashboard/`) is designed for seamless extension to:
- Automatic Number Plate Recognition (ANPR) & OCR extraction
- Custom-trained YOLO models for Indian vehicle classes (auto-rickshaw, e-rickshaw, tempo)
- Wrong-way driving and red-light signal violation detection
- Two-wheeler helmet compliance detection
- Accident/anomaly stoppage detection
- Cloud-based multi-intersection MQTT/REST telemetry aggregation

---

## 22. References

1. Ultralytics YOLO11 Documentation: https://docs.ultralytics.com/
2. Zhang, Y., et al. *"ByteTrack: Multi-Object Tracking by Associating Every Detection Box."* ECCV 2022.
3. OpenCV Perspective Transformation & Camera Calibration Documentation: https://docs.opencv.org/
4. ONNX Runtime CPU Execution Provider Documentation: https://onnxruntime.ai/
5. Streamlit & Plotly Documentation: https://docs.streamlit.io/ and https://plotly.com/python/
