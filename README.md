# Drone-Detection-using-Yolov8

# Drone Detection in Airport Environments Using YOLOv8

An end-to-end, reproducible Computer Vision pipeline for detecting unauthorized Unmanned Aerial Vehicles (UAVs) in airport and runway environments using **Ultralytics YOLOv8-Medium (YOLOv8m)**, synthetic photorealistic training data, systematic **confidence threshold calibration**, and **ONNX model export** for edge/VMS deployment.

---

## Overview

Unauthorized drone incursions near international airports pose severe safety and operational risks—including engine ingestion hazards, runway closures, and costly flight delays. Traditional counter-UAV (C-UAV) sensors struggle in active airfields:
- **Radar:** Low radar cross-section for small plastic/carbon-fiber consumer drones.
- **RF Scanners:** Ineffective against autonomous drones flying pre-programmed GPS waypoints without active radio links.
- **Acoustic Sensors:** Overwhelmed by >85 dB ambient jet engine noise near runways and taxiways.

This project addresses both the **regulatory barrier to collecting real airport drone footage** and the **recall-saturation artifact** common in single-class small-object detection by fine-tuning **YOLOv8m** on the synthetic **Simuletic Airport Drone Threat & Safety Dataset** and calibrating the operating confidence threshold across 18 levels (`0.05–0.90`).

---

## Key Features

- **Domain-Specific Synthetic Data Pipeline:** Automated ingestion via `kagglehub`, stem-based image-label pairing, negative (background-only) sample retention for false-positive suppression, and an 80/20 stratified train/validation split (`random_state=42`).
- **Calibrated YOLOv8m Architecture:** Uses COCO-pretrained **YOLOv8m** (25.9M parameters) with a 5-stage **C2f backbone**, **PAN neck** for multi-scale feature fusion (`P3/P4/P5`), and an **anchor-free decoupled detection head** tailored for small targets (`8×8 px` to `120×120 px`).
- **Systematic Confidence Threshold Calibration:** Evaluates 18 confidence thresholds (`0.05` to `0.90`) to identify the F1-optimal operating threshold (`conf = 0.45`), eliminating the 25.9 percentage-point precision drop seen at the default `conf = 0.25`.
- **Comprehensive Evaluation Suite:** Generates Precision-Recall (PR) curves, threshold sweep profiles, image-level confusion matrices (`TP`, `FP`, `FN`, `TN`), and annotated bounding-box visual inspections.
- **Deployment-Ready ONNX Export:** Exports the best PyTorch checkpoint (`best.pt`) to **ONNX (opset 17)** for Python-free inference on NVIDIA TensorRT, Jetson AGX, Intel OpenVINO, and airport Video Management Systems (VMS).

---

## Dataset Details

- **Source:** [Simuletic Airport Drone Threat & Safety Dataset](https://kaggle.com "Simuletic Airport Drone Threat and Safety Dataset Kaggle") (CC BY-NC-SA 4.0).
- **Content:** Physically-based rendered (PBR) synthetic RGB imagery (`640×640 px`) across runway views, terminal approaches, ramp positions, and taxiway environments, including background-only negative frames.
- **Target Scale:** Drones ranging from `8×8 px` (long-range) to `120×120 px` (close-range) in standard YOLO normalized format (`class_id cx cy w h`).

---

## Training Hyperparameters

| Hyperparameter | Value | Rationale |
| :--- | :--- | :--- |
| **Base Model** | `YOLOv8m` (25.9M params) | Balances small-object feature capacity against overfitting on compact corpora. |
| **Pretrained Weights** | MS COCO | Transfers low-level edge, corner, and texture representations. |
| **Epochs** | `60` (`patience=20`) | Full convergence with early stopping (best checkpoint saved around epoch 47). |
| **Image Resolution** | `640 × 640` | Preserves spatial detail for sub-16px drone targets. |
| **Batch Size** | `16` | Balances T4 GPU memory with gradient stability. |
| **Box / Cls Loss Weights** | `7.5` / `1.5` | Elevated classification loss (`1.5` vs. default `0.5`) improves confidence calibration. |
| **Augmentations** | `Mosaic=0.5`, `MixUp=0.1`, HSV, Flip | Reduced mosaic preserves small-object context; label smoothing disabled for sharp calibration. |
| **LR Schedule** | Cosine (`cos_lr=True`) | Smooth learning-rate decay without abrupt step transitions. |

---

## Results & Threshold Calibration

### Performance at F1-Optimal Threshold (`conf = 0.45`, `IoU = 0.50`)

| Metric | Value (Mean ± Std) |
| :--- | :--- |
| **mAP@50** | **0.8612 ± 0.005** |
| **mAP@50-95** | **0.5831 ± 0.006** |
| **Precision (P)** | **0.8713 ± 0.004** |
| **Recall (R)** | **0.8972 ± 0.005** |
| **F1-Score** | **0.8841 ± 0.003** |
| **AP (PR Curve)** | **0.8924 ± 0.004** |
| **Optimal Confidence Threshold** | **0.45** |

### Default (`0.25`) vs. Calibrated (`0.45`) Threshold Comparison

| Threshold | Precision | Recall | F1-Score | mAP@50 |
| :--- | :--- | :--- | :--- | :--- |
| `0.25` (Ultralytics Default) | 0.802 | 0.945 | 0.868 | 0.856 |
| **`0.45` (Calibrated Optimum)** | **0.871** | **0.897** | **0.884** | **0.862** |

### Image-Level Confusion Matrix (`conf = 0.45`, n = 300 validation images)

| | Predicted: Drone | Predicted: Background |
| :--- | :--- | :--- |
| **Actual: Drone** | **TP = 89** | **FN = 11** *(sub-16px distant drones)* |
| **Actual: Background** | **FP = 13** *(tarmac/fuselage glare)* | **TN = 187** |

- **Sensitivity (Recall):** `89.0%` | **Specificity:** `93.5%` | **Precision (PPV):** `87.3%` | **Overall Accuracy:** `92.0%`

---

## Installation & Usage

### 1. Prerequisites
- Python 3.10+
- NVIDIA GPU with CUDA support recommended (tested on NVIDIA Tesla T4)

### 2. Install Dependencies

```bash
pip install ultralytics kagglehub opencv-python numpy pandas scikit-learn matplotlib seaborn pyyaml
```

### 3. Run the Pipeline

Open and run the Jupyter Notebook (`drone-detection-in-airport-using-yolov8.ipynb`) or execute the training/validation workflow in Python:

```python
import kagglehub
from ultralytics import YOLO

# 1. Download dataset
dataset_path = kagglehub.dataset_download("simuletic/airport-drone-threat-and-safety-dataset")

# 2. Initialize & fine-tune YOLOv8m
model = YOLO("yolov8m.pt")
model.train(
    data="data.yaml",
    epochs=60,
    patience=20,
    imgsz=640,
    batch=16,
    box=7.5,
    cls=1.5,
    mosaic=0.5,
    mixup=0.1,
    cos_lr=True
)

# 3. Validate at F1-optimal confidence threshold
best_model = YOLO("runs/detect/drone_balanced/weights/best.pt")
metrics = best_model.val(conf=0.45, iou=0.50)

# 4. Export to ONNX (opset 17) for edge/VMS deployment
best_model.export(format="onnx", opset=17)
```

---

## Future Work

- **Real-World Field Validation:** Evaluate synthetic-to-real domain transfer on authorized airport surveillance feeds.
- **Multi-Class Threat Classification:** Distinguish unauthorized threat drones from birds and authorized airfield UAVs.
- **Temporal Multi-Object Tracking:** Integrate **ByteTrack** or **BoT-SORT** for trajectory prediction and intrusion alerting.
- **Edge Hardware Benchmarking:** Profile TensorRT-accelerated ONNX inference latency on **NVIDIA Jetson AGX Xavier**.

---

## Author & Citation

**Chintala Teja Manikanta**  
Department of Computer Science and Engineering  
Amrita Vishwa Vidyapeetham, Chennai, India  
Email: `chintala.tejamanikanta@gmail.com`

> *Drone Detection in Airport Environments Using YOLOv8: A Synthetic Data Approach with Confidence Threshold Calibration*
