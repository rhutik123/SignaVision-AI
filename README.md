<div align="center">

# 🚦 SignaVision AI

### **See the Sign. Understand the Prediction. Verify Every Claim.**

**End-to-End 43-Class Traffic Sign Recognition, Explainability, Calibration, Robustness, Quantization & Serving Platform**

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.168-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)

<br/>

![Top-1 Accuracy](https://img.shields.io/badge/Official_Test_Top--1-96.45%25-success?style=flat-square)
![Top-3 Accuracy](https://img.shields.io/badge/Top--3_Accuracy-99.01%25-blue?style=flat-square)
![Calibrated ECE](https://img.shields.io/badge/Test_ECE_(After_T--Scaling)-0.0029-brightgreen?style=flat-square)
![TFLite Float16](https://img.shields.io/badge/TFLite_Float16-2.24_MB_(96.45%25)-informational?style=flat-square)
![Tests](https://img.shields.io/badge/Pytest-39_Passing-success?style=flat-square)

<br/>

**Computer Vision** · **Grad-CAM XAI** · **Temperature Scaling** · **Corruption Benchmarks** · **TFLite Quantization** · **FastAPI**

</div>

---

## Table of Contents

- [Overview](#-overview)
- [System Architecture](#-system-architecture)
- [Verified Benchmark Results](#-verified-benchmark-results)
  - [1. Custom CNN Baseline (Official GTSRB Test Set)](#1-custom-cnn-baseline-official-gtsrb-test-set)
  - [2. Custom CNN vs. MobileNetV2 Comparison](#2-custom-cnn-vs-mobilenetv2-comparison)
  - [3. Confidence Calibration & Uncertainty Analysis](#3-confidence-calibration--uncertainty-analysis)
  - [4. Corruption & Robustness Evaluation](#4-corruption--robustness-evaluation)
  - [5. TensorFlow Lite Export & Quantization](#5-tensorflow-lite-export--quantization)
- [Interactive Streamlit Dashboard](#-interactive-streamlit-dashboard)
- [FastAPI Inference Service](#-fastapi-inference-service)
- [Quickstart](#-quickstart)
- [Reproducible CLI Reference](#-reproducible-cli-reference)
- [Project Structure](#-project-structure)
- [Testing](#-testing)
- [Research Reference & Metric Integrity](#-research-reference--metric-integrity)

---

## Overview

**SignaVision AI** is a computer-vision engineering platform trained and evaluated on the **German Traffic Sign Recognition Benchmark (GTSRB)** — **51,839 images across 43 traffic sign classes**.

Beyond standard classification, every capability is backed by reproducible scripts, versioned JSON reports, and automated tests:

| Capability | Summary |
|---|---|
| **Dataset & Split Discipline** | Track-aware stratified train/val split (`27,419` / `11,790`), isolated official test set (`12,630`), zero caching errors. |
| **Model Benchmarking** | Custom 4-block CNN vs. ImageNet-pretrained MobileNetV2 using shared splits, preprocessing contract, and timing rules. |
| **Explainable AI (Grad-CAM)** | Spatial heatmaps overlaid on input signs to inspect attention patterns on correct, mistaken, and uncertain predictions. |
| **Calibration & Uncertainty** | Validation-only temperature scaling (`T = 1.237152`), ECE, Brier score, entropy, coverage/accuracy curve, and abstention policy. |
| **Robustness Suite** | Deterministic, non-mutating **blur**, **noise**, **brightness**, and **rotation** corruptions across fixed severity levels. |
| **TFLite Optimization** | Export and held-out evaluation of `float32`, `float16`, `dynamic_range`, and `int8` variants with parity and latency checks. |
| **Serving & UI** | Multi-page **Streamlit** platform + **FastAPI** REST service sharing identical preprocessing, plus `Dockerfile` packaging. |

---

## System Architecture

```mermaid
flowchart LR
    A["GTSRB Raw Archives (51,839 imgs)"] --> B["64x64 RGB PNG Cache & Split Manifests"]
    B --> C["Custom CNN & MobileNetV2"]
    C --> D["Evaluation & Benchmark Reports"]
    C --> E["Validation Temperature Scaling"]
    C --> F["Corruption Suite (Blur/Noise/Bright/Rot)"]
    C --> G["TFLite Export (FP32 / FP16 / Dyn / INT8)"]
    C --> H["Grad-CAM Explainability"]
    E --> I["Centralized TrafficSignPredictor"]
    H --> J["Streamlit Dashboard (8 Pages)"]
    I --> J
    I --> K["FastAPI Service (/health, /model-info, /predict)"]
```

- **Shared Preprocessing Contract:** `64 × 64` RGB, `float32` normalized to `[0.0, 1.0]` (`src/preprocessing/image_processor.py`). MobileNetV2 explicitly rescales `[0, 1] → [-1, 1]` inside the model graph.
- **No Test-Set Leakage:** Official `12,630` test images are held out from training, class weighting, temperature fitting, abstention thresholding, and INT8 representative calibration.

---

## Verified Benchmark Results

All metrics below were measured directly from saved repository artifacts on **Windows 11 · Intel AMD64 CPU · Python 3.12.10 · TensorFlow 2.21.0**.

### 1. Custom CNN Baseline (Official GTSRB Test Set)

Architecture: `SignaVision_Custom_CNN` — 4 Conv blocks (`16 → 32 → 64 → 128`, BatchNorm, ReLU, MaxPool), `Flatten`, `Dense(512)`, `Dropout(0.5)`, `Softmax(43)` (`last_conv` exposed for Grad-CAM).

| Metric | Value |
|---|---:|
| **Evaluation Split** | Official GTSRB Test Set (`12,630` images) |
| **Top-1 Accuracy** | **96.445%** (`96.45%`) |
| **Top-3 Accuracy** | **99.010%** (`99.01%`) |
| **Best Validation Accuracy** | **97.35%** (epoch 36 / 40) |
| **Macro Precision / Recall / F1** | `93.87%` / `94.82%` / `93.63%` |
| **Weighted Precision / Recall / F1** | `96.95%` / `96.45%` / `96.38%` |
| **Parameters** | `1,170,843` (`1,169,339` trainable) |
| **Model Size (`.keras`)** | `13.48 MB` |

Source: [`reports/model/test_metrics.json`](reports/model/test_metrics.json), [`models/saved/model_metadata.json`](models/saved/model_metadata.json).

---

### 2. Custom CNN vs. MobileNetV2 Comparison

Measured under identical runtime rules (`batch_size=1`, `10` warmup runs, `50` timed runs, model load time measured separately from steady-state inference).

| Dimension | Custom CNN | MobileNetV2 (ImageNet, Frozen) |
|---|---:|---:|
| **Total Parameters** | `1,170,843` | `2,313,067` |
| **Trainable Parameters** | `1,169,339` | `55,083` |
| **Saved File Size (`.keras`)** | `13.48 MB` | **`9.81 MB`** |
| **Model Load Time (CPU)** | **`187.21 ms`** | `768.12 ms` |
| **Mean Batch-1 Latency (CPU)** | **`10.28 ms`** | `126.70 ms` |
| **Median / P95 Latency (CPU)** | **`10.03 / 11.60 ms`** | `129.96 / 161.26 ms` |
| **Clean Top-1 Acc (2,000-img subset)** | **`96.85%`** | `48.45%` |
| **Clean Macro F1 (2,000-img subset)** | **`0.9507`** | `0.3776` |

> **Honest Engineering Note:** MobileNetV2 with ImageNet weights and a frozen backbone underperforms the custom CNN on `64 × 64` inputs because MobileNetV2's 5 stride-2 downsampling stages compress `64 × 64` down to a `2 × 2` feature map. Full-resolution (`128 × 128` / `224 × 224`) inputs and staged unfreezing with a small learning rate are recommended for transfer learning.

Source: [`reports/model/model_benchmark.json`](reports/model/model_benchmark.json), [`reports/model/corruption_benchmark_comparison.json`](reports/model/corruption_benchmark_comparison.json).

---

### 3. Confidence Calibration & Uncertainty Analysis

Post-hoc **temperature scaling** was fitted strictly on the validation set (`11,790` samples), reducing validation NLL from `0.125633 → 0.120419` with **`T = 1.237152`**.

| Metric (Official Test Set, `12,630` imgs) | Before Calibration | After Calibration (`T = 1.2372`) | Change |
|---|---:|---:|---:|
| **ECE** (`15` equal-width bins) | `0.010253` | **`0.002934`** | **-71.4%** |
| **Multiclass Brier Score** | `0.054958` | **`0.054488`** | **-0.9%** |
| **Mean Entropy** | `0.080450` | `0.121507` | Better uncertainty spread |
| **Median Entropy** | `0.000928` | `0.006881` | — |

- **Abstention Policy (validation-selected):** Confidence threshold **`0.47`** retains **`98.91%`** coverage at **`98.01%`** validation accuracy. Predictions below threshold are flagged with `"is_uncertain": true` in the FastAPI response.
- **Limitation:** Calibration reflects confidence on GTSRB-like inputs and does not guarantee reliability for unseen sign types or severe domain shifts.

Source: [`reports/model/calibration_report.json`](reports/model/calibration_report.json), [`models/saved/calibration_params.json`](models/saved/calibration_params.json).

---

### 4. Corruption & Robustness Evaluation

Controlled synthetic corruptions with fixed seeds and non-mutating pixel transforms.

#### Custom CNN — Full Official Test Set (`12,630` images)

| Corruption | Severity | Top-1 Accuracy | Δ Top-1 (pp) | Macro F1 | Δ Macro F1 (pp) |
|---|---|---:|---:|---:|---:|
| `clean` | none | **96.45%** | `0.00` | **0.9363** | `0.00` |
| `blur` | `k=3` | 96.77% | `+0.32` | 0.9416 | `+0.52` |
| `blur` | `k=5` | 96.75% | `+0.31` | 0.9466 | `+1.03` |
| `blur` | `k=7` | 96.14% | `-0.30` | 0.9400 | `+0.37` |
| `noise` | `std=5` | 95.71% | `-0.74` | 0.9225 | `-1.38` |
| `noise` | `std=12` | 91.64% | `-4.81` | 0.8744 | `-6.20` |
| `noise` | `std=25` | 76.87% | **`-19.57`** | 0.7286 | `-20.77` |
| `brightness` | `delta=-60` | 71.59% | **`-24.85`** | 0.7139 | `-22.24` |
| `brightness` | `delta=-30` | 89.25% | `-7.20` | 0.8488 | `-8.76` |
| `brightness` | `delta=+30` | 96.44% | `-0.01` | 0.9352 | `-0.12` |
| `brightness` | `delta=+60` | 95.56% | `-0.89` | 0.9294 | `-0.69` |
| `rotation` | `deg=-20` | 91.54% | `-4.90` | 0.8759 | `-6.04` |
| `rotation` | `deg=-10` | 95.84% | `-0.61` | 0.9279 | `-0.84` |
| `rotation` | `deg=+10` | 96.41% | `-0.03` | 0.9398 | `+0.35` |
| `rotation` | `deg=+20` | 93.28% | `-3.17` | 0.8907 | `-4.56` |

#### Side-by-Side Subset (`2,000` Official Test Images)

| Condition | Custom CNN Acc (Δ pp) | MobileNetV2 Frozen Acc (Δ pp) |
|---|---:|---:|
| `clean` | **96.85%** (`0.00`) | 48.45% (`0.00`) |
| `blur k=5` | **97.15%** (`+0.30`) | 51.40% (`+2.95`) |
| `noise std=12` | **91.25%** (`-5.60`) | 33.80% (`-14.65`) |
| `noise std=25` | **76.80%** (`-20.05`) | 21.75% (`-26.70`) |
| `brightness -60` | **71.20%** (`-25.65`) | 31.85% (`-16.60`) |
| `brightness +60` | **95.45%** (`-1.40`) | 47.60% (`-0.85`) |
| `rotation -20°` | **92.55%** (`-4.30`) | 46.40% (`-2.05`) |
| `rotation +20°` | **94.00%** (`-2.85`) | 44.95% (`-3.50`) |

Sources: [`reports/model/corruption_benchmark.json`](reports/model/corruption_benchmark.json), [`reports/model/corruption_benchmark_comparison.json`](reports/model/corruption_benchmark_comparison.json).

---

### 5. TensorFlow Lite Export & Quantization

Exported from `traffic_sign_cnn.keras` and evaluated on the full **`12,630` official GTSRB test set** (`int8` calibrated on `200` representative training images only).

| Variant | File Size (MB) | Load (ms) | Mean Batch-1 Latency (ms) | Top-1 Acc | Top-3 Acc | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| `keras_original` | `13.48` | `316.10` | `12.19` | `96.445%` | `99.010%` | `0.9363` |
| **`float32` (TFLite)** | `4.46` | `47.25` | `0.68` | **`96.445%`** | **`99.010%`** | **`0.9363`** |
| **`float16` (TFLite)** | **`2.24`** | `20.42` | `0.73` | **`96.445%`** | **`98.995%`** | **`0.9363`** |
| `dynamic_range` | `1.13` | `10.02` | `0.20` | `79.367%` | `94.648%` | `0.7715` |
| `int8` (200 train imgs) | `1.13` | `8.75` | `0.15` | `79.668%` | `90.143%` | `0.7770` |

> **Selection Rationale:** **`TFLite float16`** is the recommended deployment artifact — **6× smaller** than Keras (`13.48 → 2.24 MB`), **~16.7× faster** steady-state CPU batch-1 inference (`12.19 → 0.73 ms`), and **zero top-1 accuracy loss**. Post-training `dynamic_range` and `int8` both lose ~17 pp top-1 accuracy and should not be deployed without quantization-aware training (QAT).

Sources: [`reports/model/tflite_benchmark.json`](reports/model/tflite_benchmark.json), [`reports/model/tflite_test_accuracy.json`](reports/model/tflite_test_accuracy.json).

---

## Interactive Streamlit Dashboard

SignaVision AI includes **8 pages** with dark (*Midnight Aurora*) and light (*Soft Frost*) themes:

| Section | Page | Description |
|---|---|---|
| Platform | **Overview Dashboard** | High-level KPIs, model status, and quick navigation. |
| Inference & XAI | **Sign Recognition** | Upload a sign image, get top-3 predictions, confidence scores, and PDF export. |
| Inference & XAI | **Explainable AI** | Interactive Grad-CAM heatmaps overlaid on uploaded signs. |
| Analytics & Testing | **Model Performance Lab** | Training curves, confusion matrix, and per-class precision/recall/F1. |
| Analytics & Testing | **Robustness Testing Lab** | Test live images under brightness, contrast, noise, blur, and rotation. |
| Data & Knowledge | **Prediction History** | SQLite-backed inference log with filtering and history management. |
| Data & Knowledge | **Traffic Sign Library** | Browse all 43 GTSRB sign classes, categories, and metadata. |
| Documentation | **About & Research** | Research paper context, methodology, and documented deviations. |

---

## FastAPI Inference Service

The REST API (`src/api/main.py`) loads the model **once at startup**, shares exact preprocessing with Streamlit, validates uploaded files (`400`/`413`/`415` on invalid input), logs structured request metadata, and never leaks stack traces or local paths.

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Returns `200` only when the model is loaded and ready (`503` otherwise). |
| `GET` | `/model-info` | Exposes `model_version`, `num_classes`, `input_shape`, `format`, `preprocessing_version`, and `calibration_loaded`. |
| `POST` | `/predict?top_k=3` | Accepts a multipart image upload (`PNG`, `JPEG`, `BMP`, `WEBP`, `PPM`) and returns calibrated predictions. |

### Example Response (`POST /predict`)

```json
{
  "request_id": "5e9d9c82-2b3d-4c8e-9b7a-0f1a2b3c4d5e",
  "model_version": "0.1.0-SignaVision_Custom_CNN",
  "predicted_class_id": 14,
  "predicted_class_name": "Stop",
  "raw_confidence": 0.999812,
  "calibrated_confidence": 0.999104,
  "is_uncertain": false,
  "top_k": [
    { "class_id": 14, "class_name": "Stop", "confidence": 0.999812 },
    { "class_id": 17, "class_name": "No entry", "confidence": 0.000112 },
    { "class_id": 13, "class_name": "Yield", "confidence": 0.000043 }
  ],
  "inference_ms": 18.421
}
```

---

## Quickstart

### 1. Clone & Create Python 3.12 Environment

```powershell
git clone https://github.com/rhutik123/SignaVision-AI.git
cd SignaVision-AI

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install "fastapi>=0.115.0,<1.0.0" "httpx>=0.27.0,<1.0.0"
```

### 2. Run the Streamlit App

```powershell
streamlit run app.py
```

### 3. Run the FastAPI Service (Local)

```powershell
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

Test it:

```powershell
curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/model-info
curl.exe -X POST "http://localhost:8000/predict?top_k=3" -F "file=@path\to\sign.png"
```

### 4. Run with Docker (Optional)

```powershell
docker build -t signavision-api .
docker run --rm -p 8000:8000 signavision-api
```

---

## Reproducible CLI Reference

| Task | Command |
|---|---|
| Download official GTSRB dataset | `python scripts/download_dataset.py` |
| Build `64×64` PNG cache & split manifests | `python scripts/prepare_dataset.py` |
| Train custom CNN | `python scripts/train_model.py` |
| Train MobileNetV2 (frozen / partial / full) | `python scripts/train_mobilenetv2.py --weights imagenet --fine-tune-mode frozen --epochs 5 --batch-size 64` |
| Benchmark CNN vs. MobileNetV2 latency/size | `python scripts/benchmark_models.py --warmup-runs 10 --timed-runs 50` |
| Fit temperature scaling & evaluate calibration | `python scripts/run_calibration.py --batch-size 128` |
| Full corruption benchmark (Custom CNN) | `python scripts/run_corruption_benchmark.py --models custom_cnn --batch-size 128` |
| Side-by-side corruption benchmark | `python scripts/run_corruption_benchmark.py --models custom_cnn,mobilenetv2 --max-samples 2000 --batch-size 128 --output-json reports/model/corruption_benchmark_comparison.json` |
| Export & benchmark TFLite variants | `python scripts/export_tflite.py --warmup-runs 10 --timed-runs 50` |
| Evaluate TFLite on official test set | `python scripts/evaluate_tflite.py` |

---

## Project Structure

```text
SignaVision-AI/
├── app.py                              # Streamlit entry point
├── pages/                              # 8 multi-page Streamlit UI modules
├── config/settings.py                  # Centralized paths & hyperparameters
├── src/
│   ├── api/main.py                     # FastAPI inference service
│   ├── data/                           # GTSRB loaders, splitters, class metadata
│   ├── database/history_db.py          # SQLite prediction history store
│   ├── evaluation/                     # Metrics, benchmark harness, calibration
│   ├── explainability/gradcam.py       # Grad-CAM heatmap generation
│   ├── optimization/tflite_export.py   # TFLite export, quantization & parity
│   ├── prediction/                     # Shared TrafficSignPredictor & validation
│   ├── preprocessing/                  # Canonical 64x64 RGB processor & augmentation
│   ├── reporting/pdf_exporter.py       # ReportLab PDF exporter
│   ├── robustness/                     # Perturbations & repeatable corruption suite
│   ├── training/                       # Custom CNN, MobileNetV2, callbacks, trainer
│   └── ui/                             # Theme, navigation, and components
├── scripts/                            # End-to-end reproducible CLI scripts
├── models/saved/                       # Saved Keras models, metadata & calibration params
├── reports/                            # Verified JSON/CSV/PNG evaluation artifacts
├── tests/                              # 39 automated pytest unit & smoke tests
├── Dockerfile                          # Minimal inference container definition
├── requirements.txt                    # Full training/UI/dev dependencies
└── requirements-inference.txt          # Minimal inference-only container dependencies
```

---

## Testing

Run the full automated test suite (covering data pipeline, model metadata, prediction validation, Grad-CAM, calibration math, corruption suite, MobileNetV2 builder, and FastAPI endpoints):

```powershell
pytest -q
```

Latest verified result: **`39 passed, 2 warnings in 23.64s`**.

---

## Research Reference & Metric Integrity

- **GTSRB Dataset:** Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011/2012). *Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition*.
- **Architecture Inspiration:** Assemlali & Sael (2024), *Procedia Computer Science*, DOI: `10.1016/j.procs.2024.03.283`.
- **Integrity Statement:** Every accuracy, calibration, latency, corruption, and quantization figure in this README is reproduced directly from the scripts and JSON reports in `reports/model/`. No synthetic or paper-copied numbers are presented as project results.
