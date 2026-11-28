# Research-to-Implementation Mapping

This document maps the methodology of Assemlali & Sael (2024), *Traffic Sign Classification using Deep Learning Comparative Study* (DOI: `10.1016/j.procs.2024.03.283`), to the modular architecture of **SignaVision AI**.

| Research Paper Component | Paper Methodology | Target SignaVision AI Module | Planned Stage | Implementation Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Benchmark Dataset** | GTSRB (51,839 total images, 43 classes, imbalanced distribution) | `src/data/` | Stage 2 | Download/ingest official GTSRB training & test archives, verify integrity, generate class distribution metadata under `data/metadata/`. |
| **Image Standardization** | Resize to `64 x 64` RGB (`3` channels) | `src/preprocessing/` | Stage 2 | Use `cv2` / `PIL` to resize images to `(64, 64, 3)` and normalize pixel values to `[0.0, 1.0]`. |
| **Data Splitting & Encoding** | Shuffle data, 70% train / 30% validation split, one-hot encoding | `src/preprocessing/` | Stage 2 | Stratified 70/30 split with fixed `random_seed=42`; keep official test set strictly isolated for final evaluation. |
| **Class Imbalance & Augmentation** | Oversampling & augmentation (rotation, zoom, width/height shift; no flips) | `src/preprocessing/` | Stage 2 | Apply orientation-preserving augmentations and class-balancing strategies on training split only (no leakage into validation/test). |
| **Custom CNN Architecture** | Conv2D (16–128 filters, 3x3, ReLU), MaxPool, BatchNorm, Flatten, Dense(512), Dropout(0.5), Dense(43, Softmax) | `src/training/` | Stage 2 | Built with `tf.keras` (`tensorflow.keras`) optimized for CPU execution (`batch_size=16`, `max_epochs=40`). |
| **Training & Optimization** | Adam (`lr=0.001`), LR decay, categorical cross-entropy | `src/training/` | Stage 2 | Save best checkpoints to `models/checkpoints/` and final model to `models/saved/`. |
| **Performance Metrics** | Accuracy, precision, recall, F1-score, error rate, learning curves | `src/evaluation/` | Stage 2 | Compute macro/weighted metrics, per-class precision/recall/F1, confusion matrix, and training history plots under `reports/model/`. |
| **Single-Image Inference** | Multi-class softmax prediction | `src/prediction/` | Stage 3 | Predict class label, confidence score, and top-3 candidates for uploaded traffic sign images. |
| **Explainable AI** | *(Extension beyond paper)* | `src/explainability/` | Stage 3 | Implement Grad-CAM heatmaps overlaid on the `64 x 64` / original input image to highlight discriminative sign regions. |
| **Adverse-Condition Robustness** | *(Recommended in paper Section 6 Future Work)* | `src/robustness/` | Stage 3 | Evaluate model resilience under synthetic brightness, blur, Gaussian noise, and partial occlusion perturbations. |
| **Persistence & Reporting** | *(Application layer)* | `src/database/` & `pages/` | Stage 3–4 | Store prediction history in SQLite; render interactive Streamlit UI & Plotly charts; export ReportLab PDF analysis reports. |
