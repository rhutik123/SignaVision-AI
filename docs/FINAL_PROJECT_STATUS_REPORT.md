# SIGNAVISION AI — Final Project Status and Technical Documentation

**Subtitle:** Intelligent Traffic Sign Recognition and Analysis System  
**Date:** 2026-11-28  
**Current Stage:** Stage 5 Complete (Code, UI, QA, and Documentation Complete; GTSRB Image Archives & CNN Training Pending)

---

## Section 1 — Project Overview

- **Project Name:** SignaVision AI — Intelligent Traffic Sign Recognition and Analysis System
- **Objective:** Deliver a modular, CPU-friendly 43-class traffic sign image classification, explainability (Grad-CAM), robustness analysis, and PDF reporting platform built on the German Traffic Sign Recognition Benchmark (GTSRB).
- **Scope:** Static image-upload classification (JPG, JPEG, PNG, PPM), top-3 confidence analysis, Grad-CAM attribution, 5-perturbation robustness experiments, SQLite prediction history, 43-class library, and ReportLab PDF export. Out of scope: live camera/video streams, user authentication, React/Django/Flask backends.
- **Intended Users:** Researchers, students, and reviewers evaluating traffic sign recognition and explainable AI on CPU hardware.
- **Current Completion Status:** Stages 1, 3, 4, and 5 are complete; Stage 2 code and unit tests are complete, while actual GTSRB image downloads (`GTSRB_Final_Training_Images.zip`, `GTSRB_Final_Test_Images.zip`) and CNN training remain pending due to external ERDA server throttling (`~18.7 KB/s`).

---

## Section 2 — Research Foundation

- **Primary Research Paper:** Assemlali, H., & Sael, N. (2024). *Traffic Sign Classification using Deep Learning Comparative Study*. Procedia Computer Science, Volume 233, pages 939–949. DOI: `10.1016/j.procs.2024.03.283`.
- **GTSRB Dataset Reference:** Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011). *The German Traffic Sign Recognition Benchmark: A Multi-class Classification Competition*. IJCNN 2011, pages 1453–1460.
- **Paper Methodology & Relation to Our Implementation:** The paper evaluates a custom CNN (`64x64x3` RGB, `3x3` convolutions 16–128, ReLU, MaxPooling, BatchNormalization, Flatten, Dense 512, Dropout 0.5, 43-unit Softmax, Adam `lr=0.001`, 40 epochs, 30% validation split) alongside VGG19, ResNet50, and EfficientNetB7. SignaVision AI implements only the lightweight custom CNN baseline for 8 GB RAM CPU execution, extended with Grad-CAM, robustness testing, SQLite history, and Streamlit UI.
- **Differences from Published Work:** (1) Balanced class weights + on-the-fly training augmentation instead of in-memory oversampling/SMOTE; (2) Track-aware `StratifiedGroupKFold(n_splits=10, val_folds=3)` instead of random image-level splitting; (3) `batch_size=16`, `EarlyStopping`, and `ReduceLROnPlateau` for CPU efficiency.
- **Documented Paper Inconsistencies:** (1) ResNet50 accuracy reported as `99.28%` in Abstract vs. `99.25%` in Table 3/Section 5; (2) EfficientNet naming alternates between `EfficientNetB7`/`EffecientNetB7`/`EfficicentNetB7`/`EfficientNetB07`/`EfficientNetB0`; (3) Dataset naming alternates between `GTSRB` and `GTSDB`/`GSTDB`; (4) SMOTE scope differs between Figure 1 and Section 4.2; (5) Section 5 references `table 2` for accuracies and Table 3 labels its first column `Dataset`; (6) Citation mismatches (`[15]` vs. `[13]`, missing `[27]`).

---

## Section 3 — Technology Stack (Verified Installed Versions)

- **Python:** `3.12.10` (isolated `.venv`, `pip 25.0.1`)
- **Deep Learning:** `tensorflow==2.21.0` (integrated `tf.keras`, CPU `/physical_device:CPU:0`)
- **Numerical & Data:** `numpy==2.5.5`, `pandas==2.3.3`, `scikit-learn==1.9.1`
- **Image Processing:** `opencv-python-headless==4.14.0`, `pillow==12.3.0`
- **Frontend & Charts:** `streamlit==1.67.0`, `plotly==6.9.0`, `matplotlib==3.11.2`
- **Persistence & Reporting:** `sqlite3` (Python stdlib), `reportlab==4.5.1`
- **Testing:** `pytest==9.2.0`

---

## Section 4 — System Architecture

- **Data & Training Flow:** `download_dataset.py` -> `inspect_dataset.py` -> `prepare_dataset.py` (64x64x3 PNG cache + track-aware `StratifiedGroupKFold` manifests) -> `train_model.py` (`tf.data` + custom CNN) -> `evaluate_model.py` (official test metrics & confusion matrix).
- **Inference & Application Flow:** `app.py` (`st.navigation`) -> `pages/*.py` -> `@st.cache_resource` `TrafficSignPredictor` (`src/prediction/`) + `GradCAMExplainer` (`src/explainability/`) + `RobustnessTester` (`src/robustness/`) -> `PredictionHistoryDB` (`src/database/history_db.py`) & `pdf_exporter.py` (`src/reporting/`).

---

## Section 5 — Dataset

- **Source:** Official ERDA GTSRB archive (`https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html`).
- **Current Availability:** `GTSRB_Final_Test_GT.zip` (`99,620` bytes) is downloaded, verified, and extracted (`data/raw/GTSRB/GT-final_test.csv`). `GTSRB_Final_Training_Images.zip` (`276,294,756` bytes) and `GTSRB_Final_Test_Images.zip` (`88,978,620` bytes) are pending manual download due to ERDA server throttling (`~18.7 KB/s`).
- **Preprocessing & Split Design:** `64x64x3` RGB lossless PNG disk cache, `[0.0, 1.0]` `float32` normalization, `StratifiedGroupKFold(n_splits=10, val_folds=3)` on `track_key` (`70%` train / `30%` validation, `random_seed=42`), balanced class weights from training labels only, and orientation-preserving augmentation (no flips).

---

## Section 6 — Machine Learning Model

- **Architecture (`SignaVision_Custom_CNN`):** Input `(64, 64, 3)` -> 4 Conv blocks (`16 -> 32 -> 64 -> 128` filters, `3x3` kernels, `same` padding, `BatchNormalization`, `ReLU`, `MaxPooling2D(2x2)`, final conv named `last_conv`) -> `Flatten` -> `Dense(512)` -> `ReLU` -> `BatchNormalization` -> `Dropout(0.5)` -> `Dense(43, softmax)`.
- **Parameters:** `1,170,843` total (`1,169,339` trainable, `1,504` non-trainable BatchNorm params).
- **Training Config:** `Adam(lr=0.001)`, `categorical_crossentropy`, `batch_size=16`, `max_epochs=40`, `EarlyStopping(patience=7)`, `ModelCheckpoint(val_accuracy)`, `ReduceLROnPlateau(patience=3, factor=0.5)`.

---

## Section 7 — Experimental Results

- **Training, Validation & Official Test Metrics:** **Pending / Unavailable.** Genuine training has not been executed because `GTSRB_Final_Training_Images.zip` and `GTSRB_Final_Test_Images.zip` are not yet downloaded. No metrics are fabricated.

---

## Section 8 — AI Features

- `TrafficSignPredictor` (`src/prediction/predictor.py`) — **Implemented, unit-tested (fixture model)**
- `image_validator.py` (JPG/PNG/PPM/PIL/ndarray validation) — **Complete and tested**
- `GradCAMExplainer` (`src/explainability/gradcam.py`) — **Implemented, unit-tested (fixture model)**
- `RobustnessTester` (`src/robustness/robustness_tester.py`) — **Implemented, unit-tested (fixture model)**
- `ModelMetadata` & `class_metadata.py` (43 classes `0..42`) — **Complete and tested**

---

## Section 9 — Web Application

- **Navigation (`st.navigation`):** `Overview Dashboard`, `Sign Recognition`, `Explainable AI`, `Model Performance Lab`, `Robustness Testing Lab`, `Prediction History`, `Traffic Sign Library`, `About & Research`.
- **Behavior Without Trained Weights:** Pages render cleanly with `"Model Training Pending"` banners; genuine classification and Grad-CAM are disabled; Robustness Lab allows visual transformation previews; Performance Lab displays missing-artifact notices.

---

## Section 10 — Database and Reporting

- **SQLite (`src/database/history_db.py`):** Table `predictions` (`id`, `timestamp_utc`, `predicted_class_id`, `predicted_class_name`, `confidence`, `top_3_json`, `model_name`, `model_version`, `image_dimensions`). Parameterized queries, newest-first sorting, search/class filtering, confirmation-gated clearing, no permanent image storage.
- **ReportLab PDFs (`src/reporting/pdf_exporter.py`):** In-memory PDF generation with page-number footers for individual predictions, model performance, and robustness experiments.

---

## Section 11 — Testing and Quality Assurance

- **Environment Verification (`scripts/verify_environment.py`):** `OVERALL STATUS: PASS` (Python `3.12.10`, TensorFlow `2.21.0`, CPU `/physical_device:CPU:0`).
- **Automated Test Suite (`pytest -v`):** `27/27` tests passing (`test_stage1_foundation.py`, `test_stage2_pipeline.py`, `test_prediction.py`, `test_gradcam.py`, `test_robustness.py`, `test_model_metadata.py`, `test_stage4_app.py`).
- **Streamlit Launch Smoke Test:** `streamlit run app.py --server.headless true --server.port 8509` returned HTTP `200`.

---

## Section 12 — Deployment

- **Local Launch:** `.\.venv\Scripts\Activate.ps1` then `streamlit run app.py`.
- **GitHub & Streamlit Community Cloud:** `.gitignore` excludes `.venv/`, raw/processed data, weights, and `.db` files; `docs/DEPLOYMENT_GUIDE.md` documents Python `3.12`, `app.py` entry point, and Release/LFS hosting for trained `.keras` weights.

---

## Section 13 — Complete Project Structure

See `docs/FINAL_PROJECT_AUDIT.md` and `README.md` for the full tree (`app.py`, `config/`, `src/`, `pages/`, `scripts/`, `tests/`, `data/`, `models/`, `reports/`, `docs/`, `assets/`).

---

## Section 14 — Current Project Status Matrix

- **Complete and tested:** Stage 1 environment/config/docs; Stage 3 metadata & validator; Stage 4 8-page Streamlit UI, SQLite DB, ReportLab PDFs; Stage 5 audit, deployment guide, and 27-test suite.
- **Implemented, unit-tested (awaiting real weights):** Stage 2 preprocessing/splitting/CNN/training/evaluation scripts; Stage 3 `TrafficSignPredictor`, `GradCAMExplainer`, `RobustnessTester`.
- **Blocked:** Automated download of `GTSRB_Final_Training_Images.zip` and `GTSRB_Final_Test_Images.zip` from `sid.erda.dk` (`~18.7 KB/s` throttling).

---

## Section 15 — How to Continue This Project

1. Download `GTSRB_Final_Training_Images.zip` and `GTSRB_Final_Test_Images.zip` from `https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html` and place them in `data/raw/archives/`.
2. Run in `.venv`:
   - `python scripts/download_dataset.py`
   - `python scripts/inspect_dataset.py`
   - `python scripts/prepare_dataset.py`
   - `python scripts/train_model.py` (or run on Google Colab GPU if CPU 40-epoch training is too slow)
   - `python scripts/evaluate_model.py`
   - `python scripts/verify_model.py`
3. Launch `streamlit run app.py` — all 8 pages will automatically activate live classification, Grad-CAM, Performance Lab charts, and Robustness inference.
4. **Warnings for Future Developers:** Do not use Python 3.15 with TensorFlow; do not apply horizontal/vertical flips to GTSRB signs; do not present Softmax confidence as calibrated probability or perturbation consistency as accuracy.

---

## Section 16 — References

1. Assemlali, H., & Sael, N. (2024). *Traffic Sign Classification using Deep Learning Comparative Study*. Procedia Computer Science, 233, 939–949. DOI: `10.1016/j.procs.2024.03.283`.
2. Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011). *The German Traffic Sign Recognition Benchmark: A Multi-class Classification Competition*. Proceedings of the IEEE International Joint Conference on Neural Networks (IJCNN 2011), pp. 1453–1460.
