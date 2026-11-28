# Final Project Audit — SignaVision AI

**Audit Date**: 2026-11-28  
**Project Root**: `SignaVision-AI`

---

## 1. Environment & Dependencies

- **Python**: `3.12.10` inside isolated `.venv` (`pip 25.0.1`).
- **Verified Stack (`scripts/verify_environment.py`)**: `TensorFlow 2.21.0` (CPU `/physical_device:CPU:0`), `NumPy 2.5.5`, `Pandas 2.3.3`, `OpenCV 4.14.0` (headless), `Pillow 12.3.0`, `Scikit-learn 1.9.1`, `Streamlit 1.67.0`, `Plotly 6.9.0`, `Matplotlib 3.11.2`, `ReportLab 4.5.1`, `SQLite3` (stdlib), `Pytest 9.2.0`.
- **Hardware**: Intel Core i3-1115G4, 8 GB RAM, Intel UHD Graphics (no dedicated GPU).

---

## 2. Feature & Artifact Status Matrix

| Area | Feature / Module | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Stage 1** | Python 3.12 `.venv` & `verify_environment.py` | **Complete and tested** | `OVERALL STATUS: PASS` |
| **Stage 1** | `config/settings.py` & directory tree | **Complete and tested** | `pathlib` relative + env overrides |
| **Stage 1** | Research docs (`RESEARCH_REFERENCE.md`, mapping) | **Complete and tested** | 6 paper inconsistencies documented |
| **Stage 2** | `GTSRB_Final_Test_GT.zip` | **Complete and tested** | Extracted to `data/raw/GTSRB/GT-final_test.csv` |
| **Stage 2** | `GTSRB_Final_Training_Images.zip` & `Test_Images.zip` | **Blocked** | ERDA server throttled to `~18.7 KB/s`; manual download needed |
| **Stage 2** | Dataset loader, inspector, splitter, preprocessor | **Implemented, unit-tested** | Tested on synthetic fixtures; awaiting full GTSRB execution |
| **Stage 2** | Custom CNN (`cnn_model.py`, `1,170,843` params) | **Implemented, unit-tested** | `last_conv` layer verified; architecture build/save/load tested |
| **Stage 2** | Trained weights (`traffic_sign_cnn.keras`) & metrics | **Blocked** | Depends on the two missing GTSRB image archives |
| **Stage 3** | `TrafficSignPredictor` & `image_validator.py` | **Implemented, unit-tested** | Tested with tiny deterministic fixture model |
| **Stage 3** | `GradCAMExplainer` (`gradcam.py`) | **Implemented, unit-tested** | Tested with fixture model + zero-gradient/missing-layer checks |
| **Stage 3** | `RobustnessTester` (`robustness_tester.py`) | **Implemented, unit-tested** | 5 perturbations + consistency comparison tested |
| **Stage 3** | `ModelMetadata` & 43-class `class_metadata.py` | **Complete and tested** | All 43 classes (`0..42`) verified |
| **Stage 4** | 8-page Streamlit app (`app.py` + `pages/*.py`) | **Complete and tested** | `AppTest` + HTTP `200` smoke test passed; honest pending states |
| **Stage 4** | SQLite `PredictionHistoryDB` (`history_db.py`) | **Complete and tested** | Parameterized queries, CRUD, search/filter tested |
| **Stage 4** | ReportLab PDF exports (`pdf_exporter.py`) | **Complete and tested** | Prediction, Performance, and Robustness PDFs verified |

---

## 3. Security & Cleanup Verification

- `.gitignore` excludes `.venv/`, `data/raw/*`, `data/processed/*`, `models/saved/*`, `models/checkpoints/*`, `*.db`, `*.sqlite*`, `__pycache__/`, `.pytest_cache/`.
- `1-s2.0-S1877050924006434-main.pdf` (`906,169` bytes) is preserved untouched.
- Uploaded images are validated in memory (JPG/JPEG/PNG, 10 MB limit) and never stored permanently.
