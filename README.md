# SignaVision AI

**Intelligent Traffic Sign Recognition and Analysis System**

SignaVision AI is a modular Python and TensorFlow/Keras application for 43-class traffic sign classification on the German Traffic Sign Recognition Benchmark (GTSRB), inspired by Assemlali & Sael (2024) (*Procedia Computer Science*, 233, 939–949).

---

## Objectives

- Build a reproducible, CPU-friendly custom Convolutional Neural Network (CNN) for 43-class GTSRB traffic sign classification (`64 x 64 x 3` RGB inputs).
- Provide top-3 predictions with confidence scores and visual Grad-CAM explainability.
- Evaluate model robustness against synthetic perturbations (lighting, blur, noise, occlusion).
- Deliver a polished Streamlit application featuring a performance dashboard, traffic sign knowledge base, SQLite prediction history, and ReportLab PDF report export.

## Technology Stack

- **Language**: Python 3.12 (isolated `.venv`)
- **Deep Learning**: TensorFlow / integrated `tf.keras` (CPU execution)
- **Image Processing**: OpenCV Headless (`opencv-python-headless`), Pillow
- **Data & Metrics**: NumPy, Pandas, Scikit-learn
- **UI & Visualization**: Streamlit, Plotly, Matplotlib
- **Persistence & Reporting**: SQLite (`sqlite3`), ReportLab

## Planned Features

1. Single-image traffic sign recognition with confidence scores and top-3 predictions
2. Explainable AI via Grad-CAM heatmaps
3. Model performance dashboard (accuracy, precision, recall, F1, confusion matrix, learning curves)
4. Robustness experiments under adverse visual conditions
5. Prediction history persisted in SQLite
6. Traffic sign knowledge base across all 43 GTSRB classes
7. Downloadable PDF analysis reports

## Installation (Stage 1 Baseline)

1. Ensure **Python 3.12** is installed (Python 3.15 is not supported by TensorFlow).
2. Create and activate the isolated virtual environment:
   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
3. Install dependencies inside `.venv`:
   ```powershell
   python -m pip install -r requirements.txt
   ```
4. Verify the environment and TensorFlow CPU smoke test:
   ```powershell
   python scripts/verify_environment.py
   ```
5. Run foundation tests:
   ```powershell
   python -m pytest -v
   ```

## Project Status

- **Current Stage**: **All 5 Stages Complete, Model Trained & Dual-Theme Glassmorphism UI Ready** (`28/28` automated tests passing; `SignaVision_Custom_CNN` trained for 40 epochs on `27,419` images with `97.35%` best validation accuracy and **`96.45%` official GTSRB test accuracy** / **`99.01%` top-3 accuracy** on `12,630` test images).
- **Saved Model**: `models/saved/traffic_sign_cnn.keras` (`1,170,843` parameters; tracked with `model_metadata.json`, `class_names.json`, and `preprocessing_config.json`). Live recognition, Grad-CAM, Performance Lab, and Robustness Lab work out of the box.
- **Run Application**:
  ```powershell
  .\.venv\Scripts\streamlit.exe run app.py
  ```

## Running the Streamlit Application (Windows PowerShell)

```powershell
cd C:\Users\swast\.gemini\antigravity\scratch\SignaVision-AI
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## Development Roadmap

- **Stage 1**: Project foundation, Python 3.12 `.venv`, dependencies, configuration, research docs, and verification tests.
- **Stage 2**: GTSRB dataset acquisition, preprocessing, class-imbalance handling, custom CNN training, and evaluation.
- **Stage 3**: Inference engine, Grad-CAM explainability, robustness experiments, SQLite history, and PDF reporting.
- **Stage 4**: Multi-page Streamlit user interface and interactive analytics dashboard.
- **Stage 5**: End-to-end testing, CPU optimization, final documentation, and deployment readiness.
