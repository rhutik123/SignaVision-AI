# Streamlit Web Application — SignaVision AI (Stage 4)

## 1. Overview

**SignaVision AI** is a multi-page Streamlit application (`app.py`) serving as the local frontend for 43-class GTSRB traffic sign recognition, Grad-CAM explainability, robustness experimentation, SQLite prediction history, and ReportLab PDF reporting.

---

## 2. Application Architecture & Pages

- **Entry Point**: [app.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/app.py) — configures `st.set_page_config`, injects global CSS from [assets/styles/theme.css](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/assets/styles/theme.css), and registers grouped `st.navigation` pages from [src/ui/navigation.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/ui/navigation.py).
- **8 Pages (`pages/`)**:
  1. `pages/overview.py` — Overview Dashboard (KPI cards, model status, recent SQLite activity)
  2. `pages/recognition.py` — Sign Recognition (JPG/JPEG/PNG upload, preview, top-3 Plotly chart, SQLite logging, PDF export)
  3. `pages/explainable_ai.py` — Explainable AI (Grad-CAM side-by-side original, heatmap, overlay on `last_conv`)
  4. `pages/performance_lab.py` — Model Performance Lab (Stage 2 metrics, training curves, confusion matrix, per-class F1, PDF export)
  5. `pages/robustness_lab.py` — Robustness Testing Lab (5 perturbations, visual preview, multi-transform experiment, PDF export)
  6. `pages/prediction_history.py` — Prediction History (SQLite search/filter, detail JSON, two-step clear history)
  7. `pages/sign_library.py` — Traffic Sign Library (43 GTSRB classes, search, category & ID filters)
  8. `pages/about.py` — About & Research Information (Assemlali & Sael 2024 DOI `10.1016/j.procs.2024.03.283`, Stallkamp et al. 2011)

---

## 3. Caching, Database & PDF Export

- **Model Caching**: `get_cached_predictor()` (`@st.cache_resource`) loads `TrafficSignPredictor` once per session and verifies `ModelMetadata.is_trained` before enabling classification or Grad-CAM.
- **Database**: `PredictionHistoryDB` ([src/database/history_db.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/database/history_db.py)) stores metadata only using parameterized SQLite queries (`data/metadata/prediction_history.db`); uploaded image bytes are never saved permanently.
- **PDF Export**: [src/reporting/pdf_exporter.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/reporting/pdf_exporter.py) generates in-memory ReportLab PDFs for individual predictions, model performance, and robustness experiments.

---

## 4. Local Execution (Windows PowerShell)

```powershell
cd C:\Users\swast\.gemini\antigravity\scratch\SignaVision-AI
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

## 5. Known Limitations

- Genuine classification, Grad-CAM attribution, and Model Performance Lab charts require Stage 2 trained weights (`models/saved/traffic_sign_cnn.keras`) and evaluation artifacts (`reports/model/`). Until Stage 2 training completes, those features display honest pending states.
