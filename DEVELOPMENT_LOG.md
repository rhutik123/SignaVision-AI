# Development Log — SignaVision AI

All completed tasks, technical decisions, issues encountered, and resolutions are recorded chronologically below.

---

## 2026-11-28 — Stage 1: Project Foundation and Environment

### Completed Tasks

1. **Workspace & Research Paper Inspection**
   - Verified `1-s2.0-S1877050924006434-main.pdf` (906,169 bytes) in `SignaVision-AI/` and preserved it untouched.
   - Read all 11 pages of Assemlali & Sael (2024), *Traffic Sign Classification using Deep Learning Comparative Study* (`10.1016/j.procs.2024.03.283`).

2. **Python 3.12 Runtime & Isolated Virtual Environment**
   - Installed `Python 3.12.10` per-user via official `python-3.12.10-amd64.exe` (legacy `py.exe` lacked `py install`).
   - Created `.venv` with Python `3.12.10` and `pip 25.0.1`.

3. **Dependency Configuration & Verification**
   - Installed `tensorflow==2.21.0` and all stack dependencies into `.venv`.
   - Verified `scripts/verify_environment.py`: `OVERALL STATUS: PASS`.

4. **Foundation Tests**
   - `pytest -v`: 6/6 passed.

---

## 2026-11-28 — Stage 2: GTSRB Dataset Preparation & Custom CNN Pipeline

### Completed Tasks

1. **Configuration & Stage 2 Modules**
   - Extended `config/settings.py` with Stage 2 paths (`archives_dir`, `gtsrb_dir`, `processed_images_dir`, manifests, saved model/metadata paths) and callback patience parameters.
   - Implemented dataset & preprocessing modules: `src/data/class_names.py`, `src/data/dataset_loader.py`, `src/data/dataset_inspector.py`, `src/data/dataset_splitter.py`, `src/preprocessing/image_processor.py`, `src/preprocessing/augmentation.py`.
   - Implemented training & evaluation modules: `src/training/cnn_model.py` (with `last_conv` layer for Grad-CAM), `src/training/class_weights.py`, `src/training/callbacks.py`, `src/training/trainer.py`, `src/evaluation/metrics.py`, `src/evaluation/visualizations.py`, `src/evaluation/evaluator.py`.
   - Implemented CLI scripts: `scripts/download_dataset.py`, `scripts/inspect_dataset.py`, `scripts/prepare_dataset.py`, `scripts/train_model.py`, `scripts/evaluate_model.py`, `scripts/verify_model.py`.

2. **Official GTSRB Archive Acquisition (Partial — External Bandwidth Bottleneck)**
   - Inspected `https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html`.
   - Downloaded, verified (`verify_zip_integrity`), and extracted `GTSRB_Final_Test_GT.zip` (`99,620` bytes) -> `data/raw/GTSRB/GT-final_test.csv`.
   - Measured `sid.erda.dk` download speed on `GTSRB_Final_Test_Images.zip` (`88,978,620` bytes) via `curl.exe`: ~`18.7 KB/s` (`375,725` bytes in 20s), projecting ~79 minutes for Test Images and >3 hours for `GTSRB_Final_Training_Images.zip` (`276,294,756` bytes). Halted automated download per timeout policy without substituting unofficial copies.

3. **Unit & Smoke Tests**
   - Added `tests/test_stage2_pipeline.py` (5 tests covering annotation loading, PPM decoding/RGB/64x64/PNG cache, track-aware splitting, class weights, CNN output shape/probability/save-load).
   - Ran `pytest -v`: **11/11 passed in 7.70s**.

4. **Documentation**
   - Created `docs/MODEL_DEVELOPMENT.md` and updated `README.md`, `DATASET_GUIDE.md`, `PROJECT_PLAN.md`, and `DEVELOPMENT_LOG.md`.

---

## 2026-11-28 — Stage 3: AI Intelligence Layer

### Completed Tasks

1. **Model & Filesystem Inspection**
   - Confirmed `models/saved/traffic_sign_cnn.keras` and `models/saved/model_metadata.json` do not exist yet (awaiting Stage 2 training).

2. **Class Metadata & Model Inspection**
   - Created `src/data/class_metadata.py` with structured category, description, and road instruction for all 43 GTSRB classes (`0..42`), backed by `GTSRB_CLASS_NAMES`.
   - Created `src/prediction/model_metadata.py` (`ModelMetadata`) to inspect model availability, genuine training status, parameters, validation metrics, and official test metrics gracefully.

3. **Prediction Engine, Grad-CAM & Robustness**
   - Created `src/prediction/image_validator.py` and `src/prediction/predictor.py` (`TrafficSignPredictor`) reusing `resize_and_normalize` (`64x64x3` RGB) with strict input and probability validation.
   - Created `src/explainability/gradcam.py` (`GradCAMExplainer`) targeting `last_conv` via `tf.GradientTape` with safe zero/NaN-gradient handling.
   - Created `src/robustness/robustness_tester.py` (`RobustnessTester`) with brightness, contrast, Gaussian noise, Gaussian blur, and small rotation perturbations (no flips).
   - Exported clean Streamlit-free interfaces in `src/prediction/__init__.py`, `src/explainability/__init__.py`, and `src/robustness/__init__.py`.

4. **Testing & Documentation**
   - Added `tests/test_prediction.py`, `tests/test_gradcam.py`, `tests/test_robustness.py`, and `tests/test_model_metadata.py` using tiny deterministic fixture models (never presented as trained weights).
   - Created `docs/AI_INTELLIGENCE_LAYER.md` and updated `README.md` and `DEVELOPMENT_LOG.md`.

---

## 2026-11-28 — Stage 4: Complete Streamlit Web Application

### Completed Tasks

1. **Pre-Implementation Audit**
   - Created `docs/STAGE_4_AUDIT.md` verifying environment, package versions (`streamlit 1.67.0`, `plotly 6.9.0`, `reportlab 4.5.1`), missing trained weights, and existing 23/23 passing tests.

2. **Database & PDF Reporting**
   - Implemented parameterized SQLite `PredictionHistoryDB` in `src/database/history_db.py` (stores prediction metadata only, no uploaded image bytes).
   - Implemented ReportLab PDF generators in `src/reporting/pdf_exporter.py` for predictions, model performance, and robustness experiments.

3. **Centralized UI Theme & 8-Page Streamlit App**
   - Created `assets/styles/theme.css`, `src/ui/theme.py`, `src/ui/styles.py`, `src/ui/navigation.py`, and `src/ui/components.py` (`@st.cache_resource` model loading).
   - Built `app.py` and all 8 pages under `pages/` (`overview.py`, `recognition.py`, `explainable_ai.py`, `performance_lab.py`, `robustness_lab.py`, `prediction_history.py`, `sign_library.py`, `about.py`) with honest pending states when trained weights are absent.

4. **Testing & Documentation**
   - Added `tests/test_stage4_app.py` (navigation, SQLite CRUD/filtering, ReportLab PDFs, and `AppTest` smoke tests across `app.py` and all 8 pages).
   - Created `docs/STREAMLIT_APPLICATION.md` and updated `README.md` and `DEVELOPMENT_LOG.md`.

---

## 2026-11-28 — Stage 5: Final Testing, QA, Documentation & Handoff

### Completed Tasks

1. **Complete Project Audit & Deployment Readiness**
   - Created `docs/FINAL_PROJECT_AUDIT.md` and `docs/DEPLOYMENT_GUIDE.md`.
   - Verified `.gitignore`, `requirements.txt`, `pyproject.toml`, `1-s2.0-S1877050924006434-main.pdf` preservation, and `scripts/verify_environment.py` (`PASS`).

2. **PDF Polish & Final Handoff Report**
   - Added consistent page-number footers to `src/reporting/pdf_exporter.py`.
   - Authored `docs/FINAL_PROJECT_STATUS_REPORT.md` and generated `reports/SignaVision_AI_Final_Project_Status_Report.pdf`.

3. **Final Automated Verification**
   - Executed `pytest -v` (`27/27` passed) and verified the generated final PDF report.

---

## 2026-11-28 — Stage 2 Completion: GTSRB Dataset Preparation, Training & Evaluation

### Completed Tasks

1. **Archive Verification & Extraction**
   - Verified ZIP integrity and extracted `GTSRB_Final_Training_Images.zip` (`276,294,756` bytes), `GTSRB_Final_Test_Images.zip` (`88,978,620` bytes), and `GTSRB_Final_Test_GT.zip` (`99,620` bytes).
   - `scripts/inspect_dataset.py` verified `39,209` training images (`1,307` tracks), `12,630` test images, `51,839` total across `43` classes (`0..42`), with `0` missing and `0` corrupted images.

2. **Preprocessing & Track-Aware Splitting**
   - `scripts/prepare_dataset.py` cached all `51,839` images as `64x64x3` lossless PNGs (`errors=0`) and created `StratifiedGroupKFold(n_splits=10, val_folds=3)` manifests (`27,419` train / `11,790` validation / `12,630` test, `0` track or path overlap).

3. **Custom CNN Training, Evaluation & Verification**
   - `scripts/train_model.py` trained `SignaVision_Custom_CNN` (`1,170,843` params) for `40` epochs (`5,578.58s` on CPU): Best Epoch `36`, Best Train Acc `97.28%`, Best Val Acc `97.35%` (`val_loss=0.1256`).
   - `scripts/evaluate_model.py` evaluated on `12,630` untouched official test images: **Accuracy `96.45%` (`0.96445`)**, **Top-3 Accuracy `99.01%` (`0.990103`)**, **Macro F1 `0.9363`**, **Weighted F1 `0.9638`**.
   - `scripts/verify_model.py` passed all checks on `12/12` official test images (`12/12` correct).

---

## 2026-11-28 — Post-Audit Fix: Grad-CAM Pre-Softmax Logit Gradients

### Completed Tasks

1. **Root Cause & Fix (`src/explainability/gradcam.py`)**
   - Diagnosed `degenerate_zero_gradients` on the trained CNN (`status` returned on 100%-confident predictions): post-Softmax differentiation suffered from Softmax saturation (`p*(1-p) ≈ 0`), and pre-BN/ReLU `last_conv` activations produced negative weighted maps.
   - Updated `_get_grad_model()` and `explain()` to compute `GradientTape` gradients w.r.t. **pre-Softmax class logits** (preserving original trained weights untouched) and safely min-max normalize negative pre-BN/ReLU weighted maps when gradients are non-zero.

2. **Verification**
   - Tested live Grad-CAM on `10` genuine official GTSRB test images: `10/10` returned `status="ok"` with non-zero spatial variation (`hm_std` `0.0806–0.2554`) and exact `(H, W, 3)` overlay shapes.
   - Added `test_gradcam_saturated_softmax_produces_nonzero_gradients` to `tests/test_gradcam.py` (`28/28` tests passing).

---

## 2026-11-28 — UI/UX Redesign (Soft Midnight + Teal)

### Completed Tasks

1. **Permanent Soft Midnight + Teal Design System**
   - Created `.streamlit/config.toml` (`base="dark"`, `#17232D` bg, `#22323E` surface, `#78B9AE` primary, `#E1E8EC` text).
   - Overhauled `assets/styles/theme.css` and `src/ui/theme.py` (Plotly dark styling, card/button/input/uploader/tab/expander contrast fixes, `150ms–220ms` transitions, and `prefers-reduced-motion` support).

2. **Sidebar, Components & All 8 Pages**
   - Updated `src/ui/navigation.py` with `:material/*:` icons and `app.py` with inline SVG emblem + branded sidebar footer.
   - Enhanced all 8 pages (`pages/*.py`) including 3-column Sign Library cards and the academic `About & Research` page with Rhutik Krushna Bhoir's profile card.

---

## 2026-11-28 — Complete Glassmorphism UI Redesign Using Tailwind CSS

### Completed Tasks

1. **Local Compiled Tailwind CSS & Dual-Theme Architecture**
   - Added `tailwind.config.js` and `assets/styles/input.css`, compiled locally via Tailwind CSS v3.4.17 standalone CLI to `assets/styles/tailwind.compiled.css` (zero CDN dependency).
   - Implemented **Midnight Aurora (Dark)** (`#0B1220`, `#5EEAD4`, `#A78BFA`, `#F5C878`) and **Soft Frost (Light)** (`#F1F5F4`, `#0F766E`, `#7C3AED`, `#C18A35`) in `src/ui/theme.py` and `src/ui/styles.py`, persisted across reruns and browser refreshes via `st.session_state` + `st.query_params["theme"]`.

2. **Glassmorphism Components, Dual-Theme Plotly & Browser Visual Audit**
   - Updated `app.py`, `src/ui/components.py`, and all 8 `pages/*.py` with `.sv-glass` / `.sv-glass-elevated` translucent panels, dual-theme Plotly charts (`paper_bgcolor="rgba(0,0,0,0)"`), inline base64 sign thumbnails in `Traffic Sign Library`, and responsive `800px` / `1440px` layouts.
   - Verified Dark Mode, Light Mode toggle/refresh persistence, and all pages via live browser inspection and `pytest -v` (`28/28` passed).
10. **Glassmorphism Refinements & UI Bug Fixes**:
    - Softened Light Mode (`Soft Frost`) palette (`#E6ECE9` main bg, `#E1E9E5` secondary bg, `rgba(247, 250, 248, 0.78)` main glass, `rgba(250, 252, 250, 0.88)` elevated surfaces, `rgba(115, 140, 129, 0.22)` borders, `#0F766E` primary, `#7856B8` secondary, `#24332F` text, `#53655E` secondary text, `#788981` muted text) in `src/ui/theme.py` while keeping Dark Mode (`Midnight Aurora`) intact.
    - Enhanced `.sv-glass` (`blur(18px)` and inner top highlight `--sv-inner-highlight`), added theme-aware diagonal/wavy background SVG pattern (`--sv-pattern` on `.stApp::before` with `pointer-events: none` and `z-index: 0`), and fixed Light Mode contrast on sidebar labels, section headers, and tooltip icons.
    - Implemented fixed-top / scrollable-middle / fixed-bottom sidebar layout in `assets/styles/input.css` and `app.py`, pinning `Documentation` -> `About & Research` and the theme switcher at the bottom without duplicating it in `nav[data-testid="stSidebarNav"]`.
    - Fixed the literal `</div>` HTML leak in `src/ui/components.py` (`render_metric_card`) by eliminating blank lines inside CommonMark HTML blocks, widened the `Predicted Sign` metric column (`[1.85, 0.95, 1.2]`), and cleaned up `Top-3 Candidate Confidence (%)` Plotly axis labels and margins in `pages/recognition.py`.
    - Verified via `tailwindcss.exe --minify` (`329ms`), `pytest -v` (`28 passed, 36 warnings in 13.44s`), and live browser inspection on `http://localhost:8514` in both Dark and Light Modes with genuine `sample_sign.png` inference.
11. **Complete UI Repair, Code Cleanup & Visual Consistency Fix**:
    - Removed obsolete `assets/styles/theme.css` (565 lines from Warm Carbon + Eucalyptus) and updated `.streamlit/config.toml` to Midnight Aurora base tokens (`#0B1220`, `#111B2E`, `#5EEAD4`, `#F1F5F9`).
    - Fixed Tailwind CLI build CWD issue (`Set-Location` into project root) so all utility classes (`grid`, `grid-cols-2`, `p-5`, `p-4`, `min-h-[136px]`, etc.) compile into `assets/styles/tailwind.compiled.css` with zero content warnings (`Done in 486ms`).
    - Eliminated CommonMark 4-space-indented multiline HTML blocks across `src/ui/components.py`, `pages/overview.py`, `pages/prediction_history.py`, `pages/sign_library.py`, and `pages/about.py` so every dashboard card, architecture grid, and table renders inside its intended glass container.
    - Updated Soft Frost Light Mode tokens in `src/ui/theme.py` (`#E5ECE8` bg, `#DFE8E3` secondary bg, `#DCE7E1` sidebar, `rgba(247, 250, 248, 0.88)` main glass, `rgba(250, 252, 250, 0.94)` elevated, `#08796F` primary, `#7451A8` secondary, `#20332D` text, `#465D53` secondary text, `#63786D` muted text, `#B8CAC0` borders).
    - Fixed Light Mode contrast and widget styling in `assets/styles/input.css` for disabled buttons (`opacity: 1`, `cursor: not-allowed`), explicit `.sv-icon-chip` SVG sizing/strokes, `st.info` / `[data-testid="stAlert"]` banners, `stTextInput`, and Streamlit 1.57 React Aria widgets (`[data-testid="stTab"]`, `.react-aria-ComboBox`, `.react-aria-Popover`).
    - Verified `pytest -v` (`28 passed, 36 warnings in 13.58s`) and live Dark/Light visual matrix across all 8 pages on `http://localhost:8516` (`1440x900`, zero JS console errors, zero horizontal overflow).
