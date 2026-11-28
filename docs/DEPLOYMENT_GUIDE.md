# Deployment Guide — SignaVision AI

## 1. Local Execution (Windows PowerShell)

```powershell
cd C:\Users\swast\.gemini\antigravity\scratch\SignaVision-AI
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

---

## 2. GitHub Preparation

- **Recommended Repository Description**:  
  `SignaVision AI — Modular 43-class GTSRB traffic sign recognition system with TensorFlow/Keras CNN, Grad-CAM explainability, robustness testing, SQLite history, ReportLab PDF export, and Streamlit UI.`
- **Verify Before Pushing**:
  - `.gitignore` excludes `.venv/`, `data/raw/*`, `data/processed/*`, `models/saved/*`, `models/checkpoints/*`, `*.db`, and caches.
  - No secrets or API keys exist in source files.
- **Handling Large Model Weights (`traffic_sign_cnn.keras`)**:
  - Once Stage 2 training produces `models/saved/traffic_sign_cnn.keras`, avoid committing large binary weights directly to ordinary Git history. Instead, attach the `.keras` file to a **GitHub Release** (or store via Git LFS / external object storage) and download it into `models/saved/` during setup.

---

## 3. Streamlit Community Cloud Readiness

| Requirement | Current Status | Notes |
| :--- | :--- | :--- |
| **Entry Point** | Ready | `app.py` at repository root |
| **Dependencies** | Ready | `requirements.txt` (CPU TensorFlow, headless OpenCV) |
| **Python Version** | Compatible (`3.12`) | Select Python `3.12` in Streamlit Cloud Advanced Settings |
| **Relative Paths** | Ready | All paths resolved via `pathlib` in `config/settings.py` |
| **Trained Model Weights** | **Pending** | Must be trained in Stage 2 and fetched at startup or via Git LFS/Release |
| **SQLite Persistence** | **Ephemeral on Cloud** | Streamlit Community Cloud resets local filesystem on redeploy/sleep |

### Deployment Steps (Once Trained Model Is Hosted)
1. Push clean repository to GitHub.
2. In Streamlit Community Cloud, select the repository, branch (`main`), and main file path `app.py`.
3. Under **Advanced Settings**, set **Python version** to `3.12`.
4. Ensure `models/saved/traffic_sign_cnn.keras` and `models/saved/model_metadata.json` are available (via Release download or Git LFS) before expecting live inference.
