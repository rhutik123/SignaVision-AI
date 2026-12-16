<div align="center">

# 🚦 SignaVision AI

### SEE THE SIGN. UNDERSTAND THE PREDICTION.

**An Intelligent Traffic Sign Recognition & Explainable AI Platform**

A deep-learning application that recognizes 43 traffic sign categories, explains its predictions using Grad-CAM, evaluates model robustness under visual distortions, and provides an interactive analytical dashboard.

<br>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit Learn](https://img.shields.io/badge/Scikit--learn-1.9-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

<br>

![Model Accuracy](https://img.shields.io/badge/Official_Test_Accuracy-96.45%25-success?style=flat-square)
![Top 3 Accuracy](https://img.shields.io/badge/Top--3_Accuracy-99.01%25-blue?style=flat-square)
![Classes](https://img.shields.io/badge/Traffic_Sign_Classes-43-purple?style=flat-square)
![Tests](https://img.shields.io/badge/Automated_Tests-28_Passing-success?style=flat-square)

<br>

**Deep Learning** &nbsp; • &nbsp; **Computer Vision** &nbsp; • &nbsp; **Explainable AI** &nbsp; • &nbsp; **Model Robustness**

</div>

---

## 🧠 About the Project

Traffic sign recognition is an important component of Intelligent Transportation Systems (ITS). Recognizing road signs accurately helps autonomous vehicles and driver-assistance systems interpret road regulations and driving conditions.

However, real-world traffic sign images are not always ideal.

Lighting changes, image blur, noise, and other visual disturbances can affect the quality of an image and make classification more difficult.

**SignaVision AI explores this problem through a custom Convolutional Neural Network trained on the German Traffic Sign Recognition Benchmark (GTSRB).**

The project goes beyond basic classification by integrating explainability, robustness testing, model evaluation, and an interactive web application.

Users can upload a traffic sign image, receive a predicted class with confidence scores, inspect the model's visual attention through Grad-CAM, and experiment with different image distortions.

### What makes SignaVision AI different?

<div align="center">

| 🔍 Recognize | 🧩 Explain | 🛡️ Evaluate | 📊 Analyze |
|:---:|:---:|:---:|:---:|
| 43-class CNN | Grad-CAM | Robustness Lab | Performance Lab |
| Image classification | Visual heatmaps | Five perturbations | Evaluation metrics |

</div>

---

## 📈 Model Performance

The custom CNN was trained and evaluated using the official GTSRB dataset.

The following results come from the repository's saved model metadata and final verification report.

<div align="center">

<table>
<tr>
<td align="center" width="33%">

# 96.45%

**Official Test Accuracy**

12,630 test images

</td>
<td align="center" width="33%">

# 99.01%

**Top-3 Accuracy**

Correct class in top 3

</td>
<td align="center" width="33%">

# 97.35%

**Best Validation Accuracy**

Best epoch: 36

</td>
</tr>
</table>

</div>

### Detailed Evaluation Metrics

| Metric | Official Test Result |
|---|---:|
| Accuracy | 96.45% |
| Top-3 Accuracy | 99.01% |
| Macro Precision | 93.87% |
| Macro Recall | 94.82% |
| Macro F1-Score | 93.63% |
| Weighted Precision | 96.95% |
| Weighted Recall | 96.45% |
| Weighted F1-Score | 96.38% |

**Evaluation scope:** 12,630 official GTSRB test images, kept separate from training and validation.

These are the project's measured results, not accuracy figures copied from the research paper.

---

## ✨ Features

<div align="center">

<table>
<tr>
<td width="50%" valign="top">

### 🚦 Traffic Sign Recognition

- 43-class classification.
- JPG, JPEG, and PNG uploads.
- Predicted sign identification.
- Confidence scores.
- Top-3 candidate predictions.
- Input image validation.

</td>
<td width="50%" valign="top">

### 🧩 Explainable AI

- Grad-CAM visualization.
- Original image comparison.
- Heatmap generation.
- Heatmap overlay.
- CNN feature attribution.
- Visual inspection of model attention.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📊 Model Performance Lab

- Overall evaluation metrics.
- Accuracy and loss curves.
- Confusion matrix.
- Per-class precision.
- Per-class recall.
- Per-class F1-score.
- Downloadable performance reports.

</td>
<td width="50%" valign="top">

### 🛡️ Robustness Testing Lab

- Brightness perturbation.
- Contrast perturbation.
- Gaussian noise.
- Gaussian blur.
- Small image rotation.
- Multi-transform experiments.
- Prediction consistency analysis.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 🕘 Prediction History

- SQLite-backed history.
- Search and filtering.
- Prediction details.
- Stored classification metadata.
- JSON inspection.
- Controlled history deletion.

</td>
<td width="50%" valign="top">

### 📚 Traffic Sign Library

- All 43 GTSRB classes.
- Sign names and descriptions.
- Sign categories.
- Road instructions.
- Search and filtering.
- Class-based navigation.

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 📄 PDF Reporting

- Individual prediction reports.
- Model performance reports.
- Robustness experiment reports.
- In-memory PDF generation.
- Downloadable analysis.

</td>
<td width="50%" valign="top">

### 🎨 Interactive Dashboard

- Eight Streamlit pages.
- Dark and light themes.
- Interactive Plotly visualizations.
- KPI cards.
- Recent prediction activity.
- Cached model loading.

</td>
</tr>
</table>

</div>

---

# 🔬 The Machine Learning Pipeline

## 1. Dataset: German Traffic Sign Recognition Benchmark

SignaVision AI uses the **German Traffic Sign Recognition Benchmark (GTSRB)**.

GTSRB is a publicly available traffic sign image classification benchmark containing 43 different traffic sign categories.

<div align="center">

| Dataset Property | Value |
|:---|---:|
| Total Images | 51,839 |
| Training Images | 39,209 |
| Validation Images | 11,790 |
| Official Test Images | 12,630 |
| Traffic Sign Classes | 43 |
| Image Format | PPM |
| Model Input | 64 × 64 × 3 RGB |

</div>

### Dataset Characteristics

The dataset contains:

- Speed limit signs.
- Warning signs.
- Prohibitory signs.
- Mandatory direction signs.
- Priority signs.
- Road condition signs.
- Other traffic regulations.

The dataset is also significantly imbalanced.

For example, some classes contain thousands of training images, while others contain only a few hundred.

This makes class balancing and evaluation particularly important.

### Dataset Integrity

The project includes dataset inspection utilities that check:

- Missing images.
- Corrupted images.
- Duplicate image paths.
- Annotation consistency.
- Class distribution.
- Image dimensions.
- Physical traffic sign track identifiers.

The dataset preparation pipeline verified all 51,839 images across 43 classes.

---

## 2. Data Preprocessing

All input images are standardized before being passed to the CNN.

### Preprocessing Workflow

```mermaid
flowchart TD
    A[Original GTSRB Images] --> B[Image Decoding]
    B --> C[Convert to RGB]
    C --> D[Resize to 64 x 64]
    D --> E[Cache as PNG]
    E --> F[Load Through tf.data]
    F --> G[Normalize to 0-1]
    G --> H[Model Input]
```

### Image Standardization

| Operation | Configuration |
|---|---|
| Color Space | RGB |
| Image Height | 64 pixels |
| Image Width | 64 pixels |
| Channels | 3 |
| Data Type | float32 |
| Normalization | Divide by 255 |
| Value Range | 0.0–1.0 |
| ROI Cropping | Disabled |

Processed images are cached as lossless PNG files to reduce repeated image decoding during training.

The TensorFlow data pipeline performs normalization and batching.

### Train / Validation / Test Separation

One of the important design decisions in this project is the use of **track-aware data splitting**.

Images from the same physical traffic sign track should not appear in both training and validation sets, as that could lead to overly optimistic evaluation.

The project uses:

`StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)`

Three folds are combined for validation and seven for training.

<div align="center">

| Split | Images | Purpose |
|:---|---:|:---|
| Training | 27,419 | Model learning |
| Validation | 11,790 | Model selection and tuning |
| Official Test | 12,630 | Final evaluation |
| **Total** | **51,839** | |

</div>

The final verification confirmed:

- Zero image-path overlap between training and validation.
- Zero physical-track overlap between training and validation.
- All 43 classes represented in both training and validation.
- Official test data isolated from training and validation.

### Class Imbalance Handling

The training pipeline uses balanced class weights calculated from training labels.

This gives underrepresented classes greater influence during optimization.

### Data Augmentation

Moderate orientation-preserving augmentation is applied during training.

| Augmentation | Configuration |
|---|---|
| Rotation | Small rotations |
| Translation | Width and height shifts |
| Zoom | Approximately ±8% |
| Contrast | 0.10 |
| Brightness | 0.08 |

Horizontal and vertical flips are deliberately excluded because reversing a traffic sign can change its meaning.

Augmentation is applied only to training data.

---

## 3. Custom CNN Architecture

SignaVision AI uses a custom Convolutional Neural Network rather than relying on a large pretrained architecture.

The model was designed around the project's CPU-only training constraints.

### Architecture Overview

```mermaid
flowchart TD
    A["Input Image<br/>64 × 64 × 3"] --> B["Conv2D<br/>16 Filters"]
    B --> C["BatchNorm + ReLU"]
    C --> D["MaxPooling"]

    D --> E["Conv2D<br/>32 Filters"]
    E --> F["BatchNorm + ReLU"]
    F --> G["MaxPooling"]

    G --> H["Conv2D<br/>64 Filters"]
    H --> I["BatchNorm + ReLU"]
    I --> J["MaxPooling"]

    J --> K["Conv2D<br/>128 Filters"]
    K --> L["BatchNorm + ReLU"]
    L --> M["MaxPooling"]

    M --> N["Flatten"]
    N --> O["Dense 512"]
    O --> P["ReLU + BatchNorm"]
    P --> Q["Dropout 0.5"]
    Q --> R["Dense 43"]
    R --> S["Softmax Output"]
```

### Layer Configuration

| Layer | Configuration |
|---|---|
| Input | 64 × 64 × 3 |
| Convolution Block 1 | 16 filters, 3 × 3 |
| Convolution Block 2 | 32 filters, 3 × 3 |
| Convolution Block 3 | 64 filters, 3 × 3 |
| Convolution Block 4 | 128 filters, 3 × 3 |
| Normalization | BatchNormalization |
| Activation | ReLU |
| Pooling | MaxPooling2D |
| Fully Connected | Dense 512 |
| Regularization | Dropout 0.5 |
| Output | Dense 43, Softmax |

### Model Parameters

<div align="center">

| Parameter | Value |
|---|---:|
| Total Parameters | 1,170,843 |
| Trainable Parameters | 1,169,339 |
| Non-trainable Parameters | 1,504 |

</div>

### Training Configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | Categorical Crossentropy |
| Batch Size | 16 |
| Maximum Epochs | 40 |
| Random Seed | 42 |
| Early Stopping Patience | 7 |
| Learning Rate Reduction Patience | 3 |
| Learning Rate Reduction Factor | 0.5 |

Additional callbacks include:

- ModelCheckpoint.
- EarlyStopping.
- ReduceLROnPlateau.
- CSVLogger.

### Actual Training Results

The model completed 40 training epochs.

| Metric | Result |
|---|---:|
| Training Duration | Approximately 93 minutes |
| Best Epoch | 36 |
| Best Training Accuracy | 97.28% |
| Best Validation Accuracy | 97.35% |
| Best Validation Loss | 0.1256 |

**Training environment:** Windows 11, Intel Core i3-1115G4 CPU, 8 GB RAM.

The training configuration was intentionally kept CPU-friendly rather than relying on GPU acceleration or large pretrained architectures.

---

# 🧩 Explainable AI — Grad-CAM

A model predicting the correct class does not automatically explain why it made that prediction.

SignaVision AI integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)** to visualize the image regions that influence a particular prediction.

### How Grad-CAM Works

Grad-CAM uses gradients flowing into a selected convolutional layer to generate a class-specific localization map.

In this project, the target convolutional layer is:

`last_conv`

The generated heatmap can be used to inspect which spatial regions contributed to the selected class prediction.

### Visualization Workflow

```mermaid
flowchart TD
    A[Input Image] --> B[Trained CNN]
    B --> C[Predicted Class]
    C --> D[Gradient Computation]
    D --> E[Feature Map Weighting]
    E --> F[Grad-CAM Heatmap]
    F --> G[Overlay on Original Image]
    G --> H[Visual Explanation]
```

### Grad-CAM Interface

The Explainable AI page provides a visual comparison of:

- Original traffic sign image.
- Grad-CAM heatmap.
- Heatmap overlay.

The heatmap is intended as a visual explanation of model attention, not a guarantee that the model's reasoning is correct.

The implementation also handles numerical edge cases such as zero or non-finite gradients.

The final verification successfully generated non-zero Grad-CAM heatmaps for ten genuine official test images.

---

# 🛡️ Robustness Testing Lab

A traffic sign classifier should be evaluated under conditions that alter the appearance of an image.

The Robustness Lab allows users to apply synthetic image perturbations and observe how predictions change.

### Supported Perturbations

<div align="center">

| Perturbation | Simulates |
|:---:|---|
| ☀️ Brightness | Lighting changes |
| 🎚️ Contrast | Contrast variations |
| 🌫️ Gaussian Blur | Image blur |
| 📡 Gaussian Noise | Sensor or image noise |
| 🔄 Small Rotation | Changes in image orientation |

</div>

### Experiment Workflow

```mermaid
flowchart TD
    A[Select Test Image] --> B[Load Trained Model]
    B --> C[Generate Perturbed Images]
    C --> D[Run Classification]
    D --> E[Compare Predictions]
    E --> F[Calculate Consistency]
    F --> G[Visualize Results]
    G --> H[Export PDF Report]
```

### Robustness Evaluation

The system can examine:

- Original prediction.
- Prediction under each perturbation.
- Confidence changes.
- Classification consistency.
- Experiment-level results.

The final verification confirmed that the robustness experiment workflow successfully executed against a genuine official test image and the trained model.

**Important:** Synthetic perturbation experiments are controlled tests. They do not establish real-world performance under every weather, camera, road, or environmental condition.

---

# 📊 Model Performance Lab

The Performance Lab provides a detailed view of the trained model's evaluation results.

### Available Visualizations

- Training accuracy.
- Training loss.
- Learning-rate progression.
- Confusion matrix.
- Per-class precision.
- Per-class recall.
- Per-class F1-score.

### Evaluation Metrics

The project calculates:

| Metric | Purpose |
|---|---|
| Accuracy | Overall classification correctness |
| Top-3 Accuracy | Correct class appears among the three highest predictions |
| Precision | Reliability of positive predictions |
| Recall | Ability to identify actual class instances |
| F1-Score | Balance between precision and recall |
| Confusion Matrix | Detailed classification error analysis |

Both macro and weighted metrics are reported.

Macro metrics treat each class equally, while weighted metrics account for the number of samples in each class.

The repository also contains saved evaluation artifacts under `reports/model/`.

---

# 🖥️ Streamlit Application

SignaVision AI includes a multi-page Streamlit application that brings the machine-learning pipeline and analysis tools together.

The application contains eight pages.

<div align="center">

| Page | Functionality |
|:---:|---|
| 🏠 Overview | KPI cards, model status, recent activity |
| 🚦 Recognition | Upload images and classify traffic signs |
| 🧩 Explainable AI | Grad-CAM visualizations |
| 📊 Performance Lab | Training and evaluation analytics |
| 🛡️ Robustness Lab | Synthetic perturbation experiments |
| 🕘 Prediction History | Search and inspect past predictions |
| 📚 Sign Library | Browse all 43 traffic sign classes |
| ℹ️ About | Project and research information |

</div>

### Overview Dashboard

The main dashboard provides a consolidated view of the system.

It includes:

- Model availability and training status.
- Evaluation metrics.
- Recent prediction activity.
- Navigation to analytical tools.

### Recognition Page

Users can upload a traffic sign image and receive:

- Predicted traffic sign.
- Confidence score.
- Top-3 predictions.
- Interactive confidence visualization.
- Downloadable PDF prediction report.

### Prediction History

Prediction metadata is stored in a local SQLite database.

The database stores prediction information rather than permanently storing uploaded image bytes.

This includes information needed to review previous classification activity.

### Model Caching

The application uses Streamlit's `st.cache_resource` to avoid loading the trained TensorFlow model repeatedly during normal page interactions.

Model metadata is checked before enabling classification and Grad-CAM functionality.

---

# 🗄️ Persistence and PDF Reporting

## SQLite Prediction History

The application uses SQLite through Python's standard `sqlite3` library.

Database location:

```text
data/metadata/prediction_history.db
```

The `PredictionHistoryDB` service provides database operations using parameterized SQL queries.

**Privacy-oriented design:** Uploaded image bytes are not permanently stored in the prediction history database.

## PDF Report Generation

SignaVision AI uses ReportLab to generate PDF documents in memory.

Three report categories are supported:

| Report | Contents |
|---|---|
| Prediction Report | Individual classification results |
| Performance Report | Model evaluation metrics and analysis |
| Robustness Report | Perturbation experiment results |

The reports can be downloaded directly through the Streamlit interface.

---

# 🏗️ Project Architecture

SignaVision AI follows a modular Python architecture.

Machine-learning functionality is separated into independent modules so that dataset preparation, training, inference, explainability, robustness testing, and reporting can be developed and tested independently.

### Architecture Overview

```mermaid
flowchart TB
    U[User] --> UI[Streamlit Application]

    UI --> P[Prediction Engine]
    UI --> X[Grad-CAM Explainer]
    UI --> R[Robustness Tester]
    UI --> E[Evaluation Dashboard]
    UI --> H[Prediction History]
    UI --> PDF[PDF Reporting]

    P --> M[Trained CNN Model]
    X --> M
    R --> P

    E --> MET[Evaluation Artifacts]
    H --> DB[(SQLite)]
    PDF --> REP[ReportLab]

    M --> TF[TensorFlow / Keras]
```

### Core Modules

| Module | Responsibility |
|---|---|
| `src/data/` | Dataset inspection, loading, splitting, and class metadata |
| `src/preprocessing/` | Image resizing, normalization, and augmentation |
| `src/training/` | CNN architecture, training, callbacks, and class weights |
| `src/evaluation/` | Metrics, evaluation, and visualizations |
| `src/prediction/` | Image validation, inference, and model metadata |
| `src/explainability/` | Grad-CAM visualization |
| `src/robustness/` | Synthetic image perturbation experiments |
| `src/database/` | SQLite prediction history |
| `src/reporting/` | PDF report generation |
| `src/ui/` | Streamlit navigation, themes, and reusable components |

---

# 🧰 Technology Stack

<div align="center">

| Category | Technology | Purpose |
|:---|:---|:---|
| Language | Python 3.12 | Application and ML development |
| Deep Learning | TensorFlow 2.21 / Keras | CNN training and inference |
| Image Processing | OpenCV Headless | Image transformations |
| Image Handling | Pillow | Image loading and processing |
| Numerical Computing | NumPy | Tensor and numerical operations |
| Data Processing | Pandas | Dataset handling |
| Machine Learning Utilities | Scikit-learn | Splitting and evaluation metrics |
| Web Application | Streamlit | Interactive frontend |
| Visualization | Plotly | Interactive charts |
| Plotting | Matplotlib | Evaluation visualizations |
| Database | SQLite | Prediction history |
| PDF Generation | ReportLab | Downloadable reports |
| Testing | pytest | Automated testing |
| Configuration | pathlib | Portable project paths |

</div>

### Why TensorFlow?

TensorFlow/Keras was selected to implement the custom CNN and provide a consistent training and inference pipeline.

The project was developed and verified using CPU execution, allowing model development on hardware without a dedicated CUDA-capable GPU.

---

# 📚 Research Foundation

SignaVision AI is inspired by the research paper:

**Assemlali, H., & Sael, N. (2024).**

*Traffic Sign Classification using Deep Learning Comparative Study.*

Procedia Computer Science, Volume 233, Pages 939–949.

**DOI:** `10.1016/j.procs.2024.03.283`

The research investigates different deep-learning architectures for traffic sign classification using GTSRB.

The paper compares:

- Custom CNN.
- VGG19.
- ResNet50.
- EfficientNetB7.

### SignaVision AI's Approach

Rather than reproducing every architecture, this project implements a lightweight custom CNN suited to a CPU-only development environment.

The project also extends the research-oriented classification workflow with:

- Track-aware data splitting.
- Class-weighted training.
- Grad-CAM explainability.
- Synthetic robustness experiments.
- Interactive performance analytics.
- Prediction history.
- PDF reporting.

### Important Methodological Differences

| Research Paper | SignaVision AI |
|---|---|
| Compares four architectures | Implements a custom CNN baseline |
| Reports oversampling and augmentation | Uses class-weighted loss and on-the-fly augmentation |
| Random image-level split described | Uses track-aware stratified group splitting |
| Compares pretrained architectures | Focuses on CPU-friendly training |
| Classification evaluation | Adds explainability and robustness experiments |

The project's measured results should be interpreted independently of the paper's published results.

For more information, see:

- `docs/research/RESEARCH_REFERENCE.md`
- `docs/research/RESEARCH_IMPLEMENTATION_MAPPING.md`
- `docs/MODEL_DEVELOPMENT.md`

---

# 🚀 Getting Started

## Prerequisites

SignaVision AI requires:

- Windows 10 or Windows 11 for the documented setup.
- Python 3.12.x.
- pip.
- Git.

**Python 3.12 is required by the project's package configuration.** Python 3.13 and later are outside the declared supported range.

Verify Python:

```powershell
python --version
```

Expected version:

```text
Python 3.12.x
```

## 1. Clone the Repository

```powershell
git clone https://github.com/rhutik123/SignaVision-AI.git
```

Navigate into the project:

```powershell
cd SignaVision-AI
```

## 2. Create a Virtual Environment

```powershell
py -3.12 -m venv .venv
```

A virtual environment keeps project dependencies isolated from your global Python installation.

## 3. Activate the Environment

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script execution, use the following in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Then activate the environment again.

## 4. Upgrade pip

```powershell
python -m pip install --upgrade pip
```

## 5. Install Dependencies

```powershell
pip install -r requirements.txt
```

This installs:

- TensorFlow.
- NumPy.
- Pandas.
- Scikit-learn.
- OpenCV Headless.
- Pillow.
- Streamlit.
- Plotly.
- Matplotlib.
- ReportLab.
- pytest.

## 6. Verify the Environment

Run:

```powershell
python scripts/verify_environment.py
```

This checks the Python environment and TensorFlow CPU execution.

## 7. Run the Application

```powershell
streamlit run app.py
```

Open your browser:

**http://localhost:8501**

The trained model and metadata are included in the repository archive.

You do not need to retrain the model just to use the recognition application.

---

# 🧪 Running Tests

The project includes automated tests covering its major components.

Run the complete test suite:

```powershell
python -m pytest -v
```

The final verification report records:

<div align="center">

# ✅ 28 / 28

**Automated Tests Passed**

0 Failed · 0 Skipped

</div>

### Test Coverage

The test suite includes:

- Environment verification.
- Dataset loading and annotation handling.
- Image preprocessing.
- Track-aware data splitting.
- Class-weight generation.
- CNN architecture.
- Model prediction.
- Input image validation.
- Grad-CAM.
- Robustness testing.
- Model metadata.
- SQLite history.
- PDF report generation.
- Streamlit application pages.

The final application audit also verified all eight Streamlit pages using smoke tests.

---

# 📂 Repository Structure

```text
SignaVision-AI/
│
├── app.py
│
├── config/
│   ├── __init__.py
│   └── settings.py
│
├── src/
│   ├── data/
│   │   ├── class_metadata.py
│   │   ├── class_names.py
│   │   ├── dataset_inspector.py
│   │   ├── dataset_loader.py
│   │   └── dataset_splitter.py
│   │
│   ├── preprocessing/
│   │   ├── augmentation.py
│   │   └── image_processor.py
│   │
│   ├── training/
│   │   ├── cnn_model.py
│   │   ├── trainer.py
│   │   ├── callbacks.py
│   │   └── class_weights.py
│   │
│   ├── evaluation/
│   │   ├── evaluator.py
│   │   ├── metrics.py
│   │   └── visualizations.py
│   │
│   ├── prediction/
│   │   ├── predictor.py
│   │   ├── image_validator.py
│   │   └── model_metadata.py
│   │
│   ├── explainability/
│   │   └── gradcam.py
│   │
│   ├── robustness/
│   │   └── robustness_tester.py
│   │
│   ├── database/
│   │   └── history_db.py
│   │
│   ├── reporting/
│   │   └── pdf_exporter.py
│   │
│   └── ui/
│       ├── components.py
│       ├── navigation.py
│       ├── styles.py
│       └── theme.py
│
├── pages/
│   ├── overview.py
│   ├── recognition.py
│   ├── explainable_ai.py
│   ├── performance_lab.py
│   ├── robustness_lab.py
│   ├── prediction_history.py
│   ├── sign_library.py
│   └── about.py
│
├── assets/
│   ├── icons/
│   └── styles/
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── metadata/
│
├── models/
│   ├── checkpoints/
│   └── saved/
│       ├── traffic_sign_cnn.keras
│       ├── class_names.json
│       ├── model_metadata.json
│       └── preprocessing_config.json
│
├── reports/
│   ├── dataset/
│   ├── model/
│   └── environment/
│
├── scripts/
│   ├── verify_environment.py
│   ├── download_dataset.py
│   ├── inspect_dataset.py
│   ├── prepare_dataset.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── verify_model.py
│
├── tests/
│
├── docs/
│   ├── AI_INTELLIGENCE_LAYER.md
│   ├── MODEL_DEVELOPMENT.md
│   ├── STREAMLIT_APPLICATION.md
│   ├── DEPLOYMENT_GUIDE.md
│   └── research/
│
├── requirements.txt
├── pyproject.toml
└── README.md
```

---

# 📊 Project Verification

The final project verification audit was conducted on **28 November 2026**.

All 20 verification checks passed.

| Verification | Result |
|---|:---:|
| Python 3.12 environment | ✅ |
| TensorFlow CPU execution | ✅ |
| Dependency imports | ✅ |
| pip dependency consistency | ✅ |
| Automated tests | ✅ |
| Dataset archive integrity | ✅ |
| Dataset image and class verification | ✅ |
| Train/validation/test separation | ✅ |
| Trained model integrity | ✅ |
| Genuine training metadata | ✅ |
| Official test evaluation | ✅ |
| Independent model loading | ✅ |
| Real-image inference verification | ✅ |
| Grad-CAM verification | ✅ |
| Robustness testing | ✅ |
| SQLite history operations | ✅ |
| Eight Streamlit page smoke tests | ✅ |
| PDF generation | ✅ |
| Application startup | ✅ |

**Verification result: 20/20 checks passed.**

Detailed results are available in:

`reports/SignaVision_AI_Verification_Report.md`

---

# ⚠️ Limitations & Scope

SignaVision AI is an image-classification research and demonstration platform, not a production-ready autonomous driving system.

Important limitations:

- The model classifies a single traffic sign image rather than detecting multiple signs in a complete road scene.
- The model is trained on GTSRB and may not generalize to every country or traffic sign design.
- Robustness experiments use synthetic image transformations rather than a comprehensive real-world driving dataset.
- Grad-CAM visualizations are approximate explanations and do not prove model reasoning.
- The current application uses local SQLite storage.
- Streamlit Community Cloud uses ephemeral local storage, so prediction history should not be treated as permanently persistent there.
- Uploaded images are not permanently stored in the prediction history database.
- The model is CPU-compatible but inference speed depends on the deployment hardware.

The system should not be used as the sole basis for real-world driving decisions.

---

# 🔮 Future Improvements

Potential extensions include:

- Real-time traffic sign detection from video.
- Object detection using YOLO or similar architectures.
- Support for additional traffic sign datasets.
- Evaluation under real-world weather and lighting conditions.
- Additional explainability methods.
- Model comparison against pretrained architectures.
- Persistent cloud database support.
- Model monitoring and drift analysis.
- Deployment as a production API.

These are possible future directions, not features currently implemented.

---

# 👨‍💻 Author

<div align="center">

### Rhutik Bhoir

[![GitHub](https://img.shields.io/badge/GitHub-rhutik123-181717?style=for-the-badge&logo=github)](https://github.com/rhutik123)

</div>

---

# 📄 References

1. Assemlali, H., & Sael, N. (2024). *Traffic Sign Classification using Deep Learning Comparative Study*. Procedia Computer Science, 233, 939–949.  
   DOI: `10.1016/j.procs.2024.03.283`

2. Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011/2012). *Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition.*

3. German Traffic Sign Recognition Benchmark (GTSRB).

---

<div align="center">

# 🚦 SignaVision AI

### SEE THE SIGN. UNDERSTAND THE PREDICTION.

*Combining computer vision, deep learning, and explainable AI.*

</div>
