# AI Intelligence Layer — SignaVision AI (Stage 3)

## 1. Overview & Model Availability State

Stage 3 implements the reusable, Streamlit-independent AI intelligence layer for **SignaVision AI**:
- `TrafficSignPredictor` ([src/prediction/predictor.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/prediction/predictor.py))
- `ModelMetadata` ([src/prediction/model_metadata.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/prediction/model_metadata.py))
- `GradCAMExplainer` ([src/explainability/gradcam.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/explainability/gradcam.py))
- `RobustnessTester` ([src/robustness/robustness_tester.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/robustness/robustness_tester.py))
- Authoritative 43-class metadata ([src/data/class_metadata.py](file:///C:/Users/swast/.gemini/antigravity/scratch/SignaVision-AI/src/data/class_metadata.py))

> **Important Current State**: `models/saved/traffic_sign_cnn.keras` and `models/saved/model_metadata.json` do **not** exist yet because the official GTSRB image archives were throttled during Stage 2. Genuine traffic sign classification and meaningful Grad-CAM heatmaps require trained Stage 2 weights. All Stage 3 unit tests use a separate tiny deterministic fixture model solely to verify pipeline mechanics.

---

## 2. Prediction Architecture & Preprocessing

1. **Input Validation (`src/prediction/image_validator.py`)**:
   - Accepts `str` / `Path`, `PIL.Image.Image`, or `numpy.ndarray` (2D grayscale, 3D 1/3/4-channel).
   - Rejects `None`, empty arrays, 0-byte or corrupted files, unsupported extensions, NaN/Inf values, invalid channel counts, and images exceeding `8192 x 8192` or `50,000,000` pixels.
2. **Preprocessing Parity**:
   - Converts inputs to `(H, W, 3)` `uint8` RGB and calls `resize_and_normalize(..., target_size=(64, 64))` from `src/preprocessing/image_processor.py` (`cv2.INTER_AREA`, `/ 255.0` `float32`).
3. **Model Loading & Reuse**:
   - `TrafficSignPredictor.load_model()` loads the Keras model once (`compile=False`) for CPU inference and checks `ModelMetadata` to report `is_trained_model` honestly.
4. **Output & Confidence Interpretation**:
   - Validates 43-class Softmax probabilities (finite, `[0, 1]`, sum ~ `1.0`), extracts top-3 predictions, and returns JSON-serializable output.
   - **Confidence Note**: Softmax scores represent uncalibrated model confidence, not a calibrated probability of correctness.

---

## 3. Class Mapping & Metadata

- `src/data/class_names.py` holds the authoritative 43 GTSRB class names (`0..42`).
- `src/data/class_metadata.py` enriches each class with `category`, `description`, and `road_instruction` without inventing legal statutes.

---

## 4. Grad-CAM Explainability (`src/explainability/gradcam.py`)

- Targets `last_conv` (128-filter final convolutional layer in `SignaVision_Custom_CNN`).
- Uses `tf.GradientTape` to compute gradients of the **pre-Softmax class logit** (extracted from the final `Dense` layer's linear output prior to Softmax) with respect to `last_conv` activations, avoiding Softmax saturation (`p ≈ 1.0`) zero-gradient collapse.
- Global-average-pools gradients for channel importance weights, applies ReLU (with safe min-max fallback when pre-BN/ReLU `last_conv` weighted maps are negative despite non-zero gradients), normalizes `[0, 1]` without division by zero, resizes to original `(H, W)`, and blends a `COLORMAP_JET` overlay.
- Handles missing layers, invalid target classes, NaN gradients, and zero gradients (`status="degenerate_zero_gradients"`).
- **Interpretation Note**: Grad-CAM highlights influential spatial regions; it is not a complete causal explanation or guarantee of correctness.

---

## 5. Robustness Testing (`src/robustness/robustness_tester.py`)

- Implements five orientation-preserving perturbations (no horizontal/vertical flips):
  1. `adjust_brightness`
  2. `adjust_contrast`
  3. `add_gaussian_noise` (seeded via `np.random.default_rng`)
  4. `apply_gaussian_blur`
  5. `apply_small_rotation`
- `RobustnessTester.run_experiment(image, predictor)` compares perturbed predictions against the unperturbed baseline and reports `consistency_rate`.
- **Evaluation Limitation**: Prediction consistency measures stability relative to baseline output, **not** classification accuracy (which requires ground-truth labels on a labeled test set).

---

## 6. Future Stage 4 Streamlit Integration

Stage 4 pages can import directly without any Streamlit coupling in `src/`:
```python
from src.prediction import TrafficSignPredictor, ModelMetadata
from src.explainability import GradCAMExplainer
from src.robustness import RobustnessTester
```
