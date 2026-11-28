# Model Development & Stage 2 Engineering Report — SignaVision AI

## 1. Citations

- **Primary Research Paper**: Assemlali, H., & Sael, N. (2024). *Traffic Sign Classification using Deep Learning Comparative Study*. Procedia Computer Science, 233, 939–949. DOI: `10.1016/j.procs.2024.03.283`.
- **Official Dataset Citation**: Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011). *The German Traffic Sign Recognition Benchmark: A Multi-class Classification Competition*. Proceedings of the IEEE International Joint Conference on Neural Networks (IJCNN 2011), pp. 1453–1460.

---

## 2. Dataset Source & Acquisition Status

- **Official Source**: ERDA Published Archive (`https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html`)
- **Required Archives (All Verified & Extracted)**:
  1. `GTSRB_Final_Training_Images.zip` (`276,294,756` bytes) — **Verified & Extracted** (`39,209` images across `43` classes and `1,307` physical tracks)
  2. `GTSRB_Final_Test_Images.zip` (`88,978,620` bytes) — **Verified & Extracted** (`12,630` official test images)
  3. `GTSRB_Final_Test_GT.zip` (`99,620` bytes) — **Verified & Extracted** (`GT-final_test.csv`)
- **Total Dataset**: `51,839` images, `43` classes (`0..42`), `0` missing, `0` corrupted, imbalance ratio `10.71` (`210` min vs `2,250` max training images per class).
- **Track-Aware Split (`split_summary.json`)**: `27,419` train (`43` classes) / `11,790` validation (`43` classes, `30.07%`) with `0` path overlap and `0` physical track overlap; `12,630` official test images strictly isolated.

---

## 3. Implemented Pipeline Architecture

### 3.1 Dataset Inspection (`src/data/dataset_loader.py`, `src/data/dataset_inspector.py`)
- Parses semicolon-separated `GT-*.csv` and `GT-final_test.csv` annotations.
- Extracts 5-digit track IDs (`XXXXX_YYYYY.ppm`) scoped by `ClassId` (`track_key = f"{class_id:05d}_{track_id}"`).
- Verifies missing files, corrupted images, duplicate paths, folder-vs-CSV class consistency, image formats, and resolution distributions.
- Generates `dataset_summary.json`, `class_distribution.csv`, `class_distribution.png`, `sample_images.png`, `image_dimensions.csv`, and `data_quality_report.json`.

### 3.2 Preprocessing & Disk Cache (`src/preprocessing/image_processor.py`, `scripts/prepare_dataset.py`)
- Decodes `.ppm` images to RGB, resizes full images to `64 x 64` (no ROI cropping, matching our implementation of Assemlali & Sael, 2024), and caches lossless PNGs under `data/processed/images/`.
- Normalizes pixel values to `[0.0, 1.0]` `float32` inside the `tf.data` input pipeline (`prefetch(2)`).

### 3.3 Track-Aware Splitting (`src/data/dataset_splitter.py`)
- Isolates the official test set strictly for final evaluation.
- Splits official training data using `StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)` grouped by `track_key`, combining 3 folds (~30%) for validation and 7 folds (~70%) for training.
- Verifies zero path overlap and zero physical track overlap between training and validation.

### 3.4 Class Imbalance & Augmentation (`src/training/class_weights.py`, `src/preprocessing/augmentation.py`)
- Computes balanced class weights from training labels only (`sklearn.utils.class_weight.compute_class_weight`).
- Applies moderate, orientation-preserving augmentation during training only: small rotation (`factor=0.04`), width/height translation (`0.08`), zoom (`+/-8%`), contrast (`0.10`), and brightness (`0.08`). Horizontal and vertical flips are strictly excluded.

### 3.5 Custom CNN Architecture (`src/training/cnn_model.py`)
- Input: `(64, 64, 3)` RGB
- Block 1: `Conv2D(16, 3x3, same)` -> `BatchNormalization` -> `ReLU` -> `MaxPooling2D(2x2)`
- Block 2: `Conv2D(32, 3x3, same)` -> `BatchNormalization` -> `ReLU` -> `MaxPooling2D(2x2)`
- Block 3: `Conv2D(64, 3x3, same)` -> `BatchNormalization` -> `ReLU` -> `MaxPooling2D(2x2)`
- Block 4: `Conv2D(128, 3x3, same, name="last_conv")` -> `BatchNormalization` -> `ReLU` -> `MaxPooling2D(2x2)`
- Head: `Flatten` -> `Dense(512)` -> `ReLU` -> `BatchNormalization` -> `Dropout(0.5)` -> `Dense(43, Softmax)`
- Compiled with `Adam(learning_rate=0.001)` and `categorical_crossentropy`.

### 3.6 Training & Evaluation (`src/training/trainer.py`, `src/evaluation/`)
- Disk-backed `tf.data.Dataset` with `batch_size=16`, `max_epochs=40`, `EarlyStopping`, `ModelCheckpoint`, `ReduceLROnPlateau`, and `CSVLogger`.
- Evaluates on the official test set with accuracy, top-3 accuracy, macro/weighted/per-class precision, recall, F1, and 43x43 confusion matrix.

---

## 4. Documented Differences From the Paper

1. **Class-Weighted Loss vs. Oversampling/SMOTE**: Used balanced class weights + on-the-fly training augmentation instead of materializing oversampled/SMOTE arrays in memory, keeping RAM usage safe for an 8 GB CPU laptop.
2. **Track-Aware Split**: Used `StratifiedGroupKFold` on `track_key` instead of random image-level 70/30 splitting to prevent physical sign track leakage.
3. **Training Schedule**: Added `EarlyStopping` (patience 7) and `ReduceLROnPlateau` (patience 3, factor 0.5) with `batch_size=16` for CPU efficiency.

---

## 5. Actual Training & Official Test Results

- **Training Environment**: Windows 11, Intel Core i3-1115G4 CPU, 8 GB RAM, TensorFlow `2.21.0`
- **Parameters**: `1,170,843` total (`1,169,339` trainable, `1,504` non-trainable)
- **Training Run**: `40/40` epochs completed in `5,578.58` seconds (~93 minutes); **Best Epoch**: `36`
  - **Best Train Accuracy**: `97.28%` (`0.972756`), **Best Train Loss**: `0.0644`
  - **Best Validation Accuracy**: `97.35%` (`0.973452`), **Best Validation Loss**: `0.1256`
- **Official GTSRB Test Set Evaluation (`12,630` untouched images)**:
  - **Accuracy**: `96.45%` (`0.96445`)
  - **Top-3 Accuracy**: `99.01%` (`0.990103`)
  - **Macro Precision / Recall / F1**: `0.9387` / `0.9482` / `0.9363`
  - **Weighted Precision / Recall / F1**: `0.9695` / `0.9645` / `0.9638`
- **Independent Inference Verification (`scripts/verify_model.py`)**: `12/12` official test images passed all shape, probability-sum, consistency, and accuracy checks.
- **Saved Model Artifacts**:
  - `models/saved/traffic_sign_cnn.keras`
  - `models/checkpoints/best_traffic_sign_cnn.keras`
  - `models/saved/model_metadata.json`, `models/saved/class_names.json`, `models/saved/preprocessing_config.json`
  - `reports/model/training_history.csv`, `test_metrics.json`, `classification_report.csv`, `per_class_performance.csv`, `confusion_matrix.csv`, `confusion_matrix.png`, `training_accuracy.png`, `training_loss.png`, `learning_rate.png`, `inference_verification.json`
