# GTSRB Dataset Guide — SignaVision AI

> **Stage 2 Status**: `GTSRB_Final_Test_GT.zip` (`99,620` bytes) has been downloaded, ZIP-verified, and extracted to `data/raw/GTSRB/GT-final_test.csv`. `GTSRB_Final_Training_Images.zip` (`276,294,756` bytes) and `GTSRB_Final_Test_Images.zip` (`88,978,620` bytes) are pending manual placement in `data/raw/archives/` because the official ERDA host throttled transfers to ~18–25 KB/s. Once placed, run `scripts/download_dataset.py`, `scripts/inspect_dataset.py`, and `scripts/prepare_dataset.py`.

---

## 1. Dataset Source

- **Name**: German Traffic Sign Recognition Benchmark (GTSRB)
- **Origin**: Institut für Neuroinformatik, Ruhr-Universität Bochum (IJCNN 2011 competition)
- **Primary Reference**: Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011/2012). *Man vs. Computer: Benchmarking Machine Learning Algorithms for Traffic Sign Recognition*.
- **Paper Context**: Assemlali & Sael (2024) report 51,839 total images across 43 traffic sign classes.

## 2. Expected Local Directory Structure (Stage 2)

```text
data/
├── raw/
│   ├── GTSRB/
│   │   ├── Final_Training/Images/00000..00042/   # 43 class folders (.ppm images + GT-*.csv)
│   │   └── Final_Test/Images/                    # Test .ppm images
│   └── GT-final_test.csv                         # Official test ground-truth labels
├── processed/                                    # Standardized arrays / splits (Stage 2)
└── metadata/                                     # Class names, counts, split manifests
```

## 3. Training & Official Test Data

- **Training Set**: 39,209 images organized into 43 class directories (`00000` through `00042`), each accompanied by a `GT-XXXXX.csv` annotation file.
- **Official Test Set**: 12,630 images in `Final_Test/Images/` paired with `GT-final_test.csv` containing filenames, ROI bounding boxes, and ground-truth `ClassId`.
- **Total**: `39,209 + 12,630 = 51,839` images.

## 4. Class Annotations

- `43` distinct German traffic sign classes (`ClassId` `0` to `42`), spanning:
  - Speed limits (`20`, `30`, `50`, `60`, `70`, `80`, `100`, `120` km/h, end of speed limit)
  - Prohibitory & mandatory signs (no passing, stop, yield, no entry, turn/keep-right/left)
  - Warning signs (general caution, dangerous curves, slippery road, road work, pedestrians, children, etc.)
- The dataset exhibits substantial class imbalance (e.g., `2,250` training images for Speed Limit 50 km/h vs. `210` / `~200` for minority classes like Dangerous Curve Left).

## 5. Image Dimensions & Planned Preprocessing

- **Original Dimensions**: Variable resolutions (typically `15 x 15` up to `250 x 250` pixels), `.ppm` format.
- **Standardized Input**: Resize to `64 x 64` pixels with `3` RGB channels (`(64, 64, 3)`), matching `config/settings.py`.
- **Normalization**: Scale pixel values to `[0.0, 1.0]` (`float32` for CPU memory efficiency).
- **Label Format**: Integer `ClassId` (`0..42`) and one-hot encoded vectors of length `43`.

## 6. Planned Train / Validation / Test Separation

- **Official Test Set**: Strictly held out for final unbiased evaluation—never used during training, oversampling, or hyperparameter tuning.
- **Train / Validation Split**: `70%` training / `30%` validation (`validation_split = 0.30`, `random_seed = 42`), stratified by `ClassId`.
- **Augmentation & Class Balancing**: Applied **only** to the 70% training partition (rotation, zoom, width/height shift; no horizontal or vertical flips so directional signs retain their meaning).
