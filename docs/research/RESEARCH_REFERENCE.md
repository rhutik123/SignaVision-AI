# Research Reference — SignaVision AI

## 1. Full Paper Citation

Assemlali, H., & Sael, N. (2024). *Traffic Sign Classification using Deep Learning Comparative Study*. Procedia Computer Science, 233, 939–949. (5th International Conference on Innovative Data Communication Technologies and Application, ICIDCA 2024).

## 2. DOI

`10.1016/j.procs.2024.03.283`

## 3. Research Context

Traffic sign recognition is a core component of Intelligent Transportation Systems (ITS), supporting autonomous vehicle compliance, driver-assistance systems, pedestrian safety, and traffic flow management. Classical computer vision and rule-based pipelines struggle under real-world variations such as lighting shifts, weather, partial occlusions, and viewpoint changes. Deep learning—particularly Convolutional Neural Networks (CNNs) and transfer learning—addresses these limitations by learning hierarchical visual representations directly from traffic sign imagery.

## 4. Research Objectives

The paper pursues three primary objectives:
1. Survey and categorize existing literature on traffic sign detection, classification, and combined detection-and-classification systems.
2. Compare reported techniques across public and custom benchmarks to identify accuracy and efficiency trade-offs.
3. Implement and evaluate four deep learning architectures—a custom CNN, VGG19, ResNet50, and EfficientNetB7—on the German Traffic Sign Recognition Benchmark (GTSRB) using a unified preprocessing pipeline.

## 5. Dataset Information (Paper-Reported)

- **Benchmark**: German Traffic Sign Recognition Benchmark (GTSRB)
- **Task**: Single-image, multi-class classification
- **Total reported images**: 51,839
- **Number of classes**: 43
- **Class imbalance**: Strongly imbalanced (e.g., "Speed Limit 50 km/h" has 2,250 training images, while "Dangerous Curve Left" has 200 training images).

## 6. Preprocessing Methodology (Paper-Reported)

The paper describes the following preprocessing pipeline applied prior to training:
- **Resizing**: Standardize all images to `64 x 64` pixels with 3 RGB color channels.
- **Shuffling**: Randomly shuffle samples before partitioning.
- **Train/Validation Split**: Partition training data with 70% training and 30% validation.
- **Label Encoding**: One-hot encode categorical labels into binary vectors across 43 classes.
- **Imbalance & Augmentation**: Apply oversampling and data augmentation (rotation, zoom, width shift, height shift; Figure 1 also notes shear in ResNet50 text and SMOTE only for EfficientNetB7). Horizontal and vertical flips are explicitly excluded in ResNet50 training to preserve traffic sign orientation semantics.

## 7. CNN Architecture (Paper-Reported)

The paper's custom CNN (Section 4.3.1) consists of:
- Convolutional blocks with filter counts ranging from `16` to `128`, `(3, 3)` kernels, and `ReLU` activations
- `MaxPooling` and `BatchNormalization` layers for spatial downsampling and feature normalization
- `Flatten` layer transitioning to fully connected layers
- Dense hidden layer with `512` units, `ReLU` activation, and `BatchNormalization`
- `Dropout` layer with rate `0.5` for regularization
- Final `Dense` output layer with `43` units and `Softmax` activation

## 8. Training Hyperparameters (Paper-Reported)

From Table 2 of the paper:

| Model | Optimizer | Initial Learning Rate | Learning Rate Decay | Epochs | Loss Function |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Custom CNN | Adam | `0.001` | `Lr / (epochs * 0.5)` | 40 | Categorical cross-entropy |
| VGG19 | Adam | `0.001` | Exponential decay (steps=1000, rate=0.9) | 20 | Categorical cross-entropy |
| ResNet50 | Adam | `0.001` | `Lr / (epochs * 0.5)` | 20 | Categorical cross-entropy |
| EfficientNetB7 | Adam | `0.0001` | Exponential decay (steps=1000, rate=0.9) | 20 | Categorical cross-entropy |

*Note*: EfficientNetB7 also uses L2 regularization and early stopping with patience of 5 epochs (Section 4.3.4).

## 9. Model Comparison Described in the Paper

The paper compares four deep learning approaches:
1. **Custom CNN**: Lightweight task-specific baseline trained from scratch.
2. **VGG19**: Pre-trained transfer-learning backbone with dense classification head.
3. **ResNet50**: Pre-trained residual network on ImageNet with a 512-unit dense head, batch normalization, and 0.5 dropout.
4. **EfficientNetB7**: Pre-trained ImageNet feature extractor fine-tuned with lower initial learning rate, exponential decay, L2 regularization, and early stopping.

## 10. Paper-Reported Evaluation Results (Published Results Only)

> **Important**: The metrics below are **published results reported by Assemlali & Sael (2024)**, not results measured by SignaVision AI.

From Table 3 (*Performance Metrics Average*):

| Model (Paper) | Accuracy | Precision | F1-Score | Recall |
| :--- | :--- | :--- | :--- | :--- |
| CNN | 99.25% | 99.12% | 99.01% | 99.06% |
| VGG19 | 98.95% | 98.99% | 98.80% | 98.91% |
| ResNet50 | 99.25% | 99.17% | 99.24% | 99.22% |
| EfficientNetB7 | 98.24% | 98.63% | 98.73% | 98.29% |

*(Abstract reports ResNet50 accuracy as 99.28%; see Section 12 below.)*

## 11. Limitations and Future Directions Discussed in the Paper

The authors note the following future directions in Section 6:
- Extending evaluation to more challenging datasets containing real-world imperfections.
- Investigating model robustness under adverse weather and lighting conditions.
- Moving beyond static single-image classification toward real-time detection and classification in dynamic traffic environments.

## 12. Documented Inconsistencies Within the Paper

Per strict research-integrity standards, the following inconsistencies in the source PDF are documented as observed rather than silently corrected:

1. **ResNet50 Accuracy Discrepancy**: The Abstract reports ResNet50 accuracy as `99.28%`, whereas Table 3 and Section 5 prose report `99.25%`.
2. **EfficientNet Variant Naming**: The Abstract, Section 4.3.4, Table 2, Table 3, and Figure 5 refer to `EfficientNetB7` (with typos `EffecientNetB7` and `EfficicentNetB7`), Section 3 and Section 4 intro write `EfficientNetB07`, and Section 5 prose and Section 6 (Conclusion) refer to `EfficientNetB0`.
3. **Dataset Naming (GTSRB vs. GTSDB/GSTDB)**: Although the experiment targets single-image classification on the 43-class GTSRB dataset (51,839 images), Section 4.1 refers to `GSTDB` and `GTSDB`, Section 5 compares classification results against `GTSDB`, and Section 6 alternates between `GTSDB` and `GTSRB`. (GTSDB is the *Detection* benchmark; GTSRB is the *Recognition* benchmark.)
4. **SMOTE / Oversampling Scope**: Section 4.2 states that oversampling and data augmentation were uniformly applied across all algorithms, whereas Figure 1 annotates `SMOTE: only for EffecientNetB7`.
5. **Table Cross-Reference & Header Typos**: Section 5 prose says `(table 2)` when comparing model accuracies, though Table 2 lists hyperparameters and Table 3 lists performance metrics. Table 3's first column header is labeled `Dataset` instead of `Model`.
6. **Citation Mismatch**: Section 5 compares ResNet50 (`99.25%`) against `paper's [15] reported accuracy of 99.51%`, whereas `99.51%` on GTSRB was reported by `[13]` (Manzari & Shokouhi, 2021) in Section 2.2 and Table 1. Additionally, Section 4 cites `[27]` for GTSRB, but the References section only lists `[1]`–`[25]`.

## 13. Our Intended Implementation (SignaVision AI)

SignaVision AI will implement a **lightweight custom CNN** inspired by the paper's CNN architecture (`64 x 64 x 3` RGB input, `3 x 3` convolutions scaling from 16 to 128 filters, ReLU, MaxPooling, BatchNormalization, Flatten, 512-unit Dense layer, 0.5 Dropout, and 43-class Softmax output) trained with Adam (`lr=0.001`), categorical cross-entropy, and CPU-friendly batching (`batch_size=16`, up to `40` epochs).

We will **not** implement VGG19, ResNet50, or EfficientNetB7 in our initial baseline, as our target environment is a CPU-only 8 GB RAM Windows laptop. Instead, we will focus on:
- Reproducible GTSRB preprocessing and class-imbalance handling
- Comprehensive evaluation (confusion matrix, per-class metrics)
- Explainability via Grad-CAM
- Synthetic robustness experiments (brightness, blur, noise, occlusion/rotation)
- Interactive Streamlit interface, SQLite prediction history, and ReportLab PDF reporting

## 14. Expected Differences From the Paper

- **Hardware & Training Time**: Training on an Intel Core i3-1115G4 CPU (8 GB RAM) requires smaller batch sizes (`16`), careful memory management (e.g., `tf.data` or float32 streaming), and possibly early stopping or fewer effective epochs if convergence plateaus.
- **Exact Accuracy**: Our lightweight CNN accuracy will be measured empirically on our own stratified/official split and may differ from the paper's `99.25%` depending on exact layer count, augmentation parameters, and oversampling strategy.
- **Evaluation Rigor**: We will evaluate strictly on the official GTSRB test set (with `GT-final_test.csv` ground truth) in addition to the 30% validation split, ensuring zero data leakage between training and test sets.
