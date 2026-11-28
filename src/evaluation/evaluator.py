"""Official GTSRB test-set evaluation and metadata updater."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from config.settings import Settings
from src.data.class_names import GTSRB_CLASS_NAMES
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_training_history,
)
from src.training.trainer import make_image_dataset


def evaluate_on_official_test_set(settings: Settings) -> dict[str, Any]:
    """Load saved best model, evaluate on official test manifest, and save reports."""
    model = tf.keras.models.load_model(settings.model_save_path)
    test_df = pd.read_csv(settings.test_manifest_path)

    test_ds = make_image_dataset(
        test_df,
        num_classes=settings.num_classes,
        batch_size=settings.batch_size,
        shuffle=False,
        augment=False,
        seed=settings.random_seed,
        prefetch_buffer=2,
    )

    y_true = test_df["class_id"].to_numpy(dtype=np.int64)
    y_pred_probs = model.predict(test_ds, verbose=1)

    results = compute_classification_metrics(
        y_true=y_true,
        y_pred_probs=y_pred_probs,
        num_classes=settings.num_classes,
    )

    reports_dir = settings.model_reports_dir
    reports_dir.mkdir(parents=True, exist_ok=True)

    (reports_dir / "test_metrics.json").write_text(
        json.dumps(results["summary"], indent=2), encoding="utf-8"
    )
    results["classification_report_df"].to_csv(
        reports_dir / "classification_report.csv", index=True
    )
    results["per_class_df"].to_csv(
        reports_dir / "per_class_performance.csv", index=False
    )
    pd.DataFrame(results["confusion_matrix"]).to_csv(
        reports_dir / "confusion_matrix.csv", index=False
    )
    plot_confusion_matrix(
        results["confusion_matrix"], reports_dir / "confusion_matrix.png"
    )

    history_csv = reports_dir / "training_history.csv"
    if history_csv.exists():
        plot_training_history(pd.read_csv(history_csv), reports_dir)

    # Build/update model_metadata.json combining training summary + official test metrics
    training_summary_path = reports_dir / "training_summary.json"
    training_summary = (
        json.loads(training_summary_path.read_text(encoding="utf-8"))
        if training_summary_path.exists()
        else {}
    )
    metadata = {
        "architecture": "SignaVision_Custom_CNN (4 Conv blocks: 16-32-64-128, Dense 512, Dropout 0.5, Softmax 43)",
        "input_dimensions": list(settings.input_shape),
        "num_classes": settings.num_classes,
        "class_mapping": {str(k): v for k, v in GTSRB_CLASS_NAMES.items()},
        "training_date_utc": training_summary.get("training_date_utc"),
        "training_seed": settings.random_seed,
        "optimizer": "Adam",
        "learning_rate": settings.learning_rate,
        "batch_size": settings.batch_size,
        "max_epochs": settings.max_epochs,
        "actual_epochs_completed": training_summary.get("actual_epochs_completed"),
        "best_epoch": training_summary.get("best_epoch"),
        "best_validation_metrics": {
            "val_accuracy": training_summary.get("best_val_accuracy"),
            "val_loss": training_summary.get("best_val_loss"),
        },
        "official_test_metrics": results["summary"],
        "training_duration_seconds": training_summary.get("training_duration_seconds"),
        "parameter_counts": training_summary.get("parameter_counts"),
        "research_paper_doi": "10.1016/j.procs.2024.03.283",
        "documented_deviations": [
            "Used class-weighted categorical cross-entropy + on-the-fly augmentation instead of full dataset oversampling/SMOTE to fit 8 GB RAM CPU constraints.",
            "Used track-aware StratifiedGroupKFold(n_splits=10, val_folds=3) instead of random image-level 70/30 split to prevent physical sign track leakage.",
            "Used batch_size=16, EarlyStopping, and ReduceLROnPlateau for CPU efficiency.",
        ],
    }
    settings.model_metadata_path.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    return results["summary"]
