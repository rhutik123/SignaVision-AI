"""CLI to fit temperature scaling on validation data and evaluate on test data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.training.trainer import make_image_dataset  # noqa: E402
from src.evaluation.calibration import (  # noqa: E402
    evaluate_calibration,
    extract_logits_from_probs,
    fit_temperature_scaling,
    save_calibration_params,
    select_abstention_threshold,
    softmax_with_temperature,
)


def _predict_dataset(
    model: tf.keras.Model, manifest_path: Path, batch_size: int, image_size: tuple[int, int], num_classes: int
) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(manifest_path)
    ds = make_image_dataset(
        df,
        num_classes=num_classes,
        batch_size=batch_size,
        shuffle=False,
        augment=False,
    )
    probs_list = []
    labels_list = []
    for x_batch, y_batch in ds:
        probs_list.append(model.predict(x_batch, verbose=0))
        labels_list.append(np.argmax(y_batch.numpy(), axis=1))
    return np.concatenate(probs_list, axis=0), np.concatenate(labels_list, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fit temperature scaling and run calibration report.")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-bins", type=int, default=15)
    parser.add_argument("--target-accuracy", type=float, default=0.98)
    args = parser.parse_args()

    settings = get_settings()
    if not settings.validation_manifest_path.is_file() or not settings.test_manifest_path.is_file():
        print(
            "Validation/test manifests not found in data/processed/. "
            "Place GTSRB data and run scripts/prepare_dataset.py first."
        )
        return 1

    model_path = args.model_path or settings.model_save_path
    model = tf.keras.models.load_model(model_path, compile=False)

    val_probs, val_labels = _predict_dataset(
        model, settings.validation_manifest_path, args.batch_size, settings.image_size, settings.num_classes
    )
    test_probs, test_labels = _predict_dataset(
        model, settings.test_manifest_path, args.batch_size, settings.image_size, settings.num_classes
    )

    val_logits = extract_logits_from_probs(val_probs)
    test_logits = extract_logits_from_probs(test_probs)

    fit = fit_temperature_scaling(val_logits, val_labels)
    temperature = fit["temperature"]

    val_cal_probs = softmax_with_temperature(val_logits, temperature)
    test_cal_probs = softmax_with_temperature(test_logits, temperature)
    abstention = select_abstention_threshold(
        val_cal_probs, val_labels, target_accuracy=args.target_accuracy
    )

    report = {
        "model_path": str(model_path),
        "temperature_scaling": fit,
        "abstention_policy": abstention,
        "test_before_calibration": evaluate_calibration(
            test_probs, test_labels, n_bins=args.n_bins, split_name="official_gtsrb_test_set"
        ),
        "test_after_calibration": evaluate_calibration(
            test_cal_probs, test_labels, n_bins=args.n_bins, split_name="official_gtsrb_test_set"
        ),
    }

    params_path = settings.saved_models_dir / "calibration_params.json"
    save_calibration_params(
        {
            "temperature": temperature,
            "abstention_threshold": abstention["threshold"],
            "fit_split": "validation_only",
            "rationale": abstention["rationale"],
        },
        params_path,
    )
    report_path = settings.model_reports_dir / "calibration_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved calibration params to {params_path}")
    print(f"Saved calibration report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
