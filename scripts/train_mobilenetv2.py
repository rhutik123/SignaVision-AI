"""CLI to train MobileNetV2 on the exact same GTSRB split as the custom CNN."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.training.callbacks import build_training_callbacks  # noqa: E402
from src.training.class_weights import compute_balanced_class_weights  # noqa: E402
from src.training.mobilenet_model import (  # noqa: E402
    build_mobilenetv2_model,
    get_mobilenetv2_config_dict,
)
from src.training.trainer import make_image_dataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train MobileNetV2 on GTSRB.")
    parser.add_argument(
        "--weights",
        choices=["imagenet", "none"],
        default="imagenet",
        help="Initialization weights ('imagenet' or 'none' for scratch).",
    )
    parser.add_argument(
        "--fine-tune-mode",
        choices=["frozen", "partial", "full"],
        default="partial",
        help="Backbone fine-tuning strategy.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--output-model", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    if not settings.train_manifest_path.is_file() or not settings.validation_manifest_path.is_file():
        print(
            "GTSRB split manifests not found in data/processed/. "
            "Place GTSRB data in data/raw/GTSRB and run scripts/prepare_dataset.py first."
        )
        return 1

    tf.keras.utils.set_random_seed(settings.random_seed)
    weights = None if args.weights == "none" else args.weights

    out_path = args.output_model or (settings.saved_models_dir / "traffic_sign_mobilenetv2.keras")
    ckpt_path = settings.checkpoints_dir / "mobilenetv2_best.keras"
    report_dir = settings.model_reports_dir / "mobilenetv2"
    report_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(settings.train_manifest_path)
    val_df = pd.read_csv(settings.validation_manifest_path)

    train_ds = make_image_dataset(
        train_df,
        num_classes=settings.num_classes,
        batch_size=args.batch_size,
        shuffle=True,
        augment=True,
        seed=settings.random_seed,
    )
    val_ds = make_image_dataset(
        val_df,
        num_classes=settings.num_classes,
        batch_size=args.batch_size,
        shuffle=False,
        augment=False,
        seed=settings.random_seed,
    )
    class_weights = compute_balanced_class_weights(
        train_df["class_id"].tolist(),
        num_classes=settings.num_classes,
    )
    (report_dir / "class_weights.json").write_text(
        json.dumps({str(k): float(v) for k, v in class_weights.items()}, indent=2),
        encoding="utf-8",
    )

    model = build_mobilenetv2_model(
        input_shape=settings.input_shape,
        num_classes=settings.num_classes,
        weights=weights,
        fine_tune_mode=args.fine_tune_mode,
        learning_rate=args.learning_rate,
    )
    callbacks = build_training_callbacks(
        checkpoint_path=ckpt_path,
        history_csv_path=report_dir / "training_history.csv",
        early_stopping_patience=settings.early_stopping_patience,
        reduce_lr_patience=settings.reduce_lr_patience,
        reduce_lr_factor=settings.reduce_lr_factor,
        min_lr=settings.min_learning_rate,
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        class_weight=class_weights,
        callbacks=callbacks,
    )
    if ckpt_path.is_file():
        model = tf.keras.models.load_model(ckpt_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "seed": settings.random_seed,
        "model_path": str(out_path),
        "checkpoint_path": str(ckpt_path),
        "config": get_mobilenetv2_config_dict(
            input_shape=settings.input_shape,
            num_classes=settings.num_classes,
            weights=weights,
            fine_tune_mode=args.fine_tune_mode,
            learning_rate=args.learning_rate,
        ),
        "epochs_completed": len(history.history.get("loss", [])),
        "best_val_accuracy": float(max(history.history.get("val_accuracy", [0.0]))),
        "best_val_loss": float(min(history.history.get("val_loss", [np.inf]))),
    }
    (report_dir / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(f"Saved MobileNetV2 model to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
