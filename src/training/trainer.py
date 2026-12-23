"""Memory-efficient tf.data training pipeline for SignaVision AI."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tensorflow as tf

from config.settings import Settings
from src.data.class_names import GTSRB_CLASS_NAMES
from src.preprocessing.augmentation import (
    apply_training_augmentation,
    build_augmentation_layer,
)
from src.training.callbacks import build_training_callbacks
from src.training.class_weights import compute_balanced_class_weights
from src.training.cnn_model import (
    LAST_CONV_LAYER_NAME,
    build_traffic_sign_cnn,
    get_model_summary_text,
    get_parameter_counts,
)


def make_image_dataset(
    manifest_df: pd.DataFrame,
    num_classes: int = 43,
    batch_size: int = 16,
    shuffle: bool = False,
    augment: bool = False,
    seed: int = 42,
    prefetch_buffer: int = 2,
) -> tf.data.Dataset:
    """Build a disk-backed tf.data.Dataset from a processed PNG manifest."""
    if shuffle:
        manifest_df = manifest_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    paths = manifest_df["processed_path"].astype(str).tolist()
    labels = manifest_df["class_id"].astype(np.int32).tolist()

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(
            buffer_size=len(paths),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def _load_png(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(path)
        img = tf.image.decode_png(raw, channels=3)
        img = tf.cast(img, tf.float32) / 255.0
        img.set_shape((64, 64, 3))
        one_hot = tf.one_hot(label, depth=num_classes, dtype=tf.float32)
        return img, one_hot

    ds = ds.map(_load_png, num_parallel_calls=2)
    ds = ds.batch(batch_size, drop_remainder=False)

    if augment:
        aug_layer = build_augmentation_layer(seed=seed)

        def _augment_batch(images: tf.Tensor, one_hot: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
            return apply_training_augmentation(images, aug_layer), one_hot

        ds = ds.map(_augment_batch, num_parallel_calls=2)

    return ds.prefetch(prefetch_buffer)


def train_custom_cnn(settings: Settings) -> dict[str, Any]:
    """Train the custom CNN on cached GTSRB splits and save model & artifacts."""
    tf.keras.utils.set_random_seed(settings.random_seed)

    train_df = pd.read_csv(settings.train_manifest_path)
    val_df = pd.read_csv(settings.validation_manifest_path)

    train_ds = make_image_dataset(
        train_df,
        num_classes=settings.num_classes,
        batch_size=settings.batch_size,
        shuffle=True,
        augment=True,
        seed=settings.random_seed,
        prefetch_buffer=2,
    )
    val_ds = make_image_dataset(
        val_df,
        num_classes=settings.num_classes,
        batch_size=settings.batch_size,
        shuffle=False,
        augment=False,
        seed=settings.random_seed,
        prefetch_buffer=2,
    )

    class_weights = compute_balanced_class_weights(
        train_df["class_id"].tolist(),
        num_classes=settings.num_classes,
    )

    model = build_traffic_sign_cnn(
        input_shape=settings.input_shape,
        num_classes=settings.num_classes,
        learning_rate=settings.learning_rate,
    )

    checkpoint_path = settings.checkpoints_dir / "best_traffic_sign_cnn.keras"
    history_csv_path = settings.model_reports_dir / "training_history.csv"
    callbacks = build_training_callbacks(
        checkpoint_path=checkpoint_path,
        history_csv_path=history_csv_path,
        early_stopping_patience=settings.early_stopping_patience,
        reduce_lr_patience=settings.reduce_lr_patience,
        reduce_lr_factor=settings.reduce_lr_factor,
        min_lr=settings.min_learning_rate,
    )

    # Save model architecture summary
    summary_text = get_model_summary_text(model)
    (settings.model_reports_dir / "model_summary.txt").write_text(
        summary_text, encoding="utf-8"
    )
    param_counts = get_parameter_counts(model)

    start_time = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=settings.max_epochs,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )
    duration_sec = round(time.perf_counter() - start_time, 2)

    # Ensure best checkpoint weights are saved to final model path
    if checkpoint_path.exists():
        best_model = tf.keras.models.load_model(checkpoint_path)
    else:
        best_model = model
    settings.saved_models_dir.mkdir(parents=True, exist_ok=True)
    best_model.save(settings.model_save_path)

    # Save class_names.json and preprocessing_config.json
    (settings.class_names_path).write_text(
        json.dumps({str(k): v for k, v in GTSRB_CLASS_NAMES.items()}, indent=2),
        encoding="utf-8",
    )
    preprocessing_cfg = {
        "image_height": settings.image_height,
        "image_width": settings.image_width,
        "image_channels": settings.image_channels,
        "color_space": "RGB",
        "normalization": "divide_by_255_float32",
        "value_range": [0.0, 1.0],
        "roi_cropping": False,
        "last_conv_layer_name": LAST_CONV_LAYER_NAME,
    }
    settings.preprocessing_config_path.write_text(
        json.dumps(preprocessing_cfg, indent=2), encoding="utf-8"
    )

    hist_dict = {
        k: [float(v) for v in vals] for k, vals in history.history.items()
    }
    val_accs = hist_dict.get("val_accuracy", [])
    best_epoch = int(np.argmax(val_accs) + 1) if val_accs else 0
    best_idx = best_epoch - 1 if best_epoch > 0 else -1

    training_summary = {
        "training_date_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": settings.random_seed,
        "optimizer": "Adam",
        "initial_learning_rate": settings.learning_rate,
        "batch_size": settings.batch_size,
        "max_epochs": settings.max_epochs,
        "actual_epochs_completed": len(val_accs),
        "best_epoch": best_epoch,
        "training_duration_seconds": duration_sec,
        "best_train_accuracy": hist_dict["accuracy"][best_idx] if best_idx >= 0 else None,
        "best_train_loss": hist_dict["loss"][best_idx] if best_idx >= 0 else None,
        "best_val_accuracy": hist_dict["val_accuracy"][best_idx] if best_idx >= 0 else None,
        "best_val_loss": hist_dict["val_loss"][best_idx] if best_idx >= 0 else None,
        "parameter_counts": param_counts,
        "checkpoint_path": str(checkpoint_path),
        "saved_model_path": str(settings.model_save_path),
    }
    (settings.model_reports_dir / "training_summary.json").write_text(
        json.dumps(training_summary, indent=2), encoding="utf-8"
    )
    return training_summary
