"""Stage 2 unit and smoke tests for SignaVision AI (no full training)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image

from src.data.dataset_loader import extract_track_id, read_gtsrb_csv
from src.data.dataset_splitter import split_train_validation
from src.preprocessing.image_processor import (
    cache_resized_png,
    decode_rgb_image,
    load_and_preprocess_image,
)
from src.training.class_weights import compute_balanced_class_weights
from src.training.cnn_model import (
    LAST_CONV_LAYER_NAME,
    build_traffic_sign_cnn,
    get_parameter_counts,
)


def test_annotation_loading_and_track_id(tmp_path: Path) -> None:
    """Verify semicolon-separated GTSRB CSV parsing and track ID extraction."""
    csv_path = tmp_path / "GT-00000.csv"
    csv_path.write_text(
        "Filename;Width;Height;Roi.X1;Roi.Y1;Roi.X2;Roi.Y2;ClassId\n"
        "00000_00000.ppm;29;30;5;6;24;25;0\n"
        "00000_00001.ppm;30;30;5;5;25;25;0\n",
        encoding="utf-8",
    )
    df = read_gtsrb_csv(csv_path)
    assert list(df["ClassId"]) == [0, 0]
    assert list(df["Filename"]) == ["00000_00000.ppm", "00000_00001.ppm"]
    assert extract_track_id("00000_00000.ppm") == "00000"
    assert extract_track_id("00012_00029.ppm") == "00012"
    assert extract_track_id("00001.ppm") is None


def test_ppm_loading_rgb_resizing_and_png_cache(tmp_path: Path) -> None:
    """Verify PPM decoding, RGB conversion, 64x64 resizing, normalization, and PNG cache."""
    ppm_path = tmp_path / "sample.ppm"
    arr = np.zeros((32, 48, 3), dtype=np.uint8)
    arr[:, :, 0] = 255  # Pure red in RGB
    Image.fromarray(arr, mode="RGB").save(ppm_path)

    decoded = decode_rgb_image(ppm_path)
    assert decoded.shape == (32, 48, 3)
    assert decoded[0, 0, 0] > 200 and decoded[0, 0, 2] < 20

    norm = load_and_preprocess_image(ppm_path, target_size=(64, 64))
    assert norm.shape == (64, 64, 3)
    assert norm.dtype == np.float32
    assert 0.0 <= float(norm.min()) and float(norm.max()) <= 1.0

    cached_png = tmp_path / "cache" / "sample.png"
    orig_w, orig_h = cache_resized_png(ppm_path, cached_png, target_size=(64, 64))
    assert (orig_w, orig_h) == (48, 32)
    assert cached_png.is_file()


def test_track_aware_split_separation_and_labels() -> None:
    """Verify track-aware 70/30 split has zero path/track overlap and keeps all classes."""
    rows = []
    for cls_id in range(4):
        for track in range(10):
            for frame in range(3):
                fn = f"{track:05d}_{frame:05d}.ppm"
                rows.append(
                    {
                        "Filename": fn,
                        "ClassId": cls_id,
                        "original_path": f"/fake/{cls_id:05d}/{fn}",
                        "track_id": f"{track:05d}",
                        "track_key": f"{cls_id:05d}_{track:05d}",
                    }
                )
    df = pd.DataFrame(rows)
    train_df, val_df, summary = split_train_validation(
        df, validation_fraction=0.30, random_seed=42
    )
    assert summary["track_aware"] is True
    assert summary["path_overlap_count"] == 0
    assert summary["track_overlap_count"] == 0
    assert train_df["ClassId"].nunique() == 4
    assert val_df["ClassId"].nunique() == 4
    assert len(train_df) + len(val_df) == len(df)


def test_class_weights_balancing() -> None:
    """Verify minority classes receive higher weights than majority classes."""
    labels = [0] * 100 + [1] * 10
    weights = compute_balanced_class_weights(labels, num_classes=2)
    assert weights[1] > weights[0]
    assert np.isclose(weights[0], 110 / (2 * 100))
    assert np.isclose(weights[1], 110 / (2 * 10))


def test_cnn_architecture_output_and_save_load(tmp_path: Path) -> None:
    """Verify custom CNN construction, Grad-CAM layer name, probability output, and save/load."""
    model = build_traffic_sign_cnn(
        input_shape=(64, 64, 3), num_classes=43, learning_rate=0.001
    )
    assert model.get_layer(LAST_CONV_LAYER_NAME) is not None
    counts = get_parameter_counts(model)
    assert counts["total_params"] > 0
    assert counts["trainable_params"] > 0

    dummy = np.random.default_rng(42).random((2, 64, 64, 3), dtype=np.float32)
    probs = model.predict(dummy, verbose=0)
    assert probs.shape == (2, 43)
    assert np.all(np.isfinite(probs))
    assert np.allclose(np.sum(probs, axis=1), 1.0, atol=1e-5)

    save_path = tmp_path / "test_cnn.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(save_path)
    probs_reloaded = reloaded.predict(dummy, verbose=0)
    assert np.allclose(probs, probs_reloaded, atol=1e-6)
