"""Unit tests for image validation and TrafficSignPredictor (using fixture model)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from config.settings import get_settings
from src.prediction.image_validator import validate_and_to_rgb_uint8
from src.prediction.predictor import TrafficSignPredictor
from src.training.cnn_model import LAST_CONV_LAYER_NAME


def _build_tiny_fixture_model(save_path: Path, num_classes: int = 43) -> Path:
    """Create a tiny deterministic fixture CNN (NOT a trained classifier)."""
    tf.keras.utils.set_random_seed(42)
    inputs = tf.keras.Input(shape=(64, 64, 3), name="input_image")
    x = tf.keras.layers.Conv2D(
        4, (3, 3), padding="same", activation="relu", name=LAST_CONV_LAYER_NAME
    )(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="predictions"
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.save(save_path)
    return save_path


def test_image_validation_valid_formats(tmp_path: Path) -> None:
    """Verify RGB, grayscale, RGBA, PIL, and file path inputs normalize to (H, W, 3) uint8."""
    rgb = np.full((50, 60, 3), 120, dtype=np.uint8)
    assert validate_and_to_rgb_uint8(rgb).shape == (50, 60, 3)

    gray_2d = np.full((40, 45), 90, dtype=np.uint8)
    assert validate_and_to_rgb_uint8(gray_2d).shape == (40, 45, 3)

    gray_3d = np.full((40, 45, 1), 90, dtype=np.uint8)
    assert validate_and_to_rgb_uint8(gray_3d).shape == (40, 45, 3)

    rgba = np.full((32, 32, 4), 200, dtype=np.uint8)
    assert validate_and_to_rgb_uint8(rgba).shape == (32, 32, 3)

    pil_gray = Image.fromarray(gray_2d, mode="L")
    assert validate_and_to_rgb_uint8(pil_gray).shape == (40, 45, 3)

    pil_rgba = Image.fromarray(rgba, mode="RGBA")
    assert validate_and_to_rgb_uint8(pil_rgba).shape == (32, 32, 3)

    ppm_path = tmp_path / "sign.ppm"
    Image.fromarray(rgb, mode="RGB").save(ppm_path)
    assert validate_and_to_rgb_uint8(ppm_path).shape == (50, 60, 3)


def test_image_validation_rejects_invalid_inputs(tmp_path: Path) -> None:
    """Verify empty, corrupted, unsupported, and oversized inputs raise errors."""
    with pytest.raises(ValueError):
        validate_and_to_rgb_uint8(None)  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        validate_and_to_rgb_uint8(np.array([], dtype=np.uint8))

    with pytest.raises(ValueError):
        validate_and_to_rgb_uint8(np.zeros((10, 10, 2), dtype=np.uint8))

    with pytest.raises(ValueError):
        validate_and_to_rgb_uint8(np.zeros((9000, 9000, 3), dtype=np.uint8))

    txt_file = tmp_path / "not_an_image.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_and_to_rgb_uint8(txt_file)

    empty_png = tmp_path / "empty.png"
    empty_png.write_bytes(b"")
    with pytest.raises(ValueError):
        validate_and_to_rgb_uint8(empty_png)

    corrupt_png = tmp_path / "corrupt.png"
    corrupt_png.write_bytes(b"not-a-valid-png-stream")
    with pytest.raises(ValueError):
        validate_and_to_rgb_uint8(corrupt_png)

    with pytest.raises(FileNotFoundError):
        validate_and_to_rgb_uint8(tmp_path / "missing.png")


def test_predictor_missing_model_raises(monkeypatch, tmp_path: Path) -> None:
    """Verify TrafficSignPredictor raises FileNotFoundError when model is missing."""
    monkeypatch.setenv("SIGNAVISION_MODELS_DIR", str(tmp_path / "models"))
    cfg = get_settings()
    predictor = TrafficSignPredictor(settings=cfg)
    assert predictor.is_trained_model is False
    with pytest.raises(FileNotFoundError):
        predictor.load_model()


def test_predictor_with_fixture_model(tmp_path: Path) -> None:
    """Verify prediction output shape, probability sum, top-3, mapping, and JSON output."""
    model_path = _build_tiny_fixture_model(tmp_path / "fixture_cnn.keras")
    predictor = TrafficSignPredictor(model_path=model_path)
    predictor.load_model()

    assert predictor.is_loaded is True
    assert predictor.is_trained_model is False

    img = np.random.default_rng(7).integers(0, 255, size=(72, 96, 3), dtype=np.uint8)
    result = predictor.predict(img)

    assert 0 <= result["predicted_class_id"] < 43
    assert isinstance(result["predicted_class_name"], str)
    assert len(result["probabilities"]) == 43
    assert all(np.isfinite(result["probabilities"]))
    assert abs(sum(result["probabilities"]) - 1.0) < 1e-3
    assert len(result["top_3"]) == 3
    assert len(result["top_3_classes"]) == 3
    assert len(result["top_3_scores"]) == 3
    assert result["top_3_scores"] == sorted(result["top_3_scores"], reverse=True)

    # Verify JSON serializability
    serialized = json.dumps(result)
    assert isinstance(serialized, str)
