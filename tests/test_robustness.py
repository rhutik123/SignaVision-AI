"""Unit tests for image robustness transformations and RobustnessTester."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf

from src.prediction.predictor import TrafficSignPredictor
from src.robustness.robustness_tester import (
    PerturbationConfig,
    RobustnessTester,
    add_gaussian_noise,
    adjust_brightness,
    adjust_contrast,
    apply_gaussian_blur,
    apply_small_rotation,
)
from src.training.cnn_model import LAST_CONV_LAYER_NAME


def _save_fixture_model(path: Path) -> Path:
    tf.keras.utils.set_random_seed(42)
    inputs = tf.keras.Input(shape=(64, 64, 3), name="input_image")
    x = tf.keras.layers.Conv2D(
        4, (3, 3), padding="same", activation="relu", name=LAST_CONV_LAYER_NAME
    )(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    outputs = tf.keras.layers.Dense(43, activation="softmax")(x)
    tf.keras.Model(inputs=inputs, outputs=outputs).save(path)
    return path


def test_individual_robustness_transformations() -> None:
    """Verify all 5 transformations preserve RGB uint8 shape and deterministic behavior."""
    img = np.random.default_rng(5).integers(20, 230, size=(64, 64, 3), dtype=np.uint8)

    bright = adjust_brightness(img, delta=25.0)
    contrast = adjust_contrast(img, factor=1.3)
    blur = apply_gaussian_blur(img, kernel_size=5)
    rot = apply_small_rotation(img, angle_deg=10.0)
    noise_a = add_gaussian_noise(img, std=10.0, seed=42)
    noise_b = add_gaussian_noise(img, std=10.0, seed=42)

    for out in (bright, contrast, blur, rot, noise_a):
        assert out.shape == (64, 64, 3)
        assert out.dtype == np.uint8

    assert np.array_equal(noise_a, noise_b)
    assert not np.array_equal(bright, img)


def test_robustness_tester_experiment_output(tmp_path: Path) -> None:
    """Verify RobustnessTester produces structured comparison results."""
    model_path = _save_fixture_model(tmp_path / "fixture_cnn.keras")
    predictor = TrafficSignPredictor(model_path=model_path)
    predictor.load_model()

    img = np.random.default_rng(9).integers(0, 255, size=(64, 64, 3), dtype=np.uint8)
    tester = RobustnessTester()
    configs = [
        PerturbationConfig("Bright +20", "brightness", {"delta": 20.0}),
        PerturbationConfig("Noise std=8", "gaussian_noise", {"std": 8.0}),
        PerturbationConfig("Blur k=3", "gaussian_blur", {"kernel_size": 3}),
    ]
    report = tester.run_experiment(img, predictor, configs=configs, seed=42)

    assert "baseline" in report
    assert len(report["results"]) == 3
    assert report["summary"]["total_perturbations"] == 3
    assert 0.0 <= report["summary"]["consistency_rate"] <= 1.0
    assert "not classification accuracy" in report["disclaimer"].lower()
