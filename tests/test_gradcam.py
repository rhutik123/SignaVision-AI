"""Unit tests for GradCAMExplainer (using a tiny test fixture model)."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from src.explainability.gradcam import GradCAMExplainer
from src.training.cnn_model import LAST_CONV_LAYER_NAME


def _make_fixture_model(zero_weights: bool = False) -> tf.keras.Model:
    """Build a small deterministic CNN fixture for Grad-CAM unit testing."""
    tf.keras.utils.set_random_seed(42)
    inputs = tf.keras.Input(shape=(64, 64, 3), name="input_image")
    x = tf.keras.layers.Conv2D(
        8, (3, 3), padding="same", activation="relu", name=LAST_CONV_LAYER_NAME
    )(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    if zero_weights:
        outputs = tf.keras.layers.Dense(
            43,
            activation="softmax",
            kernel_initializer="zeros",
            bias_initializer="zeros",
            name="predictions",
        )(x)
    else:
        outputs = tf.keras.layers.Dense(
            43, activation="softmax", name="predictions"
        )(x)
    return tf.keras.Model(inputs=inputs, outputs=outputs)


def test_gradcam_heatmap_dimensions_and_normalization() -> None:
    """Verify Grad-CAM returns normalized heatmap and overlay matching input size."""
    model = _make_fixture_model(zero_weights=False)
    explainer = GradCAMExplainer(model, layer_name=LAST_CONV_LAYER_NAME)

    img = np.random.default_rng(11).integers(0, 255, size=(80, 120, 3), dtype=np.uint8)
    result = explainer.explain(img)

    assert result["original_image"].shape == (80, 120, 3)
    assert result["raw_heatmap"].shape == (80, 120)
    assert result["colored_heatmap"].shape == (80, 120, 3)
    assert result["overlay_image"].shape == (80, 120, 3)
    assert np.all(np.isfinite(result["raw_heatmap"]))
    assert float(result["raw_heatmap"].min()) >= 0.0
    assert float(result["raw_heatmap"].max()) <= 1.0
    assert result["layer_name"] == LAST_CONV_LAYER_NAME
    assert 0 <= result["target_class_id"] < 43


def test_gradcam_zero_gradient_edge_case() -> None:
    """Verify zero gradients are handled gracefully without NaN or division by zero."""
    model = _make_fixture_model(zero_weights=True)
    explainer = GradCAMExplainer(model, layer_name=LAST_CONV_LAYER_NAME)

    img = np.full((64, 64, 3), 128, dtype=np.uint8)
    result = explainer.explain(img, target_class=0)

    assert result["status"] == "degenerate_zero_gradients"
    assert np.all(np.isfinite(result["raw_heatmap"]))
    assert np.allclose(result["raw_heatmap"], 0.0)


def test_gradcam_missing_layer_and_invalid_class() -> None:
    """Verify missing conv layer and out-of-range target class raise ValueError."""
    model = _make_fixture_model()
    bad_explainer = GradCAMExplainer(model, layer_name="nonexistent_layer")
    img = np.full((64, 64, 3), 128, dtype=np.uint8)

    with pytest.raises(ValueError):
        bad_explainer.explain(img)

    good_explainer = GradCAMExplainer(model, layer_name=LAST_CONV_LAYER_NAME)
    with pytest.raises(ValueError):
        good_explainer.explain(img, target_class=99)


def test_gradcam_saturated_softmax_produces_nonzero_gradients() -> None:
    """Verify pre-Softmax logit gradients avoid Softmax saturation (p ~ 1.0)."""
    tf.keras.utils.set_random_seed(42)
    inputs = tf.keras.Input(shape=(64, 64, 3), name="input_image")
    x = tf.keras.layers.Conv2D(
        4,
        (3, 3),
        padding="same",
        activation="relu",
        kernel_initializer="ones",
        name=LAST_CONV_LAYER_NAME,
    )(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    # Large weight + bias forces Softmax probability to saturate at 1.0 in float32
    dense_w = np.zeros((4, 43), dtype=np.float32)
    dense_w[:, 0] = 50.0
    dense_b = np.zeros((43,), dtype=np.float32)
    dense_b[0] = 50.0
    outputs = tf.keras.layers.Dense(
        43,
        activation="softmax",
        name="predictions",
    )(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    model.get_layer("predictions").set_weights([dense_w, dense_b])

    explainer = GradCAMExplainer(model, layer_name=LAST_CONV_LAYER_NAME)
    # Non-uniform image so spatial activation varies
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[16:48, 16:48, :] = 255

    result = explainer.explain(img, target_class=0)
    assert result["target_score"] == 1.0
    assert result["status"] == "ok"
    assert float(result["raw_heatmap"].max()) > 0.0
    assert float(result["raw_heatmap"].std()) > 0.0
