"""Unit tests for MobileNetV2 builder and benchmark utilities."""

from __future__ import annotations

import numpy as np

from src.evaluation.benchmark import summarize_timings_ms
from src.training.mobilenet_model import (
    build_mobilenetv2_model,
    get_mobilenetv2_config_dict,
    preprocess_for_mobilenetv2,
)


def test_preprocess_for_mobilenetv2_range() -> None:
    x = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    out = preprocess_for_mobilenetv2(x)
    assert np.allclose(out, [-1.0, 0.0, 1.0])


def test_build_mobilenetv2_from_scratch_frozen_and_partial() -> None:
    model_frozen = build_mobilenetv2_model(
        input_shape=(64, 64, 3),
        num_classes=43,
        weights=None,
        fine_tune_mode="frozen",
    )
    assert model_frozen.output_shape == (None, 43)

    x = np.random.default_rng(0).uniform(0.0, 1.0, size=(2, 64, 64, 3)).astype(np.float32)
    y = model_frozen.predict(x, verbose=0)
    assert y.shape == (2, 43)
    assert np.allclose(np.sum(y, axis=1), 1.0, atol=1e-4)

    cfg = get_mobilenetv2_config_dict(weights=None, fine_tune_mode="frozen")
    assert cfg["architecture"] == "MobileNetV2"
    assert cfg["num_classes"] == 43


def test_summarize_timings_ms() -> None:
    stats = summarize_timings_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["mean_ms"] == 3.0
    assert stats["median_ms"] == 3.0
    assert stats["min_ms"] == 1.0
    assert stats["max_ms"] == 5.0
