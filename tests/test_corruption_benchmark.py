"""Unit tests for repeatable corruption benchmark suite."""

from __future__ import annotations

import numpy as np

from src.robustness.corruption_benchmark import (
    DEFAULT_CORRUPTION_SUITE,
    CorruptionSpec,
    apply_corruption,
    run_corruption_benchmark,
)


def test_corruption_is_non_mutating_and_deterministic() -> None:
    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    original_copy = img.copy()

    noise_spec = CorruptionSpec("noise", "std=12", "std", 12.0, "test")
    out1 = apply_corruption(img, noise_spec, seed=123)
    out2 = apply_corruption(img, noise_spec, seed=123)

    assert np.array_equal(img, original_copy)
    assert np.array_equal(out1, out2)
    assert out1.dtype == np.uint8
    assert out1.shape == img.shape


def test_run_corruption_benchmark_structure() -> None:
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(6, 64, 64, 3), dtype=np.uint8)
    labels = np.array([0, 1, 2, 0, 1, 2], dtype=np.int64)

    def dummy_model(x: np.ndarray) -> np.ndarray:
        out = np.full((x.shape[0], 3), 0.1, dtype=np.float32)
        out[np.arange(x.shape[0]), labels] = 0.8
        return out

    report = run_corruption_benchmark(
        imgs,
        labels,
        {"dummy": dummy_model},
        suite=DEFAULT_CORRUPTION_SUITE[:4],
        seed=42,
        split_name="unit_test",
    )
    assert report["baselines"]["dummy"]["top_1_accuracy"] == 1.0
    assert len(report["results"]) == 5  # 1 clean + 4 corruptions
    assert report["results"][0]["corruption"] == "clean"
