"""Repeatable corruption and robustness benchmark suite for GTSRB models.

Covers blur, noise, brightness, and rotation across fixed severity levels with
deterministic seeds and non-mutating pixel transforms.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from src.robustness.robustness_tester import (
    add_gaussian_noise,
    adjust_brightness,
    apply_gaussian_blur,
    apply_small_rotation,
)


@dataclass(frozen=True)
class CorruptionSpec:
    """Single corruption type and severity level definition."""

    corruption_type: str
    severity_label: str
    param_name: str
    param_value: float | int
    implementation_note: str


DEFAULT_CORRUPTION_SUITE: tuple[CorruptionSpec, ...] = (
    # Blur
    CorruptionSpec("blur", "k=3", "kernel_size", 3, "cv2.GaussianBlur(k=3, sigmaX=0)"),
    CorruptionSpec("blur", "k=5", "kernel_size", 5, "cv2.GaussianBlur(k=5, sigmaX=0)"),
    CorruptionSpec("blur", "k=7", "kernel_size", 7, "cv2.GaussianBlur(k=7, sigmaX=0)"),
    # Gaussian noise (fixed seed per image index)
    CorruptionSpec("noise", "std=5", "std", 5.0, "Zero-mean Gaussian noise, fixed seed"),
    CorruptionSpec("noise", "std=12", "std", 12.0, "Zero-mean Gaussian noise, fixed seed"),
    CorruptionSpec("noise", "std=25", "std", 25.0, "Zero-mean Gaussian noise, fixed seed"),
    # Brightness (darkening & brightening)
    CorruptionSpec("brightness", "delta=-60", "delta", -60.0, "Additive shift clipped to [0,255]"),
    CorruptionSpec("brightness", "delta=-30", "delta", -30.0, "Additive shift clipped to [0,255]"),
    CorruptionSpec("brightness", "delta=+30", "delta", 30.0, "Additive shift clipped to [0,255]"),
    CorruptionSpec("brightness", "delta=+60", "delta", 60.0, "Additive shift clipped to [0,255]"),
    # Rotation (positive & negative angles)
    CorruptionSpec("rotation", "deg=-20", "angle_deg", -20.0, "cv2.warpAffine INTER_LINEAR BORDER_REPLICATE"),
    CorruptionSpec("rotation", "deg=-10", "angle_deg", -10.0, "cv2.warpAffine INTER_LINEAR BORDER_REPLICATE"),
    CorruptionSpec("rotation", "deg=+10", "angle_deg", 10.0, "cv2.warpAffine INTER_LINEAR BORDER_REPLICATE"),
    CorruptionSpec("rotation", "deg=+20", "angle_deg", 20.0, "cv2.warpAffine INTER_LINEAR BORDER_REPLICATE"),
)


def apply_corruption(
    image_rgb: np.ndarray,
    spec: CorruptionSpec,
    seed: int = 42,
) -> np.ndarray:
    """Apply a CorruptionSpec without mutating the source uint8 RGB image."""
    src = np.array(image_rgb, copy=True, dtype=np.uint8)
    ctype = spec.corruption_type.lower()
    if ctype == "blur":
        return apply_gaussian_blur(src, kernel_size=int(spec.param_value))
    if ctype == "noise":
        return add_gaussian_noise(src, std=float(spec.param_value), seed=int(seed))
    if ctype == "brightness":
        return adjust_brightness(src, delta=float(spec.param_value))
    if ctype == "rotation":
        return apply_small_rotation(src, angle_deg=float(spec.param_value))
    raise ValueError(f"Unsupported corruption_type: '{spec.corruption_type}'")


def apply_corruption_batch(
    images_rgb: np.ndarray,
    spec: CorruptionSpec,
    seed: int = 42,
) -> np.ndarray:
    """Apply a CorruptionSpec to a batch (N, H, W, 3) uint8 RGB array without mutation."""
    arr = np.asarray(images_rgb, dtype=np.uint8)
    out = np.empty_like(arr)
    for idx in range(arr.shape[0]):
        out[idx] = apply_corruption(arr[idx], spec, seed=int(seed) + idx)
    return out


def _score_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    y_pred = np.argmax(probs, axis=1)
    top1 = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return {"top_1_accuracy": round(top1, 6), "macro_f1": round(macro_f1, 6)}


def run_corruption_benchmark(
    images_rgb: np.ndarray,
    y_true: np.ndarray,
    predict_fns: dict[str, Callable[[np.ndarray], np.ndarray]],
    suite: tuple[CorruptionSpec, ...] = DEFAULT_CORRUPTION_SUITE,
    seed: int = 42,
    split_name: str = "official_gtsrb_test_set",
) -> dict[str, Any]:
    """Run clean baseline + full corruption matrix identically across all models.

    Args:
        images_rgb: (N, H, W, 3) uint8 RGB clean images (never mutated).
        y_true: (N,) integer class labels.
        predict_fns: Mapping of model_name -> callable taking (N, H, W, 3) float32
            images in [0, 1] and returning (N, C) probability arrays.
        suite: Tuple of CorruptionSpec items to evaluate.
        seed: Base deterministic random seed for stochastic corruptions.
        split_name: Name of the evaluation split.
    """
    clean_float = np.asarray(images_rgb, dtype=np.float32) / 255.0
    labels = np.asarray(y_true, dtype=np.int64)

    baselines: dict[str, dict[str, float]] = {}
    records: list[dict[str, Any]] = []

    for model_name, fn in predict_fns.items():
        clean_probs = fn(clean_float)
        base = _score_predictions(labels, clean_probs)
        baselines[model_name] = base
        records.append(
            {
                "model": model_name,
                "split": split_name,
                "corruption": "clean",
                "severity": "none",
                "top_1_accuracy": base["top_1_accuracy"],
                "macro_f1": base["macro_f1"],
                "top_1_drop_pp": 0.0,
                "macro_f1_drop_pp": 0.0,
                "implementation_note": "Unperturbed baseline",
            }
        )

    for spec in suite:
        corrupted_uint8 = apply_corruption_batch(images_rgb, spec, seed=seed)
        corrupted_float = corrupted_uint8.astype(np.float32) / 255.0
        for model_name, fn in predict_fns.items():
            probs = fn(corrupted_float)
            scores = _score_predictions(labels, probs)
            base = baselines[model_name]
            records.append(
                {
                    "model": model_name,
                    "split": split_name,
                    "corruption": spec.corruption_type,
                    "severity": spec.severity_label,
                    "top_1_accuracy": scores["top_1_accuracy"],
                    "macro_f1": scores["macro_f1"],
                    "top_1_drop_pp": round(
                        (scores["top_1_accuracy"] - base["top_1_accuracy"]) * 100.0, 4
                    ),
                    "macro_f1_drop_pp": round(
                        (scores["macro_f1"] - base["macro_f1"]) * 100.0, 4
                    ),
                    "implementation_note": spec.implementation_note,
                }
            )

    return {
        "split_name": split_name,
        "num_samples": int(len(labels)),
        "seed": int(seed),
        "baselines": baselines,
        "results": records,
        "limitations": (
            "Synthetic corruptions approximate selected imaging conditions and do "
            "not prove robustness to all cameras, weather, or domain shifts."
        ),
    }
