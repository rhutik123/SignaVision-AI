"""Image perturbation and robustness evaluation engine for SignaVision AI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from src.prediction.image_validator import ImageInput, validate_and_to_rgb_uint8
from src.prediction.predictor import TrafficSignPredictor


def adjust_brightness(image_rgb: np.ndarray, delta: float = 30.0) -> np.ndarray:
    """Shift RGB pixel intensity by delta in [-100, 100], preserving uint8 RGB."""
    arr = image_rgb.astype(np.float32) + float(delta)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def adjust_contrast(image_rgb: np.ndarray, factor: float = 1.25) -> np.ndarray:
    """Scale contrast around 127.5 midpoint, preserving uint8 RGB."""
    f = max(0.1, float(factor))
    arr = 127.5 + f * (image_rgb.astype(np.float32) - 127.5)
    return np.clip(np.round(arr), 0, 255).astype(np.uint8)


def add_gaussian_noise(
    image_rgb: np.ndarray,
    std: float = 12.0,
    seed: int = 42,
) -> np.ndarray:
    """Add reproducible zero-mean Gaussian noise, preserving uint8 RGB."""
    sigma = max(0.0, float(std))
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=image_rgb.shape)
    noisy = image_rgb.astype(np.float32) + noise.astype(np.float32)
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def apply_gaussian_blur(image_rgb: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """Apply Gaussian blur with an odd kernel size >= 3, preserving uint8 RGB."""
    k = max(3, int(kernel_size))
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(image_rgb, (k, k), sigmaX=0)


def apply_small_rotation(image_rgb: np.ndarray, angle_deg: float = 10.0) -> np.ndarray:
    """Apply small in-plane rotation (no flips), preserving dimensions and RGB."""
    h, w = image_rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    return cv2.warpAffine(
        image_rgb,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


@dataclass(frozen=True)
class PerturbationConfig:
    """Configuration for a single robustness perturbation experiment."""

    name: str
    transform: str
    params: dict[str, Any]


DEFAULT_PERTURBATION_CONFIGS: tuple[PerturbationConfig, ...] = (
    PerturbationConfig("Brightness (+30)", "brightness", {"delta": 30.0}),
    PerturbationConfig("Brightness (-30)", "brightness", {"delta": -30.0}),
    PerturbationConfig("Contrast (1.3x)", "contrast", {"factor": 1.3}),
    PerturbationConfig("Contrast (0.7x)", "contrast", {"factor": 0.7}),
    PerturbationConfig("Gaussian Noise (std=12)", "gaussian_noise", {"std": 12.0}),
    PerturbationConfig("Gaussian Blur (k=5)", "gaussian_blur", {"kernel_size": 5}),
    PerturbationConfig("Rotation (+10 deg)", "rotation", {"angle_deg": 10.0}),
    PerturbationConfig("Rotation (-10 deg)", "rotation", {"angle_deg": -10.0}),
)


class RobustnessTester:
    """Evaluates prediction stability under controlled visual perturbations."""

    def apply_transform(
        self,
        image_rgb: np.ndarray,
        transform: str,
        params: dict[str, Any],
        seed: int = 42,
    ) -> np.ndarray:
        """Apply a named transformation to an RGB uint8 image."""
        key = transform.strip().lower()
        if key == "brightness":
            return adjust_brightness(image_rgb, **params)
        if key == "contrast":
            return adjust_contrast(image_rgb, **params)
        if key == "gaussian_noise":
            merged = {"seed": seed, **params}
            return add_gaussian_noise(image_rgb, **merged)
        if key == "gaussian_blur":
            return apply_gaussian_blur(image_rgb, **params)
        if key == "rotation":
            return apply_small_rotation(image_rgb, **params)
        raise ValueError(f"Unsupported robustness transform: '{transform}'")

    def run_experiment(
        self,
        image: ImageInput,
        predictor: TrafficSignPredictor,
        configs: list[PerturbationConfig] | tuple[PerturbationConfig, ...] | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        """Run baseline + perturbed inference and return structured comparison results."""
        orig_rgb = validate_and_to_rgb_uint8(image)
        baseline = predictor.predict(orig_rgb)
        base_class_id = baseline["predicted_class_id"]
        base_confidence = baseline["confidence"]

        active_configs = configs if configs is not None else DEFAULT_PERTURBATION_CONFIGS
        rows: list[dict[str, Any]] = []

        for cfg in active_configs:
            transformed = self.apply_transform(
                orig_rgb, cfg.transform, cfg.params, seed=seed
            )
            pred = predictor.predict(transformed)
            changed = pred["predicted_class_id"] != base_class_id
            rows.append(
                {
                    "name": cfg.name,
                    "transform": cfg.transform,
                    "params": cfg.params,
                    "predicted_class_id": pred["predicted_class_id"],
                    "predicted_class_name": pred["predicted_class_name"],
                    "confidence": pred["confidence"],
                    "confidence_delta": round(pred["confidence"] - base_confidence, 6),
                    "top_3": pred["top_3"],
                    "prediction_changed": changed,
                    "transformed_image": transformed,
                }
            )

        total = len(rows)
        changed_count = sum(1 for r in rows if r["prediction_changed"])
        consistent_count = total - changed_count

        return {
            "baseline": baseline,
            "results": rows,
            "summary": {
                "total_perturbations": total,
                "consistent_count": consistent_count,
                "changed_count": changed_count,
                "consistency_rate": round(consistent_count / total, 4) if total > 0 else 1.0,
            },
            "disclaimer": (
                "Prediction consistency measures output stability relative to the "
                "unperturbed baseline prediction; it is not classification accuracy, "
                "which requires ground-truth labels on a labeled evaluation dataset."
            ),
        }
