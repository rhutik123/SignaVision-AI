"""Reusable CPU-compatible traffic sign prediction engine for SignaVision AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from config.settings import Settings, get_settings
from src.data.class_names import GTSRB_CLASS_NAMES
from src.prediction.image_validator import ImageInput, prepare_model_input
from src.prediction.model_metadata import ModelMetadata


class TrafficSignPredictor:
    """Loads the custom CNN once and performs validated 43-class inference."""

    def __init__(
        self,
        model_path: Path | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.model_path = Path(model_path) if model_path else self.settings.model_save_path
        self._model: tf.keras.Model | None = None
        self._class_names: dict[int, str] = self._load_class_names()
        self._metadata_summary: dict[str, Any] = ModelMetadata(self.settings).load()

    def _load_class_names(self) -> dict[int, str]:
        """Load and validate 0..42 class mapping against authoritative GTSRB names."""
        path = self.settings.class_names_path
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                parsed = {int(k): str(v) for k, v in raw.items()}
                if set(parsed.keys()) == set(range(self.settings.num_classes)):
                    return parsed
            except Exception:
                pass
        return dict(GTSRB_CLASS_NAMES)

    @property
    def is_loaded(self) -> bool:
        """Return True if a Keras model instance is currently loaded in memory."""
        return self._model is not None

    @property
    def model(self) -> tf.keras.Model:
        """Return the loaded Keras model, raising if not yet loaded."""
        if self._model is None:
            raise RuntimeError(
                "Model is not loaded. Call predictor.load_model() first."
            )
        return self._model

    @property
    def is_trained_model(self) -> bool:
        """Return True only when genuine Stage 2 trained weights & metadata exist."""
        return bool(
            self._metadata_summary.get("is_trained", False)
            and self.model_path.resolve() == self.settings.model_save_path.resolve()
        )

    def load_model(self, force_reload: bool = False) -> tf.keras.Model:
        """Load the Keras model from disk once (CPU-compatible)."""
        if self._model is not None and not force_reload:
            return self._model

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Trained model file not found at '{self.model_path}'. "
                "Stage 2 training must be completed before running genuine inference."
            )

        self._model = tf.keras.models.load_model(self.model_path, compile=False)
        self._metadata_summary = ModelMetadata(self.settings).load()
        return self._model

    def _validate_probabilities(self, probs: np.ndarray) -> np.ndarray:
        """Validate 43-class softmax probability vector."""
        if probs.ndim != 1 or probs.shape[0] != self.settings.num_classes:
            raise ValueError(
                f"Expected {self.settings.num_classes} output probabilities, "
                f"got shape {probs.shape}."
            )
        if not np.all(np.isfinite(probs)):
            raise ValueError("Model output contains NaN or Inf probabilities.")
        if np.any(probs < -1e-6) or np.any(probs > 1.0 + 1e-6):
            raise ValueError("Model output probabilities fall outside [0, 1].")
        prob_sum = float(np.sum(probs))
        if abs(prob_sum - 1.0) > 1e-3:
            raise ValueError(
                f"Model output probabilities sum to {prob_sum:.6f}, expected ~1.0."
            )
        return np.clip(probs, 0.0, 1.0)

    def predict(self, image: ImageInput, top_k: int = 3) -> dict[str, Any]:
        """Validate, preprocess, and classify a single traffic sign image."""
        if not self.is_loaded:
            self.load_model()

        _, model_tensor = prepare_model_input(
            image, target_size=self.settings.image_size
        )
        batch = np.expand_dims(model_tensor, axis=0)

        raw_output = self.model.predict(batch, verbose=0)
        probs = self._validate_probabilities(np.asarray(raw_output[0], dtype=np.float64))

        k = max(1, min(int(top_k), self.settings.num_classes))
        top_indices = np.argsort(probs)[::-1][:k]

        top_predictions = [
            {
                "class_id": int(idx),
                "class_name": self._class_names[int(idx)],
                "confidence": round(float(probs[idx]), 6),
            }
            for idx in top_indices
        ]

        best = top_predictions[0]
        return {
            "predicted_class_id": best["class_id"],
            "predicted_class_name": best["class_name"],
            "confidence": best["confidence"],
            "top_3": top_predictions,
            "top_3_classes": [item["class_name"] for item in top_predictions],
            "top_3_scores": [item["confidence"] for item in top_predictions],
            "model_id": self._metadata_summary.get("model_name", "SignaVision_Custom_CNN"),
            "is_trained_model": self.is_trained_model,
            "confidence_note": (
                "Softmax score represents uncalibrated model confidence, "
                "not a calibrated probability of correctness."
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "probabilities": [round(float(p), 6) for p in probs],
        }
