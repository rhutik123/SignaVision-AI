"""Model availability and metadata inspection for SignaVision AI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.settings import Settings, get_settings


class ModelMetadata:
    """Inspects saved model artifacts, metadata JSON, and training status."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def model_path(self) -> Path:
        return self.settings.model_save_path

    @property
    def metadata_path(self) -> Path:
        return self.settings.model_metadata_path

    @property
    def class_names_path(self) -> Path:
        return self.settings.class_names_path

    @property
    def history_csv_path(self) -> Path:
        return self.settings.model_reports_dir / "training_history.csv"

    @property
    def test_metrics_path(self) -> Path:
        return self.settings.model_reports_dir / "test_metrics.json"

    def _read_json_safe(self, path: Path) -> dict[str, Any] | None:
        if not path.is_file():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    def load(self) -> dict[str, Any]:
        """Load and summarize model availability, metadata, and training status."""
        model_exists = self.model_path.is_file() and self.model_path.stat().st_size > 0
        raw_meta = self._read_json_safe(self.metadata_path)
        history_exists = (
            self.history_csv_path.is_file()
            and self.history_csv_path.stat().st_size > 0
        )
        test_metrics = self._read_json_safe(self.test_metrics_path)

        epochs_completed = (
            raw_meta.get("actual_epochs_completed") if raw_meta else None
        )
        is_trained = bool(
            model_exists
            and raw_meta is not None
            and isinstance(epochs_completed, int)
            and epochs_completed > 0
        )

        if is_trained:
            training_status = "trained"
        elif model_exists:
            training_status = "unverified_weights_missing_training_metadata"
        else:
            training_status = "not_trained_awaiting_stage2_weights"

        return {
            "model_name": "SignaVision_Custom_CNN",
            "model_file_path": str(self.model_path),
            "model_file_available": model_exists,
            "metadata_file_available": raw_meta is not None,
            "class_names_file_available": self.class_names_path.is_file(),
            "training_history_available": history_exists,
            "is_trained": is_trained,
            "training_status": training_status,
            "architecture": (
                raw_meta.get("architecture")
                if raw_meta
                else "SignaVision_Custom_CNN (4 Conv blocks: 16-32-64-128, Dense 512, Dropout 0.5, Softmax 43)"
            ),
            "parameter_counts": raw_meta.get("parameter_counts") if raw_meta else None,
            "input_dimensions": (
                raw_meta.get("input_dimensions")
                if raw_meta
                else list(self.settings.input_shape)
            ),
            "num_classes": (
                raw_meta.get("num_classes")
                if raw_meta
                else self.settings.num_classes
            ),
            "training_configuration": {
                "optimizer": raw_meta.get("optimizer", "Adam") if raw_meta else "Adam",
                "learning_rate": (
                    raw_meta.get("learning_rate", self.settings.learning_rate)
                    if raw_meta
                    else self.settings.learning_rate
                ),
                "batch_size": (
                    raw_meta.get("batch_size", self.settings.batch_size)
                    if raw_meta
                    else self.settings.batch_size
                ),
                "max_epochs": (
                    raw_meta.get("max_epochs", self.settings.max_epochs)
                    if raw_meta
                    else self.settings.max_epochs
                ),
                "actual_epochs_completed": epochs_completed,
                "best_epoch": raw_meta.get("best_epoch") if raw_meta else None,
                "training_date_utc": raw_meta.get("training_date_utc") if raw_meta else None,
                "training_duration_seconds": (
                    raw_meta.get("training_duration_seconds") if raw_meta else None
                ),
            },
            "best_validation_metrics": (
                raw_meta.get("best_validation_metrics") if raw_meta else None
            ),
            "official_test_metrics": (
                raw_meta.get("official_test_metrics") if raw_meta else test_metrics
            ),
            "research_paper_doi": "10.1016/j.procs.2024.03.283",
            "documented_deviations": (
                raw_meta.get("documented_deviations") if raw_meta else []
            ),
        }
