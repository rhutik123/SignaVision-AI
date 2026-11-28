"""Unit tests for ModelMetadata and 43-class GTSRB metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from config.settings import get_settings
from src.data.class_metadata import (
    get_all_class_metadata,
    get_class_metadata,
    get_classes_by_category,
)
from src.prediction.model_metadata import ModelMetadata


def test_class_metadata_completeness() -> None:
    """Verify all 43 classes (0..42) have valid name, category, description, instruction."""
    all_items = get_all_class_metadata()
    assert len(all_items) == 43
    assert [item["class_id"] for item in all_items] == list(range(43))

    stop = get_class_metadata(14)
    assert stop["name"] == "Stop"
    assert stop["category"] == "Priority / Right-of-Way"

    warnings = get_classes_by_category("Warning")
    assert len(warnings) > 0

    with pytest.raises(ValueError):
        get_class_metadata(43)


def test_model_metadata_when_untrained(monkeypatch, tmp_path: Path) -> None:
    """Verify ModelMetadata reports untrained status gracefully when files are absent."""
    monkeypatch.setenv("SIGNAVISION_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SIGNAVISION_REPORTS_DIR", str(tmp_path / "reports"))
    cfg = get_settings()

    info = ModelMetadata(cfg).load()
    assert info["model_file_available"] is False
    assert info["metadata_file_available"] is False
    assert info["is_trained"] is False
    assert info["training_status"] == "not_trained_awaiting_stage2_weights"
    assert info["official_test_metrics"] is None


def test_model_metadata_when_trained_files_present(monkeypatch, tmp_path: Path) -> None:
    """Verify ModelMetadata detects trained status when valid model + metadata exist."""
    monkeypatch.setenv("SIGNAVISION_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SIGNAVISION_REPORTS_DIR", str(tmp_path / "reports"))
    cfg = get_settings()
    cfg.ensure_directories()

    cfg.model_save_path.write_bytes(b"placeholder-keras-zip-bytes")
    cfg.model_metadata_path.write_text(
        json.dumps(
            {
                "architecture": "SignaVision_Custom_CNN",
                "actual_epochs_completed": 12,
                "best_epoch": 10,
                "best_validation_metrics": {"val_accuracy": 0.95},
                "official_test_metrics": {"accuracy": 0.94},
            }
        ),
        encoding="utf-8",
    )

    info = ModelMetadata(cfg).load()
    assert info["model_file_available"] is True
    assert info["metadata_file_available"] is True
    assert info["is_trained"] is True
    assert info["training_status"] == "trained"
    assert info["best_validation_metrics"]["val_accuracy"] == 0.95
