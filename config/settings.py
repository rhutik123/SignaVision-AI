"""Centralized configuration for SignaVision AI.

Uses pathlib-based relative path resolution from the repository root and
supports safe overrides via environment variables without machine-specific
hardcoded paths.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


def _resolve_path(env_var: str, default_path: Path) -> Path:
    """Resolve a configurable directory path from an environment variable."""
    override = os.environ.get(env_var)
    if override:
        return Path(override).expanduser().resolve()
    return default_path


@dataclass(frozen=True)
class Settings:
    """Immutable application and ML pipeline configuration."""

    # Application metadata
    app_name: str = "SignaVision AI"
    app_subtitle: str = "Intelligent Traffic Sign Recognition and Analysis System"
    project_version: str = "0.1.0"
    python_min_version: tuple[int, int] = (3, 12)
    python_max_exclusive: tuple[int, int] = (3, 13)

    # Base paths
    root_dir: Path = field(
        default_factory=lambda: _resolve_path("SIGNAVISION_ROOT", PROJECT_ROOT)
    )
    data_dir: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAVISION_DATA_DIR", PROJECT_ROOT / "data"
        )
    )
    models_dir: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAVISION_MODELS_DIR", PROJECT_ROOT / "models"
        )
    )
    reports_dir: Path = field(
        default_factory=lambda: _resolve_path(
            "SIGNAVISION_REPORTS_DIR", PROJECT_ROOT / "reports"
        )
    )

    # Image & dataset parameters (GTSRB baseline)
    image_height: int = 64
    image_width: int = 64
    image_channels: int = 3
    num_classes: int = 43
    validation_split: float = 0.30
    random_seed: int = 42

    # Training hyperparameters (CPU-friendly baseline)
    batch_size: int = 16
    max_epochs: int = 40
    learning_rate: float = 0.001
    early_stopping_patience: int = 7
    reduce_lr_patience: int = 3
    reduce_lr_factor: float = 0.5
    min_learning_rate: float = 1e-6
    max_upload_size_mb: int = 10

    @property
    def database_path(self) -> Path:
        """Path to local SQLite prediction history database."""
        return self.metadata_dir / "prediction_history.db"

    @property
    def archives_dir(self) -> Path:
        """Directory for downloaded raw dataset archives."""
        return self.raw_data_dir / "archives"

    @property
    def gtsrb_dir(self) -> Path:
        """Directory for extracted GTSRB dataset."""
        return self.raw_data_dir / "GTSRB"

    @property
    def processed_images_dir(self) -> Path:
        """Directory for cached resized PNG images."""
        return self.processed_data_dir / "images"

    @property
    def train_manifest_path(self) -> Path:
        """Path to the training split manifest CSV."""
        return self.processed_data_dir / "train_manifest.csv"

    @property
    def validation_manifest_path(self) -> Path:
        """Path to the validation split manifest CSV."""
        return self.processed_data_dir / "validation_manifest.csv"

    @property
    def test_manifest_path(self) -> Path:
        """Path to the official test split manifest CSV."""
        return self.processed_data_dir / "test_manifest.csv"

    @property
    def model_save_path(self) -> Path:
        """Path to the final saved Keras model."""
        return self.saved_models_dir / "traffic_sign_cnn.keras"

    @property
    def class_names_path(self) -> Path:
        """Path to saved 43-class name mapping JSON."""
        return self.saved_models_dir / "class_names.json"

    @property
    def model_metadata_path(self) -> Path:
        """Path to saved model metadata JSON."""
        return self.saved_models_dir / "model_metadata.json"

    @property
    def preprocessing_config_path(self) -> Path:
        """Path to saved preprocessing configuration JSON."""
        return self.saved_models_dir / "preprocessing_config.json"

    @property
    def image_size(self) -> tuple[int, int]:
        """Return (height, width) tuple."""
        return (self.image_height, self.image_width)

    @property
    def input_shape(self) -> tuple[int, int, int]:
        """Return (height, width, channels) tuple."""
        return (self.image_height, self.image_width, self.image_channels)

    @property
    def raw_data_dir(self) -> Path:
        """Directory for raw downloaded datasets."""
        return self.data_dir / "raw"

    @property
    def processed_data_dir(self) -> Path:
        """Directory for preprocessed arrays/splits."""
        return self.data_dir / "processed"

    @property
    def metadata_dir(self) -> Path:
        """Directory for dataset metadata and class mappings."""
        return self.data_dir / "metadata"

    @property
    def saved_models_dir(self) -> Path:
        """Directory for final trained models."""
        return self.models_dir / "saved"

    @property
    def checkpoints_dir(self) -> Path:
        """Directory for training checkpoints."""
        return self.models_dir / "checkpoints"

    @property
    def dataset_reports_dir(self) -> Path:
        """Directory for dataset analysis reports."""
        return self.reports_dir / "dataset"

    @property
    def model_reports_dir(self) -> Path:
        """Directory for model evaluation reports."""
        return self.reports_dir / "model"

    @property
    def environment_reports_dir(self) -> Path:
        """Directory for environment verification reports."""
        return self.reports_dir / "environment"

    @property
    def required_directories(self) -> tuple[Path, ...]:
        """Return all core directories required by the project."""
        return (
            self.data_dir,
            self.raw_data_dir,
            self.processed_data_dir,
            self.metadata_dir,
            self.models_dir,
            self.saved_models_dir,
            self.checkpoints_dir,
            self.reports_dir,
            self.dataset_reports_dir,
            self.model_reports_dir,
            self.environment_reports_dir,
        )

    def ensure_directories(self) -> list[Path]:
        """Create required directories if they do not exist."""
        created_or_verified: list[Path] = []
        for directory in self.required_directories:
            directory.mkdir(parents=True, exist_ok=True)
            created_or_verified.append(directory)
        return created_or_verified


def get_settings() -> Settings:
    """Create a fresh Settings instance reflecting current environment variables."""
    return Settings()


settings = get_settings()
