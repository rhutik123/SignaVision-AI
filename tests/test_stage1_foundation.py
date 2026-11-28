"""Stage 1 foundation tests for SignaVision AI."""

from __future__ import annotations

from pathlib import Path

from config.settings import PROJECT_ROOT, Settings, get_settings
from scripts.verify_environment import (
    check_package,
    detect_ram_gb,
    format_report,
    is_virtualenv_active,
)


def test_default_settings_values() -> None:
    """Verify core ML and application defaults in Settings."""
    cfg = Settings()
    assert cfg.app_name == "SignaVision AI"
    assert cfg.project_version == "0.1.0"
    assert cfg.python_min_version == (3, 12)
    assert cfg.image_size == (64, 64)
    assert cfg.image_channels == 3
    assert cfg.input_shape == (64, 64, 3)
    assert cfg.num_classes == 43
    assert cfg.validation_split == 0.30
    assert cfg.random_seed == 42
    assert cfg.batch_size == 16
    assert cfg.max_epochs == 40
    assert cfg.learning_rate == 0.001


def test_project_path_resolution() -> None:
    """Verify pathlib-based paths resolve relative to PROJECT_ROOT."""
    cfg = get_settings()
    assert cfg.root_dir == PROJECT_ROOT
    assert cfg.raw_data_dir == cfg.data_dir / "raw"
    assert cfg.processed_data_dir == cfg.data_dir / "processed"
    assert cfg.metadata_dir == cfg.data_dir / "metadata"
    assert cfg.saved_models_dir == cfg.models_dir / "saved"
    assert cfg.checkpoints_dir == cfg.models_dir / "checkpoints"
    assert cfg.dataset_reports_dir == cfg.reports_dir / "dataset"
    assert cfg.model_reports_dir == cfg.reports_dir / "model"
    assert cfg.environment_reports_dir == cfg.reports_dir / "environment"


def test_env_override_path_resolution(monkeypatch, tmp_path: Path) -> None:
    """Verify environment variable overrides safely redirect data/model/report paths."""
    custom_data = tmp_path / "custom_data"
    custom_models = tmp_path / "custom_models"
    custom_reports = tmp_path / "custom_reports"

    monkeypatch.setenv("SIGNAVISION_DATA_DIR", str(custom_data))
    monkeypatch.setenv("SIGNAVISION_MODELS_DIR", str(custom_models))
    monkeypatch.setenv("SIGNAVISION_REPORTS_DIR", str(custom_reports))

    cfg = get_settings()
    assert cfg.data_dir == custom_data.resolve()
    assert cfg.raw_data_dir == custom_data.resolve() / "raw"
    assert cfg.models_dir == custom_models.resolve()
    assert cfg.saved_models_dir == custom_models.resolve() / "saved"
    assert cfg.reports_dir == custom_reports.resolve()
    assert cfg.environment_reports_dir == custom_reports.resolve() / "environment"


def test_ensure_directories_creates_required_tree(monkeypatch, tmp_path: Path) -> None:
    """Verify ensure_directories creates all required project subdirectories."""
    monkeypatch.setenv("SIGNAVISION_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("SIGNAVISION_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("SIGNAVISION_REPORTS_DIR", str(tmp_path / "reports"))

    cfg = get_settings()
    created = cfg.ensure_directories()

    assert len(created) == len(cfg.required_directories)
    for directory in cfg.required_directories:
        assert directory.exists()
        assert directory.is_dir()


def test_environment_detection_and_dependency_checks() -> None:
    """Verify environment inspection helpers and package check logic."""
    assert isinstance(is_virtualenv_active(), bool)

    total_ram, avail_ram = detect_ram_gb()
    if total_ram is not None:
        assert total_ram > 0
    if avail_ram is not None:
        assert avail_ram >= 0

    ok_pkg = check_package("JSON (stdlib)", "json")
    assert ok_pkg.ok is True
    assert ok_pkg.error is None

    missing_pkg = check_package("MissingPkg", "nonexistent_signavision_pkg_xyz")
    assert missing_pkg.ok is False
    assert missing_pkg.error is not None
    assert "ModuleNotFoundError" in missing_pkg.error


def test_format_report_reflects_pass_and_fail() -> None:
    """Verify report formatting marks PASS only when all checks and smoke test pass."""
    runtime_info = {
        "timestamp_utc": "2026-11-28T00:00:00+00:00",
        "python_version": "3.12.10",
        "python_executable": "/path/to/python",
        "venv_active": True,
        "sys_prefix": "/path/to/.venv",
        "os": "Windows 11",
        "os_version": "10.0",
        "architecture": "AMD64",
        "pip_version": "25.0.1",
        "total_ram_gb": 8.0,
        "available_ram_gb": 4.0,
    }
    ok_pkg = check_package("JSON", "json")
    bad_pkg = check_package("Missing", "nonexistent_signavision_pkg_xyz")
    smoke_ok = {
        "imported": True,
        "tf_version": "2.21.0",
        "keras_api_available": True,
        "cpu_devices": ["/physical_device:CPU:0"],
        "gpu_devices": [],
        "smoke_test_passed": True,
        "smoke_test_output": [[19.0, 22.0], [43.0, 50.0]],
        "error": None,
    }

    pass_report = format_report(runtime_info, [ok_pkg], smoke_ok)
    assert "OVERALL STATUS: PASS" in pass_report

    fail_report = format_report(runtime_info, [ok_pkg, bad_pkg], smoke_ok)
    assert "OVERALL STATUS: FAIL" in fail_report
    assert "[FAIL] Missing" in fail_report
