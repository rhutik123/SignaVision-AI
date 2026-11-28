"""Stage 4 unit and Streamlit smoke tests for SignaVision AI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from config.settings import PROJECT_ROOT
from src.database.history_db import PredictionHistoryDB
from src.reporting.pdf_exporter import (
    generate_performance_report,
    generate_prediction_report,
    generate_robustness_report,
)
from src.ui.navigation import APP_PAGES
from src.ui.theme import THEME_COLORS


def test_navigation_pages_exist() -> None:
    """Verify all configured navigation pages exist on disk."""
    assert len(APP_PAGES) == 8
    for spec in APP_PAGES:
        assert (PROJECT_ROOT / spec.path).is_file(), f"Missing page: {spec.path}"
    assert "primary" in THEME_COLORS


def test_sqlite_prediction_history_crud_and_filters(tmp_path: Path) -> None:
    """Verify SQLite history insert, newest-first sorting, search, filter, and clear."""
    db = PredictionHistoryDB(db_path=tmp_path / "test_history.db")
    assert db.get_total_count() == 0

    pred1 = {
        "timestamp_utc": "2026-11-28T10:00:00+00:00",
        "predicted_class_id": 14,
        "predicted_class_name": "Stop",
        "confidence": 0.91,
        "top_3": [{"class_id": 14, "class_name": "Stop", "confidence": 0.91}],
        "model_id": "SignaVision_Custom_CNN",
    }
    pred2 = {
        "timestamp_utc": "2026-11-28T10:05:00+00:00",
        "predicted_class_id": 2,
        "predicted_class_name": "Speed limit (50km/h)",
        "confidence": 0.87,
        "top_3": [{"class_id": 2, "class_name": "Speed limit (50km/h)", "confidence": 0.87}],
        "model_id": "SignaVision_Custom_CNN",
    }

    id1 = db.insert_prediction(pred1, model_version="0.1.0", image_dimensions="64x64")
    id2 = db.insert_prediction(pred2, model_version="0.1.0", image_dimensions="100x100")
    assert id2 > id1
    assert db.get_total_count() == 2

    all_rows = db.get_history()
    assert [r["id"] for r in all_rows] == [id2, id1]

    stop_rows = db.get_history(search_query="Stop")
    assert len(stop_rows) == 1
    assert stop_rows[0]["predicted_class_id"] == 14

    cid_rows = db.get_history(class_id=2)
    assert len(cid_rows) == 1
    assert cid_rows[0]["predicted_class_name"] == "Speed limit (50km/h)"

    deleted = db.clear_history()
    assert deleted == 2
    assert db.get_total_count() == 0


def test_pdf_report_generators() -> None:
    """Verify ReportLab generates valid PDF bytes for all three report types."""
    sample_img = np.full((64, 64, 3), 128, dtype=np.uint8)
    pred_pdf = generate_prediction_report(
        {
            "timestamp_utc": "2026-11-28T10:00:00+00:00",
            "predicted_class_id": 14,
            "predicted_class_name": "Stop",
            "confidence": 0.95,
            "model_id": "SignaVision_Custom_CNN",
            "is_trained_model": False,
            "top_3": [{"class_id": 14, "class_name": "Stop", "confidence": 0.95}],
        },
        image_rgb=sample_img,
    )
    assert pred_pdf.startswith(b"%PDF-")

    perf_pdf = generate_performance_report(
        metadata={"model_name": "SignaVision_Custom_CNN", "training_status": "not_trained"},
        test_metrics={"accuracy": 0.95, "macro_f1": 0.94},
        per_class_df=pd.DataFrame(
            [{"class_id": 14, "class_name": "Stop", "precision": 0.96, "recall": 0.95, "f1_score": 0.955, "support": 270}]
        ),
    )
    assert perf_pdf.startswith(b"%PDF-")

    rob_pdf = generate_robustness_report(
        {
            "baseline": {"predicted_class_id": 14, "predicted_class_name": "Stop", "confidence": 0.95},
            "summary": {"total_perturbations": 1, "consistent_count": 1, "changed_count": 0, "consistency_rate": 1.0},
            "results": [
                {"name": "Brightness (+30)", "predicted_class_name": "Stop", "confidence": 0.93, "confidence_delta": -0.02, "prediction_changed": False}
            ],
            "disclaimer": "Consistency is not accuracy.",
        }
    )
    assert rob_pdf.startswith(b"%PDF-")


def test_streamlit_pages_smoke_without_trained_model() -> None:
    """Verify Streamlit pages render cleanly without exceptions when model is untrained."""
    for rel_path in (
        "app.py",
        "pages/overview.py",
        "pages/recognition.py",
        "pages/explainable_ai.py",
        "pages/performance_lab.py",
        "pages/robustness_lab.py",
        "pages/prediction_history.py",
        "pages/sign_library.py",
        "pages/about.py",
    ):
        at = AppTest.from_file(str(PROJECT_ROOT / rel_path), default_timeout=15)
        at.run()
        assert not at.exception, f"Exception in {rel_path}: {at.exception}"
