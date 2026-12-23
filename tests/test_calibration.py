"""Unit tests for calibration, temperature scaling, and uncertainty metrics."""

from __future__ import annotations

import numpy as np

from src.evaluation.calibration import (
    compute_coverage_accuracy_curve,
    compute_ece,
    compute_multiclass_brier_score,
    compute_prediction_entropy,
    evaluate_calibration,
    extract_logits_from_probs,
    fit_temperature_scaling,
    select_abstention_threshold,
    softmax_with_temperature,
)


def test_ece_perfect_and_overconfident() -> None:
    probs = np.array([[0.99, 0.01], [0.01, 0.99], [0.99, 0.01], [0.01, 0.99]])
    y = np.array([0, 1, 0, 1])
    res = compute_ece(probs, y, n_bins=10)
    assert res["ece"] < 0.02
    assert sum(b["count"] for b in res["bins"]) == 4


def test_brier_and_entropy() -> None:
    probs = np.array([[1.0, 0.0], [0.5, 0.5]])
    y = np.array([0, 1])
    assert compute_multiclass_brier_score(probs, y) == 0.25
    ent = compute_prediction_entropy(probs)
    assert ent[0] < 1e-6
    assert np.isclose(ent[1], np.log(2.0), atol=1e-4)


def test_temperature_scaling_improves_overconfident_nll() -> None:
    rng = np.random.default_rng(42)
    logits = rng.normal(0.0, 4.0, size=(200, 5))
    probs_true = softmax_with_temperature(logits, temperature=2.5)
    y = np.array([rng.choice(5, p=p) for p in probs_true], dtype=np.int64)

    fit = fit_temperature_scaling(logits, y)
    assert fit["optimizer_success"] is True
    assert fit["temperature"] > 1.2
    assert fit["nll_after"] <= fit["nll_before"]


def test_coverage_curve_and_abstention_threshold() -> None:
    probs = np.array([[0.95, 0.05], [0.90, 0.10], [0.55, 0.45], [0.52, 0.48]])
    y = np.array([0, 0, 1, 1])
    curve = compute_coverage_accuracy_curve(probs, y, thresholds=[0.0, 0.8])
    assert curve[0]["coverage"] == 1.0
    assert curve[1]["coverage"] == 0.5
    assert curve[1]["accuracy"] == 1.0

    sel = select_abstention_threshold(probs, y, target_accuracy=0.99, min_coverage=0.5)
    assert sel["validation_accuracy"] == 1.0

    pseudo = extract_logits_from_probs(probs)
    assert pseudo.shape == probs.shape
    report = evaluate_calibration(probs, y, n_bins=5, split_name="unit_test")
    assert "ece" in report and "brier_score" in report
