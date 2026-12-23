"""Confidence calibration, temperature scaling, and uncertainty analysis.

Implements:
- Expected Calibration Error (ECE) with uniform equal-width binning
- Multiclass Brier score (mean over samples of sum over classes of squared error)
- Reliability diagram bin data (with sample counts per bin)
- Prediction entropy (secondary uncertainty signal)
- Coverage vs. accuracy curve & validation-based abstention threshold selection
- Post-hoc temperature scaling fitted strictly on validation logits
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar


def extract_logits_from_probs(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """Convert softmax probabilities to centered log-probabilities (pseudo-logits)."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    log_p = np.log(clipped)
    return log_p - np.mean(log_p, axis=1, keepdims=True)


def softmax_with_temperature(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Apply numerically stable softmax scaled by temperature T > 0."""
    t = max(float(temperature), 1e-6)
    scaled = np.asarray(logits, dtype=np.float64) / t
    shifted = scaled - np.max(scaled, axis=-1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=-1, keepdims=True)


def compute_ece(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) using equal-width bins in [0, 1]."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    if p.ndim != 2 or y.ndim != 1 or p.shape[0] != y.shape[0]:
        raise ValueError("probs must be (N, C) and y_true must be (N,).")
    if p.shape[0] == 0:
        raise ValueError("Cannot compute ECE on an empty dataset.")

    confidences = np.max(p, axis=1)
    predictions = np.argmax(p, axis=1)
    accuracies = (predictions == y).astype(np.float64)

    bin_edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bins: list[dict[str, Any]] = []
    ece = 0.0
    n_total = float(len(y))

    for i in range(int(n_bins)):
        lo = float(bin_edges[i])
        hi = float(bin_edges[i + 1])
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)

        count = int(np.sum(mask))
        if count > 0:
            avg_conf = float(np.mean(confidences[mask]))
            avg_acc = float(np.mean(accuracies[mask]))
            gap = abs(avg_acc - avg_conf)
            ece += (count / n_total) * gap
        else:
            avg_conf = None
            avg_acc = None
            gap = 0.0

        bins.append(
            {
                "bin_index": i,
                "bin_lower": round(lo, 6),
                "bin_upper": round(hi, 6),
                "count": count,
                "avg_confidence": round(avg_conf, 6) if avg_conf is not None else None,
                "avg_accuracy": round(avg_acc, 6) if avg_acc is not None else None,
                "abs_gap": round(float(gap), 6),
            }
        )

    return {
        "ece": round(float(ece), 6),
        "n_bins": int(n_bins),
        "binning_method": "equal_width_uniform",
        "num_samples": int(len(y)),
        "bins": bins,
    }


def compute_multiclass_brier_score(
    probs: np.ndarray,
    y_true: np.ndarray,
    num_classes: int | None = None,
) -> float:
    """Compute multiclass Brier score: mean over samples of sum_c (p_c - y_c)^2."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    n, c = p.shape
    if num_classes is not None and c != num_classes:
        raise ValueError(f"Expected {num_classes} classes, got {c}.")
    one_hot = np.zeros((n, c), dtype=np.float64)
    one_hot[np.arange(n), y] = 1.0
    return round(float(np.mean(np.sum((p - one_hot) ** 2, axis=1))), 6)


def compute_prediction_entropy(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Compute Shannon entropy H(p) = -sum p * log(p) for each prediction."""
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    return -np.sum(p * np.log(p), axis=-1)


def compute_coverage_accuracy_curve(
    probs: np.ndarray,
    y_true: np.ndarray,
    thresholds: list[float] | np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Compute retained coverage and accuracy across confidence thresholds."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    confidences = np.max(p, axis=1)
    correct = (np.argmax(p, axis=1) == y).astype(np.float64)

    grid = (
        np.asarray(thresholds, dtype=np.float64)
        if thresholds is not None
        else np.linspace(0.0, 0.99, 21)
    )
    rows: list[dict[str, Any]] = []
    n_total = len(y)
    for thr in grid:
        mask = confidences >= thr
        retained = int(np.sum(mask))
        coverage = retained / n_total if n_total > 0 else 0.0
        acc = float(np.mean(correct[mask])) if retained > 0 else None
        rows.append(
            {
                "threshold": round(float(thr), 4),
                "retained_count": retained,
                "coverage": round(float(coverage), 6),
                "accuracy": round(acc, 6) if acc is not None else None,
            }
        )
    return rows


def select_abstention_threshold(
    probs: np.ndarray,
    y_true: np.ndarray,
    target_accuracy: float = 0.98,
    min_coverage: float = 0.5,
) -> dict[str, Any]:
    """Select the lowest confidence threshold on validation data meeting target_accuracy."""
    curve = compute_coverage_accuracy_curve(
        probs, y_true, thresholds=np.linspace(0.0, 0.99, 100)
    )
    candidates = [
        row
        for row in curve
        if row["accuracy"] is not None
        and row["accuracy"] >= target_accuracy
        and row["coverage"] >= min_coverage
    ]
    if candidates:
        chosen = candidates[0]
        rationale = (
            f"Lowest threshold achieving >= {target_accuracy:.2%} accuracy "
            f"with >= {min_coverage:.2%} coverage on validation data."
        )
    else:
        non_empty = [r for r in curve if r["accuracy"] is not None and r["coverage"] >= min_coverage]
        chosen = max(non_empty, key=lambda r: r["accuracy"]) if non_empty else curve[0]
        rationale = (
            "No threshold met target accuracy at minimum coverage; "
            "selected highest-accuracy validation threshold above minimum coverage."
        )
    return {
        "threshold": chosen["threshold"],
        "validation_coverage": chosen["coverage"],
        "validation_accuracy": chosen["accuracy"],
        "target_accuracy": target_accuracy,
        "min_coverage": min_coverage,
        "rationale": rationale,
    }


def _negative_log_likelihood(temperature: float, logits: np.ndarray, y_true: np.ndarray) -> float:
    probs = softmax_with_temperature(logits, temperature=temperature)
    p_true = np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0)
    return float(-np.mean(np.log(p_true)))


def fit_temperature_scaling(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    bounds: tuple[float, float] = (0.05, 10.0),
) -> dict[str, Any]:
    """Fit temperature scalar T > 0 by minimizing NLL strictly on validation data."""
    logits = np.asarray(val_logits, dtype=np.float64)
    labels = np.asarray(val_labels, dtype=np.int64)
    nll_before = _negative_log_likelihood(1.0, logits, labels)

    result = minimize_scalar(
        _negative_log_likelihood,
        bounds=bounds,
        args=(logits, labels),
        method="bounded",
    )
    temperature = float(result.x)
    nll_after = float(result.fun)

    return {
        "temperature": round(temperature, 6),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "optimizer_success": bool(result.success),
        "fit_split": "validation_only",
    }


def evaluate_calibration(
    probs: np.ndarray,
    y_true: np.ndarray,
    n_bins: int = 15,
    split_name: str = "official_gtsrb_test_set",
) -> dict[str, Any]:
    """Compute full calibration summary (ECE, Brier, entropy stats, coverage curve)."""
    ece_info = compute_ece(probs, y_true, n_bins=n_bins)
    brier = compute_multiclass_brier_score(probs, y_true)
    entropies = compute_prediction_entropy(probs)
    curve = compute_coverage_accuracy_curve(probs, y_true)
    return {
        "split_name": split_name,
        "num_samples": int(len(y_true)),
        "ece": ece_info["ece"],
        "n_bins": n_bins,
        "binning_method": ece_info["binning_method"],
        "brier_score": brier,
        "brier_convention": "mean_over_samples_sum_over_classes_sq_error",
        "entropy_mean": round(float(np.mean(entropies)), 6),
        "entropy_median": round(float(np.median(entropies)), 6),
        "reliability_bins": ece_info["bins"],
        "coverage_accuracy_curve": curve,
    }


def save_calibration_params(params: dict[str, Any], output_path: Path) -> Path:
    """Persist fitted temperature and abstention threshold JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(params, indent=2), encoding="utf-8")
    return path


def load_calibration_params(params_path: Path) -> dict[str, Any] | None:
    """Load calibration parameters JSON if present and valid."""
    path = Path(params_path)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "temperature" in data:
            return data
    except Exception:
        return None
    return None
