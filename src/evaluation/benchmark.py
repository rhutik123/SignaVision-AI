"""Fair model benchmarking utilities for Custom CNN vs. MobileNetV2."""

from __future__ import annotations

import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf

from src.evaluation.metrics import compute_classification_metrics
from src.training.cnn_model import get_parameter_counts


def collect_runtime_info() -> dict[str, Any]:
    """Capture hardware, OS, Python, and TensorFlow runtime details."""
    gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    cpus = [d.name for d in tf.config.list_physical_devices("CPU")]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "tensorflow_version": tf.__version__,
        "numpy_version": np.__version__,
        "device_type": "GPU" if gpus else "CPU",
        "cpu_devices": cpus,
        "gpu_devices": gpus,
    }


def summarize_timings_ms(timings_ms: list[float]) -> dict[str, float]:
    """Compute summary latency statistics from raw per-run durations (ms)."""
    arr = np.asarray(timings_ms, dtype=np.float64)
    if arr.size == 0:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0, "std_ms": 0.0}
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "std_ms": round(float(np.std(arr)), 4),
    }


def benchmark_keras_model_latency(
    model_path: Path,
    input_shape: tuple[int, int, int] = (64, 64, 3),
    warmup_runs: int = 10,
    timed_runs: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure model load time separately from steady-state batch-1 inference latency."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}")

    t_load_start = time.perf_counter()
    model = tf.keras.models.load_model(path, compile=False)
    load_time_ms = (time.perf_counter() - t_load_start) * 1000.0

    rng = np.random.default_rng(seed)
    sample = rng.uniform(0.0, 1.0, size=(1, *input_shape)).astype(np.float32)

    for _ in range(max(0, warmup_runs)):
        _ = model(sample, training=False)

    raw_timings_ms: list[float] = []
    for _ in range(max(1, timed_runs)):
        t0 = time.perf_counter()
        _ = model(sample, training=False)
        raw_timings_ms.append(round((time.perf_counter() - t0) * 1000.0, 4))

    size_bytes = path.stat().st_size
    return {
        "model_path": str(path),
        "model_name": model.name,
        "parameter_counts": get_parameter_counts(model),
        "file_size_bytes": size_bytes,
        "file_size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "batch_size": 1,
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "load_time_ms": round(load_time_ms, 4),
        "latency": summarize_timings_ms(raw_timings_ms),
        "raw_timings_ms": raw_timings_ms,
    }


def evaluate_model_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    num_classes: int = 43,
    weakest_k: int = 5,
    split_name: str = "official_gtsrb_test_set",
) -> dict[str, Any]:
    """Evaluate predictions using the shared metric implementation."""
    metrics = compute_classification_metrics(y_true, y_pred_probs, num_classes=num_classes)
    summary = dict(metrics["summary"])
    summary["evaluation_scope"] = split_name
    summary["model_name"] = model_name

    per_class_df = metrics["per_class_df"]
    weakest = (
        per_class_df.sort_values(by=["recall", "f1_score", "class_id"], ascending=[True, True, True])
        .head(weakest_k)
        .to_dict(orient="records")
    )
    return {
        "summary": summary,
        "weakest_classes": weakest,
        "per_class_rows": per_class_df.to_dict(orient="records"),
    }
