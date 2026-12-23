"""TensorFlow Lite export, quantization, parity verification, and benchmarking."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Iterable, Literal

import numpy as np
import tensorflow as tf

from src.evaluation.benchmark import collect_runtime_info, summarize_timings_ms

QuantizationMode = Literal["float32", "dynamic_range", "float16", "int8"]


def export_tflite_model(
    keras_model: tf.keras.Model,
    output_path: Path,
    mode: QuantizationMode = "float32",
    representative_dataset_fn: Callable[[], Iterable[list[np.ndarray]]] | None = None,
) -> Path:
    """Convert a Keras model to TFLite with the requested quantization mode."""
    if mode not in {"float32", "dynamic_range", "float16", "int8"}:
        raise ValueError(f"Unsupported TFLite quantization mode: '{mode}'")

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)

    if mode == "float32":
        pass
    elif mode == "dynamic_range":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif mode == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif mode == "int8":
        if representative_dataset_fn is None:
            raise ValueError(
                "Full integer INT8 quantization requires representative_dataset_fn "
                "(representative training images with production preprocessing)."
            )
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = representative_dataset_fn
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

    tflite_bytes = converter.convert()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(tflite_bytes)
    return path


def _prepare_tflite_input(tensor_float: np.ndarray, input_detail: dict[str, Any]) -> np.ndarray:
    dtype = input_detail["dtype"]
    if dtype == np.float32:
        return tensor_float.astype(np.float32)
    scale, zero_point = input_detail.get("quantization", (0.0, 0))
    if scale and scale > 0:
        quantized = np.round(tensor_float / scale) + zero_point
        info = np.iinfo(dtype)
        return np.clip(quantized, info.min, info.max).astype(dtype)
    return tensor_float.astype(dtype)


def _dequantize_tflite_output(output_arr: np.ndarray, output_detail: dict[str, Any]) -> np.ndarray:
    dtype = output_detail["dtype"]
    if dtype == np.float32:
        return output_arr.astype(np.float32)
    scale, zero_point = output_detail.get("quantization", (0.0, 0))
    if scale and scale > 0:
        return (output_arr.astype(np.float32) - zero_point) * scale
    return output_arr.astype(np.float32)


def benchmark_tflite_model(
    tflite_path: Path,
    reference_model: tf.keras.Model | None = None,
    input_shape: tuple[int, int, int] = (64, 64, 3),
    parity_samples: int = 16,
    warmup_runs: int = 10,
    timed_runs: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    """Measure TFLite file size, load time, steady-state batch-1 latency, and parity."""
    path = Path(tflite_path)
    if not path.is_file():
        raise FileNotFoundError(f"TFLite model not found: {path}")

    t_load_start = time.perf_counter()
    interpreter = tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    load_time_ms = (time.perf_counter() - t_load_start) * 1000.0

    input_detail = interpreter.get_input_details()[0]
    output_detail = interpreter.get_output_details()[0]

    rng = np.random.default_rng(seed)
    samples = rng.uniform(0.0, 1.0, size=(max(1, parity_samples), *input_shape)).astype(np.float32)

    # Latency benchmark on batch-1
    sample_one = _prepare_tflite_input(samples[:1], input_detail)
    for _ in range(max(0, warmup_runs)):
        interpreter.set_tensor(input_detail["index"], sample_one)
        interpreter.invoke()

    raw_timings_ms: list[float] = []
    for _ in range(max(1, timed_runs)):
        t0 = time.perf_counter()
        interpreter.set_tensor(input_detail["index"], sample_one)
        interpreter.invoke()
        _ = interpreter.get_tensor(output_detail["index"])
        raw_timings_ms.append(round((time.perf_counter() - t0) * 1000.0, 4))

    parity: dict[str, Any] | None = None
    if reference_model is not None:
        ref_probs = np.asarray(reference_model(samples, training=False), dtype=np.float32)
        tflite_probs_list = []
        for i in range(samples.shape[0]):
            inp = _prepare_tflite_input(samples[i : i + 1], input_detail)
            interpreter.set_tensor(input_detail["index"], inp)
            interpreter.invoke()
            out = interpreter.get_tensor(output_detail["index"])
            tflite_probs_list.append(_dequantize_tflite_output(out[0], output_detail))
        tflite_probs = np.asarray(tflite_probs_list, dtype=np.float32)
        abs_diff = np.abs(ref_probs - tflite_probs)
        agreement = float(
            np.mean(np.argmax(ref_probs, axis=1) == np.argmax(tflite_probs, axis=1))
        )
        parity = {
            "num_samples": int(samples.shape[0]),
            "max_abs_diff": round(float(np.max(abs_diff)), 6),
            "mean_abs_diff": round(float(np.mean(abs_diff)), 6),
            "top1_agreement": round(agreement, 6),
        }

    size_bytes = path.stat().st_size
    return {
        "path": str(path),
        "file_size_bytes": size_bytes,
        "file_size_mb": round(size_bytes / (1024.0 * 1024.0), 4),
        "input_shape": [int(x) for x in input_detail["shape"]],
        "input_dtype": str(np.dtype(input_detail["dtype"])),
        "output_shape": [int(x) for x in output_detail["shape"]],
        "output_dtype": str(np.dtype(output_detail["dtype"])),
        "load_time_ms": round(load_time_ms, 4),
        "warmup_runs": warmup_runs,
        "timed_runs": timed_runs,
        "latency": summarize_timings_ms(raw_timings_ms),
        "parity_vs_keras": parity,
    }


def export_and_benchmark_all_variants(
    keras_model_path: Path,
    output_dir: Path,
    modes: tuple[QuantizationMode, ...] = ("float32", "dynamic_range", "float16"),
    input_shape: tuple[int, int, int] = (64, 64, 3),
    warmup_runs: int = 10,
    timed_runs: int = 50,
    seed: int = 42,
    representative_dataset_fn: Callable[[], Iterable[list[np.ndarray]]] | None = None,
) -> dict[str, Any]:
    """Export requested TFLite variants and return a structured benchmark report."""
    model_path = Path(keras_model_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Measure reference Keras model
    t0 = time.perf_counter()
    keras_model = tf.keras.models.load_model(model_path, compile=False)
    keras_load_ms = (time.perf_counter() - t0) * 1000.0
    rng = np.random.default_rng(seed)
    sample = rng.uniform(0.0, 1.0, size=(1, *input_shape)).astype(np.float32)
    for _ in range(max(0, warmup_runs)):
        _ = keras_model(sample, training=False)
    keras_timings: list[float] = []
    for _ in range(max(1, timed_runs)):
        ts = time.perf_counter()
        _ = keras_model(sample, training=False)
        keras_timings.append(round((time.perf_counter() - ts) * 1000.0, 4))

    keras_size = model_path.stat().st_size
    variants: dict[str, Any] = {
        "keras_original": {
            "path": str(model_path),
            "file_size_bytes": keras_size,
            "file_size_mb": round(keras_size / (1024.0 * 1024.0), 4),
            "load_time_ms": round(keras_load_ms, 4),
            "warmup_runs": warmup_runs,
            "timed_runs": timed_runs,
            "latency": summarize_timings_ms(keras_timings),
        }
    }

    for mode in modes:
        out_file = out_dir / f"{model_path.stem}_{mode}.tflite"
        if mode == "int8" and representative_dataset_fn is None:
            variants[mode] = {
                "status": "skipped",
                "reason": "Representative GTSRB training dataset not available for INT8 calibration.",
            }
            continue
        export_tflite_model(
            keras_model,
            out_file,
            mode=mode,
            representative_dataset_fn=representative_dataset_fn,
        )
        variants[mode] = {
            "status": "ok",
            **benchmark_tflite_model(
                out_file,
                reference_model=keras_model,
                input_shape=input_shape,
                warmup_runs=warmup_runs,
                timed_runs=timed_runs,
                seed=seed,
            ),
        }

    return {
        "runtime": collect_runtime_info(),
        "source_model": str(model_path),
        "variants": variants,
        "note": (
            "Parity metrics are measured on deterministic random inputs when GTSRB "
            "held-out test data is unavailable; held-out accuracy delta requires "
            "evaluating each variant on the official test manifest."
        ),
    }
