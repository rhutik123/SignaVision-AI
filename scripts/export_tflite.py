"""Export and benchmark TensorFlow Lite variants from the saved Keras model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.optimization.tflite_export import export_and_benchmark_all_variants  # noqa: E402
from src.preprocessing.image_processor import decode_rgb_image  # noqa: E402


def _build_representative_dataset_fn(
    manifest_path: Path,
    image_size: tuple[int, int],
    max_samples: int = 200,
    seed: int = 42,
):
    """Build a TFLite INT8 representative dataset generator from training data only."""
    if not manifest_path.is_file():
        return None
    df = pd.read_csv(manifest_path)
    path_col = "processed_path" if "processed_path" in df.columns else "original_path"
    sample_df = df.sample(n=min(max_samples, len(df)), random_state=seed)
    h, w = image_size
    samples: list[np.ndarray] = []
    for raw_path in sample_df[path_col].tolist():
        rgb = decode_rgb_image(Path(raw_path))
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        arr = (rgb.astype(np.float32) / 255.0)[None, ...]
        samples.append(arr)

    def _gen():
        for item in samples:
            yield [item]

    return _gen


def main() -> int:
    parser = argparse.ArgumentParser(description="Export and benchmark TFLite variants.")
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--timed-runs", type=int, default=50)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    settings = get_settings()
    model_path = args.model_path or settings.model_save_path
    output_dir = args.output_dir or (settings.models_dir / "tflite")
    report_path = args.report_path or (settings.model_reports_dir / "tflite_benchmark.json")

    if not model_path.is_file():
        print(f"Model not found: {model_path}")
        return 1

    rep_fn = _build_representative_dataset_fn(
        settings.train_manifest_path,
        settings.image_size,
        max_samples=200,
        seed=settings.random_seed,
    )
    report = export_and_benchmark_all_variants(
        keras_model_path=model_path,
        output_dir=output_dir,
        modes=("float32", "dynamic_range", "float16", "int8"),
        input_shape=settings.input_shape,
        warmup_runs=args.warmup_runs,
        timed_runs=args.timed_runs,
        seed=settings.random_seed,
        representative_dataset_fn=rep_fn,
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved TFLite benchmark report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
