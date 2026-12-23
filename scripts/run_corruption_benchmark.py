"""CLI to run the repeatable corruption & robustness benchmark on GTSRB test data."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.preprocessing.image_processor import decode_rgb_image  # noqa: E402
from src.robustness.corruption_benchmark import run_corruption_benchmark  # noqa: E402
import cv2  # noqa: E402


def _load_manifest_images(
    manifest_path: Path, target_size: tuple[int, int], max_samples: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(manifest_path)
    if max_samples is not None:
        df = df.head(max_samples)
    h, w = target_size
    imgs = []
    labels = []
    for _, row in df.iterrows():
        path_col = (
            "processed_path"
            if "processed_path" in df.columns
            else ("cached_path" if "cached_path" in df.columns else "original_path")
        )
        path = Path(row[path_col])
        rgb = decode_rgb_image(path)
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        imgs.append(rgb)
        labels.append(int(row["class_id"]))
    return np.asarray(imgs, dtype=np.uint8), np.asarray(labels, dtype=np.int64)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run GTSRB corruption benchmark.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--models", type=str, default="all", help="Comma-separated: custom_cnn,mobilenetv2 or 'all'")
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    selected = {m.strip().lower() for m in args.models.split(",") if m.strip()}
    run_all = "all" in selected

    settings = get_settings()
    if not settings.test_manifest_path.is_file():
        print(
            f"Test manifest not found at '{settings.test_manifest_path}'. "
            "Place GTSRB data and run scripts/prepare_dataset.py first."
        )
        return 1

    images_rgb, labels = _load_manifest_images(
        settings.test_manifest_path, settings.image_size, args.max_samples
    )

    predict_fns = {}
    cnn_path = settings.model_save_path
    if (run_all or "custom_cnn" in selected) and cnn_path.is_file():
        cnn_model = tf.keras.models.load_model(cnn_path, compile=False)
        predict_fns["custom_cnn"] = lambda x, m=cnn_model: np.asarray(
            m.predict(x, batch_size=args.batch_size, verbose=0), dtype=np.float64
        )

    mnv2_path = settings.saved_models_dir / "traffic_sign_mobilenetv2.keras"
    if (run_all or "mobilenetv2" in selected) and mnv2_path.is_file():
        mnv2_model = tf.keras.models.load_model(mnv2_path, compile=False)
        predict_fns["mobilenetv2"] = lambda x, m=mnv2_model: np.asarray(
            m.predict(x, batch_size=args.batch_size, verbose=0), dtype=np.float64
        )

    if not predict_fns:
        print("No trained models found in models/saved/.")
        return 1

    report = run_corruption_benchmark(
        images_rgb=images_rgb,
        y_true=labels,
        predict_fns=predict_fns,
        seed=args.seed,
        split_name="official_gtsrb_test_set",
    )
    out_path = args.output_json or (settings.model_reports_dir / "corruption_benchmark.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved corruption benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
