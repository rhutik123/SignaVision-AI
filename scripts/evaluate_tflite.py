"""Evaluate exported TFLite variants on the official GTSRB test set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, top_k_accuracy_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.optimization.tflite_export import _dequantize_tflite_output, _prepare_tflite_input  # noqa: E402
from src.preprocessing.image_processor import decode_rgb_image  # noqa: E402


def _eval_tflite(tflite_path: Path, images_float: np.ndarray, y_true: np.ndarray) -> dict[str, object]:
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    in_det = interpreter.get_input_details()[0]
    out_det = interpreter.get_output_details()[0]

    probs = np.empty((len(y_true), int(out_det["shape"][-1])), dtype=np.float32)
    for i in range(len(y_true)):
        inp = _prepare_tflite_input(images_float[i : i + 1], in_det)
        interpreter.set_tensor(in_det["index"], inp)
        interpreter.invoke()
        out = interpreter.get_tensor(out_det["index"])
        probs[i] = _dequantize_tflite_output(out[0], out_det)

    y_pred = np.argmax(probs, axis=1)
    labels = list(range(probs.shape[1]))
    return {
        "path": str(tflite_path),
        "file_size_mb": round(tflite_path.stat().st_size / (1024.0 * 1024.0), 4),
        "num_test_samples": int(len(y_true)),
        "top_1_accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "top_3_accuracy": round(float(top_k_accuracy_score(y_true, probs, k=3, labels=labels)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
    }


def main() -> int:
    settings = get_settings()
    if not settings.test_manifest_path.is_file():
        print("test_manifest.csv not found.")
        return 1

    df = pd.read_csv(settings.test_manifest_path)
    path_col = "processed_path" if "processed_path" in df.columns else "original_path"
    h, w = settings.image_size
    imgs = np.empty((len(df), h, w, 3), dtype=np.float32)
    for i, raw_path in enumerate(df[path_col].tolist()):
        rgb = decode_rgb_image(Path(raw_path))
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        imgs[i] = rgb.astype(np.float32) / 255.0
    y_true = df["class_id"].astype(np.int64).to_numpy()

    tflite_dir = settings.models_dir / "tflite"
    results: dict[str, object] = {}
    for mode in ("float32", "dynamic_range", "float16", "int8"):
        path = tflite_dir / f"traffic_sign_cnn_{mode}.tflite"
        if path.is_file():
            results[mode] = _eval_tflite(path, imgs, y_true)
            print(f"[{mode}] top1={results[mode]['top_1_accuracy']:.6f} top3={results[mode]['top_3_accuracy']:.6f} macro_f1={results[mode]['macro_f1']:.6f}")

    out_path = settings.model_reports_dir / "tflite_test_accuracy.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved TFLite held-out accuracy report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
