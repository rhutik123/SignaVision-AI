"""Independent inference smoke test on at least 10 official GTSRB test images."""

from __future__ import annotations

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
from src.preprocessing.image_processor import load_and_preprocess_image  # noqa: E402


def main() -> int:
    """Load saved model independently and verify inference on >= 10 test images."""
    settings = get_settings()
    model = tf.keras.models.load_model(settings.model_save_path)
    class_names = json.loads(settings.class_names_path.read_text(encoding="utf-8"))
    preproc_cfg = json.loads(
        settings.preprocessing_config_path.read_text(encoding="utf-8")
    )

    test_df = pd.read_csv(settings.test_manifest_path)
    sample_df = test_df.head(12)

    target_size = (
        int(preproc_cfg["image_height"]),
        int(preproc_cfg["image_width"]),
    )

    records = []
    all_checks_passed = True

    for row in sample_df.itertuples(index=False):
        raw_path = Path(row.original_path)
        true_id = int(row.class_id)
        img = load_and_preprocess_image(raw_path, target_size=target_size)

        assert img.shape == (target_size[0], target_size[1], 3), f"Bad shape: {img.shape}"
        assert img.dtype == np.float32
        assert 0.0 <= float(img.min()) and float(img.max()) <= 1.0

        batch = np.expand_dims(img, axis=0)
        probs1 = model.predict(batch, verbose=0)[0]
        probs2 = model.predict(batch, verbose=0)[0]

        shape_ok = probs1.shape == (settings.num_classes,)
        finite_ok = bool(np.all(np.isfinite(probs1)))
        prob_sum = float(np.sum(probs1))
        sum_ok = abs(prob_sum - 1.0) < 1e-4
        consistent_ok = bool(np.allclose(probs1, probs2, atol=1e-6))

        top3_idx = np.argsort(probs1)[::-1][:3]
        top3 = [
            {
                "class_id": int(idx),
                "class_name": class_names[str(int(idx))],
                "confidence": round(float(probs1[idx]), 6),
            }
            for idx in top3_idx
        ]

        if not (shape_ok and finite_ok and sum_ok and consistent_ok):
            all_checks_passed = False

        records.append(
            {
                "image_path": str(raw_path),
                "true_class_id": true_id,
                "true_class_name": class_names[str(true_id)],
                "predicted_class_id": int(top3_idx[0]),
                "predicted_class_name": class_names[str(int(top3_idx[0]))],
                "correct": int(top3_idx[0]) == true_id,
                "probability_sum": round(prob_sum, 6),
                "consistent_repeat": consistent_ok,
                "top_3": top3,
            }
        )

    output = {
        "model_path": str(settings.model_save_path),
        "images_tested": len(records),
        "all_checks_passed": all_checks_passed,
        "correct_in_sample": sum(1 for r in records if r["correct"]),
        "samples": records,
    }

    out_path = settings.model_reports_dir / "inference_verification.json"
    out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k != "samples"}, indent=2))
    print(f"Saved inference verification to {out_path}")
    return 0 if all_checks_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
