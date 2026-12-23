"""Benchmark Custom CNN (and MobileNetV2 if present) under identical rules."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.evaluation.benchmark import (  # noqa: E402
    benchmark_keras_model_latency,
    collect_runtime_info,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark saved Keras models.")
    parser.add_argument("--warmup-runs", type=int, default=10)
    parser.add_argument("--timed-runs", type=int, default=50)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    settings = get_settings()
    report: dict[str, object] = {
        "runtime": collect_runtime_info(),
        "models": {},
    }

    candidates = {
        "custom_cnn": settings.model_save_path,
        "mobilenetv2": settings.saved_models_dir / "traffic_sign_mobilenetv2.keras",
    }
    models_out: dict[str, object] = {}
    for name, path in candidates.items():
        if path.is_file():
            models_out[name] = benchmark_keras_model_latency(
                path,
                input_shape=settings.input_shape,
                warmup_runs=args.warmup_runs,
                timed_runs=args.timed_runs,
                seed=settings.random_seed,
            )
        else:
            models_out[name] = {
                "status": "missing",
                "expected_path": str(path),
                "note": "Model artifact not present. Run scripts/train_mobilenetv2.py once GTSRB data is available.",
            }
    report["models"] = models_out

    report_path = args.report_path or (settings.model_reports_dir / "model_benchmark.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved model benchmark report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
