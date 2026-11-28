"""Evaluate the trained SignaVision AI CNN on the official GTSRB test set."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.evaluation.evaluator import evaluate_on_official_test_set  # noqa: E402


def main() -> int:
    """Evaluate saved model on official GTSRB test set and print metrics."""
    settings = get_settings()
    summary = evaluate_on_official_test_set(settings)
    print("Official GTSRB Test Evaluation:")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
