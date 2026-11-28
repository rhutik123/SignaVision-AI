"""Inspect extracted GTSRB dataset and generate Stage 2 quality reports."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.data.dataset_inspector import inspect_and_report  # noqa: E402
from src.data.dataset_loader import (  # noqa: E402
    load_test_annotations,
    load_training_annotations,
)


def main() -> int:
    """Load GTSRB training & test annotations and run dataset inspection."""
    settings = get_settings()
    settings.ensure_directories()

    print(f"Loading training annotations from {settings.gtsrb_dir}...")
    train_df = load_training_annotations(settings.gtsrb_dir)
    print(f"Loading test annotations from {settings.gtsrb_dir}...")
    test_df = load_test_annotations(settings.gtsrb_dir)

    print("Inspecting images, dimensions, class balance, and integrity...")
    result = inspect_and_report(
        train_df=train_df,
        test_df=test_df,
        reports_dataset_dir=settings.dataset_reports_dir,
    )
    summary = result["summary"]
    quality = result["quality"]

    print(
        f"Inspection complete: train={summary['training_images']}, "
        f"test={summary['test_images']}, total={summary['total_images']}, "
        f"classes={summary['num_classes']}"
    )
    print(
        f"Quality: missing(train/test)="
        f"{quality['train']['missing_count']}/{quality['test']['missing_count']}, "
        f"corrupted(train/test)="
        f"{quality['train']['corrupted_count']}/{quality['test']['corrupted_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
