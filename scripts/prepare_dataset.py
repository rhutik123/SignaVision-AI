"""Preprocess GTSRB images into a 64x64 RGB PNG cache and split manifests."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import get_settings  # noqa: E402
from src.data.dataset_loader import (  # noqa: E402
    load_test_annotations,
    load_training_annotations,
)
from src.data.dataset_splitter import split_train_validation  # noqa: E402
from src.preprocessing.image_processor import cache_resized_png  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def _cache_split_images(
    df: pd.DataFrame,
    split_name: str,
    cache_root: Path,
    target_size: tuple[int, int],
) -> pd.DataFrame:
    """Resize and cache all images for a split, returning a clean manifest."""
    records: list[dict] = []
    errors = 0
    total = len(df)

    for idx, row in enumerate(df.itertuples(index=False), start=1):
        src_path = Path(row.original_path)
        class_id = int(row.ClassId)
        stem = src_path.stem
        if split_name in {"train", "validation"}:
            dst_path = cache_root / split_name / f"{class_id:05d}" / f"{stem}.png"
        else:
            dst_path = cache_root / split_name / f"{stem}.png"

        try:
            orig_w, orig_h = cache_resized_png(
                src_path=src_path,
                dst_path=dst_path,
                target_size=target_size,
            )
            records.append(
                {
                    "original_path": str(src_path),
                    "processed_path": str(dst_path.resolve()),
                    "class_id": class_id,
                    "original_width": orig_w,
                    "original_height": orig_h,
                    "split": split_name,
                    "track_id": getattr(row, "track_id", None),
                    "track_key": getattr(row, "track_key", None),
                }
            )
        except Exception as exc:
            errors += 1
            logger.error("Failed to preprocess %s: %s", src_path, exc)

        if idx % 5000 == 0 or idx == total:
            logger.info("[%s] Cached %d/%d images (errors=%d)", split_name, idx, total, errors)

    return pd.DataFrame(records)


def main() -> int:
    """Create track-aware train/val splits, isolate test set, and cache 64x64 PNGs."""
    settings = get_settings()
    settings.ensure_directories()

    train_raw_df = load_training_annotations(settings.gtsrb_dir)
    test_raw_df = load_test_annotations(settings.gtsrb_dir)

    train_split_df, val_split_df, split_summary = split_train_validation(
        train_df=train_raw_df,
        validation_fraction=settings.validation_split,
        random_seed=settings.random_seed,
    )
    test_raw_df["split"] = "test"

    # Verify official test set is completely disjoint from train/validation
    test_paths = set(test_raw_df["original_path"])
    assert not (test_paths & set(train_split_df["original_path"]))
    assert not (test_paths & set(val_split_df["original_path"]))

    train_manifest = _cache_split_images(
        train_split_df, "train", settings.processed_images_dir, settings.image_size
    )
    val_manifest = _cache_split_images(
        val_split_df, "validation", settings.processed_images_dir, settings.image_size
    )
    test_manifest = _cache_split_images(
        test_raw_df, "test", settings.processed_images_dir, settings.image_size
    )

    train_manifest.to_csv(settings.train_manifest_path, index=False)
    val_manifest.to_csv(settings.validation_manifest_path, index=False)
    test_manifest.to_csv(settings.test_manifest_path, index=False)

    split_summary["cached_train_count"] = int(len(train_manifest))
    split_summary["cached_validation_count"] = int(len(val_manifest))
    split_summary["cached_test_count"] = int(len(test_manifest))

    split_summary_path = settings.dataset_reports_dir / "split_summary.json"
    split_summary_path.write_text(json.dumps(split_summary, indent=2), encoding="utf-8")

    logger.info("Saved manifests and split summary to %s", split_summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
