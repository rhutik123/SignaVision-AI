"""Dataset inspection, quality verification, and visualization for GTSRB."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src.data.class_names import get_class_name
from src.preprocessing.image_processor import decode_rgb_image


def _inspect_split_images(df: pd.DataFrame, split_name: str) -> dict[str, Any]:
    """Verify file existence, image readability, formats, and dimensions."""
    missing_files: list[str] = []
    corrupted_files: list[str] = []
    formats: dict[str, int] = {}
    dimensions: list[tuple[int, int, str]] = []

    total_rows = len(df)
    for idx, row in enumerate(df.itertuples(index=False), start=1):
        if idx % 10000 == 0 or idx == total_rows:
            print(f"  [{split_name}] Inspected {idx}/{total_rows} images...", flush=True)
        img_path = Path(row.original_path)
        if not img_path.is_file():
            missing_files.append(str(img_path))
            continue
        try:
            with Image.open(img_path) as im:
                fmt = im.format or img_path.suffix.lstrip(".").upper()
                w, h = im.size
                im.verify()
            formats[fmt] = formats.get(fmt, 0) + 1
            dimensions.append((w, h, split_name))
        except Exception:
            corrupted_files.append(str(img_path))

    duplicate_paths = int(df["original_path"].duplicated().sum())
    return {
        "split": split_name,
        "annotation_rows": int(len(df)),
        "missing_count": len(missing_files),
        "missing_files_sample": missing_files[:10],
        "corrupted_count": len(corrupted_files),
        "corrupted_files_sample": corrupted_files[:10],
        "duplicate_path_count": duplicate_paths,
        "formats": formats,
        "dimensions": dimensions,
    }


def _plot_class_distribution(
    dist_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save horizontal/vertical bar chart of training & test counts across 43 classes."""
    fig, ax = plt.subplots(figsize=(14, 6))
    x = dist_df["ClassId"].to_numpy()
    width = 0.42
    ax.bar(x - width / 2, dist_df["train_count"], width=width, label="Training", color="#2563EB")
    ax.bar(x + width / 2, dist_df["test_count"], width=width, label="Official Test", color="#F59E0B")
    ax.set_title("GTSRB Class Distribution Across 43 Traffic Sign Classes", fontsize=13, fontweight="bold")
    ax.set_xlabel("Class ID (0–42)")
    ax.set_ylabel("Number of Images")
    ax.set_xticks(x)
    ax.set_xticklabels([str(i) for i in x], fontsize=7)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_sample_grid(
    train_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Save a 7x7 grid showing one representative image for each of the 43 classes."""
    fig, axes = plt.subplots(7, 7, figsize=(14, 14))
    axes_flat = axes.flatten()

    for idx, ax in enumerate(axes_flat):
        ax.axis("off")
        if idx >= 43:
            continue
        subset = train_df[train_df["ClassId"] == idx]
        if subset.empty:
            continue
        sample_path = Path(subset.iloc[0]["original_path"])
        try:
            rgb = decode_rgb_image(sample_path)
            ax.imshow(rgb)
        except Exception:
            pass
        short_name = get_class_name(idx)
        if len(short_name) > 20:
            short_name = short_name[:18] + ".."
        ax.set_title(f"{idx}: {short_name}", fontsize=7)

    fig.suptitle("Representative GTSRB Samples (Classes 0–42)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def inspect_and_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    reports_dataset_dir: Path,
) -> dict[str, Any]:
    """Run full GTSRB inspection and write all required dataset reports."""
    reports_dataset_dir.mkdir(parents=True, exist_ok=True)

    train_check = _inspect_split_images(train_df, "train")
    test_check = _inspect_split_images(test_df, "test")

    # Annotation consistency: folder_class_id vs ClassId
    folder_mismatch_count = 0
    if "folder_class_id" in train_df.columns:
        folder_mismatch_count = int(
            (train_df["folder_class_id"] != train_df["ClassId"]).sum()
        )

    # Class distribution table
    train_counts = train_df["ClassId"].value_counts().sort_index()
    test_counts = test_df["ClassId"].value_counts().sort_index()
    all_classes = sorted(set(train_counts.index) | set(test_counts.index))

    dist_rows = []
    for cls_id in all_classes:
        tr_c = int(train_counts.get(cls_id, 0))
        te_c = int(test_counts.get(cls_id, 0))
        dist_rows.append(
            {
                "ClassId": int(cls_id),
                "class_name": get_class_name(int(cls_id)),
                "train_count": tr_c,
                "test_count": te_c,
                "total_count": tr_c + te_c,
            }
        )
    dist_df = pd.DataFrame(dist_rows)
    dist_df.to_csv(reports_dataset_dir / "class_distribution.csv", index=False)

    # Image dimensions summary
    dim_records = train_check["dimensions"] + test_check["dimensions"]
    dim_df = pd.DataFrame(dim_records, columns=["width", "height", "split"])
    dim_summary_df = (
        dim_df.groupby(["split", "width", "height"])
        .size()
        .reset_index(name="count")
        .sort_values(["split", "count"], ascending=[True, False])
    )
    dim_summary_df.to_csv(reports_dataset_dir / "image_dimensions.csv", index=False)

    # Visualizations
    _plot_class_distribution(dist_df, reports_dataset_dir / "class_distribution.png")
    _plot_sample_grid(train_df, reports_dataset_dir / "sample_images.png")

    # Summary JSON
    summary = {
        "training_images": int(len(train_df)),
        "test_images": int(len(test_df)),
        "total_images": int(len(train_df) + len(test_df)),
        "num_classes": int(len(all_classes)),
        "class_ids_range": [int(min(all_classes)), int(max(all_classes))],
        "training_tracks_count": int(train_df["track_key"].nunique())
        if "track_key" in train_df.columns
        else 0,
        "min_train_class_count": int(dist_df["train_count"].min()),
        "max_train_class_count": int(dist_df["train_count"].max()),
        "imbalance_ratio": round(
            float(dist_df["train_count"].max()) / max(1, int(dist_df["train_count"].min())),
            2,
        ),
        "width_range": [int(dim_df["width"].min()), int(dim_df["width"].max())],
        "height_range": [int(dim_df["height"].min()), int(dim_df["height"].max())],
    }
    (reports_dataset_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    quality_report = {
        "folder_class_mismatch_count": folder_mismatch_count,
        "train": {k: v for k, v in train_check.items() if k != "dimensions"},
        "test": {k: v for k, v in test_check.items() if k != "dimensions"},
        "all_classes_present_0_to_42": all_classes == list(range(43)),
    }
    (reports_dataset_dir / "data_quality_report.json").write_text(
        json.dumps(quality_report, indent=2), encoding="utf-8"
    )

    return {"summary": summary, "quality": quality_report}
