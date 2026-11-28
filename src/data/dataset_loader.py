"""GTSRB annotation and directory loader for SignaVision AI."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import pandas as pd

TRACK_FILENAME_RE = re.compile(r"^(\d{5})_(\d{5})\.[A-Za-z0-9]+$")


def find_training_images_root(gtsrb_dir: Path) -> Path:
    """Locate Final_Training/Images inside extracted GTSRB directory."""
    candidates = [
        gtsrb_dir / "GTSRB" / "Final_Training" / "Images",
        gtsrb_dir / "Final_Training" / "Images",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Could not find GTSRB Final_Training/Images under {gtsrb_dir}"
    )


def find_test_images_root(gtsrb_dir: Path) -> Path:
    """Locate Final_Test/Images inside extracted GTSRB directory."""
    candidates = [
        gtsrb_dir / "GTSRB" / "Final_Test" / "Images",
        gtsrb_dir / "Final_Test" / "Images",
    ]
    for path in candidates:
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"Could not find GTSRB Final_Test/Images under {gtsrb_dir}"
    )


def find_test_gt_csv(gtsrb_dir: Path) -> Path:
    """Locate GT-final_test.csv inside extracted GTSRB directory."""
    candidates = [
        gtsrb_dir / "GT-final_test.csv",
        gtsrb_dir / "GTSRB" / "GT-final_test.csv",
        gtsrb_dir / "GTSRB" / "Final_Test" / "GT-final_test.csv",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Could not find GT-final_test.csv under {gtsrb_dir}"
    )


def extract_track_id(filename: str) -> Optional[str]:
    """Extract 5-digit track ID from GTSRB training filename (XXXXX_YYYYY.ppm)."""
    match = TRACK_FILENAME_RE.match(Path(filename).name)
    return match.group(1) if match else None


def read_gtsrb_csv(csv_path: Path) -> pd.DataFrame:
    """Read a semicolon-separated GTSRB annotation CSV with normalized columns."""
    df = pd.read_csv(csv_path, sep=";")
    df.columns = [col.strip() for col in df.columns]
    rename_map = {}
    for col in df.columns:
        low = col.lower()
        if low == "filename":
            rename_map[col] = "Filename"
        elif low == "width":
            rename_map[col] = "Width"
        elif low == "height":
            rename_map[col] = "Height"
        elif low == "roi.x1":
            rename_map[col] = "Roi.X1"
        elif low == "roi.y1":
            rename_map[col] = "Roi.Y1"
        elif low == "roi.x2":
            rename_map[col] = "Roi.X2"
        elif low == "roi.y2":
            rename_map[col] = "Roi.Y2"
        elif low == "classid":
            rename_map[col] = "ClassId"
    return df.rename(columns=rename_map)


def load_training_annotations(gtsrb_dir: Path) -> pd.DataFrame:
    """Load all 43 class GT-*.csv annotation files into a single DataFrame."""
    train_root = find_training_images_root(gtsrb_dir)
    frames: list[pd.DataFrame] = []

    for class_dir in sorted(p for p in train_root.iterdir() if p.is_dir()):
        csv_files = sorted(class_dir.glob("GT-*.csv"))
        if not csv_files:
            continue
        df = read_gtsrb_csv(csv_files[0])
        df["original_path"] = df["Filename"].apply(
            lambda fn: str((class_dir / fn).resolve())
        )
        df["folder_class_id"] = int(class_dir.name)
        df["track_id"] = df["Filename"].apply(extract_track_id)
        df["track_key"] = df.apply(
            lambda row: (
                f"{int(row['ClassId']):05d}_{row['track_id']}"
                if pd.notna(row["track_id"])
                else None
            ),
            axis=1,
        )
        frames.append(df)

    if not frames:
        raise ValueError(f"No training annotation CSV files found in {train_root}")

    combined = pd.concat(frames, ignore_index=True)
    combined["ClassId"] = combined["ClassId"].astype(int)
    return combined


def load_test_annotations(gtsrb_dir: Path) -> pd.DataFrame:
    """Load official GTSRB test ground-truth annotations."""
    test_root = find_test_images_root(gtsrb_dir)
    gt_csv = find_test_gt_csv(gtsrb_dir)
    df = read_gtsrb_csv(gt_csv)
    df["original_path"] = df["Filename"].apply(
        lambda fn: str((test_root / fn).resolve())
    )
    df["ClassId"] = df["ClassId"].astype(int)
    df["track_id"] = None
    df["track_key"] = None
    return df
