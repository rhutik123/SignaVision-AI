"""Group-aware stratified train/validation splitting for GTSRB."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit


def split_train_validation(
    train_df: pd.DataFrame,
    validation_fraction: float = 0.30,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Split official training data into ~70% train / ~30% validation.

    Uses StratifiedGroupKFold(n_splits=10) grouped by 'track_key' whenever
    track identifiers are available for all rows, combining 3 folds (~30%)
    for validation so no physical traffic sign track leaks across splits.
    Falls back to StratifiedShuffleSplit if track_key is unavailable.
    """
    df = train_df.copy().reset_index(drop=True)
    has_tracks = "track_key" in df.columns and df["track_key"].notna().all()

    if has_tracks:
        n_splits = 10
        val_folds = max(1, round(n_splits * validation_fraction))
        splitter = StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=random_seed,
        )
        fold_indices = [
            val_idx
            for _, val_idx in splitter.split(
                df,
                y=df["ClassId"].to_numpy(),
                groups=df["track_key"].to_numpy(),
            )
        ]
        val_idx = np.concatenate(fold_indices[:val_folds])
        val_mask = np.zeros(len(df), dtype=bool)
        val_mask[val_idx] = True

        train_split = df.loc[~val_mask].copy().reset_index(drop=True)
        val_split = df.loc[val_mask].copy().reset_index(drop=True)
        method = "StratifiedGroupKFold(n_splits=10, val_folds=3)"
    else:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=validation_fraction,
            random_state=random_seed,
        )
        train_idx, val_idx = next(
            splitter.split(df, df["ClassId"].to_numpy())
        )
        train_split = df.iloc[train_idx].copy().reset_index(drop=True)
        val_split = df.iloc[val_idx].copy().reset_index(drop=True)
        method = "StratifiedShuffleSplit_fallback"

    train_split["split"] = "train"
    val_split["split"] = "validation"

    # Leakage verification
    train_paths = set(train_split["original_path"])
    val_paths = set(val_split["original_path"])
    path_overlap = len(train_paths & val_paths)

    track_overlap = 0
    if has_tracks:
        train_tracks = set(train_split["track_key"])
        val_tracks = set(val_split["track_key"])
        track_overlap = len(train_tracks & val_tracks)

    summary = {
        "method": method,
        "random_seed": random_seed,
        "target_validation_fraction": validation_fraction,
        "actual_validation_fraction": round(len(val_split) / len(df), 4),
        "train_count": int(len(train_split)),
        "validation_count": int(len(val_split)),
        "train_classes": int(train_split["ClassId"].nunique()),
        "validation_classes": int(val_split["ClassId"].nunique()),
        "path_overlap_count": path_overlap,
        "track_overlap_count": track_overlap,
        "track_aware": bool(has_tracks),
    }

    if path_overlap > 0 or track_overlap > 0:
        raise AssertionError(
            f"Data leakage detected! path_overlap={path_overlap}, "
            f"track_overlap={track_overlap}"
        )

    return train_split, val_split, summary
