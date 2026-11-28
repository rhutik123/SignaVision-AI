"""Class-weight computation for imbalanced GTSRB training data."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def compute_balanced_class_weights(
    labels: Iterable[int],
    num_classes: int = 43,
) -> dict[int, float]:
    """Compute balanced class weights from training labels only.

    Uses scikit-learn's 'balanced' heuristic: n_samples / (n_classes * n_samples_j).
    """
    y = np.asarray(list(labels), dtype=np.int64)
    if y.size == 0:
        raise ValueError("Cannot compute class weights from empty label sequence.")

    present_classes = np.unique(y)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y,
    )
    weight_map = {int(cls): float(w) for cls, w in zip(present_classes, weights)}

    # Ensure all 0..num_classes-1 keys exist if a subset is passed in unit tests
    for cls in range(num_classes):
        weight_map.setdefault(cls, 1.0)
    return weight_map
