"""Classification metric calculations for GTSRB evaluation."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    top_k_accuracy_score,
)

from src.data.class_names import get_class_name


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    num_classes: int = 43,
) -> dict[str, Any]:
    """Compute overall, macro, weighted, top-3, and per-class metrics."""
    y_pred = np.argmax(y_pred_probs, axis=1)
    labels = list(range(num_classes))

    acc = float(accuracy_score(y_true, y_pred))
    top3_acc = float(
        top_k_accuracy_score(y_true, y_pred_probs, k=3, labels=labels)
    )

    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )

    per_class_rows = []
    for cls_id in labels:
        per_class_rows.append(
            {
                "class_id": cls_id,
                "class_name": get_class_name(cls_id),
                "precision": round(float(per_p[cls_id]), 6),
                "recall": round(float(per_r[cls_id]), 6),
                "f1_score": round(float(per_f1[cls_id]), 6),
                "support": int(per_sup[cls_id]),
            }
        )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    summary_metrics = {
        "evaluation_scope": "official_gtsrb_test_set",
        "num_test_samples": int(len(y_true)),
        "accuracy": round(acc, 6),
        "top_3_accuracy": round(top3_acc, 6),
        "macro_precision": round(float(macro_p), 6),
        "macro_recall": round(float(macro_r), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_precision": round(float(weighted_p), 6),
        "weighted_recall": round(float(weighted_r), 6),
        "weighted_f1": round(float(weighted_f1), 6),
    }

    return {
        "summary": summary_metrics,
        "per_class_df": pd.DataFrame(per_class_rows),
        "classification_report_df": pd.DataFrame(report_dict).transpose(),
        "confusion_matrix": cm,
    }
