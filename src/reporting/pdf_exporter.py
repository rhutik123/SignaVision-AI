"""ReportLab PDF report generators for SignaVision AI."""

from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _base_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "SVTitle",
            parent=base["Title"],
            fontSize=17,
            textColor=colors.HexColor("#0F172A"),
            spaceAfter=4,
        ),
        "sub": ParagraphStyle(
            "SVSub",
            parent=base["Normal"],
            fontSize=9.5,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        ),
        "h2": ParagraphStyle(
            "SVH2",
            parent=base["Heading2"],
            fontSize=12,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "SVBody",
            parent=base["Normal"],
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=4,
        ),
    }


def _draw_page_footer(canvas: Any, doc: Any) -> None:
    """Render consistent footer and page number on exported PDFs."""
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748B"))
    canvas.drawString(0.7 * inch, 0.45 * inch, "SignaVision AI — Generated Report")
    canvas.drawRightString(A4[0] - 0.7 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def _styled_table(data: list[list[Any]], col_widths: list[float]) -> Table:
    tbl = Table(data, colWidths=col_widths)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_prediction_report(
    prediction: dict[str, Any],
    image_rgb: np.ndarray | None = None,
) -> bytes:
    """Generate a PDF report for an individual traffic sign prediction."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=0.7 * inch, rightMargin=0.7 * inch)
    st = _base_styles()

    story: list[Any] = [
        Paragraph("SignaVision AI — Prediction Analysis Report", st["title"]),
        Paragraph(f"Timestamp (UTC): {prediction.get('timestamp_utc', 'N/A')}", st["sub"]),
    ]

    if image_rgb is not None:
        img_buf = io.BytesIO()
        Image.fromarray(image_rgb).save(img_buf, format="PNG")
        img_buf.seek(0)
        story.append(RLImage(img_buf, width=2.0 * inch, height=2.0 * inch))
        story.append(Spacer(1, 10))

    story.append(Paragraph("Classification Summary", st["h2"]))
    summary_rows = [
        ["Field", "Value"],
        ["Predicted Sign", str(prediction.get("predicted_class_name", "N/A"))],
        ["Class ID", str(prediction.get("predicted_class_id", "N/A"))],
        ["Model Confidence", f"{float(prediction.get('confidence', 0.0)) * 100:.2f}%"],
        ["Model ID", str(prediction.get("model_id", "SignaVision_Custom_CNN"))],
        ["Trained Weights", str(prediction.get("is_trained_model", False))],
    ]
    story.append(_styled_table(summary_rows, [2.0 * inch, 4.8 * inch]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Top-3 Predictions", st["h2"]))
    top3_rows = [["Rank", "Class ID", "Sign Name", "Model Confidence"]]
    for idx, item in enumerate(prediction.get("top_3", []), start=1):
        top3_rows.append(
            [
                str(idx),
                str(item.get("class_id", "")),
                str(item.get("class_name", "")),
                f"{float(item.get('confidence', 0.0)) * 100:.2f}%",
            ]
        )
    story.append(_styled_table(top3_rows, [0.7 * inch, 0.9 * inch, 3.6 * inch, 1.6 * inch]))
    story.append(Spacer(1, 10))
    story.append(
        Paragraph(
            "<i>Note: Softmax confidence indicates uncalibrated model confidence, "
            "not a guarantee of correctness.</i>",
            st["body"],
        )
    )

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buf.getvalue()


def generate_performance_report(
    metadata: dict[str, Any],
    test_metrics: dict[str, Any] | None = None,
    per_class_df: pd.DataFrame | None = None,
) -> bytes:
    """Generate a PDF report summarizing genuine model evaluation metrics."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=0.7 * inch, rightMargin=0.7 * inch)
    st = _base_styles()

    story: list[Any] = [
        Paragraph("SignaVision AI — Model Performance Report", st["title"]),
        Paragraph(
            f"Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
            st["sub"],
        ),
        Paragraph("Model Overview", st["h2"]),
    ]

    overview_rows = [
        ["Property", "Value"],
        ["Model Name", str(metadata.get("model_name", "N/A"))],
        ["Architecture", str(metadata.get("architecture", "N/A"))],
        ["Training Status", str(metadata.get("training_status", "N/A"))],
        ["Input Dimensions", str(metadata.get("input_dimensions", "N/A"))],
        ["Research DOI", str(metadata.get("research_paper_doi", "10.1016/j.procs.2024.03.283"))],
    ]
    story.append(_styled_table(overview_rows, [2.0 * inch, 4.8 * inch]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("Official GTSRB Test Metrics", st["h2"]))
    if test_metrics:
        metric_rows = [["Metric", "Value"]]
        for key in (
            "num_test_samples",
            "accuracy",
            "top_3_accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1",
        ):
            if key in test_metrics:
                metric_rows.append([key, str(test_metrics[key])])
        story.append(_styled_table(metric_rows, [2.8 * inch, 4.0 * inch]))
    else:
        story.append(Paragraph("Official test metrics are not available yet.", st["body"]))

    if per_class_df is not None and not per_class_df.empty:
        story.append(Spacer(1, 10))
        story.append(Paragraph("Per-Class Performance (Top 15 Rows)", st["h2"]))
        rows = [["Class ID", "Sign Name", "Precision", "Recall", "F1-Score", "Support"]]
        for r in per_class_df.head(15).itertuples(index=False):
            rows.append(
                [
                    str(r.class_id),
                    str(r.class_name)[:32],
                    f"{r.precision:.4f}",
                    f"{r.recall:.4f}",
                    f"{r.f1_score:.4f}",
                    str(r.support),
                ]
            )
        story.append(
            _styled_table(
                rows,
                [0.7 * inch, 2.5 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch],
            )
        )

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buf.getvalue()


def generate_robustness_report(experiment: dict[str, Any]) -> bytes:
    """Generate a PDF report for a robustness perturbation experiment."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=0.7 * inch, rightMargin=0.7 * inch)
    st = _base_styles()

    baseline = experiment.get("baseline", {})
    summary = experiment.get("summary", {})

    story: list[Any] = [
        Paragraph("SignaVision AI — Robustness Experiment Report", st["title"]),
        Paragraph(
            f"Baseline Prediction: {baseline.get('predicted_class_name', 'N/A')} "
            f"(Class {baseline.get('predicted_class_id', 'N/A')}, "
            f"Confidence {float(baseline.get('confidence', 0.0)) * 100:.2f}%)",
            st["sub"],
        ),
        Paragraph("Experiment Summary", st["h2"]),
        Paragraph(
            f"Total Perturbations: {summary.get('total_perturbations', 0)} | "
            f"Consistent: {summary.get('consistent_count', 0)} | "
            f"Changed: {summary.get('changed_count', 0)} | "
            f"Consistency Rate: {float(summary.get('consistency_rate', 0.0)) * 100:.1f}%",
            st["body"],
        ),
        Spacer(1, 6),
    ]

    rows = [["Perturbation", "Predicted Sign", "Confidence", "Delta", "Changed"]]
    for item in experiment.get("results", []):
        rows.append(
            [
                str(item.get("name", "")),
                str(item.get("predicted_class_name", ""))[:26],
                f"{float(item.get('confidence', 0.0)) * 100:.2f}%",
                f"{float(item.get('confidence_delta', 0.0)) * 100:+.2f}%",
                "Yes" if item.get("prediction_changed") else "No",
            ]
        )
    story.append(
        _styled_table(
            rows,
            [1.7 * inch, 2.3 * inch, 1.0 * inch, 0.9 * inch, 0.9 * inch],
        )
    )
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"<i>{experiment.get('disclaimer', '')}</i>", st["body"]))

    doc.build(story, onFirstPage=_draw_page_footer, onLaterPages=_draw_page_footer)
    return buf.getvalue()
