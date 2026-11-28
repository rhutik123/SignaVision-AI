"""Page 4: Model Performance Lab for SignaVision AI."""

from __future__ import annotations

import json
import logging

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import get_settings
from src.prediction.model_metadata import ModelMetadata
from src.reporting.pdf_exporter import generate_performance_report
from src.ui.components import render_metric_card, render_page_header
from src.ui.styles import get_active_theme
from src.ui.theme import apply_plotly_theme, get_theme_tokens

logger = logging.getLogger(__name__)


def render() -> None:
    """Render the Model Performance Lab page using real Stage 2 artifacts."""
    settings = get_settings()
    theme_mode = get_active_theme()
    t = get_theme_tokens(theme_mode)
    reports_dir = settings.model_reports_dir
    meta = ModelMetadata(settings).load()

    render_page_header(
        title="Model Performance Lab",
        subtitle="Training curves, official GTSRB test metrics, confusion matrix, and class-wise diagnostics.",
        badge_text="Evaluation Ready" if meta.get("official_test_metrics") else "Evaluation Pending",
        badge_variant="ok" if meta.get("official_test_metrics") else "warn",
        eyebrow="SIGNAVISION AI · MODEL EVALUATION",
    )

    test_metrics_path = reports_dir / "test_metrics.json"
    history_path = reports_dir / "training_history.csv"
    per_class_path = reports_dir / "per_class_performance.csv"
    cm_path = reports_dir / "confusion_matrix.csv"
    cls_report_path = reports_dir / "classification_report.csv"

    test_metrics = None
    if test_metrics_path.is_file():
        try:
            test_metrics = json.loads(test_metrics_path.read_text(encoding="utf-8"))
        except Exception:
            logger.exception("Failed to read test_metrics.json")

    if not test_metrics and not history_path.is_file():
        st.warning(
            "Evaluation results not available yet. Required Stage 2 artifacts "
            "(`reports/model/test_metrics.json`, `reports/model/training_history.csv`) "
            "have not been generated."
        )
        return

    if test_metrics:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("Test Accuracy", f"{test_metrics.get('accuracy', 0.0) * 100:.2f}%", f"{test_metrics.get('num_test_samples', 0):,} official images", icon="target", accent="primary")
        with c2:
            render_metric_card("Top-3 Accuracy", f"{test_metrics.get('top_3_accuracy', 0.0) * 100:.2f}%", "Held-out GTSRB test", icon="check", accent="secondary")
        with c3:
            render_metric_card("Macro F1-Score", f"{test_metrics.get('macro_f1', 0.0) * 100:.2f}%", f"Precision {test_metrics.get('macro_precision', 0.0) * 100:.2f}%", icon="activity", accent="highlight")
        with c4:
            render_metric_card("Weighted F1-Score", f"{test_metrics.get('weighted_f1', 0.0) * 100:.2f}%", f"Recall {test_metrics.get('weighted_recall', 0.0) * 100:.2f}%", icon="layers", accent="neutral")

    per_class_df = pd.read_csv(per_class_path) if per_class_path.is_file() else None

    tab_curves, tab_classes, tab_cm = st.tabs(
        ["Training & Validation History", "Class-Wise Performance", "Confusion Matrix"]
    )

    with tab_curves:
        if history_path.is_file():
            hist_df = pd.read_csv(history_path)
            hist_df["epoch_num"] = hist_df["epoch"] + 1 if "epoch" in hist_df.columns else range(1, len(hist_df) + 1)
            col_a, col_b = st.columns(2, gap="medium")
            with col_a:
                acc_cols = [c for c in ("accuracy", "val_accuracy") if c in hist_df.columns]
                fig_acc = px.line(
                    hist_df, x="epoch_num", y=acc_cols,
                    title="Accuracy vs. Epochs", markers=True,
                    color_discrete_sequence=[t["primary"], t["secondary"]],
                )
                apply_plotly_theme(fig_acc, height=360, theme_mode=theme_mode)
                st.plotly_chart(fig_acc, use_container_width=True, config={"displayModeBar": False})
            with col_b:
                loss_cols = [c for c in ("loss", "val_loss") if c in hist_df.columns]
                fig_loss = px.line(
                    hist_df, x="epoch_num", y=loss_cols,
                    title="Loss vs. Epochs", markers=True,
                    color_discrete_sequence=[t["primary"], t["highlight"]],
                )
                apply_plotly_theme(fig_loss, height=360, theme_mode=theme_mode)
                st.plotly_chart(fig_loss, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Training history CSV is not available.")

    with tab_classes:
        if per_class_df is not None and not per_class_df.empty:
            selected_cls = st.selectbox(
                "Inspect Specific Class",
                ["All Classes"] + [f"{r.class_id}: {r.class_name}" for r in per_class_df.itertuples(index=False)],
            )
            display_df = (
                per_class_df
                if selected_cls == "All Classes"
                else per_class_df[per_class_df["class_id"] == int(selected_cls.split(":")[0])]
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)

            fig_f1 = px.bar(
                per_class_df,
                x="class_id",
                y="f1_score",
                hover_data=["class_name", "precision", "recall", "support"],
                title="Per-Class F1-Score Across 43 GTSRB Classes",
                color_discrete_sequence=[t["primary"]],
            )
            apply_plotly_theme(fig_f1, height=350, theme_mode=theme_mode)
            st.plotly_chart(fig_f1, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Per-class performance CSV is not available.")

    with tab_cm:
        if cm_path.is_file():
            cm_df = pd.read_csv(cm_path)
            cm_scale = (
                [[0.0, "#F1F5F4"], [0.5, "#5EEAD4"], [1.0, "#0F766E"]]
                if theme_mode == "light"
                else [[0.0, "#0B1220"], [0.5, "#256D68"], [1.0, "#5EEAD4"]]
            )
            fig_cm = px.imshow(
                cm_df.to_numpy(),
                color_continuous_scale=cm_scale,
                title="Official Test Confusion Matrix (43 x 43)",
            )
            apply_plotly_theme(fig_cm, height=520, theme_mode=theme_mode)
            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})
        if cls_report_path.is_file():
            with st.expander("Full Scikit-Learn Classification Report"):
                st.dataframe(pd.read_csv(cls_report_path), use_container_width=True)

    try:
        pdf_bytes = generate_performance_report(meta, test_metrics=test_metrics, per_class_df=per_class_df)
        st.download_button(
            "Download Performance PDF Report",
            data=pdf_bytes,
            file_name="signavision_performance_report.pdf",
            mime="application/pdf",
        )
    except Exception:
        logger.exception("Performance PDF generation failed")


render()
