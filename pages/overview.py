"""Page 1: Overview Dashboard for SignaVision AI."""

from __future__ import annotations

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import get_settings
from src.prediction.model_metadata import ModelMetadata
from src.ui.components import (
    format_local_timestamp,
    get_history_db,
    render_metric_card,
    render_model_unavailable_banner,
    render_page_header,
)
from src.ui.styles import get_active_theme
from src.ui.theme import apply_plotly_theme, get_theme_tokens


def render() -> None:
    """Render the Overview Dashboard page."""
    settings = get_settings()
    theme_mode = get_active_theme()
    t = get_theme_tokens(theme_mode)

    meta = ModelMetadata(settings).load()
    db = get_history_db()
    total_preds = db.get_total_count()
    recent_preds = db.get_history(limit=8)

    is_trained = bool(meta.get("is_trained", False))
    test_metrics = meta.get("official_test_metrics") or {}
    params = meta.get("parameter_counts") or {}
    train_cfg = meta.get("training_configuration") or {}

    acc_val = test_metrics.get("accuracy")
    badge_text = (
        f"Model Ready · {acc_val * 100:.2f}% Test Acc"
        if is_trained and isinstance(acc_val, (int, float))
        else ("Model Ready" if is_trained else "Model Training Pending")
    )

    render_page_header(
        title="Overview Dashboard",
        subtitle="Intelligent Traffic Sign Recognition & Analysis System — Live Diagnostics",
        badge_text=badge_text,
        badge_variant="ok" if is_trained else "warn",
        eyebrow="SIGNAVISION AI · EXECUTIVE OVERVIEW",
    )

    if not is_trained:
        render_model_unavailable_banner()

    # Primary 4 KPI cards
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card(
            "Model Status",
            "Trained" if is_trained else "Pending",
            f"Best Epoch {train_cfg.get('best_epoch')}/{train_cfg.get('max_epochs', 40)}"
            if is_trained
            else "Awaiting Stage 2 weights",
            icon="check",
            accent="primary",
        )
    with col2:
        render_metric_card(
            "Supported Classes",
            str(meta.get("num_classes", 43)),
            "Official GTSRB Taxonomy",
            icon="layers",
            accent="secondary",
        )
    with col3:
        render_metric_card(
            "Official Test Accuracy",
            f"{acc_val * 100:.2f}%" if isinstance(acc_val, (int, float)) else "Unavailable",
            f"Top-3: {test_metrics['top_3_accuracy'] * 100:.2f}%"
            if isinstance(test_metrics.get("top_3_accuracy"), (int, float))
            else "12,630 held-out images",
            icon="target",
            accent="highlight",
        )
    with col4:
        render_metric_card(
            "Total Predictions",
            f"{total_preds:,}",
            "Logged in local SQLite",
            icon="activity",
            accent="neutral",
        )

    # Secondary Analytics Split
    left_col, right_col = st.columns([1.15, 1], gap="large")
    with left_col:
        macro_f1 = test_metrics.get("macro_f1")
        weighted_f1 = test_metrics.get("weighted_f1")
        total_params = params.get("total_params")

        macro_str = f"{macro_f1 * 100:.2f}%" if isinstance(macro_f1, (int, float)) else "Unavailable"
        weighted_str = f"{weighted_f1 * 100:.2f}%" if isinstance(weighted_f1, (int, float)) else "Unavailable"
        param_str = f"{total_params / 1_000_000:.2f}M" if isinstance(total_params, int) else "1.17M"
        epoch_str = (
            f"{train_cfg.get('best_epoch')} / {train_cfg.get('actual_epochs_completed')}"
            if is_trained
            else "Pending"
        )

        arch_html = (
            f'<div class="sv-glass p-5 mb-4">'
            f'<div class="text-base font-bold mb-3" style="color:var(--sv-text);">Model Architecture &amp; Evaluation Summary</div>'
            f'<div class="grid grid-cols-2 gap-3">'
            f'<div class="sv-glass-elevated p-3.5"><div class="sv-kpi-label">Macro F1-Score</div><div class="text-xl font-bold mt-1" style="color:var(--sv-text);font-variant-numeric:tabular-nums;">{macro_str}</div></div>'
            f'<div class="sv-glass-elevated p-3.5"><div class="sv-kpi-label">Weighted F1-Score</div><div class="text-xl font-bold mt-1" style="color:var(--sv-text);font-variant-numeric:tabular-nums;">{weighted_str}</div></div>'
            f'<div class="sv-glass-elevated p-3.5"><div class="sv-kpi-label">CNN Parameters</div><div class="text-xl font-bold mt-1" style="color:var(--sv-text);font-variant-numeric:tabular-nums;">{param_str}</div></div>'
            f'<div class="sv-glass-elevated p-3.5"><div class="sv-kpi-label">Best / Total Epochs</div><div class="text-xl font-bold mt-1" style="color:var(--sv-text);font-variant-numeric:tabular-nums;">{epoch_str}</div></div>'
            f'</div>'
            f'<div class="mt-3.5 px-3.5 py-2.5 rounded-xl text-xs" style="background:var(--sv-elevated);border:1px solid var(--sv-border);border-left:3px solid var(--sv-highlight);color:var(--sv-text-sec);">'
            f'<strong style="color:var(--sv-text);">Pipeline:</strong> Input 64×64×3 RGB &rarr; Conv2D (16 &rarr; 32 &rarr; 64 &rarr; 128, BN, ReLU, Pool) &rarr; Dense 512 (Dropout 0.5) &rarr; 43 Softmax'
            f'</div>'
            f'</div>'
        )
        st.markdown(arch_html, unsafe_allow_html=True)

    with right_col:
        if test_metrics:
            bench_df = pd.DataFrame(
                [
                    {"Metric": "Test Accuracy", "Score (%)": round(test_metrics["accuracy"] * 100, 2)},
                    {"Metric": "Top-3 Accuracy", "Score (%)": round(test_metrics["top_3_accuracy"] * 100, 2)},
                    {"Metric": "Macro F1", "Score (%)": round(test_metrics["macro_f1"] * 100, 2)},
                    {"Metric": "Weighted F1", "Score (%)": round(test_metrics["weighted_f1"] * 100, 2)},
                ]
            )
            fig = px.bar(
                bench_df,
                x="Metric",
                y="Score (%)",
                title="Official GTSRB Test Benchmark (%)",
                color="Metric",
                color_discrete_sequence=[t["primary"], t["secondary"], t["highlight"], "#60A5FA"],
            )
            fig.update_layout(showlegend=False, yaxis_range=[80, 101])
            apply_plotly_theme(fig, height=300, theme_mode=theme_mode)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.markdown(
                '<div class="sv-empty-state">Evaluation results not available yet. Run Stage 2 evaluation to view official GTSRB benchmark metrics.</div>',
                unsafe_allow_html=True,
            )

    # Recent Prediction Activity
    st.subheader("Recent Prediction Activity")
    if recent_preds:
        rows_html = []
        for r in recent_preds:
            conf_pct = float(r["confidence"]) * 100.0
            bar_w = max(4, min(100, int(round(conf_pct))))
            rows_html.append(
                f"<tr>"
                f'<td><span class="sv-id-chip">#{int(r["id"])}</span></td>'
                f'<td>{html.escape(format_local_timestamp(str(r["timestamp_utc"])))}</td>'
                f'<td><strong>{html.escape(str(r["predicted_class_name"]))}</strong></td>'
                f'<td>{int(r["predicted_class_id"])}</td>'
                f'<td><div class="sv-conf-bar">'
                f'<div class="sv-conf-track"><div class="sv-conf-fill" style="width:{bar_w}%;"></div></div>'
                f'<span>{conf_pct:.2f}%</span></div></td>'
                f'<td class="sv-col-hide-sm" style="color:var(--sv-text-sec);">{html.escape(str(r["model_name"]))}</td>'
                f"</tr>"
            )
        table_html = (
            '<div class="sv-table-wrap">'
            '<table class="sv-table">'
            '<thead><tr>'
            '<th>Prediction ID</th><th>Date &amp; Time</th><th>Predicted Sign</th><th>Class ID</th><th>Confidence</th><th class="sv-col-hide-sm">Model</th>'
            '</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody>'
            '</table>'
            '</div>'
        )
        st.markdown(table_html, unsafe_allow_html=True)
    else:
        st.markdown(
            '<div class="sv-empty-state">No genuine predictions recorded yet. '
            "Run classifications in <b>Sign Recognition</b> to populate recent activity here.</div>",
            unsafe_allow_html=True,
        )


render()
