"""Page 6: Prediction History for SignaVision AI."""

from __future__ import annotations

import html

import streamlit as st

from src.ui.components import (
    format_local_timestamp,
    get_history_db,
    render_metric_card,
    render_page_header,
)


def render() -> None:
    """Render the Prediction History page backed by SQLite."""
    db = get_history_db()
    total = db.get_total_count()

    render_page_header(
        title="Prediction History",
        subtitle="Searchable log of genuine CNN predictions stored in local SQLite (no uploaded images saved).",
        badge_text=f"{total} Record{'s' if total != 1 else ''}",
        badge_variant="info",
        eyebrow="SIGNAVISION AI · AUDIT LOG",
    )

    col_s, col_c = st.columns([2, 1])
    with col_s:
        search = st.text_input("Search by sign name or model", placeholder="e.g. Stop, Speed limit")
    with col_c:
        class_filter = st.text_input("Filter by Class ID (0–42)", placeholder="Leave blank for all")

    parsed_cid = None
    if class_filter.strip():
        try:
            parsed_cid = int(class_filter.strip())
        except ValueError:
            st.error("Class ID filter must be an integer between 0 and 42.")
            return

    records = db.get_history(search_query=search, class_id=parsed_cid, limit=250)

    if not records:
        st.markdown(
            '<div class="sv-empty-state">No prediction history records match your criteria. '
            "Run a classification in <b>Sign Recognition</b> to log records here.</div>",
            unsafe_allow_html=True,
        )
    else:
        k1, k2 = st.columns(2)
        with k1:
            render_metric_card("Matching Records", str(len(records)), "Sorted newest first", icon="layers", accent="primary")
        with k2:
            latest = records[0]
            render_metric_card(
                "Most Recent Sign",
                latest["predicted_class_name"],
                f"Confidence: {float(latest['confidence']) * 100:.2f}%",
                icon="check",
                accent="secondary",
            )

        rows_html = []
        for r in records:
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
                f'<td style="color:var(--sv-text-sec);">{html.escape(str(r["model_name"]))}</td>'
                f"</tr>"
            )

        history_html = (
            '<div class="sv-table-wrap mb-4">'
            '<table class="sv-table">'
            '<thead><tr>'
            '<th>Prediction ID</th><th>Date &amp; Time</th><th>Predicted Sign</th><th>Class ID</th><th>Confidence</th><th>Model</th>'
            '</tr></thead>'
            f'<tbody>{"".join(rows_html)}</tbody>'
            '</table>'
            '</div>'
        )
        st.markdown(history_html, unsafe_allow_html=True)

        selected_id = st.selectbox(
            "Inspect Prediction Details",
            [r["id"] for r in records],
            format_func=lambda rid: f"Prediction #{rid}",
        )
        detail = next(r for r in records if r["id"] == selected_id)
        with st.expander(f"Details for Prediction #{selected_id}", expanded=False):
            st.json(
                {
                    "id": detail["id"],
                    "timestamp_utc": detail["timestamp_utc"],
                    "predicted_class_id": detail["predicted_class_id"],
                    "predicted_class_name": detail["predicted_class_name"],
                    "confidence": detail["confidence"],
                    "model_name": detail["model_name"],
                    "model_version": detail["model_version"],
                    "image_dimensions": detail["image_dimensions"],
                    "top_3": detail["top_3"],
                }
            )

    with st.expander("Manage History — Clear All Records"):
        confirm = st.checkbox("Confirm permanent deletion of all prediction history records")
        st.markdown('<div class="sv-danger-btn">', unsafe_allow_html=True)
        if st.button("Clear All History", disabled=not confirm):
            deleted = db.clear_history()
            st.success(f"Deleted {deleted} prediction record(s).")
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


render()
