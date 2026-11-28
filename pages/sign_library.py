"""Page 7: Traffic Sign Library (43-Class GTSRB Knowledge Base)."""

from __future__ import annotations

import base64
import html
from pathlib import Path

import pandas as pd
import streamlit as st

from config.settings import get_settings
from src.ui.components import get_cached_class_metadata, render_page_header


def _find_sample_image(class_id: int) -> Path | None:
    """Return a representative cached PNG sample for class_id if available locally."""
    settings = get_settings()
    class_dir = settings.processed_images_dir / "train" / f"{class_id:05d}"
    if class_dir.is_dir():
        for png in sorted(class_dir.glob("*.png")):
            return png
    return None


def _find_sample_b64(class_id: int) -> str | None:
    """Return base64-encoded PNG data URI for class_id if available locally."""
    p = _find_sample_image(class_id)
    if p is None:
        return None
    return base64.b64encode(p.read_bytes()).decode("ascii")


def render() -> None:
    """Render the browsable 43-class GTSRB Traffic Sign Library."""
    all_classes = get_cached_class_metadata()

    render_page_header(
        title="Traffic Sign Library",
        subtitle="Authoritative 43-class German Traffic Sign Recognition Benchmark (GTSRB) reference.",
        badge_text="43 Classes",
        badge_variant="info",
        eyebrow="SIGNAVISION AI · KNOWLEDGE BASE",
    )

    categories = ["All Categories"] + sorted({item["category"] for item in all_classes})
    c1, c2, c3 = st.columns([2, 1.2, 1])
    with c1:
        query = st.text_input("Search sign name or description", placeholder="e.g. Yield, curve, 50")
    with c2:
        cat_filter = st.selectbox("Category", categories)
    with c3:
        cid_filter = st.text_input("Class ID (0–42)", placeholder="All")

    filtered = all_classes
    if cat_filter != "All Categories":
        filtered = [c for c in filtered if c["category"] == cat_filter]
    if query.strip():
        q = query.strip().lower()
        filtered = [
            c for c in filtered
            if q in c["name"].lower() or q in c["description"].lower()
        ]
    if cid_filter.strip():
        try:
            target_cid = int(cid_filter.strip())
            filtered = [c for c in filtered if c["class_id"] == target_cid]
        except ValueError:
            st.error("Class ID filter must be an integer between 0 and 42.")
            return

    if not filtered:
        st.markdown(
            '<div class="sv-empty-state">No traffic sign classes match the current filter.</div>',
            unsafe_allow_html=True,
        )
        return

    tab_grid, tab_table = st.tabs(["Card Grid View", "Table View"])

    with tab_grid:
        cols_per_row = 3
        for start in range(0, len(filtered), cols_per_row):
            row_items = filtered[start : start + cols_per_row]
            cols = st.columns(cols_per_row, gap="medium")
            for col, item in zip(cols, row_items):
                with col:
                    b64 = _find_sample_b64(item["class_id"])
                    img_html = (
                        f'<img src="data:image/png;base64,{b64}" alt="Class {item["class_id"]}" '
                        f'class="w-14 h-14 rounded-lg object-cover shrink-0 border" style="border-color:var(--sv-border);" />'
                        if b64
                        else ""
                    )
                    card_html = (
                        f'<div class="sv-glass sv-glass-hover p-4 mb-3 min-h-[146px] flex gap-3.5 items-start">'
                        f'{img_html}'
                        f'<div class="min-w-0">'
                        f'<div class="sv-kpi-label mb-1">Class {item["class_id"]} · {html.escape(item["category"])}</div>'
                        f'<div class="text-sm font-bold mb-1" style="color:var(--sv-text);">{html.escape(item["name"])}</div>'
                        f'<div class="text-xs leading-relaxed" style="color:var(--sv-text-sec);">{html.escape(item["description"])}</div>'
                        f'</div>'
                        f'</div>'
                    )
                    st.markdown(card_html, unsafe_allow_html=True)

    with tab_table:
        df = pd.DataFrame(filtered)[["class_id", "name", "category", "description"]].rename(
            columns={
                "class_id": "Class ID",
                "name": "Sign Name",
                "category": "Category",
                "description": "Description",
            }
        )
        st.dataframe(df, use_container_width=True, hide_index=True)

    st.subheader("Sign Detail Inspector")
    selected = st.selectbox(
        "Select a Traffic Sign",
        filtered,
        format_func=lambda item: f"Class {item['class_id']}: {item['name']}",
    )
    det_col1, det_col2 = st.columns([0.22, 1])
    with det_col1:
        det_img = _find_sample_image(selected["class_id"])
        if det_img is not None:
            st.image(str(det_img), caption=f"Class {selected['class_id']}", width=110)
    with det_col2:
        detail_html = (
            f'<div class="sv-glass p-5">'
            f'<div class="sv-kpi-label">Class {selected["class_id"]} — {html.escape(selected["category"])}</div>'
            f'<div class="text-xl font-bold mt-1 mb-2" style="color:var(--sv-text);">{html.escape(selected["name"])}</div>'
            f'<p class="text-sm m-0 mb-1" style="color:var(--sv-text);"><b>Description:</b> {html.escape(selected["description"])}</p>'
            f'<p class="text-sm m-0" style="color:var(--sv-text-sec);"><b>Road Guidance:</b> {html.escape(selected["road_instruction"])}</p>'
            f'</div>'
        )
        st.markdown(detail_html, unsafe_allow_html=True)


render()
