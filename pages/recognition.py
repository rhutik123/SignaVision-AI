"""Page 2: Sign Recognition for SignaVision AI."""

from __future__ import annotations

import html
import logging

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import get_settings
from src.data.class_metadata import get_class_metadata
from src.reporting.pdf_exporter import generate_prediction_report
from src.ui.components import (
    decode_uploaded_image,
    get_cached_predictor,
    get_history_db,
    render_metric_card,
    render_model_unavailable_banner,
    render_page_header,
)
from src.ui.styles import get_active_theme
from src.ui.theme import apply_plotly_theme, get_theme_tokens

logger = logging.getLogger(__name__)


def render() -> None:
    """Render the Sign Recognition page."""
    settings = get_settings()
    theme_mode = get_active_theme()
    t = get_theme_tokens(theme_mode)
    predictor, load_err = get_cached_predictor()

    render_page_header(
        title="Traffic Sign Recognition",
        subtitle="Upload a traffic sign image (JPG, JPEG, PNG) for 43-class custom CNN inference.",
        badge_text="Ready for Inference" if predictor else "Model Training Pending",
        badge_variant="ok" if predictor else "warn",
        eyebrow="SIGNAVISION AI · INFERENCE WORKBENCH",
    )

    if predictor is None:
        render_model_unavailable_banner(load_err)

    col_left, col_right = st.columns([1, 1.35], gap="large")

    with col_left:
        uploaded = st.file_uploader(
            "Upload Traffic Sign Image (JPG, JPEG, PNG)",
            type=["jpg", "jpeg", "png"],
            help=f"Maximum size: {settings.max_upload_size_mb} MB. Processed in memory only.",
        )
        if uploaded is not None:
            try:
                rgb_img = decode_uploaded_image(uploaded)
                st.session_state["active_rgb_image"] = rgb_img
            except ValueError as exc:
                st.error(f"Invalid image upload: {exc}")
                return
            except Exception:
                logger.exception("Unexpected upload decoding error")
                st.error("Unable to read the uploaded image. Please try another valid JPG or PNG file.")
                return

        rgb_img = st.session_state.get("active_rgb_image")
        if rgb_img is not None:
            h, w, c = rgb_img.shape
            st.image(rgb_img, caption="Uploaded Specimen Preview", use_container_width=True)
            st.markdown(
                f'<div class="flex flex-wrap gap-2 mt-2 mb-2">'
                f'<span class="sv-id-chip">{w} &times; {h} px</span>'
                f'<span class="sv-id-chip">{c} Channels (RGB)</span>'
                f'<span class="sv-id-chip">CNN Input: 64&times;64</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
            if st.button("Remove Image", type="secondary", use_container_width=True):
                st.session_state.pop("active_rgb_image", None)
                st.session_state.pop("last_prediction", None)
                st.rerun()
        else:
            st.markdown(
                '<div class="sv-empty-state mt-2">Drag and drop a JPG, JPEG, or PNG traffic sign image above to begin.</div>',
                unsafe_allow_html=True,
            )

    with col_right:
        rgb_img = st.session_state.get("active_rgb_image")
        run_clicked = st.button(
            "Predict Traffic Sign",
            type="primary",
            disabled=(predictor is None or rgb_img is None),
            use_container_width=True,
        )

        if predictor is None:
            st.info(
                "Classification is disabled until genuine trained CNN weights are available "
                "at `models/saved/traffic_sign_cnn.keras`."
            )
        elif run_clicked and rgb_img is not None:
            h, w, _ = rgb_img.shape
            try:
                with st.spinner("Running CNN inference on CPU..."):
                    result = predictor.predict(rgb_img, top_k=3)
                st.session_state["last_prediction"] = result
                st.session_state["last_prediction_image"] = rgb_img

                if result.get("is_trained_model"):
                    db = get_history_db()
                    db.insert_prediction(
                        result,
                        model_version=settings.project_version,
                        image_dimensions=f"{w}x{h}",
                    )
            except Exception as exc:
                logger.exception("Inference failed")
                st.error(f"Prediction failed: {exc}")

        last_pred = st.session_state.get("last_prediction")
        if last_pred and predictor is not None:
            cid = last_pred["predicted_class_id"]
            cls_meta = get_class_metadata(cid)

            c1, c2, c3 = st.columns([1.85, 0.95, 1.2], gap="small")
            with c1:
                render_metric_card("Predicted Sign", last_pred["predicted_class_name"], cls_meta["category"], icon="check", accent="primary")
            with c2:
                render_metric_card("Class ID", str(cid), "GTSRB 0–42", icon="layers", accent="secondary")
            with c3:
                render_metric_card("Confidence", f"{last_pred['confidence'] * 100:.2f}%", "Uncalibrated Softmax", icon="target", accent="highlight")

            desc_html = (
                f'<div class="sv-glass p-4 mb-3">'
                f'<div class="text-sm font-bold mb-1.5" style="color:var(--sv-text);">Sign Interpretation &amp; Guidance</div>'
                f'<p class="text-sm m-0 mb-1" style="color:var(--sv-text);"><b>Description:</b> {html.escape(cls_meta["description"])}</p>'
                f'<p class="text-sm m-0" style="color:var(--sv-text-sec);"><b>Road Guidance:</b> {html.escape(cls_meta["road_instruction"])}</p>'
                f'</div>'
            )
            st.markdown(desc_html, unsafe_allow_html=True)

            top3_df = pd.DataFrame(last_pred["top_3"])
            top3_df["confidence_pct"] = top3_df["confidence"] * 100.0
            fig = px.bar(
                top3_df,
                x="confidence_pct",
                y="class_name",
                orientation="h",
                title="Top-3 Candidate Confidence (%)",
                labels={"confidence_pct": "Confidence (%)", "class_name": ""},
                color_discrete_sequence=[t["primary"]],
            )
            fig.update_xaxes(range=[0, 108], tickvals=[0, 25, 50, 75, 100])
            fig.update_yaxes(autorange="reversed", title="")
            apply_plotly_theme(fig, height=250, theme_mode=theme_mode)
            fig.update_layout(margin=dict(l=12, r=26, t=44, b=36))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

            try:
                pdf_bytes = generate_prediction_report(last_pred, image_rgb=rgb_img)
                st.download_button(
                    "Download Prediction PDF Report",
                    data=pdf_bytes,
                    file_name=f"signavision_prediction_class_{cid}.pdf",
                    mime="application/pdf",
                )
            except Exception:
                logger.exception("Prediction PDF generation failed")
                st.warning("Could not generate PDF report for this prediction.")
        elif rgb_img is not None and predictor is not None:
            st.markdown(
                '<div class="sv-empty-state mt-3">Click <b>Predict Traffic Sign</b> above to run 43-class CNN inference.</div>',
                unsafe_allow_html=True,
            )


render()
