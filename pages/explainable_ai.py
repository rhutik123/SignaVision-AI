"""Page 3: Explainable AI (Grad-CAM) for SignaVision AI."""

from __future__ import annotations

import logging

import streamlit as st

from src.data.class_metadata import get_all_class_metadata
from src.explainability.gradcam import GradCAMExplainer
from src.ui.components import (
    decode_uploaded_image,
    get_cached_predictor,
    render_metric_card,
    render_model_unavailable_banner,
    render_page_header,
)

logger = logging.getLogger(__name__)


def render() -> None:
    """Render the Explainable AI (Grad-CAM) page."""
    predictor, load_err = get_cached_predictor()

    render_page_header(
        title="Explainable AI — Grad-CAM",
        subtitle="Grad-CAM highlights image regions that contributed to the model's prediction.",
        badge_text="Grad-CAM Ready" if predictor else "Model Training Pending",
        badge_variant="ok" if predictor else "warn",
        eyebrow="SIGNAVISION AI · MODEL ATTRIBUTION",
    )

    st.info(
        "Grad-CAM highlights image regions that contributed to the model's prediction "
        "(using pre-Softmax class logits at layer `last_conv`)."
    )

    if predictor is None:
        render_model_unavailable_banner(load_err)
        return

    uploaded = st.file_uploader(
        "Upload Traffic Sign Image for Grad-CAM",
        type=["jpg", "jpeg", "png"],
        key="gradcam_uploader",
    )
    if uploaded is not None:
        try:
            st.session_state["active_rgb_image"] = decode_uploaded_image(uploaded)
        except ValueError as exc:
            st.error(f"Invalid image: {exc}")
            return

    rgb_img = st.session_state.get("active_rgb_image")
    if rgb_img is None:
        st.markdown(
            '<div class="sv-empty-state">Upload an image above (or in Sign Recognition) '
            "to compute side-by-side Grad-CAM heatmaps and overlays.</div>",
            unsafe_allow_html=True,
        )
        return

    all_classes = get_all_class_metadata()
    options = ["Auto (Predicted Class)"] + [
        f"{item['class_id']}: {item['name']}" for item in all_classes
    ]
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1.8, 1, 1], gap="medium")
    with col_ctrl1:
        selection = st.selectbox("Target Class to Inspect", options)
    with col_ctrl2:
        alpha = st.slider("Overlay Opacity", min_value=0.1, max_value=0.8, value=0.4, step=0.05)
    with col_ctrl3:
        st.markdown("<div style='height:1.65rem;'></div>", unsafe_allow_html=True)
        run_gradcam = st.button("Generate Grad-CAM", type="primary", use_container_width=True)

    target_class = None if selection.startswith("Auto") else int(selection.split(":")[0])

    if run_gradcam:
        try:
            with st.spinner("Computing Grad-CAM logit gradients..."):
                explainer = GradCAMExplainer(predictor)
                res = explainer.explain(rgb_img, target_class=target_class, overlay_alpha=alpha)

            k1, k2, k3 = st.columns(3)
            with k1:
                render_metric_card("Predicted / Target Class", f"{res['target_class_id']}: {res['target_class_name']}", icon="layers", accent="primary")
            with k2:
                render_metric_card("Confidence", f"{res['target_score'] * 100:.2f}%", "Pre-Softmax Logit Grad-CAM", icon="target", accent="highlight")
            with k3:
                render_metric_card("Attribution Status", res["status"].upper(), f"Layer: {res['layer_name']}", icon="check", accent="secondary")

            c1, c2, c3 = st.columns(3, gap="medium")
            with c1:
                st.markdown('<div class="sv-glass px-3 py-2 mb-2 text-sm font-bold" style="color:var(--sv-text);">Original Uploaded Image</div>', unsafe_allow_html=True)
                st.image(res["original_image"], caption="Unmodified RGB traffic sign specimen.", use_container_width=True)
            with c2:
                st.markdown('<div class="sv-glass px-3 py-2 mb-2 text-sm font-bold" style="color:var(--sv-text);">Grad-CAM Heatmap</div>', unsafe_allow_html=True)
                st.image(res["colored_heatmap"], caption="Warmer colors indicate stronger logit sensitivity.", use_container_width=True)
            with c3:
                st.markdown('<div class="sv-glass px-3 py-2 mb-2 text-sm font-bold" style="color:var(--sv-text);">Overlay Visualization</div>', unsafe_allow_html=True)
                st.image(res["overlay_image"], caption=f"Overlay opacity: {alpha:.2f} over original image.", use_container_width=True)
            st.caption(res["interpretation_note"])
        except Exception as exc:
            logger.exception("Grad-CAM failed")
            st.error(f"Unable to compute Grad-CAM: {exc}")


render()
