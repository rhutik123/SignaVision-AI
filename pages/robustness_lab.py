"""Page 5: Robustness Testing Lab for SignaVision AI."""

from __future__ import annotations

import logging

import pandas as pd
import plotly.express as px
import streamlit as st

from src.reporting.pdf_exporter import generate_robustness_report
from src.robustness.robustness_tester import (
    DEFAULT_PERTURBATION_CONFIGS,
    PerturbationConfig,
    RobustnessTester,
)
from src.ui.components import (
    decode_uploaded_image,
    get_cached_predictor,
    render_metric_card,
    render_model_unavailable_banner,
    render_page_header,
)
from src.ui.styles import get_active_theme
from src.ui.theme import apply_plotly_theme, get_theme_tokens

logger = logging.getLogger(__name__)


def render() -> None:
    """Render the Robustness Testing Lab page."""
    theme_mode = get_active_theme()
    t = get_theme_tokens(theme_mode)
    predictor, load_err = get_cached_predictor()
    tester = RobustnessTester()

    render_page_header(
        title="Robustness Testing Lab",
        subtitle="Preview controlled visual perturbations and evaluate prediction consistency against baseline.",
        badge_text="Inference + Preview Ready" if predictor else "Visual Preview Only",
        badge_variant="ok" if predictor else "warn",
        eyebrow="SIGNAVISION AI · STABILITY LAB",
    )

    st.info(
        "Prediction consistency measures whether the model outputs the same class across "
        "visual perturbations. Consistency is not equivalent to classification accuracy, "
        "which requires ground-truth labels on a labeled test set."
    )

    if predictor is None:
        render_model_unavailable_banner(load_err)

    uploaded = st.file_uploader(
        "Upload Image for Robustness Experiment",
        type=["jpg", "jpeg", "png"],
        key="robustness_uploader",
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
            "to preview perturbations and run robustness checks.</div>",
            unsafe_allow_html=True,
        )
        return

    st.subheader("Single Transformation Preview")
    ctrl_col1, ctrl_col2 = st.columns([1, 1.5], gap="medium")
    with ctrl_col1:
        t_choice = st.selectbox(
            "Transformation",
            ["Brightness", "Contrast", "Gaussian Blur", "Gaussian Noise", "Small Rotation"],
        )

    with ctrl_col2:
        if t_choice == "Brightness":
            delta = st.slider("Brightness Delta", -80, 80, 30, step=5)
            cfg = PerturbationConfig(f"Brightness ({delta:+d})", "brightness", {"delta": float(delta)})
        elif t_choice == "Contrast":
            factor = st.slider("Contrast Factor", 0.4, 1.8, 1.3, step=0.1)
            cfg = PerturbationConfig(f"Contrast ({factor:.1f}x)", "contrast", {"factor": float(factor)})
        elif t_choice == "Gaussian Blur":
            k = st.slider("Kernel Size (odd)", 3, 11, 5, step=2)
            cfg = PerturbationConfig(f"Gaussian Blur (k={k})", "gaussian_blur", {"kernel_size": int(k)})
        elif t_choice == "Gaussian Noise":
            std = st.slider("Noise Std Dev", 2, 35, 12, step=2)
            cfg = PerturbationConfig(f"Gaussian Noise (std={std})", "gaussian_noise", {"std": float(std)})
        else:
            angle = st.slider("Rotation Angle (deg)", -15, 15, 10, step=1)
            cfg = PerturbationConfig(f"Rotation ({angle:+d} deg)", "rotation", {"angle_deg": float(angle)})

    transformed_preview = tester.apply_transform(rgb_img, cfg.transform, cfg.params, seed=42)
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.markdown('<div class="sv-glass px-3 py-2 mb-2 text-sm font-bold" style="color:var(--sv-text);">Original Specimen</div>', unsafe_allow_html=True)
        st.image(rgb_img, use_container_width=True)
    with c2:
        st.markdown(f'<div class="sv-glass px-3 py-2 mb-2 text-sm font-bold" style="color:var(--sv-text);">Transformed ({cfg.name})</div>', unsafe_allow_html=True)
        st.image(transformed_preview, use_container_width=True)

    st.subheader("Multi-Transformation Experiment")
    run_suite = st.checkbox("Run full default perturbation suite (8 transformations)", value=True)
    if st.button("Run Robustness Experiment", type="primary", disabled=(predictor is None)):
        try:
            configs = list(DEFAULT_PERTURBATION_CONFIGS) if run_suite else [cfg]
            with st.spinner("Running robustness experiment..."):
                exp = tester.run_experiment(rgb_img, predictor, configs=configs, seed=42)
            st.session_state["last_robustness_exp"] = exp
        except Exception as exc:
            logger.exception("Robustness experiment failed")
            st.error(f"Experiment failed: {exc}")

    exp = st.session_state.get("last_robustness_exp")
    if exp and predictor is not None:
        base = exp["baseline"]
        summary = exp["summary"]

        m1, m2, m3 = st.columns(3)
        with m1:
            render_metric_card("Baseline Prediction", f"{base['predicted_class_name']}", f"Class ID {base['predicted_class_id']}", icon="layers", accent="primary")
        with m2:
            render_metric_card("Baseline Confidence", f"{base['confidence'] * 100:.2f}%", "Unperturbed input", icon="target", accent="highlight")
        with m3:
            render_metric_card(
                "Consistency Rate",
                f"{summary['consistency_rate'] * 100:.1f}%",
                f"{summary['consistent_count']}/{summary['total_perturbations']} unchanged",
                icon="check",
                accent="secondary",
            )

        rows = [
            {
                "Perturbation": r["name"],
                "Predicted Sign": r["predicted_class_name"],
                "Confidence (%)": round(r["confidence"] * 100.0, 2),
                "Delta (%)": round(r["confidence_delta"] * 100.0, 2),
                "Changed": "Yes" if r["prediction_changed"] else "No",
            }
            for r in exp["results"]
        ]
        df_res = pd.DataFrame(rows)
        st.dataframe(df_res, use_container_width=True, hide_index=True)

        fig = px.bar(
            df_res,
            x="Perturbation",
            y="Confidence (%)",
            color="Changed",
            title="Model Confidence Across Perturbations",
            color_discrete_map={"No": t["primary"], "Yes": t["danger"]},
        )
        apply_plotly_theme(fig, height=340, theme_mode=theme_mode)
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        try:
            pdf_bytes = generate_robustness_report(exp)
            st.download_button(
                "Download Robustness PDF Report",
                data=pdf_bytes,
                file_name="signavision_robustness_report.pdf",
                mime="application/pdf",
            )
        except Exception:
            logger.exception("Robustness PDF generation failed")


render()
