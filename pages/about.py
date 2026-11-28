"""Page 8: About & Research Information for SignaVision AI."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_metric_card, render_page_header


def render() -> None:
    """Render the academic About & Research Information page."""
    render_page_header(
        title="SignaVision AI — Intelligent Traffic Sign Recognition and Analysis System",
        subtitle="Master of Science in Information Technology (MSc IT) · Academic Year 2026–2027",
        badge_text="GTSRB 43-Class Research Platform",
        badge_variant="info",
        eyebrow="SIGNAVISION AI · ACADEMIC DOCUMENTATION",
    )

    st.subheader("About the Project")
    st.markdown(
        "SignaVision AI is a modular, CPU-compatible deep learning platform developed as an "
        "academic Master of Science in Information Technology (MSc IT) project. It classifies "
        "uploaded traffic sign images across all 43 classes of the German Traffic Sign Recognition "
        "Benchmark (GTSRB) and pairs predictions with Grad-CAM visual attribution, perturbation "
        "robustness testing, SQLite prediction history, and structured ReportLab PDF exports."
    )

    c1, c2 = st.columns(2, gap="large")
    with c1:
        obj_html = (
            '<div class="sv-glass p-5 mb-4">'
            '<div class="text-base font-bold mb-2" style="color:var(--sv-text);">Project Objectives</div>'
            '<ul class="text-sm leading-relaxed pl-4 m-0" style="color:var(--sv-text-sec);">'
            '<li>Train a lightweight, reproducible custom CNN from scratch on GTSRB using CPU hardware.</li>'
            '<li>Prevent physical traffic sign track leakage via group-aware 70/30 stratified splitting.</li>'
            '<li>Provide interpretable predictions with top-3 confidence scores and Grad-CAM overlays.</li>'
            '<li>Evaluate prediction stability under brightness, contrast, noise, blur, and rotation shifts.</li>'
            '<li>Deliver a glassmorphic Streamlit interface backed by SQLite and ReportLab PDF reporting.</li>'
            '</ul>'
            '</div>'
        )
        st.markdown(obj_html, unsafe_allow_html=True)

    with c2:
        feat_html = (
            '<div class="sv-glass p-5 mb-4">'
            '<div class="text-base font-bold mb-2" style="color:var(--sv-text);">Key Features</div>'
            '<ul class="text-sm leading-relaxed pl-4 m-0" style="color:var(--sv-text-sec);">'
            '<li><strong style="color:var(--sv-text);">Overview Dashboard:</strong> Model status, evaluation KPIs, and formatted prediction activity.</li>'
            '<li><strong style="color:var(--sv-text);">Sign Recognition:</strong> Validated JPG/JPEG/PNG upload with top-3 probabilities and PDF export.</li>'
            '<li><strong style="color:var(--sv-text);">Explainable AI:</strong> Pre-Softmax logit Grad-CAM targeting <code style="color:var(--sv-primary);">last_conv</code>.</li>'
            '<li><strong style="color:var(--sv-text);">Model Performance Lab:</strong> Interactive training curves, confusion matrix, and per-class F1.</li>'
            '<li><strong style="color:var(--sv-text);">Robustness Lab &amp; Library:</strong> 5-perturbation stability testing and 43-class sign reference.</li>'
            '</ul>'
            '</div>'
        )
        st.markdown(feat_html, unsafe_allow_html=True)

    st.subheader("Technology Stack")
    t1, t2, t3, t4 = st.columns(4)
    with t1:
        render_metric_card("Runtime", "Python 3.12", "Isolated .venv", icon="cpu", accent="primary")
    with t2:
        render_metric_card("Deep Learning", "TensorFlow 2.21", "CPU / tf.keras", icon="layers", accent="secondary")
    with t3:
        render_metric_card("UI & Styling", "Streamlit + Tailwind", "Plotly Charts", icon="activity", accent="highlight")
    with t4:
        render_metric_card("Storage & PDF", "SQLite + ReportLab", "OpenCV / Scikit-learn", icon="check", accent="neutral")

    c3, c4 = st.columns(2, gap="large")
    with c3:
        st.subheader("Dataset Information")
        st.markdown(
            "- **Benchmark**: German Traffic Sign Recognition Benchmark (GTSRB)\n"
            "- **Total Images**: 51,839 (39,209 training across 1,307 physical tracks + 12,630 official test)\n"
            "- **Classes**: 43 distinct traffic sign categories (`ClassId` 0–42)\n"
            "- **Preprocessing**: 64×64×3 RGB lossless PNG cache normalized to `[0.0, 1.0]`"
        )

    with c4:
        st.subheader("Model Architecture and Methodology")
        st.markdown(
            "- **Custom CNN**: 4 convolutional blocks (`16 → 32 → 64 → 128` filters, `3×3` kernels, "
            "`BatchNormalization`, `ReLU`, `MaxPooling2D`), `Flatten`, `Dense(512)`, `Dropout(0.5)`, `Dense(43, Softmax)`.\n"
            "- **Training**: Adam (`lr=0.001`), categorical cross-entropy, balanced class weights, "
            "orientation-preserving augmentation (no horizontal/vertical flips), `batch_size=16`, 40 epochs."
        )

    st.subheader("Research Paper Reference")
    st.markdown(
        "> **Primary Paper:** Assemlali, H., & Sael, N. (2024). *Traffic Sign Classification using Deep Learning "
        "Comparative Study.* Procedia Computer Science, Volume 233, pages 939–949. "
        "DOI: `10.1016/j.procs.2024.03.283`\n>\n"
        "> **Dataset Benchmark:** Stallkamp, J., Schlipsing, M., Salmen, J., & Igel, C. (2011). "
        "*The German Traffic Sign Recognition Benchmark: A Multi-class Classification Competition.* "
        "Proceedings of IJCNN 2011, pages 1453–1460."
    )
    st.caption(
        "SignaVision AI adapts the custom CNN methodology of Assemlali & Sael (2024) and credits the "
        "original authors separately for their published comparative study."
    )

    st.subheader("Project Developer")
    dev_html = (
        '<div class="sv-glass p-6 mt-2" style="border-top:3px solid var(--sv-highlight);">'
        '<div class="sv-kpi-label mb-1">MSc IT Academic Project · Academic Year 2026–2027</div>'
        '<div class="text-xl font-bold mb-0.5" style="color:var(--sv-text);">Rhutik Krushna Bhoir</div>'
        '<div class="text-sm font-semibold mb-3" style="color:var(--sv-highlight);">Master of Science in Information Technology (MSc IT) · L. D. Sonawane College, Kalyan</div>'
        '<p class="text-sm leading-relaxed mb-4" style="color:var(--sv-text-sec);">'
        'Designed and implemented SignaVision AI as an MSc IT academic project exploring reproducible '
        'CPU-based traffic sign classification on GTSRB, Grad-CAM visual attribution, perturbation '
        'robustness evaluation, SQLite prediction logging, and interactive analytics.'
        '</p>'
        '<div class="flex flex-wrap gap-6 text-sm">'
        '<span><strong style="color:var(--sv-text);">GitHub:</strong> <a href="https://github.com/rhutik123" target="_blank" style="color:var(--sv-primary);text-decoration:none;">https://github.com/rhutik123</a></span>'
        '<span><strong style="color:var(--sv-text);">Email:</strong> <a href="mailto:rhutikbhoir@gmail.com" style="color:var(--sv-primary);text-decoration:none;">rhutikbhoir@gmail.com</a></span>'
        '</div>'
        '</div>'
    )
    st.markdown(dev_html, unsafe_allow_html=True)


render()
