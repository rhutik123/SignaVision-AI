"""Main Streamlit entry point for SignaVision AI."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ui.navigation import APP_PAGES  # noqa: E402
from src.ui.styles import (  # noqa: E402
    get_active_theme,
    inject_global_styles,
    set_active_theme,
)

st.set_page_config(
    page_title="SignaVision AI — Traffic Sign Recognition",
    layout="wide",
    initial_sidebar_state="expanded",
)

active_theme = get_active_theme()
inject_global_styles(active_theme)

logo_path = PROJECT_ROOT / "assets" / "icons" / "signavision_logo.svg"
if logo_path.is_file():
    st.logo(str(logo_path), size="large")

grouped_pages: dict[str, list[st.Page]] = {}
for spec in APP_PAGES:
    page = st.Page(
        spec.path,
        title=spec.title,
        url_path=spec.url_path,
        icon=spec.icon,
    )
    grouped_pages.setdefault(spec.section, []).append(page)

nav = st.navigation(grouped_pages)

with st.sidebar:
    st.markdown(
        '<div style="padding-top:0.65rem;border-top:1px solid var(--sv-border);">'
        '<div class="sv-kpi-label" style="margin-bottom:0.35rem;">Documentation</div></div>',
        unsafe_allow_html=True,
    )
    st.page_link("pages/about.py", label="About & Research", icon=":material/info:")

    st.markdown(
        '<div style="margin-top:0.55rem;padding-top:0.65rem;border-top:1px solid var(--sv-border);">'
        '<div class="sv-kpi-label" style="margin-bottom:0.3rem;">Appearance Theme</div></div>',
        unsafe_allow_html=True,
    )
    is_light = active_theme == "light"
    toggled_light = st.toggle(
        "Light Mode (Soft Frost)" if is_light else "Dark Mode (Midnight Aurora)",
        value=is_light,
        key="sv_theme_toggle",
        help="Switch between Midnight Aurora (Dark) and Soft Frost (Light).",
    )
    desired_theme = "light" if toggled_light else "dark"
    if desired_theme != active_theme:
        set_active_theme(desired_theme)
        st.rerun()

    st.markdown(
        '<div style="margin-top:0.65rem;padding:0.65rem 0.2rem 0.15rem 0.2rem;border-top:1px solid var(--sv-border);font-size:0.72rem;color:var(--sv-muted);line-height:1.4;">'
        '<strong style="color:var(--sv-text-sec);">SignaVision AI</strong><br/>'
        '43-Class GTSRB CNN · Grad-CAM · Robustness<br/>'
        'MSc IT Academic Platform'
        '</div>',
        unsafe_allow_html=True,
    )

nav.run()
