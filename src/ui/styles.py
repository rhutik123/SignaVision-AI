"""Tailwind CSS loader and dual-theme CSS variable injector for SignaVision AI."""

from __future__ import annotations

import streamlit as st

from config.settings import PROJECT_ROOT
from src.ui.theme import get_theme_tokens


def get_active_theme() -> str:
    """Return active theme ('dark' or 'light'), persisting across reruns and refreshes."""
    qp_theme = st.query_params.get("theme")
    if "sv_theme" not in st.session_state:
        st.session_state["sv_theme"] = qp_theme if qp_theme in ("dark", "light") else "dark"
    elif qp_theme in ("dark", "light") and qp_theme != st.session_state["sv_theme"]:
        # Sync URL query param if user toggled in session
        st.query_params["theme"] = st.session_state["sv_theme"]
    return str(st.session_state["sv_theme"])


def set_active_theme(mode: str) -> None:
    """Persist selected theme ('dark' or 'light') in session state and URL query params."""
    normalized = "light" if mode == "light" else "dark"
    st.session_state["sv_theme"] = normalized
    st.query_params["theme"] = normalized


def inject_global_styles(theme_mode: str | None = None) -> str:
    """Inject theme CSS variables and locally compiled Tailwind CSS into Streamlit."""
    mode = theme_mode or get_active_theme()
    t = get_theme_tokens(mode)

    root_vars = f"""
    :root {{
        --sv-bg: {t['bg']};
        --sv-bg-sec: {t['bg_sec']};
        --sv-sidebar: {t['sidebar']};
        --sv-glass: {t['glass']};
        --sv-elevated: {t['elevated']};
        --sv-primary: {t['primary']};
        --sv-primary-fg: {t['primary_fg']};
        --sv-secondary: {t['secondary']};
        --sv-highlight: {t['highlight']};
        --sv-text: {t['text']};
        --sv-text-sec: {t['text_sec']};
        --sv-muted: {t['muted']};
        --sv-border: {t['border']};
        --sv-border-strong: {t['border_strong']};
        --sv-inner-highlight: {t['inner_highlight']};
        --sv-danger: {t['danger']};
        --sv-shadow: {t['shadow']};
        --sv-shadow-hover: {t['shadow_hover']};
        --sv-aurora: {t['aurora']};
        --sv-pattern: {t['pattern']};
        --sv-ok-bg: {t['ok_bg']};
        --sv-ok-text: {t['ok_text']};
        --sv-ok-border: {t['ok_border']};
        --sv-warn-bg: {t['warn_bg']};
        --sv-warn-text: {t['warn_text']};
        --sv-warn-border: {t['warn_border']};
        --sv-info-bg: {t['info_bg']};
        --sv-info-text: {t['info_text']};
        --sv-info-border: {t['info_border']};
    }}
    """

    compiled_path = PROJECT_ROOT / "assets" / "styles" / "tailwind.compiled.css"
    compiled_css = compiled_path.read_text(encoding="utf-8") if compiled_path.is_file() else ""
    st.markdown(f"<style>{root_vars}\n{compiled_css}</style>", unsafe_allow_html=True)
    return mode
