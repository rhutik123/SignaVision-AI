"""Reusable Tailwind glassmorphism UI components and cached resource helpers."""

from __future__ import annotations

import html
import io
import logging
from datetime import datetime
from typing import Any

import numpy as np
import streamlit as st
from PIL import Image

from config.settings import get_settings
from src.data.class_metadata import get_all_class_metadata
from src.database.history_db import PredictionHistoryDB
from src.prediction.image_validator import validate_and_to_rgb_uint8
from src.prediction.model_metadata import ModelMetadata
from src.prediction.predictor import TrafficSignPredictor
from src.ui.styles import get_active_theme
from src.ui.theme import get_theme_tokens

logger = logging.getLogger(__name__)

_KPI_ICONS: dict[str, str] = {
    "cpu": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "layers": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "target": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "activity": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "check": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
}


@st.cache_resource(show_spinner=False)
def get_history_db() -> PredictionHistoryDB:
    """Return a cached SQLite PredictionHistoryDB instance."""
    return PredictionHistoryDB()


@st.cache_resource(show_spinner=False)
def get_cached_predictor() -> tuple[TrafficSignPredictor | None, str | None]:
    """Load TrafficSignPredictor once if genuine trained weights exist."""
    settings = get_settings()
    meta = ModelMetadata(settings).load()
    if not meta.get("model_file_available", False):
        return None, "Model training pending: saved CNN weights were not found."
    if not meta.get("is_trained", False):
        return None, (
            "Model file exists but genuine training metadata/history is missing; "
            "refusing to run unverified weights."
        )
    try:
        predictor = TrafficSignPredictor(settings=settings)
        predictor.load_model()
        return predictor, None
    except Exception as exc:
        logger.exception("Failed to load TrafficSignPredictor")
        return None, f"Unable to load trained model: {type(exc).__name__}"


@st.cache_data(show_spinner=False)
def get_cached_class_metadata() -> list[dict[str, Any]]:
    """Return cached 43-class GTSRB metadata."""
    return get_all_class_metadata()


def format_local_timestamp(iso_ts: str) -> str:
    """Format stored UTC ISO timestamp into a readable local date/time string."""
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        local_dt = dt.astimezone()
        return local_dt.strftime("%d %b %Y, %I:%M %p")
    except Exception:
        return iso_ts


def render_page_header(
    title: str,
    subtitle: str,
    badge_text: str | None = None,
    badge_variant: str = "info",
    eyebrow: str = "SIGNAVISION AI · RESEARCH PLATFORM",
) -> None:
    """Render a Tailwind glassmorphism top page header bar."""
    pill_html = ""
    if badge_text:
        pill_html = (
            f'<span class="sv-pill sv-pill-{html.escape(badge_variant)}">'
            f"{html.escape(badge_text)}</span>"
        )

    header_html = (
        f'<div class="sv-glass p-5 mb-6 flex flex-wrap items-end justify-between gap-4">'
        f'<div class="min-w-0">'
        f'<div class="sv-eyebrow">{html.escape(eyebrow)}</div>'
        f'<h1 class="text-2xl font-bold tracking-tight m-0 mb-1" style="color:var(--sv-text);">{html.escape(title)}</h1>'
        f'<p class="text-sm m-0" style="color:var(--sv-text-sec);">{html.escape(subtitle)}</p>'
        f'</div>'
        f'<div class="shrink-0">{pill_html}</div>'
        f'</div>'
    )
    st.markdown(header_html, unsafe_allow_html=True)


def render_metric_card(
    label: str,
    value: str,
    help_text: str | None = None,
    icon: str = "activity",
    accent: str = "primary",
) -> None:
    """Render a Tailwind glass KPI card with icon chip and tabular-nums value."""
    t = get_theme_tokens(get_active_theme())
    accent_map = {
        "primary": (t["primary"], t["ok_bg"]),
        "secondary": (t["secondary"], t["info_bg"]),
        "highlight": (t["highlight"], t["warn_bg"]),
        "neutral": (t["text_sec"], t["elevated"]),
    }
    fg, bg = accent_map.get(accent, accent_map["primary"])
    svg = _KPI_ICONS.get(icon, _KPI_ICONS["activity"])
    sub = (
        f'<div class="text-xs mt-1.5" style="color:var(--sv-text-sec);">{html.escape(help_text)}</div>'
        if help_text
        else ""
    )
    html_card = (
        f'<div class="sv-glass sv-glass-hover p-4 mb-3 min-h-[136px] flex flex-col justify-between">'
        f'<div class="flex items-center justify-between gap-2 mb-2">'
        f'<span class="sv-kpi-label">{html.escape(label)}</span>'
        f'<span class="sv-icon-chip" style="background:{bg};color:{fg};">{svg}</span>'
        f'</div>'
        f'<div>'
        f'<div class="sv-kpi-value" style="word-break:break-word;">{html.escape(value)}</div>'
        f'{sub}'
        f'</div>'
        f'</div>'
    )
    st.markdown(html_card, unsafe_allow_html=True)


def render_model_unavailable_banner(reason: str | None = None) -> None:
    """Display an honest empty-state notice when trained weights are absent."""
    msg = reason or "Model training pending: genuine Stage 2 CNN weights are not available yet."
    st.warning(
        f"{msg} Complete Stage 2 dataset preparation and CNN training "
        "(`scripts/train_model.py`) to enable live classification and Grad-CAM."
    )


def decode_uploaded_image(uploaded_file: Any) -> np.ndarray:
    """Validate uploaded file size and decode safely to RGB uint8 ndarray."""
    settings = get_settings()
    raw_bytes = uploaded_file.getvalue()
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if not raw_bytes:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if len(raw_bytes) > max_bytes:
        raise ValueError(
            f"File exceeds {settings.max_upload_size_mb} MB limit."
        )
    try:
        pil_img = Image.open(io.BytesIO(raw_bytes))
        pil_img.load()
    except Exception as exc:
        raise ValueError("Uploaded file is not a valid readable image.") from exc
    return validate_and_to_rgb_uint8(pil_img)
