"""Dual-theme tokens (Midnight Aurora Dark & Soft Frost Light) and Plotly theme."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

def _build_pattern_url(stroke_a: str, stroke_b: str, op_a: float, op_b: float) -> str:
    """Build a lightweight inline SVG data URI with subtle diagonal & wavy lines."""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="600" height="600" viewBox="0 0 600 600" fill="none">'
        f'<line x1="-50" y1="150" x2="250" y2="-50" stroke="{stroke_a}" stroke-opacity="{op_a}" stroke-width="1"/>'
        f'<line x1="150" y1="650" x2="650" y2="150" stroke="{stroke_a}" stroke-opacity="{op_a}" stroke-width="1"/>'
        f'<line x1="-50" y1="480" x2="480" y2="-50" stroke="{stroke_a}" stroke-opacity="{op_a}" stroke-width="1"/>'
        f'<path d="M-40 260 Q 180 180, 340 290 T 640 240" stroke="{stroke_b}" stroke-opacity="{op_b}" stroke-width="1.2" fill="none"/>'
        f'<path d="M-40 490 Q 160 410, 360 510 T 640 460" stroke="{stroke_b}" stroke-opacity="{op_b}" stroke-width="1.2" fill="none"/>'
        f'</svg>'
    )
    return f'url("data:image/svg+xml,{quote(svg)}")'


DARK_THEME = {
    "name": "dark",
    "label": "Midnight Aurora",
    "bg": "#0B1220",
    "bg_sec": "#111B2E",
    "sidebar": "rgba(17, 27, 46, 0.84)",
    "glass": "rgba(30, 41, 59, 0.58)",
    "elevated": "rgba(51, 65, 85, 0.56)",
    "primary": "#5EEAD4",
    "primary_fg": "#082F2C",
    "secondary": "#A78BFA",
    "highlight": "#F5C878",
    "text": "#F1F5F9",
    "text_sec": "#BAC7D5",
    "muted": "#8FA1B5",
    "border": "rgba(148, 163, 184, 0.22)",
    "border_strong": "rgba(148, 163, 184, 0.38)",
    "inner_highlight": "rgba(255, 255, 255, 0.07)",
    "danger": "#FCA5A5",
    "shadow": "0 8px 32px rgba(2, 6, 23, 0.36)",
    "shadow_hover": "0 12px 36px rgba(2, 6, 23, 0.48)",
    "aurora": (
        "radial-gradient(at 12% 8%, rgba(94, 234, 212, 0.08) 0px, transparent 48%), "
        "radial-gradient(at 88% 12%, rgba(167, 139, 250, 0.07) 0px, transparent 45%)"
    ),
    "pattern": _build_pattern_url("#5EEAD4", "#94A3B8", 0.055, 0.05),
    "ok_bg": "rgba(94, 234, 212, 0.14)",
    "ok_text": "#99F6E4",
    "ok_border": "rgba(94, 234, 212, 0.35)",
    "warn_bg": "rgba(245, 200, 120, 0.14)",
    "warn_text": "#FDE68A",
    "warn_border": "rgba(245, 200, 120, 0.35)",
    "info_bg": "rgba(167, 139, 250, 0.14)",
    "info_text": "#DDD6FE",
    "info_border": "rgba(167, 139, 250, 0.35)",
    "grid": "rgba(148, 163, 184, 0.14)",
}

LIGHT_THEME = {
    "name": "light",
    "label": "Soft Frost",
    "bg": "#E5ECE8",
    "bg_sec": "#DFE8E3",
    "sidebar": "#DCE7E1",
    "glass": "rgba(247, 250, 248, 0.88)",
    "elevated": "rgba(250, 252, 250, 0.94)",
    "primary": "#08796F",
    "primary_fg": "#F5F8F6",
    "secondary": "#7451A8",
    "highlight": "#B97B1E",
    "text": "#20332D",
    "text_sec": "#465D53",
    "muted": "#63786D",
    "border": "#B8CAC0",
    "border_strong": "#8FA69A",
    "inner_highlight": "rgba(255, 255, 255, 0.72)",
    "danger": "#B91C1C",
    "shadow": "0 8px 28px rgba(32, 51, 45, 0.07)",
    "shadow_hover": "0 12px 32px rgba(32, 51, 45, 0.12)",
    "aurora": (
        "radial-gradient(at 10% 8%, rgba(8, 121, 111, 0.06) 0px, transparent 50%), "
        "radial-gradient(at 88% 12%, rgba(116, 81, 168, 0.05) 0px, transparent 46%)"
    ),
    "pattern": _build_pattern_url("#465D53", "#63786D", 0.055, 0.05),
    "ok_bg": "rgba(8, 121, 111, 0.13)",
    "ok_text": "#065F57",
    "ok_border": "rgba(8, 121, 111, 0.34)",
    "warn_bg": "rgba(185, 123, 30, 0.14)",
    "warn_text": "#8A530B",
    "warn_border": "rgba(185, 123, 30, 0.36)",
    "info_bg": "rgba(116, 81, 168, 0.12)",
    "info_text": "#563885",
    "info_border": "rgba(116, 81, 168, 0.32)",
    "grid": "rgba(99, 120, 109, 0.20)",
}

# Backwards-compatible alias for tests/imports
THEME_COLORS = {
    "primary": DARK_THEME["primary"],
    "secondary": DARK_THEME["secondary"],
    "highlight": DARK_THEME["highlight"],
    "background": DARK_THEME["bg"],
    "surface": DARK_THEME["bg_sec"],
    "text": DARK_THEME["text"],
    "text_secondary": DARK_THEME["text_sec"],
    "muted": DARK_THEME["muted"],
    "danger": DARK_THEME["danger"],
}


def get_theme_tokens(theme_mode: str = "dark") -> dict[str, str]:
    """Return the token dictionary for 'dark' (Midnight Aurora) or 'light' (Soft Frost)."""
    return LIGHT_THEME if theme_mode == "light" else DARK_THEME


def apply_plotly_theme(
    fig: Any,
    height: int = 360,
    theme_mode: str = "dark",
) -> Any:
    """Apply active Midnight Aurora or Soft Frost styling to a Plotly figure."""
    t = get_theme_tokens(theme_mode)
    fig.update_layout(
        template="plotly_white" if theme_mode == "light" else "plotly_dark",
        height=height,
        margin=dict(l=28, r=22, t=54, b=36),
        font=dict(color=t["text"], size=12),
        title=dict(font=dict(color=t["text"], size=14), x=0.0, xanchor="left"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(
            bgcolor=t["bg_sec"],
            bordercolor=t["primary"],
            font=dict(color=t["text"], size=12),
        ),
        legend=dict(
            title=dict(text=""),
            orientation="h",
            yanchor="top",
            y=-0.20,
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=t["text_sec"], size=11),
        ),
        coloraxis_colorbar=dict(
            tickfont=dict(color=t["text_sec"]),
            title=dict(font=dict(color=t["text_sec"])),
        ),
        xaxis=dict(
            gridcolor=t["grid"],
            zerolinecolor=t["border"],
            tickfont=dict(color=t["text_sec"]),
            title_font=dict(color=t["text_sec"]),
        ),
        yaxis=dict(
            gridcolor=t["grid"],
            zerolinecolor=t["border"],
            tickfont=dict(color=t["text_sec"]),
            title_font=dict(color=t["text_sec"]),
        ),
    )
    return fig
