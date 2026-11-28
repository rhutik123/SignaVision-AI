"""Centralized Streamlit navigation configuration for SignaVision AI."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PageSpec:
    """Descriptor for a SignaVision AI application page."""

    path: str
    title: str
    url_path: str
    section: str
    icon: str


APP_PAGES: tuple[PageSpec, ...] = (
    PageSpec("pages/overview.py", "Overview Dashboard", "overview", "Platform", ":material/dashboard:"),
    PageSpec("pages/recognition.py", "Sign Recognition", "recognition", "Inference & XAI", ":material/traffic:"),
    PageSpec("pages/explainable_ai.py", "Explainable AI", "explainable-ai", "Inference & XAI", ":material/visibility:"),
    PageSpec("pages/performance_lab.py", "Model Performance Lab", "performance-lab", "Analytics & Testing", ":material/analytics:"),
    PageSpec("pages/robustness_lab.py", "Robustness Testing Lab", "robustness-lab", "Analytics & Testing", ":material/science:"),
    PageSpec("pages/prediction_history.py", "Prediction History", "prediction-history", "Data & Knowledge", ":material/history:"),
    PageSpec("pages/sign_library.py", "Traffic Sign Library", "sign-library", "Data & Knowledge", ":material/menu_book:"),
    PageSpec("pages/about.py", "About & Research", "about", "Documentation", ":material/info:"),
)
