"""Reusable visual components for the Streamlit dashboard."""

from pathlib import Path
from typing import Iterable

import plotly.graph_objects as go
import streamlit as st


THEME_CSS_PATH = Path(__file__).with_name("theme.css")


def apply_theme() -> None:
    """Load the project-wide dark enterprise theme."""
    css = THEME_CSS_PATH.read_text(encoding="utf-8")
    st.markdown(css, unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render consistent page heading hierarchy."""
    if eyebrow.strip():
        st.markdown(f"<div class='page-eyebrow'>{eyebrow}</div>", unsafe_allow_html=True)
    st.markdown(f"<div class='page-title'>{title}</div>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='page-subtitle'>{subtitle}</div>",
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, accent: str = "#31d7ff") -> None:
    """Render one professional compact KPI card."""
    st.markdown(
        f"<div class='metric-card'><div class='label'>{label}</div>"
        f"<div class='value'>{value}</div>"
        f"<div class='accent' style='background:{accent}'></div></div>",
        unsafe_allow_html=True,
    )


def verdict_color(verdict: str) -> str:
    """Map a textual verdict to a dashboard color."""
    normalized = verdict.lower()
    if "very high" in normalized or "critical" in normalized:
        return "#ff5570"
    if "high" in normalized:
        return "#ff9e64"
    if "moderate" in normalized:
        return "#f6c85f"
    if "lower" in normalized:
        return "#42d392"
    return "#91a4b7"


def risk_gauge(score: int) -> go.Figure:
    """Create a safe 0–100 risk gauge."""
    normalized_score = max(0, min(100, int(score)))
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=normalized_score,
            number={"font": {"color": "#edf6ff", "size": 38}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#91a4b7"},
                "bar": {"color": verdict_color_from_score(normalized_score)},
                "bgcolor": "#091725",
                "bordercolor": "#1b3553",
                "steps": [
                    {"range": [0, 29], "color": "#173b32"},
                    {"range": [30, 59], "color": "#4a4025"},
                    {"range": [60, 79], "color": "#4b3325"},
                    {"range": [80, 100], "color": "#4b2532"},
                ],
            },
        )
    )
    figure.update_layout(
        height=260,
        margin={"l": 35, "r": 35, "t": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#edf6ff"},
    )
    return figure


def verdict_color_from_score(score: int) -> str:
    """Map a score to one of the four risk colors."""
    if score >= 80:
        return "#ff5570"
    if score >= 60:
        return "#ff9e64"
    if score >= 30:
        return "#f6c85f"
    return "#42d392"


def status_pill(label: str, status: str) -> str:
    """Return a styled status-pill HTML fragment."""
    normalized = status.lower()
    css_class = "status-good"
    if "unavailable" in normalized or "fallback" in normalized:
        css_class = "status-warn"
    if "failed" in normalized:
        css_class = "status-danger"
    return (
        f"<span class='status-pill {css_class}'>{label}: {status}</span>"
    )
