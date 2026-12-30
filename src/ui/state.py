"""Session-state helpers for Streamlit navigation and history."""

from typing import Any
from base64 import b64encode
from pathlib import Path

import streamlit as st
from datetime import datetime, timezone


NAVIGATION_ITEMS = [
    "Dashboard",
    "Investigate",
    "Reports",
    "Model Performance",
    "Settings",
]


def initialize_state() -> None:
    """Initialize navigation and investigation history once per session."""
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Dashboard"
    if "investigations" not in st.session_state:
        st.session_state.investigations = []
    if "selected_investigation" not in st.session_state:
        st.session_state.selected_investigation = None


def render_sidebar() -> str:
    """Render persistent professional navigation and return the selected page."""
    with st.sidebar:
        logo_path = Path("assets/upi-sentinel-logo.svg")
        if logo_path.is_file():
            logo_uri = "data:image/svg+xml;base64," + b64encode(
                logo_path.read_bytes()
            ).decode("ascii")
            brand_logo = f"<img src='{logo_uri}' alt='UPI Sentinel shield logo'/>"
        else:
            brand_logo = "<span style='font-size:44px'>🛡️</span>"
        st.markdown(
            "<div class='brand-shell'>"
            f"{brand_logo}"
            "<div><div class='brand-name'>UPI Sentinel</div>"
            "<div class='brand-tagline'>AI-Powered UPI<br/>Fraud Detection</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        navigation_options = [
            "◫  Dashboard",
            "⌕  Investigate",
            "▧  Reports",
            "▣  Model Performance",
            "⚙  Settings",
        ]
        active_page = str(
            st.session_state.get("active_page", "Dashboard")
        )
        active_index = (
            NAVIGATION_ITEMS.index(active_page)
            if active_page in NAVIGATION_ITEMS
            else 0
        )
        active_option = navigation_options[active_index]
        selected = st.radio(
            "Navigation",
            navigation_options,
            index=navigation_options.index(active_option),
            label_visibility="collapsed",
        )
        selected_index = navigation_options.index(selected)
        st.session_state.active_page = NAVIGATION_ITEMS[selected_index]
        st.markdown(
            "<div class='sidebar-status'>"
            "<div class='engine-status'>✓ Investigation Engine Ready</div>"
            "</div>",
            unsafe_allow_html=True,
        )
    return st.session_state.active_page


def add_investigation(result: Any) -> dict[str, Any]:
    """Store a Pydantic result in session state and return a dict copy."""
    result_dict = (
        result.model_dump(mode="json")
        if hasattr(result, "model_dump")
        else dict(result)
    )
    result_dict.setdefault(
        "created_at",
        datetime.now(timezone.utc).isoformat(),
    )
    st.session_state.investigations.insert(0, result_dict)
    st.session_state.selected_investigation = result_dict
    return result_dict
