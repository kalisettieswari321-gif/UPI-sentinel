"""UPI Sentinel - professional Streamlit frontend."""

from base64 import b64encode
from pathlib import Path

import streamlit as st

from src.ui.components import apply_theme
from src.ui.pages import (
    render_dashboard,
    render_investigate,
    render_model_performance,
    render_reports,
    render_settings,
)
from src.ui.state import initialize_state, render_sidebar


st.set_page_config(
    page_title="UPI Sentinel",
    page_icon="shield",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()
initialize_state()
selected_page = render_sidebar()
logo_path = Path("assets/upi-sentinel-logo.svg")

PAGE_RENDERERS = {
    "Dashboard": render_dashboard,
    "Investigate": render_investigate,
    "Reports": render_reports,
    "Model Performance": render_model_performance,
    "Settings": render_settings,
}

with st.container(key="page-content"):
    if logo_path.is_file():
        logo_uri = "data:image/svg+xml;base64," + b64encode(
            logo_path.read_bytes()
        ).decode("ascii")
        st.markdown(
            "<div class='app-header'>"
            f"<img src='{logo_uri}' alt='UPI Sentinel logo'/>"
            "<div><div class='app-header-title'>UPI Sentinel</div>"
            "<div class='app-header-tag'>AI-Powered UPI Fraud Detection</div></div>"
            "</div>",
            unsafe_allow_html=True,
        )
    PAGE_RENDERERS[selected_page]()
