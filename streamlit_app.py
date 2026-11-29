"""Streamlit entry point. Run with: streamlit run streamlit_app.py."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from forgeai.ui.api_client import APIError, ForgeAIAPI
from forgeai.ui.chat_page import default_agent_root, render_chat_page
from forgeai.ui.factory_page import render_factory_page

st.set_page_config(
    page_title="ForgeAI",
    page_icon="⚒️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1180px; padding-top: 2rem; padding-bottom: 3rem;}
    [data-testid="stMetric"] {
        background: rgba(96, 165, 250, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 1rem;
        border-radius: 0.75rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("⚒️ ForgeAI")
    st.caption("Grounded agents, evaluated before they reach users.")
    page = st.radio("Workspace", ["Agent Factory", "Agent Chat"], label_visibility="collapsed")
    st.divider()
    api_url = st.text_input(
        "FastAPI URL",
        value=st.session_state.get("forgeai_api_url", "http://127.0.0.1:8000"),
        help="Base URL of the ForgeAI FastAPI service.",
    )
    st.session_state["forgeai_api_url"] = api_url
    agent_root = st.text_input(
        "Generated agents directory",
        value=st.session_state.get("forgeai_agent_root", str(default_agent_root())),
        help="This should match FORGEAI_API_DATA_DIR used by the API.",
    )
    st.session_state["forgeai_agent_root"] = agent_root

if not api_url.strip():
    st.error("Enter the base URL for the FastAPI backend.")
    st.stop()

try:
    api = ForgeAIAPI(api_url)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

try:
    api.health()
except APIError as exc:
    st.error(f"Backend unavailable: {exc}")
    st.info("Start the API with `uvicorn forgeai.api:app --reload`.")
    api.close()
    st.stop()

try:
    if page == "Agent Factory":
        render_factory_page(api)
    else:
        render_chat_page(api, Path(agent_root))
finally:
    api.close()
