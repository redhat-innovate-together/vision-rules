"""Main application file for the PDF Flyers Parser."""

import logging
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from src.model_discovery import discover_models
from dotenv import load_dotenv


def load_environment_variables() -> None:
    """Load environment variables from .env file if it exists."""
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)


def init_session_state() -> None:
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "available_models" not in st.session_state:
        st.session_state["available_models"] = {}
    if "selected_provider" not in st.session_state:
        st.session_state["selected_provider"] = None
    if "selected_model" not in st.session_state:
        st.session_state["selected_model"] = None
    if "selected_host" not in st.session_state:
        st.session_state["selected_host"] = None
    if "debug_mode" not in st.session_state:
        st.session_state["debug_mode"] = False
    if "api_key" not in st.session_state:
        st.session_state["api_key"] = "N/A"
    if "max_tokens" not in st.session_state:
        st.session_state["max_tokens"] = 8192
    if "selected_language" not in st.session_state:
        st.session_state["selected_language"] = "cz"
    if "custom_prompts" not in st.session_state:
        st.session_state["custom_prompts"] = {}


@st.cache_data(show_spinner=False)
def get_available_models(enable_local_scan: Optional[bool] = None) -> dict[str, Any]:
    return discover_models(verbose=False, enable_local_scan=enable_local_scan)


def main():
    # Load environment variables first
    load_environment_variables()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )

    st.set_page_config(page_title="Receipts Analyzer", page_icon="🤖", layout="wide")
    init_session_state()

    chat_page = st.Page(
        "src/ui_chat.py", title="Chat", icon=":material/chat:", default=True
    )
    config_page = st.Page(
        "src/ui_configuration.py", title="Settings", icon=":material/settings:"
    )
    prompts_page = st.Page(
        "src/ui_prompts.py", title="Prompts", icon=":material/prompt_suggestion:"
    )

    pg = st.navigation([chat_page, config_page, prompts_page], position="top")
    pg.run()


if __name__ == "__main__":
    main()
