"""Main application file for the PDF Flyers Parser."""

import logging
from pathlib import Path
from typing import Optional
import uuid

import streamlit as st

from src.model_discovery import DiscoveryResult, discover_models
from dotenv import load_dotenv
from src.config import get_config


def load_environment_variables() -> None:
    """Load environment variables from .env file if it exists."""
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)


def init_session_state() -> None:
    """Initialize config-backed session state."""
    get_config()  # ensure created
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = f"chat-{uuid.uuid4()}"
    if "messages" not in st.session_state:
        st.session_state["messages"] = []


@st.cache_resource(show_spinner=False)
def get_available_models(enable_local_scan: Optional[bool] = None) -> DiscoveryResult:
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
