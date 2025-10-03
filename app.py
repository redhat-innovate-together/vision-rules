"""Main application entry point."""

import logging
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.core_app import init_app
from src.core_session import init_session_defaults


def main():
    """Application entry point."""
    # Load environment variables
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )

    st.set_page_config(
        page_title="Receipts Analyzer",
        page_icon="🤖",
        layout="wide"
    )

    # Initialize app-level config (models, env vars)
    init_app()

    # Initialize session state
    init_session_defaults()

    # Page navigation
    chat_page = st.Page(
        "src/page_chat.py",
        title="Chat",
        icon=":material/chat:",
        default=True
    )
    config_page = st.Page(
        "src/page_configuration.py",
        title="Settings",
        icon=":material/settings:"
    )
    prompts_page = st.Page(
        "src/page_prompts.py",
        title="Prompts",
        icon=":material/prompt_suggestion:"
    )

    pg = st.navigation([chat_page, config_page, prompts_page], position="top")
    pg.run()


if __name__ == "__main__":
    main()
