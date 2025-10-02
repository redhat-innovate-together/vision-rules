"""Main application file for the PDF Flyers Parser."""

import logging
import os
import uuid
from pathlib import Path
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from src.config import get_config, sync_config
from src.model_discovery import (
    DiscoveredModel,
    DiscoveryResult,
    discover_models,
    openai_api_base_url,
)


def load_environment_variables() -> None:
    """Load environment variables from .env file if it exists."""
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)


def load_env_model_config() -> None:
    """Load VLM and reasoning model configuration from environment variables if set."""
    cfg = get_config()

    def _apply_env_model_config(
        section_prefix: str,
        provider: Optional[str],
        host: Optional[str],
        model_id: Optional[str],
        api_key_env_var: str,
    ) -> None:
        """Apply environment-driven model configuration for the given section.

        section_prefix: "vlm" or "reasoning"; determines config keys, e.g. "vlm.provider".
        provider, host, model_id: Environment-provided values to set and register.
        api_key_env_var: Name of the env var that may contain the API key.
        """
        if not (provider and host and model_id):
            return

        endpoint = f"https://{host}" if not host.startswith("http") else host
        discovered_model = DiscoveredModel(
            host=host,
            model_id=model_id,
            provider=provider,
            endpoint=endpoint,
            openai_api_base_url=openai_api_base_url(provider, endpoint),
        )

        if cfg.available_models is None:
            cfg.available_models = DiscoveryResult(models=[])

        if not cfg.available_models.find_model(provider, host, model_id):
            cfg.available_models.models.append(discovered_model)

        sync_config(f"{section_prefix}.provider", provider)
        sync_config(f"{section_prefix}.host", host)
        sync_config(f"{section_prefix}.model_id", model_id)

        # Set API key if provided
        api_key = os.getenv(api_key_env_var)
        if api_key:
            sync_config(f"{section_prefix}.params.api_key", api_key)

    # VLM configuration from env vars
    vlm_provider = os.getenv("VLM_PROVIDER")
    vlm_host = os.getenv("VLM_HOST")
    vlm_model_id = os.getenv("VLM_MODEL_ID")

    # Reasoning model configuration from env vars
    reasoning_provider = os.getenv("REASONING_PROVIDER")
    reasoning_host = os.getenv("REASONING_HOST")
    reasoning_model_id = os.getenv("REASONING_MODEL_ID")

    _apply_env_model_config(
        section_prefix="vlm",
        provider=vlm_provider,
        host=vlm_host,
        model_id=vlm_model_id,
        api_key_env_var="VLM_API_KEY",
    )

    _apply_env_model_config(
        section_prefix="reasoning",
        provider=reasoning_provider,
        host=reasoning_host,
        model_id=reasoning_model_id,
        api_key_env_var="REASONING_API_KEY",
    )


def init_session_state() -> None:
    """Initialize config-backed session state."""
    cfg = get_config()  # ensure created
    load_env_model_config()  # load model config from env vars if set

    # Load LLM_DEBUG from environment if set
    llm_debug = os.getenv("LLM_DEBUG", "").lower() in ("1", "true", "yes", "on")
    if llm_debug:
        cfg.debug_mode = True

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
