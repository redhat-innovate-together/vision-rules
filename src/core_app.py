"""Application-level initialization (config, models, environment)."""

import os
from typing import Optional

import streamlit as st

from src.config import get_config, sync_config
from src.model_discovery import (
    DiscoveredModel,
    DiscoveryResult,
    discover_models,
    openai_api_base_url,
)


def init_app() -> None:
    """
    Initialize application-level configuration.

    This runs once per app instance and handles:
    - Loading model configuration from environment variables
    - Setting debug mode from environment
    - Discovering available models (cached)
    """
    _load_model_config_from_env()
    _load_debug_mode_from_env()


def _load_model_config_from_env() -> None:
    """Load VLM and reasoning model configuration from environment variables if set."""
    # VLM configuration
    vlm_provider = os.getenv("VLM_PROVIDER")
    vlm_host = os.getenv("VLM_HOST")
    vlm_model_id = os.getenv("VLM_MODEL_ID")

    # Reasoning model configuration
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


def _apply_env_model_config(
    section_prefix: str,
    provider: Optional[str],
    host: Optional[str],
    model_id: Optional[str],
    api_key_env_var: str,
) -> None:
    """
    Apply environment-driven model configuration for the given section.

    Args:
        section_prefix: "vlm" or "reasoning"; determines config keys, e.g. "vlm.provider".
        provider, host, model_id: Environment-provided values to set and register.
        api_key_env_var: Name of the env var that may contain the API key.
    """
    if not (provider and host and model_id):
        return

    cfg = get_config()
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


def _load_debug_mode_from_env() -> None:
    """Load debug mode setting from LLM_DEBUG environment variable."""
    llm_debug = os.getenv("LLM_DEBUG", "").lower() in ("1", "true", "yes", "on")
    if llm_debug:
        cfg = get_config()
        cfg.debug_mode = True


@st.cache_resource(show_spinner=False)
def get_available_models(enable_local_scan: Optional[bool] = None) -> DiscoveryResult:
    """
    Discover available AI models (cached).

    Args:
        enable_local_scan: Whether to scan local network for models.

    Returns:
        DiscoveryResult containing discovered models.
    """
    return discover_models(verbose=False, enable_local_scan=enable_local_scan)
