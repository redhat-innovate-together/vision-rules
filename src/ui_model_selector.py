"""Model selection UI component."""

from typing import Literal

import streamlit as st

from src.config import get_config, sync_config
from src.model_discovery import DiscoveryResult, guess_api_key


def render_model_selector(
    model_type: Literal["vlm", "reasoning"],
    title: str,
) -> None:
    """
    Render provider/host/model, API key and parameters for a model type.

    Args:
        model_type: Type of model ("vlm" or "reasoning")
        title: Column title to display
    """
    st.markdown(f"**{title}**")

    cfg = get_config()
    available_models = cfg.available_models or DiscoveryResult([])
    selected_model = getattr(cfg, model_type)

    # Provider selection
    provider_options = available_models.providers()
    if not provider_options:
        st.warning("No providers discovered.")
        return

    provider_default = (
        selected_model.provider
        if selected_model.provider in provider_options
        else provider_options[0]
    )
    provider = st.pills(
        label="Select provider",
        options=provider_options,
        default=provider_default,
        format_func=lambda x: x.capitalize(),
        key=f"{model_type}.provider",
    )

    if not provider:
        return

    sync_config(f"{model_type}.provider", provider)

    # Host selection
    host_options = available_models.provider_hosts(provider)
    if not host_options:
        st.info("No hosts available for this provider.")
        return

    host_default = (
        selected_model.host if selected_model.host in host_options else host_options[0]
    )
    host = st.pills(
        label="Select host",
        options=host_options,
        default=host_default,
        key=f"{model_type}.host.{provider or 'none'}",
    )

    if not host:
        return

    sync_config(f"{model_type}.host", host)

    # Model selection with exclusions
    all_models = available_models.by_provider_and_host(provider, host)
    exclude_terms = [t.lower() for t in cfg.exclude_models]
    filtered_models = [
        m
        for m in all_models
        if not any(term in m.model_id.lower() for term in exclude_terms)
    ]
    model_options = [m.model_id for m in filtered_models]

    if model_options:
        model_default = (
            selected_model.model_id
            if selected_model.model_id in model_options
            else model_options[0]
        )
    else:
        model_default = None

    model = st.pills(
        label="Select model",
        options=model_options,
        default=model_default,
        key=f"{model_type}.model_id.{provider or 'none'}.{host or 'none'}",
    )

    if model:
        sync_config(f"{model_type}.model_id", model)

    # API Key input for cloud providers
    if provider in ["openai", "gemini"]:
        default_api_key = selected_model.params.api_key or guess_api_key(provider, host)
        api_key = st.text_input(
            f"{provider.upper()} API Key:",
            type="password",
            value=default_api_key,
            key=f"{model_type}.params.api_key.{provider or 'none'}.{host or 'none'}",
            help=f"Enter your {provider.upper()} API key",
        )
        sync_config(f"{model_type}.params.api_key", api_key)

    st.caption(
        f"Enabled {len(filtered_models)} model(s) on {host} from total {len(all_models)} models, some models were excluded"
    )

    # Model parameters
    st.markdown("**Model parameters**")

    max_tokens = st.select_slider(
        "Max Tokens",
        options=[2**i for i in list(range(7, 15))],
        value=selected_model.params.max_tokens,
        key=f"{model_type}.params.max_tokens.{model or 'none'}",
        help="Maximum number of tokens in response",
    )
    sync_config(f"{model_type}.params.max_tokens", max_tokens)

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=selected_model.params.temperature,
        key=f"{model_type}.params.temperature.{model or 'none'}",
        step=0.1,
    )
    sync_config(f"{model_type}.params.temperature", temperature)
