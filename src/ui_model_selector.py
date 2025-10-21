"""Model selection UI component."""

from typing import Literal

import streamlit as st

from src.config import get_config, sync_config
from src.core_app import register_model_config
from src.model_discovery import DiscoveryResult, guess_api_key, test_model_connection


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

    # Provider selection - always include "manual" option
    provider_options = (
        available_models.providers() if available_models.providers() else []
    )
    # Always add "manual" as an option
    if "manual" not in provider_options:
        provider_options = ["manual"] + provider_options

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

    # Manual configuration mode
    if provider == "manual":
        st.info("💡 Manual mode: Enter your model configuration manually")

        def on_manual_config_change() -> None:
            """Register manual model when config changes."""
            cfg = get_config()
            selected = getattr(cfg, model_type)
            if selected.provider and selected.host and selected.model_id:
                register_model_config(
                    provider=selected.provider,
                    host=selected.host,
                    model_id=selected.model_id,
                )

        # Immediately attempt to register if manual is selected and fields are already set
        on_manual_config_change()

        # Host input
        host = st.text_input(
            "Host (e.g., api.openai.com, localhost:11434)",
            value=selected_model.host or "",
            key=f"{model_type}.host.manual",
            help="Enter the API host URL (without http/https)",
            on_change=lambda: (
                sync_config(
                    f"{model_type}.host", st.session_state[f"{model_type}.host.manual"]
                ),
                on_manual_config_change(),
            ),
        )

        # Model ID input
        model = st.text_input(
            f"Model ID (e.g., {'gpt-oss' if model_type == 'reasoning' else 'gemma3-27b'})",
            value=selected_model.model_id or "",
            key=f"{model_type}.model_id.manual",
            help="Enter the exact model identifier",
            on_change=lambda: (
                sync_config(
                    f"{model_type}.model_id",
                    st.session_state[f"{model_type}.model_id.manual"],
                ),
                on_manual_config_change(),
            ),
        )

        # API Key input (optional)
        api_key = st.text_input(
            "API Key (optional)",
            type="password",
            value=selected_model.params.api_key or "",
            key=f"{model_type}.params.api_key.manual",
            help="Enter API key if required by your provider",
            on_change=lambda: sync_config(
                f"{model_type}.params.api_key",
                st.session_state[f"{model_type}.params.api_key.manual"],
            ),
        )

        if host and model:
            st.caption(f"✓ Manual configuration: {model} on {host}")

            # Test Connection button
            with st.container(horizontal_alignment="center"):
                if st.button("🔌 Test Connection", key=f"{model_type}.test_connection"):
                    with st.spinner("Testing connection..."):
                        success, message = test_model_connection(
                            host,
                            model,
                            api_key,
                            model_type,
                        )
                        if success:
                            st.success(message)
                        else:
                            st.error(message)
        else:
            st.caption("⚠️ Please fill in both Host and Model ID")

    # Discovered models mode
    else:
        # Host selection
        host_options = available_models.provider_hosts(provider)
        if not host_options:
            st.info("No hosts available for this provider.")
            return

        host_default = (
            selected_model.host
            if selected_model.host in host_options
            else host_options[0]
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
            default_api_key = selected_model.params.api_key or guess_api_key(
                provider, host
            )
            api_key = st.text_input(
                f"{provider.upper()} API Key:",
                type="password",
                value=default_api_key,
                key=f"{model_type}.params.api_key.{provider or 'none'}.{host or 'none'}",
                help=f"Enter your {provider.upper()} API key",
            )
            sync_config(f"{model_type}.params.api_key", api_key)

        st.caption(
            f"Enabled {len(filtered_models)} model(s) on {host} from total {len(all_models)} models. "
            "Some models were excluded. "
            if len(filtered_models) != len(all_models)
            else ""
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
