import os
from typing import Literal

import streamlit as st

from app import get_available_models
from src.config import (
    get_config,
    sync_config,
)
from src.model_discovery import DiscoveryResult, guess_api_key


def on_local_scan_change() -> None:
    """Callback when local scan checkbox changes.

    Clears cached discovery and resets the available models cache.
    """
    st.cache_data.clear()
    cfg = get_config()
    cfg.available_models = None


def add_model_to_exclude() -> None:
    """Add a model substring to the exclusion list stored in session state.

    Reads the value from the input key ``new_model_to_exclude`` and appends it to
    ``exclude_models`` if non-empty and not already present.
    """
    cfg = get_config()
    exclude_models = cfg.exclude_models
    value = st.session_state.get("new_model_to_exclude", "").strip()
    if value and value not in exclude_models:
        exclude_models.append(value)
        st.session_state["new_model_to_exclude"] = ""


def remove_model_from_exclude(index: int) -> None:
    """Remove an item from the exclusion list by index.

    Args:
        index: Zero-based index of the item to remove.
    """
    cfg = get_config()
    exclude_models = cfg.exclude_models
    if 0 <= index < len(exclude_models):
        exclude_models.pop(index)


def render_model_setup(model_type: Literal["vlm", "reasoning"], title: str) -> None:
    """Render provider/host/model, API key and parameters for a role.

    Args:
        model_type: Type of model (e.g., "vlm" or "reasoning").
        title: Column title to display.
    """
    st.markdown(f"**{title}**")

    cfg = get_config()

    available_models = cfg.available_models or DiscoveryResult([])
    selected_model = getattr(cfg, model_type)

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
    # Persist provider selection
    sync_config(f"{model_type}.provider", provider)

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
    # Persist host selection
    sync_config(f"{model_type}.host", host)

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
        f"Enabled {len(filtered_models)} model(s) on {host} from total {len(all_models)} models, some models were are excluded"
    )

    # Per-model parameters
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


st.title("Settings")


# Default is disabled, enable only if environment variable is set
LOCAL_MODEL_SCAN = os.getenv("LOCAL_MODEL_SCAN", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

LLM_DEBUG = os.getenv("LLM_DEBUG", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

cfg = get_config()
enable_local_model_scan = st.checkbox(
    "🔍 Enable Local Network Scanning",
    key="enable_local_model_scan",
    value=cfg.enable_local_model_scan or LOCAL_MODEL_SCAN,
    help="Enable scanning local network and localhost for AI models. When disabled (default), only known external endpoints will be checked.",
)
if enable_local_model_scan != cfg.enable_local_model_scan:
    sync_config("enable_local_model_scan", enable_local_model_scan)
    on_local_scan_change()

# Discover available models (cached, minimal loading indicator)
if not cfg.available_models:
    # Show a subtle loading message only on first load
    with st.spinner("🔍 Loading AI models configuration..."):
        enable_local = cfg.enable_local_model_scan or LOCAL_MODEL_SCAN
        cfg.available_models = get_available_models(enable_local_scan=enable_local)

if cfg.available_models:

    exclude_models = cfg.exclude_models

    st.markdown("**Excluded models:**")
    col1, col2 = st.columns([1, 5])
    with col1:
        col1.text_input(
            label="Add new",
            key="new_model_to_exclude",
            help="Add a model name substring to exclude it",
            on_change=add_model_to_exclude,
            placeholder="Type and press Enter",
        )

    with col2:
        # Display excluded models with remove buttons
        if exclude_models:
            with st.container(horizontal=True):
                for i, m in enumerate(exclude_models):
                    st.button(
                        f"✕ {m}",
                        key=f"del_{i}",
                        on_click=remove_model_from_exclude,
                        type="tertiary",
                        args=(i,),
                    )

    st.divider()

    left_col, right_col = st.columns(2)
    with left_col:
        render_model_setup("vlm", "🖼️ VLM Model")
    with right_col:
        render_model_setup("reasoning", "🧠 Reasoning Model")

    # No legacy mirrors; config is the source of truth
else:
    st.warning(
        "No AI models discovered. Please check your network and ensure AI servers are running."
    )

st.divider()

debug_mode = st.checkbox(
    "Debug Mode",
    key="debug_mode",
    value=cfg.debug_mode or LLM_DEBUG,
    help="Enable tracing of requests and responses in Langfuse. You have to configure `LANGFUSE_HOST`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` in your environment as well. Can also be enabled via LLM_DEBUG environment variable.",
)

sync_config("debug_mode", debug_mode)

st.divider()

segment_size = st.select_slider(
    "📐 Segment Size",
    options=[0, 128, 256, 384, 512, 640, 768, 896, 1024, 1152, 1280, 1408, 1536, 1664, 1792, 1920, 2048],
    value=cfg.segment_size,
    key="segment_size",
    help="Image segment size in pixels. Set to 0 to process the original image without segmentation. Larger images are split into overlapping segments of this size for VLM processing. Larger segments capture more context but may slow processing.",
)

sync_config("segment_size", segment_size)

if st.button("🔄 Refresh Available Models & Tools"):
    st.cache_resource.clear()
    st.cache_data.clear()
    cfg.available_models = None
    st.rerun()
