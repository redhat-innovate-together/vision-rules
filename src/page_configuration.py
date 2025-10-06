import os

import streamlit as st

from src.config import get_config, sync_config
from src.core_app import get_available_models
from src.model_discovery import KNOWN_AI_ENDPOINTS
from src.ui_model_selector import render_model_selector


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

# Discover available models (cached, minimal loading indicator)
if not cfg.available_models:
    # Show a subtle loading message only on first load
    with st.spinner("🔍 Loading AI models configuration..."):
        enable_local = cfg.enable_local_model_scan or LOCAL_MODEL_SCAN
        cfg.available_models = get_available_models(enable_local_scan=enable_local)

if cfg.available_models:

    left_col, right_col = st.columns(2)
    with left_col:
        render_model_selector("vlm", "🖼️ VLM Model")
    with right_col:
        render_model_selector("reasoning", "🧠 Reasoning Model")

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
    options=[
        0,
        128,
        256,
        384,
        512,
        640,
        768,
        896,
        1024,
        1152,
        1280,
        1408,
        1536,
        1664,
        1792,
        1920,
        2048,
    ],
    value=cfg.segment_size,
    key="segment_size",
    help="Image segment size in pixels. Set to 0 to process the original image without segmentation. Larger images are split into overlapping segments of this size for VLM processing. Larger segments capture more context but may slow processing.",
)

sync_config("segment_size", segment_size)

st.divider()

# Advanced Discovery Settings Section
st.subheader("🔍 Advanced Discovery Settings")

st.markdown("**Known AI Endpoints:**")
st.caption("These external endpoints are checked for AI models during discovery:")
for endpoint in KNOWN_AI_ENDPOINTS:
    st.markdown(f"- `{endpoint}`")

st.markdown("")

enable_local_model_scan = st.checkbox(
    "🔍 Enable Local Network Scanning",
    key="enable_local_model_scan",
    value=cfg.enable_local_model_scan or LOCAL_MODEL_SCAN,
    help="Enable scanning local network and localhost for AI models (Ollama, MLX). When disabled (default), only known external endpoints above will be checked.",
)
if enable_local_model_scan != cfg.enable_local_model_scan:
    sync_config("enable_local_model_scan", enable_local_model_scan)
    on_local_scan_change()

st.markdown("")
st.markdown("**Excluded Models:**")
st.caption("Add model name substrings to exclude them from discovery results:")

exclude_models = cfg.exclude_models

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
    else:
        st.caption("No models excluded. Default exclusions apply automatically.")

st.divider()

if st.button("🔄 Refresh Available Models & Tools"):
    st.cache_resource.clear()
    st.cache_data.clear()
    cfg.available_models = None
    st.rerun()
