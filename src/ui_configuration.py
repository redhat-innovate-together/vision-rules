import streamlit as st
import os

from app import get_available_models
from src import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from src.model_discovery import EXCLUDE_MODELS, guess_api_key, models_by_host

st.title("Settings")


def on_local_scan_change():
    """Callback when local scan checkbox changes."""
    st.cache_data.clear()
    st.session_state["available_models"] = None


# Default is disabled, enable only if environment variable is set
LOCAL_MODEL_SCAN = os.getenv("LOCAL_MODEL_SCAN", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

st.session_state["enable_local_model_scan"] = st.checkbox(
    "🔍 Enable Local Network Scanning",
    value=st.session_state.get("enable_local_model_scan", LOCAL_MODEL_SCAN),
    help="Enable scanning local network and localhost for AI models. When disabled (default), only known external endpoints will be checked.",
    on_change=on_local_scan_change,
)

# Discover available models (cached, minimal loading indicator)
if not st.session_state["available_models"]:
    # Show a subtle loading message only on first load
    with st.spinner("🔍 Loading AI models configuration..."):
        enable_local = st.session_state.get("enable_local_model_scan", LOCAL_MODEL_SCAN)
        st.session_state["available_models"] = get_available_models(
            enable_local_scan=enable_local
        )

if st.session_state["available_models"]:

    providers_map = {
        provider: f"{provider.capitalize()}"
        for provider in st.session_state["available_models"].keys()
    }

    def reset_host_and_model():
        st.session_state["selected_host"] = None
        st.session_state["selected_model"] = None

    def reset_model():
        st.session_state["selected_model"] = None

    def add_model_to_exclude():
        s = st.session_state["new_model_to_exclude"].strip()
        if s and s not in exclude_models:
            exclude_models.append(s)
            st.session_state["new_model_to_exclude"] = ""  # Clear input after adding

    def remove_model_from_exclude(i):
        exclude_models.pop(i)

    provider = st.pills(
        label="Select provider",
        options=providers_map.keys(),
        default=st.session_state.get("selected_provider", None),
        format_func=lambda x: providers_map[x],
        on_change=reset_host_and_model,
    )

    exclude_models = st.session_state.setdefault("exclude_models", EXCLUDE_MODELS)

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

    if provider:
        st.session_state["selected_provider"] = provider

        models = models_by_host(
            st.session_state["available_models"], provider, exclude_models
        )
        st.markdown(f"**{provider.capitalize()} Hosts**")

        host = st.pills(
            label="Select host",
            options=models.keys(),
            default=st.session_state.get("selected_host", None),
            on_change=reset_model,
        )

        if host:
            st.session_state["selected_host"] = host
            host_models = models[host]

            model_options = [m["model_id"] for m in host_models]

            if model_default := st.session_state.get("selected_model", None):
                model_default = model_default["model_id"]

            model = st.pills(
                label="Select model",
                options=model_options,
                default=model_default,
            )

            if model:
                st.session_state["selected_model"] = host_models[
                    model_options.index(model)
                ]

            # API Key inputs for cloud providers
            if provider in ["openai", "gemini"]:
                st.session_state["api_key"] = st.text_input(
                    f"{provider.upper()} API Key:",
                    type="password",
                    value=guess_api_key(provider, host),
                    help=f"Enter your {provider.upper()} API key",
                )

            # Show provider info
            all_host_models = models_by_host(
                st.session_state["available_models"], provider, []
            )[host]
            st.caption(
                f"Enabled {len(models[host])} model(s) on {host} from total {len(all_host_models)} models, some models were are excluded"
            )
else:
    st.warning(
        "No AI models discovered. Please check your network and ensure AI servers are running."
    )

st.session_state["debug_mode"] = st.checkbox(
    "Debug Mode", value=True, help="Enable debug output in stdout"
)

# Model parameters
st.subheader("🎛️ Model Parameters")

# Max tokens slider with power of 2 values
token_options = [2**i for i in list(range(7, 17))]

st.session_state["max_tokens"] = st.select_slider(
    "Max Tokens",
    options=token_options,
    value=DEFAULT_MAX_TOKENS,
    help="Maximum number of tokens in response",
)


st.session_state["temperature"] = st.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=DEFAULT_TEMPERATURE,
    step=0.1,
)

st.divider()

if st.button("🔄 Refresh Available Models & Tools"):
    st.cache_data.clear()
    st.session_state["available_models"] = None
    st.session_state["tools"] = None
    st.rerun()
