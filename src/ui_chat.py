import asyncio
import os
import uuid
from typing import Optional

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langfuse import get_client
from langfuse.langchain import CallbackHandler

from src.config import get_config, has_configured_models
from src.graph import invoke_graph
from src.st_cb import MetricsCallback, StreamlitCallbackHandler


def display_message(msg):
    """Helper function to display a message with consistent formatting."""
    if type(msg) == HumanMessage:
        st.chat_message("user").write(msg.content)
    elif type(msg) == AIMessage:
        with st.chat_message("assistant"):
            st.write(msg.content)
            if hasattr(msg, "metrics"):
                if metrics := msg.metrics.get("metrics_summary"):
                    st.caption(metrics)
    else:
        raise ValueError(f"Unsupported message type: {type(msg)}")


def display_analysis_results(
    result: dict,
    filename: str,
    processing_container=None,
) -> None:
    """
    Display the analysis results from the graph processing.

    Args:
        result: Result dictionary from graph processing
        filename: Original filename for downloads
        processing_container: Container to clear before showing results
    """
    # Clear previous processing content
    if processing_container:
        processing_container.empty()

    # Check if processing was successful
    if result.get("error"):
        st.error(f"Processing failed: {result['error']}")
        return

    st.success("Receipt validation complete!")

    # Get results from the graph state
    analysis = result.get("analysis", "")
    description = result.get("description", "")
    details = result.get("details", {})
    analysis_complete = result.get("analysis_complete", False)

    # Display results in tabs
    tab1, tab2, tab3 = st.tabs(
        ["☑️ Validation", "🧾 Receipt Content", "䷦ Structured Content"]
    )

    with tab1:
        st.subheader("Receipt Validation")
        if analysis_complete and analysis:
            st.markdown(analysis)

            # Download button for analysis
            st.download_button(
                label="Download Analysis",
                data=analysis,
                file_name=f"{filename.replace('.pdf', '')}-analysis.md",
                mime="text/markdown",
            )
        else:
            st.warning("Analysis not completed or unavailable")

    with tab2:
        st.subheader(f"Content")
        if description:
            st.markdown(description)
        else:
            st.warning("No text was extracted from the receipt")

    with tab3:
        st.subheader(f"Structured Content")
        if details:
            st.json(details)
        else:
            st.warning("No structured content was extracted from the receipt")


@staticmethod
def show_error(error_message: str, exception: Optional[Exception] = None) -> None:
    """
    Display error messages to the user.

    Args:
        error_message: Error message to display
        exception: Optional exception to show details
    """
    st.error(error_message)
    if exception is not None:
        st.exception(exception)


# New thread button
with st.container(horizontal=True, horizontal_alignment="right"):
    if st.button("🧵 New Thread"):
        st.session_state["messages"] = []
        st.session_state["session_id"] = f"chat-{uuid.uuid4()}"
        st.session_state["uploaded_file"] = None
        st.rerun()

cfg = get_config()

# Main chat interface
st.title("💬 Receipts Analyzer")
st.markdown(
    "Process your invoices and receipts with LLMs according to the rules defined in natural language."
)

if has_configured_models():
    vlm_from_env = os.getenv("VLM_MODEL_ID") is not None
    reasoning_from_env = os.getenv("REASONING_MODEL_ID") is not None

    info_text = f"""
        🤖 VLM: Using **{cfg.vlm.model_id}** from **{cfg.vlm.provider}** (at {cfg.vlm.host}){'  🔒 *Preconfigured*' if vlm_from_env else ''}

        🤖 Reasoning: Using **{cfg.reasoning.model_id}** from **{cfg.reasoning.provider}** (at {cfg.reasoning.host}){'  🔒 *Preconfigured*' if reasoning_from_env else ''}
        """
    st.info(info_text)

    # Show selected language and whether overrides exist
    selected_lang = cfg.selected_language
    overrides = cfg.custom_prompts.get(selected_lang, {})
    st.caption(
        f"Language: {('Czech' if selected_lang == 'cz' else 'English')} · Custom prompts: {'yes' if overrides else 'no'}"
    )

    # Upload file
    uploaded_file = st.file_uploader(
        "Upload a PDF or PNG file",
        type=["pdf", "png", "heif", "heic"],
        key="uploaded_file",
    )
    if uploaded_file:
        st.info(f"Uploaded: {uploaded_file.name} ({uploaded_file.size} bytes)")

    # Process button
    if st.button("Process file", type="primary") and uploaded_file is not None:

        # Process the AI's response and handles graph events using the callback mechanism
        with st.container() as processing_container:
            try:
                # Create callback handlers
                st_callback = StreamlitCallbackHandler(
                    chat_container=processing_container
                )
                metrics_callback = MetricsCallback()
                callbacks = [st_callback, metrics_callback]
                langfuse = get_client()

                if cfg.debug_mode and langfuse.auth_check():
                    callbacks.append(CallbackHandler())

                with st.spinner("Processing document..."):
                    result = asyncio.run(
                        invoke_graph(
                            uploaded_file,
                            cfg,
                            callbacks,
                            thread_id=st.session_state["session_id"],
                        )
                    )

                # Get metrics from callback
                metrics = metrics_callback.get_metrics()
                st_callback.stop_spinner("Processing completed", state="complete")

                # Display the analysis results
                display_analysis_results(
                    result, uploaded_file.name, processing_container
                )

                # Display metrics information
                if metrics and metrics.get("metrics_summary"):
                    st.caption(metrics.get("metrics_summary"))

                # Debug: show which prompts were used
                with st.expander("Show prompts used"):
                    if result.get("analysis_system_used"):
                        st.markdown("**analysis-system**")
                        st.code(result["analysis_system_used"])
                    if result.get("analysis_prompt_used"):
                        st.markdown("**analysis**")
                        st.code(result["analysis_prompt_used"])

                # Store analysis in session state for chat
                if result.get("analysis"):
                    analysis_msg = AIMessage(
                        content=f"Document analysis: {result['analysis']}"
                    )
                    analysis_msg.metrics = metrics
                    st.session_state["messages"].append(analysis_msg)

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                show_error(error_msg, e)
                st_callback.stop_spinner("Failed", state="error")
                st.session_state["messages"].append(AIMessage(content=error_msg))


else:
    st.info(
        "⚠️ Please select and configure a model in the settings page to start chatting."
    )

    # Show existing messages even when no model is selected
    for msg in st.session_state["messages"]:
        display_message(msg)
