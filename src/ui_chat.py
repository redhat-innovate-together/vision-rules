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
    debug_mode: bool = False,
) -> None:
    """
    Display the analysis results from the graph processing.

    Args:
        result: Result dictionary from graph processing
        filename: Original filename for downloads
        processing_container: Container to clear before showing results
        debug_mode: Whether to show debug tab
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
    if debug_mode:
        tab1, tab2, tab3, tab4 = st.tabs(
            ["☑️ Validation", "🧾 Receipt Content", "䷦ Structured Content", "🔍 Debug"]
        )
    else:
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

    # Debug tab (only shown when debug_mode is enabled)
    if debug_mode:
        with tab4:
            st.subheader("Debug Information")

            # Show prompts used
            if result.get("analysis_system_used"):
                st.markdown("**System Prompt (analysis-system)**")
                st.code(result["analysis_system_used"], language="markdown")

            if result.get("analysis_prompt_used"):
                st.markdown("**User Prompt (analysis)**")
                st.code(result["analysis_prompt_used"], language="markdown")

            # Download resized image sent to VLM
            if result.get("image_uri"):
                st.markdown("**Resized Image (sent to VLM)**")
                from src.input_processor import InputProcessor

                try:
                    image_bytes = InputProcessor.uri_to_bytes(result["image_uri"])
                    st.download_button(
                        label="📥 Download Resized Image",
                        data=image_bytes,
                        file_name=f"{filename.rsplit('.', 1)[0]}_resized.png",
                        mime="image/png",
                        help="Download the actual image that was sent to the VLM (after resizing to max 2048px)",
                        key="download_resized_image"
                    )
                    # Show image dimensions
                    from PIL import Image
                    import io
                    img = Image.open(io.BytesIO(image_bytes))
                    st.caption(f"Image dimensions: {img.width}x{img.height}px (max side: {max(img.width, img.height)}px)")
                except Exception as e:
                    st.error(f"Could not load resized image: {e}")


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
        # Remove the uploaded file widget state (don't set to None, delete the key)
        if "uploaded_file" in st.session_state:
            del st.session_state["uploaded_file"]
        # Clear last processing results
        if "last_result" in st.session_state:
            del st.session_state["last_result"]
        if "last_filename" in st.session_state:
            del st.session_state["last_filename"]
        if "last_metrics" in st.session_state:
            del st.session_state["last_metrics"]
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

        # Process the AI's response with high-level status updates
        processing_container = st.empty()
        with processing_container.container():
            try:
                # Create callback handlers - use 'full' mode in debug, 'minimal' otherwise
                callback_mode = 'full' if cfg.debug_mode else 'minimal'
                st_callback = StreamlitCallbackHandler(
                    chat_container=st.container(),
                    mode=callback_mode
                )
                metrics_callback = MetricsCallback()
                callbacks = [st_callback, metrics_callback]
                langfuse = get_client()

                if cfg.debug_mode and langfuse.auth_check():
                    callbacks.append(CallbackHandler())

                # Show initial progress
                st_callback.update_status("Starting document processing")

                # Process the document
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

                # Show completion message with total time
                st_callback.complete_phase("Processing completed")

                # Store results in session state for persistence across reruns
                st.session_state["last_result"] = result
                st.session_state["last_filename"] = uploaded_file.name
                st.session_state["last_metrics"] = metrics

                # Store analysis in session state for chat
                if result.get("analysis"):
                    analysis_msg = AIMessage(
                        content=f"Document analysis: {result['analysis']}"
                    )
                    analysis_msg.metrics = metrics
                    st.session_state["messages"].append(analysis_msg)

                # Wait briefly to show completion message, then clear and rerun
                import time
                time.sleep(1)
                processing_container.empty()

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                show_error(error_msg, e)
                st_callback.update_status(f"❌ Processing failed: {str(e)}")
                st.session_state["messages"].append(AIMessage(content=error_msg))

    # Display last processing results (persists across reruns)
    if "last_result" in st.session_state:
        result = st.session_state["last_result"]
        filename = st.session_state.get("last_filename", "document")
        metrics = st.session_state.get("last_metrics", {})

        # Display the analysis results with debug tab if debug mode is on
        display_analysis_results(result, filename, processing_container=None, debug_mode=cfg.debug_mode)

        # Display metrics information
        if metrics and metrics.get("metrics_summary"):
            st.caption(metrics.get("metrics_summary"))


else:
    st.info(
        "⚠️ Please select and configure a model in the settings page to start chatting."
    )

    # Show existing messages even when no model is selected
    for msg in st.session_state["messages"]:
        display_message(msg)
