import asyncio
import os
import time
import uuid
import zipfile
from io import BytesIO
from typing import Optional

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.config import get_config, has_configured_models
from src.graph import create_document_processing_graph, invoke_graph
from src.input_processor import InputProcessor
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
    validation = result.get("validation", "")
    receipt = result.get("receipt", "")

    # Display results in tabs
    if debug_mode:
        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "☑️ Validation",
                "🧾 Receipt Content",
                "🖼️ Image Segments",
                "🔍 Debug",
            ]
        )
    else:
        tab1, tab2, tab3 = st.tabs(
            [
                "☑️ Validation",
                "🧾 Receipt Content",
                "🖼️ Image Segments",
            ]
        )

    with tab1:
        st.subheader("Receipt Validation")
        if validation:
            st.markdown(validation)
        else:
            st.warning("Validation not completed or unavailable")

    with tab2:
        st.subheader(f"Merged Receipt Content")
        if receipt:
            st.markdown(receipt)

            # Show segment information
            image_uris = result.get("image_uris", [])
            if len(image_uris) > 1:
                st.info(f"ℹ️ Content merged from {len(image_uris)} image segments")
        else:
            st.warning("No text was extracted from the receipt")

    with tab3:
        st.subheader("Image Segments")
        image_uris = result.get("image_uris", [])

        if image_uris:
            st.write(f"**Total segments:** {len(image_uris)}")

            # Display each segment
            for i, uri in enumerate(image_uris):
                with st.expander(f"Segment {i+1}/{len(image_uris)}", expanded=(i == 0)):
                    try:
                        image_bytes = InputProcessor.uri_to_bytes(uri)

                        # Display image
                        st.image(image_bytes, caption=f"Segment {i+1}", width="stretch")

                        # Download button
                        st.download_button(
                            label=f"📥 Download Segment {i+1}",
                            data=image_bytes,
                            file_name=f"{filename.rsplit('.', 1)[0]}_segment_{i+1}.png",
                            mime="image/png",
                            key=f"download_segment_{i}",
                        )

                        # Show recognition result for this segment
                        recognition = result.get("recognition", [])
                        if i < len(recognition):
                            st.markdown("**Recognition result:**")
                            st.text_area(
                                "Text recognized from this segment",
                                recognition[i],
                                height=150,
                                key=f"recognition_{i}",
                                label_visibility="collapsed",
                            )
                    except Exception as e:
                        st.error(f"Could not load segment {i+1}: {e}")

            # Download all segments as zip
            if len(image_uris) > 1:
                try:
                    zip_buffer = BytesIO()
                    with zipfile.ZipFile(
                        zip_buffer, "w", zipfile.ZIP_DEFLATED
                    ) as zip_file:
                        for i, uri in enumerate(image_uris):
                            image_bytes = InputProcessor.uri_to_bytes(uri)
                            zip_file.writestr(
                                f"{filename.rsplit('.', 1)[0]}_segment_{i+1}.png",
                                image_bytes,
                            )

                    st.download_button(
                        label=f"📦 Download All {len(image_uris)} Segments (ZIP)",
                        data=zip_buffer.getvalue(),
                        file_name=f"{filename.rsplit('.', 1)[0]}_segments.zip",
                        mime="application/zip",
                        key="download_all_segments",
                    )
                except Exception as e:
                    st.error(f"Could not create zip file: {e}")
        else:
            st.info("No image segments available")

    # Debug tab (only shown when debug_mode is enabled)
    if debug_mode:
        with tab4:
            st.subheader("Debug Information")

            # Show segment processing details
            st.markdown("**Segment Processing**")
            total_segments = result.get("total_segments", 0)
            current_segment = result.get("current_segment", 0)
            st.write(f"Total segments: {total_segments}")
            st.write(f"Processed segments: {current_segment}")

            # Show raw recognition results
            recognition = result.get("recognition", [])
            if recognition:
                st.markdown("**Raw Recognition Results (per segment)**")
                for i, text in enumerate(recognition):
                    with st.expander(f"Segment {i+1} Recognition"):
                        st.code(text, language="markdown")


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
        if "uploaded_file_name" in st.session_state:
            del st.session_state["uploaded_file_name"]
        if "uploaded_file_size" in st.session_state:
            del st.session_state["uploaded_file_size"]
        if "uploaded_file_object" in st.session_state:
            del st.session_state["uploaded_file_object"]
        # Clear last processing results
        if "last_result" in st.session_state:
            del st.session_state["last_result"]
        if "last_filename" in st.session_state:
            del st.session_state["last_filename"]
        if "last_metrics" in st.session_state:
            del st.session_state["last_metrics"]
        # Clear chat messages
        if "chat_messages" in st.session_state:
            del st.session_state["chat_messages"]
        # Clear checkpointer to start fresh
        if "checkpointer" in st.session_state:
            del st.session_state["checkpointer"]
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

    # Persist uploaded file info and actual file object in session state to survive page navigation
    if uploaded_file:
        st.session_state["uploaded_file_name"] = uploaded_file.name
        st.session_state["uploaded_file_size"] = uploaded_file.size
        st.session_state["uploaded_file_object"] = uploaded_file
        st.info(f"Uploaded: {uploaded_file.name} ({uploaded_file.size} bytes)")
    elif (
        "uploaded_file_name" in st.session_state
        and "uploaded_file_size" in st.session_state
    ):
        # Show info about previously uploaded file (widget cleared after navigation)
        st.info(
            f"Previously uploaded: {st.session_state['uploaded_file_name']} ({st.session_state['uploaded_file_size']} bytes)"
        )
        st.caption("ℹ️ File data is preserved. You can process it or upload a new file.")

    # Determine which file to use: current upload or previously stored
    file_to_process = uploaded_file or st.session_state.get("uploaded_file_object")

    # Process button
    if st.button("Process file", type="primary") and file_to_process is not None:

        # Process the AI's response with high-level status updates
        processing_container = st.empty()
        with processing_container.container():
            try:
                # Create callback handlers - use 'full' mode in debug, 'minimal' otherwise
                callback_mode = "full" if cfg.debug_mode else "minimal"
                st_callback = StreamlitCallbackHandler(
                    chat_container=st.container(), mode=callback_mode
                )
                metrics_callback = MetricsCallback()
                callbacks = [st_callback, metrics_callback]
                langfuse = get_client()

                if cfg.debug_mode and langfuse.auth_check():
                    callbacks.append(CallbackHandler())

                # Show initial progress
                st_callback.update_status("Starting document processing")

                # Initialize or reuse checkpointer for this session
                if "checkpointer" not in st.session_state:
                    st.session_state["checkpointer"] = MemorySaver()

                checkpointer = st.session_state["checkpointer"]

                # Process the document
                result = asyncio.run(
                    invoke_graph(
                        file_to_process,
                        cfg,
                        callbacks,
                        thread_id=st.session_state["session_id"],
                        checkpointer=checkpointer,
                    )
                )

                # Get metrics from callback
                metrics = metrics_callback.get_metrics()

                # Show completion message with total time
                st_callback.complete_phase("Processing completed")

                # Store results in session state for persistence across reruns
                st.session_state["last_result"] = result
                st.session_state["last_filename"] = file_to_process.name
                st.session_state["last_metrics"] = metrics

                # Store analysis in session state for chat
                if result.get("analysis"):
                    analysis_msg = AIMessage(
                        content=f"Document analysis: {result['analysis']}"
                    )
                    analysis_msg.metrics = metrics
                    st.session_state["messages"].append(analysis_msg)

                # Wait briefly to show completion message, then clear and rerun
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
        display_analysis_results(
            result, filename, processing_container=None, debug_mode=cfg.debug_mode
        )

        # Display metrics information
        if metrics and metrics.get("metrics_summary"):
            st.caption(metrics.get("metrics_summary"))

        # Chat interface - ask questions about the processed receipt
        st.markdown("---")
        st.subheader("💬 Ask Questions")
        st.caption("Ask clarifying questions about the validated receipt")

        # Initialize chat messages for this session
        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = []

        # Display chat history
        for msg in st.session_state["chat_messages"]:
            display_message(msg)

        # Chat input
        if user_question := st.chat_input(
            "Ask about this receipt...", key="chat_input"
        ):
            # Add user message to display
            user_msg = HumanMessage(content=user_question)
            st.session_state["chat_messages"].append(user_msg)

            # Show user message immediately
            with st.chat_message("user"):
                st.write(user_question)

            # Process question through graph
            with st.chat_message("assistant"):
                response_container = st.empty()
                metrics_container = st.empty()

                try:
                    # Get checkpointer from session
                    checkpointer = st.session_state.get("checkpointer")
                    if not checkpointer:
                        st.error(
                            "Session checkpointer not found. Please process a file first."
                        )
                    else:
                        # Create graph with checkpointer
                        graph = create_document_processing_graph(checkpointer)

                        # Create callbacks for this chat turn
                        chat_callback = StreamlitCallbackHandler(
                            chat_container=response_container, mode="minimal"
                        )
                        chat_metrics = MetricsCallback()

                        config_update = {
                            "configurable": {
                                "thread_id": st.session_state["session_id"]
                            },
                            "callbacks": [chat_callback, chat_metrics],
                        }

                        # Resume graph from interrupt with user's question
                        async def process_chat():
                            response_text = ""
                            async for event in graph.astream(
                                Command(resume=user_question),
                                config=config_update,
                                stream_mode="updates",
                            ):
                                # Update UI as chunks arrive
                                if "apply_feedback" in event:
                                    response_text = event["apply_feedback"].get(
                                        "chat_response", ""
                                    )
                                    if response_text:
                                        response_container.markdown(response_text)
                            return response_text

                        response_text = asyncio.run(process_chat())

                        # Show metrics for this chat turn
                        turn_metrics = chat_metrics.get_metrics()
                        if turn_metrics.get("metrics_summary"):
                            metrics_container.caption(turn_metrics["metrics_summary"])

                        # Add assistant response to chat history
                        ai_msg = AIMessage(content=response_text)
                        ai_msg.metrics = turn_metrics
                        st.session_state["chat_messages"].append(ai_msg)

                except Exception as e:
                    st.error(f"Chat error: {str(e)}")
                    if cfg.debug_mode:
                        st.exception(e)

            st.rerun()


else:
    st.info(
        "⚠️ Please select and configure a model in the settings page to start chatting."
    )

    # Show existing messages even when no model is selected
    for msg in st.session_state["messages"]:
        display_message(msg)
