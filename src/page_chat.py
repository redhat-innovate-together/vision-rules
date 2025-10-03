"""Chat page - main interface for document processing and Q&A."""

import asyncio
import os

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.config import get_config, has_configured_models
from src.core_chat import process_chat_question
from src.core_processing import process_document
from src.core_session import SessionKeys, get_or_create_checkpointer
from src.ui_components import (
    render_file_uploader,
    render_message,
    render_metrics,
    render_new_thread_button,
    show_error,
)
from src.ui_results import render_validation_results

# New thread button
render_new_thread_button()

cfg = get_config()

# Main chat interface
st.title("💬 Receipts Analyzer")
st.markdown(
    "Process your invoices and receipts with LLMs according to the rules defined in natural language."
)

if has_configured_models():
    # Show indicators for configuration source
    vlm_env_provider = os.getenv("VLM_PROVIDER")
    vlm_env_host = os.getenv("VLM_HOST")
    vlm_env_model = os.getenv("VLM_MODEL_ID")
    reasoning_env_provider = os.getenv("REASONING_PROVIDER")
    reasoning_env_host = os.getenv("REASONING_HOST")
    reasoning_env_model = os.getenv("REASONING_MODEL_ID")

    vlm_preconfigured = (
        vlm_env_provider == cfg.vlm.provider
        and vlm_env_host == cfg.vlm.host
        and vlm_env_model == cfg.vlm.model_id
        and vlm_env_model is not None
    )
    reasoning_preconfigured = (
        reasoning_env_provider == cfg.reasoning.provider
        and reasoning_env_host == cfg.reasoning.host
        and reasoning_env_model == cfg.reasoning.model_id
        and reasoning_env_model is not None
    )

    def _source_badge(preconfigured: bool, provider: str | None) -> str:
        if preconfigured:
            return "  🔒 *Preconfigured*"
        if provider == "manual":
            return "  ✍️ *Manual*"
        return ""

    info_text = f"""
        🤖 VLM: Using **{cfg.vlm.model_id}** from **{cfg.vlm.provider}** (at {cfg.vlm.host}){_source_badge(vlm_preconfigured, cfg.vlm.provider)}

        🤖 Reasoning: Using **{cfg.reasoning.model_id}** from **{cfg.reasoning.provider}** (at {cfg.reasoning.host}){_source_badge(reasoning_preconfigured, cfg.reasoning.provider)}
        """
    st.info(info_text)

    # Show selected language and whether overrides exist
    selected_lang = cfg.selected_language
    overrides = cfg.custom_prompts.get(selected_lang, {})
    st.caption(
        f"Language: {('Czech' if selected_lang == 'cz' else 'English')} · Custom prompts: {'yes' if overrides else 'no'}"
    )

    # File upload
    file_to_process = render_file_uploader()

    # Process button
    if st.button("Process file", type="primary") and file_to_process is not None:
        processing_container = st.empty()

        with processing_container.container():
            try:
                st.info("Starting document processing...")

                # Get or create checkpointer
                checkpointer = get_or_create_checkpointer()

                # Process the document
                result, metrics = asyncio.run(
                    process_document(
                        file_to_process,
                        cfg,
                        st.session_state[SessionKeys.SESSION_ID],
                        checkpointer,
                    )
                )

                # Store results in session state
                st.session_state[SessionKeys.LAST_RESULT] = result
                st.session_state[SessionKeys.LAST_FILENAME] = file_to_process.name
                st.session_state[SessionKeys.LAST_METRICS] = metrics

                # Store analysis in messages
                if result.get("analysis"):
                    analysis_msg = AIMessage(
                        content=f"Document analysis: {result['analysis']}"
                    )
                    analysis_msg.metrics = metrics
                    st.session_state[SessionKeys.MESSAGES].append(analysis_msg)

                # Clear processing message
                processing_container.empty()

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                show_error(error_msg, e)
                st.session_state[SessionKeys.MESSAGES].append(
                    AIMessage(content=error_msg)
                )

    # Display last processing results
    if SessionKeys.LAST_RESULT in st.session_state:
        result = st.session_state[SessionKeys.LAST_RESULT]
        filename = st.session_state.get(SessionKeys.LAST_FILENAME, "document")
        metrics = st.session_state.get(SessionKeys.LAST_METRICS, {})

        # Display results
        render_validation_results(result, filename, debug_mode=cfg.debug_mode)

        # Display metrics
        render_metrics(metrics)

        # Chat interface
        st.markdown("---")
        st.subheader("💬 Ask Questions")
        st.caption("Ask clarifying questions about the validated receipt")

        # Display chat history
        for msg in st.session_state[SessionKeys.CHAT_MESSAGES]:
            render_message(msg)

        # Chat input
        if user_question := st.chat_input(
            "Ask about this receipt...", key="chat_input"
        ):
            # Add user message to history
            user_msg = HumanMessage(content=user_question)
            st.session_state[SessionKeys.CHAT_MESSAGES].append(user_msg)

            # Show user message
            with st.chat_message("user"):
                st.write(user_question)

            # Process question
            with st.chat_message("assistant"):
                metrics_container = st.empty()

                try:
                    checkpointer = st.session_state.get(SessionKeys.CHECKPOINTER)
                    if not checkpointer:
                        st.error(
                            "Session checkpointer not found. Please process a file first."
                        )
                    else:
                        # Process chat question
                        response_text, turn_metrics = asyncio.run(
                            process_chat_question(
                                user_question,
                                st.session_state[SessionKeys.SESSION_ID],
                                checkpointer,
                            )
                        )

                        # Show metrics
                        if turn_metrics.get("metrics_summary"):
                            metrics_container.caption(turn_metrics["metrics_summary"])

                        # Add to history
                        ai_msg = AIMessage(content=response_text)
                        ai_msg.metrics = turn_metrics
                        st.session_state[SessionKeys.CHAT_MESSAGES].append(ai_msg)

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
    for msg in st.session_state[SessionKeys.MESSAGES]:
        render_message(msg)
