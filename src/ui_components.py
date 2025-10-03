"""Reusable UI components."""

from typing import Optional

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from src.core_session import SessionKeys, clear_session


def render_message(msg: HumanMessage | AIMessage) -> None:
    """
    Display a chat message with consistent formatting.

    Args:
        msg: Message to display (HumanMessage or AIMessage)
    """
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.write(msg.content)
            if hasattr(msg, "metrics"):
                if metrics := msg.metrics.get("metrics_summary"):
                    st.caption(metrics)
    else:
        raise ValueError(f"Unsupported message type: {type(msg)}")


def render_file_uploader():
    """
    Render file uploader with session persistence.

    Returns:
        UploadedFile object or None
    """
    uploaded_file = st.file_uploader(
        "Upload a PDF or PNG file",
        type=["pdf", "png", "heif", "heic"],
        key=SessionKeys.UPLOADED_FILE,
    )

    # Persist uploaded file info and actual file object
    if uploaded_file:
        st.session_state[SessionKeys.UPLOADED_FILE_NAME] = uploaded_file.name
        st.session_state[SessionKeys.UPLOADED_FILE_SIZE] = uploaded_file.size
        st.session_state[SessionKeys.UPLOADED_FILE_OBJECT] = uploaded_file
        st.info(f"Uploaded: {uploaded_file.name} ({uploaded_file.size} bytes)")
    elif (
        SessionKeys.UPLOADED_FILE_NAME in st.session_state
        and SessionKeys.UPLOADED_FILE_SIZE in st.session_state
    ):
        # Show info about previously uploaded file
        st.info(
            f"Previously uploaded: {st.session_state[SessionKeys.UPLOADED_FILE_NAME]} "
            f"({st.session_state[SessionKeys.UPLOADED_FILE_SIZE]} bytes)"
        )
        st.caption("ℹ️ File data is preserved. You can process it or upload a new file.")

    # Return current upload or previously stored file
    return uploaded_file or st.session_state.get(SessionKeys.UPLOADED_FILE_OBJECT)


def render_new_thread_button() -> None:
    """Render new thread button with session cleanup."""
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("🧵 New Thread"):
            clear_session()
            st.rerun()


def render_metrics(metrics: dict) -> None:
    """
    Display processing metrics.

    Args:
        metrics: Metrics dictionary with 'metrics_summary' key
    """
    if metrics and metrics.get("metrics_summary"):
        st.caption(metrics.get("metrics_summary"))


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
