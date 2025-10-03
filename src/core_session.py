"""Session state management."""

import uuid
from typing import Optional

import streamlit as st
from langgraph.checkpoint.memory import MemorySaver


class SessionKeys:
    """Centralized session state keys."""

    SESSION_ID = "session_id"
    MESSAGES = "messages"
    CHECKPOINTER = "checkpointer"
    LAST_RESULT = "last_result"
    LAST_FILENAME = "last_filename"
    LAST_METRICS = "last_metrics"
    CHAT_MESSAGES = "chat_messages"
    UPLOADED_FILE = "uploaded_file"
    UPLOADED_FILE_NAME = "uploaded_file_name"
    UPLOADED_FILE_SIZE = "uploaded_file_size"
    UPLOADED_FILE_OBJECT = "uploaded_file_object"


def init_session_defaults() -> None:
    """Initialize session state with defaults."""
    if SessionKeys.SESSION_ID not in st.session_state:
        st.session_state[SessionKeys.SESSION_ID] = f"chat-{uuid.uuid4()}"
    if SessionKeys.MESSAGES not in st.session_state:
        st.session_state[SessionKeys.MESSAGES] = []
    if SessionKeys.CHAT_MESSAGES not in st.session_state:
        st.session_state[SessionKeys.CHAT_MESSAGES] = []


def clear_session(keys: Optional[list[str]] = None) -> None:
    """
    Clear all or specific session state keys.

    Args:
        keys: Specific keys to clear. If None, clears all session-related keys.
    """
    if keys is None:
        keys = [
            SessionKeys.MESSAGES,
            SessionKeys.SESSION_ID,
            SessionKeys.UPLOADED_FILE,
            SessionKeys.UPLOADED_FILE_NAME,
            SessionKeys.UPLOADED_FILE_SIZE,
            SessionKeys.UPLOADED_FILE_OBJECT,
            SessionKeys.LAST_RESULT,
            SessionKeys.LAST_FILENAME,
            SessionKeys.LAST_METRICS,
            SessionKeys.CHAT_MESSAGES,
            SessionKeys.CHECKPOINTER,
        ]

    for key in keys:
        st.session_state.pop(key, None)

    # Reinitialize defaults
    st.session_state[SessionKeys.SESSION_ID] = f"chat-{uuid.uuid4()}"
    st.session_state[SessionKeys.MESSAGES] = []
    st.session_state[SessionKeys.CHAT_MESSAGES] = []


def get_or_create_checkpointer() -> MemorySaver:
    """Get or create session checkpointer singleton."""
    if SessionKeys.CHECKPOINTER not in st.session_state:
        st.session_state[SessionKeys.CHECKPOINTER] = MemorySaver()
    return st.session_state[SessionKeys.CHECKPOINTER]
