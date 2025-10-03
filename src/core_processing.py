"""Document processing business logic."""

from typing import Any

from langfuse import get_client
from langfuse.langchain import CallbackHandler
from langgraph.checkpoint.memory import MemorySaver

from src.config import AppConfig
from src.graph import invoke_graph
from src.st_cb import MetricsCallback, StreamlitCallbackHandler


def create_callbacks(debug_mode: bool, mode: str = "minimal") -> list[Any]:
    """
    Create callback handlers for processing.

    Args:
        debug_mode: Whether to enable debug/tracing mode
        mode: Callback mode ("minimal" or "full")

    Returns:
        List of callback handlers [st_callback, metrics_callback, ...]
    """
    import streamlit as st

    st_callback = StreamlitCallbackHandler(
        chat_container=st.container(), mode=mode
    )
    metrics_callback = MetricsCallback()
    callbacks = [st_callback, metrics_callback]

    langfuse = get_client()
    if debug_mode and langfuse.auth_check():
        callbacks.append(CallbackHandler())

    return callbacks


async def process_document(
    uploaded_file,  # Streamlit UploadedFile
    config: AppConfig,
    thread_id: str,
    checkpointer: MemorySaver,
) -> tuple[dict, dict]:
    """
    Process document through LangGraph workflow.

    Args:
        uploaded_file: Streamlit UploadedFile object
        config: Application configuration
        thread_id: Session thread ID
        checkpointer: LangGraph checkpointer

    Returns:
        Tuple of (result_dict, metrics_dict)
    """
    callbacks = create_callbacks(
        debug_mode=config.debug_mode,
        mode="full" if config.debug_mode else "minimal"
    )

    # Process the document
    result = await invoke_graph(
        uploaded_file,
        config,
        callbacks,
        thread_id=thread_id,
        checkpointer=checkpointer,
    )

    # Extract metrics from callback
    metrics_callback = callbacks[1]  # MetricsCallback is second
    metrics = metrics_callback.get_metrics()

    return result, metrics
