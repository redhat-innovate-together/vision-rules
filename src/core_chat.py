"""Chat processing business logic."""

from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from src.graph import create_document_processing_graph
from src.st_cb import MetricsCallback, StreamlitCallbackHandler


async def process_chat_question(
    question: str,
    thread_id: str,
    checkpointer: MemorySaver,
) -> tuple[str, dict]:
    """
    Process chat question through LangGraph interrupt/resume.

    Args:
        question: User's question
        thread_id: Session thread ID
        checkpointer: LangGraph checkpointer

    Returns:
        Tuple of (response_text, metrics_dict)
    """
    import streamlit as st

    # Create graph with checkpointer
    graph = create_document_processing_graph(checkpointer)

    # Create callbacks for this chat turn
    response_container = st.empty()
    chat_callback = StreamlitCallbackHandler(
        chat_container=response_container, mode="minimal"
    )
    chat_metrics = MetricsCallback()

    config = {
        "configurable": {"thread_id": thread_id},
        "callbacks": [chat_callback, chat_metrics],
    }

    # Resume graph from interrupt with user's question
    response_text = ""
    async for event in graph.astream(
        Command(resume=question),
        config=config,
        stream_mode="updates",
    ):
        # Update UI as chunks arrive
        if "apply_feedback" in event:
            response_text = event["apply_feedback"].get("chat_response", "")
            if response_text:
                response_container.markdown(response_text)

    # Get metrics
    metrics = chat_metrics.get_metrics()

    return response_text, metrics
