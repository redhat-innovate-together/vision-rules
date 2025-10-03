import json
import traceback
from typing import Any, TypedDict

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, interrupt

from src.config import AppConfig, ModelParams, app_config_from_dict, as_dict
from src.input_processor import InputProcessor
from src.model_discovery import DiscoveredModel
from src.prompts import get_prompt

# ---------------------------
# Serializable graph state
# ---------------------------


class GState(TypedDict, total=False):
    # inputs
    input_uri: str  # mem://file/{id}

    # configuration (JSON-serializable only)
    app_config: dict[str, Any]
    session_id: str

    # prepared inputs (image segments)
    image_uris: list[str]  # list of mem://file/{id} for each image segment
    total_segments: int  # total number of image segments
    current_segment: int  # current segment being processed

    # recognition results (per segment)
    recognition: list[str]  # raw text from each segment

    # analysis (merged results)
    receipt: str  # merged receipt content from all segments

    # validation
    validation: str

    # chat interaction
    user_question: str | None  # Current user question (None on first run)
    chat_response: str  # LLM response to question
    continue_chat: bool  # Whether to continue chat loop


# ---------------------------
# Chat model + history
# ---------------------------


def ai_chat(model_info: DiscoveredModel, model_params: ModelParams) -> ChatOpenAI:

    provider = model_info.provider
    api_key = model_params.api_key or (
        "not-needed" if provider not in ["gemini", "openai"] else model_params.api_key
    )
    return ChatOpenAI(
        base_url=model_info.openai_api_base_url,
        api_key=api_key,
        model_name=model_info.model_id,
        temperature=model_params.temperature,
        max_tokens=model_params.max_tokens,
        streaming=True,
        stream_usage=True,
    )


_HISTORY: dict[str, InMemoryChatMessageHistory] = {}


def _get_session_id(config: RunnableConfig) -> str:
    cfg = (config or {}).get("configurable") or {}
    return cfg.get("thread_id") or cfg.get("session_id") or "default"


def get_session_history(config: RunnableConfig | str) -> InMemoryChatMessageHistory:
    sid = config if isinstance(config, str) else _get_session_id(config)
    hist = _HISTORY.get(sid)
    if hist is None:
        hist = InMemoryChatMessageHistory()
        _HISTORY[sid] = hist
    return hist


def with_history(llm: ChatOpenAI) -> RunnableWithMessageHistory:
    return RunnableWithMessageHistory(llm, get_session_history)


# ---------------------------
# Bootstrap node
# ---------------------------


async def bootstrap(state: GState, config: RunnableConfig) -> GState:
    app_cfg = app_config_from_dict(state["app_config"])
    sys_msg = SystemMessage(
        content=get_prompt(
            app_cfg, "bootstrap-system", language=app_cfg.selected_language
        )
    )
    history = get_session_history(config)
    # seed only once
    if not history.messages or not isinstance(history.messages[0], SystemMessage):
        await history.aadd_messages([sys_msg])
    return {}


# ---------------------------
# Prepare input node - split image into segments
# ---------------------------


async def prepare_input(state: GState, config: RunnableConfig) -> GState:
    """
    Prepare input by splitting image into segments if needed.

    If segment_size is 0, processes the original image without segmentation.
    Otherwise, resizes image so shorter side matches segment_size and splits into
    overlapping segments if wider side exceeds segment_size.
    """
    sid = _get_session_id(config)
    input_uri = state["input_uri"]
    app_cfg = app_config_from_dict(state["app_config"])

    # Process input (renders PDFs, handles segmentation based on segment_size)
    # If segment_size is 0, returns single image without resizing/segmentation
    segment_uris = InputProcessor.to_image_segments(
        input_uri, sid, scale=4.0, segment_size=app_cfg.segment_size, overlap=50
    )

    return {
        "image_uris": segment_uris,
        "total_segments": len(segment_uris),
        "current_segment": 0,
        "recognition": [],
    }


# ---------------------------
# Receipt recognition node - processes one segment at a time
# ---------------------------


async def recognize(state: GState, config: RunnableConfig) -> GState:
    """
    Recognize content from current image segment.

    Processes one segment at a time, stores results in arrays.
    NOTE: Does not use history to avoid bloating context with intermediate segment data.
    """
    app_cfg = app_config_from_dict(state["app_config"])
    vlm_llm = ai_chat(
        app_cfg.available_models.find_model(
            app_cfg.vlm.provider, app_cfg.vlm.host, app_cfg.vlm.model_id
        ),
        app_cfg.vlm.params,
    )

    # Get current segment info
    current_idx = state.get("current_segment", 0)
    total = state.get("total_segments", 1)
    image_uris = state.get("image_uris", [])

    if current_idx >= len(image_uris):
        return {}  # No more segments to process

    uri = image_uris[current_idx]

    # Build prompt with segment position info
    segment_hint = ""
    if total > 1:
        if current_idx == 0:
            segment_hint = get_prompt(
                app_cfg, "recognize-segment-first", language=app_cfg.selected_language
            )
        elif current_idx == total - 1:
            segment_hint = get_prompt(
                app_cfg, "recognize-segment-last", language=app_cfg.selected_language
            )
        else:
            segment_hint = get_prompt(
                app_cfg,
                "recognize-segment-middle",
                language=app_cfg.selected_language,
                current_segment=current_idx + 1,
                total_segments=total,
            )

    vlm_prompt = get_prompt(
        app_cfg,
        "recognize",
        language=app_cfg.selected_language,
        segment_hint=segment_hint,
    )

    content: list[dict[str, Any]] = [{"type": "text", "text": vlm_prompt}]
    b64 = InputProcessor.uri_to_base64(uri)
    content.append(
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
    )

    turn = HumanMessage(content=content)
    # Use LLM directly without history to avoid bloating context with segment images
    msg = await vlm_llm.ainvoke([turn], config=config)
    content_str = msg.content if isinstance(msg.content, str) else str(msg.content)

    # Append results to arrays
    recognition = state.get("recognition", [])
    recognition.append(content_str)

    # Update current segment counter
    return {
        "recognition": recognition,
        "current_segment": current_idx + 1,
    }


# ---------------------------
# Analysis node - merge recognition results from segments
# ---------------------------


async def analyze(state: GState, config: RunnableConfig) -> GState:
    """
    Analyze and merge recognition results from all segments.

    Takes multiple segment recognition results and merges them into
    a single coherent description.
    NOTE: Adds the merged receipt to conversation history as AIMessage for downstream chat.
    """
    app_cfg = app_config_from_dict(state["app_config"])
    recognition = state.get("recognition", [])

    # If only one segment, pass through directly
    if len(recognition) == 1:
        merged_receipt = recognition[0]
        # Add to history for conversation context (AI reporting what it extracted)
        hist = get_session_history(config)
        await hist.aadd_messages([
            AIMessage(content=f"I've extracted this content from the receipt:\n\n{merged_receipt}"),
        ])
        return {"receipt": merged_receipt}

    # If multiple segments, use LLM to merge them intelligently
    if len(recognition) > 1:
        reasoning_llm = ai_chat(
            app_cfg.available_models.find_model(
                app_cfg.reasoning.provider,
                app_cfg.reasoning.host,
                app_cfg.reasoning.model_id,
            ),
            app_cfg.reasoning.params,
        )

        # Build content from all segments
        segments_text = ""
        for i, text in enumerate(recognition):
            segments_text += f"\n\n--- Segment {i+1}/{len(recognition)} ---\n{text}"

        # Get merge prompts
        merge_system = get_prompt(
            app_cfg, "analyze-system", language=app_cfg.selected_language
        )
        merge_prompt = get_prompt(
            app_cfg,
            "analyze",
            language=app_cfg.selected_language,
            segments=segments_text,
            num_segments=len(recognition),
        )

        messages = [
            SystemMessage(content=merge_system),
            HumanMessage(content=merge_prompt),
        ]

        try:
            response = await reasoning_llm.ainvoke(messages, config=config)
            merged_description = (
                response.content
                if isinstance(response.content, str)
                else str(response.content)
            )

            # Add merged receipt to history for conversation context
            hist = get_session_history(config)
            await hist.aadd_messages([
                AIMessage(content=f"I've extracted this content from the receipt:\n\n{merged_description}"),
            ])

            return {"receipt": merged_description}
        except Exception as e:
            # Fallback: simple concatenation
            combined = "\n\n".join(recognition)
            # Add to history even in fallback case
            hist = get_session_history(config)
            await hist.aadd_messages([
                AIMessage(content=f"I've extracted this content from the receipt:\n\n{combined}"),
            ])
            return {"receipt": combined}

    # Fallback for empty recognition
    return {"receipt": ""}


# ---------------------------
# Validation node
# ---------------------------


async def validate(state: GState, config: RunnableConfig) -> GState:
    app_cfg = app_config_from_dict(state["app_config"])
    reasoning_llm = ai_chat(
        app_cfg.available_models.find_model(
            app_cfg.reasoning.provider,
            app_cfg.reasoning.host,
            app_cfg.reasoning.model_id,
        ),
        app_cfg.reasoning.params,
    )
    # Intentionally do NOT use history for the reasoning step to avoid resending images

    receipt = state.get("receipt", "")

    if receipt:
        analysis_prompt = get_prompt(
            app_cfg, "validate", language=app_cfg.selected_language, content=receipt
        )
    else:
        analysis_prompt = (
            "Document processing completed but no text was extracted. "
            "Please check the document format."
        )

    analysis_system = get_prompt(
        app_cfg, "validate-system", language=app_cfg.selected_language
    )
    messages = [
        SystemMessage(content=analysis_system),
        HumanMessage(content=analysis_prompt),
    ]

    try:
        # Use astream for real-time token streaming (visible in debug/full mode)
        analysis_result = ""
        async for chunk in reasoning_llm.astream(messages, config=config):
            content = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
            analysis_result += content

        # Append the reasoning exchange to history for downstream steps
        hist = get_session_history(config)
        await hist.aadd_messages(
            [HumanMessage(content=analysis_prompt), AIMessage(content=analysis_result)]
        )
        return {
            "validation": analysis_result,
        }
    except Exception as e:
        # Return concise message by default; include traceback when debug_mode is enabled
        if app_cfg.debug_mode:
            debug_details = traceback.format_exc()
            message = f"Analysis failed: {e.__class__.__name__}: {e}\n\n<debug>\n{debug_details}\n</debug>"
        else:
            message = f"Analysis failed. {str(e)}."
        return {"validation": message}


# ---------------------------
# User interactions nodes
# ---------------------------
async def ask_user(state: GState, config: RunnableConfig) -> GState:
    """
    Interrupt to wait for user question.
    On first run (after validation), interrupts with empty question.
    On subsequent runs, processes the user's question.
    """
    # Interrupt and wait for user input
    user_question = interrupt(
        value={
            "type": "awaiting_question",
            "receipt": state.get("receipt", ""),
            "validation": state.get("validation", ""),
        }
    )

    return {"user_question": user_question}


async def apply_feedback(state: GState, config: RunnableConfig) -> GState:
    """
    Answer user's question using reasoning model with conversation history.
    Streams response for real-time display and includes metrics tracking.
    """
    app_cfg = app_config_from_dict(state["app_config"])
    user_question = state.get("user_question")

    if not user_question or user_question.strip() == "":
        # No question, end the conversation
        return {"continue_chat": False}

    # Get reasoning model
    reasoning_llm = ai_chat(
        app_cfg.available_models.find_model(
            app_cfg.reasoning.provider,
            app_cfg.reasoning.host,
            app_cfg.reasoning.model_id,
        ),
        app_cfg.reasoning.params,
    )

    # Use conversation history (already has receipt content from analyze node)
    hist = get_session_history(config)

    # Add user question to history
    await hist.aadd_messages([HumanMessage(content=user_question)])

    # Build messages from history
    messages = hist.messages

    # Stream response with history context
    response_text = ""
    async for chunk in reasoning_llm.astream(messages, config=config):
        content = chunk.content if isinstance(chunk.content, str) else str(chunk.content)
        response_text += content

    # Add response to history
    await hist.aadd_messages([AIMessage(content=response_text)])

    # Continue chat loop (will go back to ask_user)
    return {
        "chat_response": response_text,
        "continue_chat": True,
    }


# ---------------------------
# Routing helpers / graph
# ---------------------------


def should_continue_recognition(state: GState) -> str:
    """
    Routing function to determine if more segments need recognition.

    Returns "recognize" if there are more segments, "analyze" if all done.
    """
    current = state.get("current_segment", 0)
    total = state.get("total_segments", 1)

    if current < total:
        return "recognize"
    else:
        return "analyze"


def should_continue_chat(state: GState) -> str:
    """
    Route back to ask_user for another question or END.

    Returns "ask_user" to continue chat loop, END to finish.
    """
    if state.get("continue_chat", False):
        return "ask_user"
    return END


def create_document_processing_graph(
    checkpointer: BaseCheckpointSaver[str],
) -> CompiledStateGraph[GState, None, GState, GState]:
    g = StateGraph(GState)

    # nodes
    g.add_node("bootstrap", bootstrap)
    g.add_node("prepare_input", prepare_input)
    g.add_node("recognize", recognize)
    g.add_node("analyze", analyze)
    g.add_node("validate", validate)
    g.add_node("ask_user", ask_user)
    g.add_node("apply_feedback", apply_feedback)

    # flow
    g.add_edge(START, "bootstrap")
    g.add_edge("bootstrap", "prepare_input")

    # Loop through all segments
    g.add_conditional_edges(
        "prepare_input",
        should_continue_recognition,
        {"recognize": "recognize", "analyze": "analyze"},
    )
    g.add_conditional_edges(
        "recognize",
        should_continue_recognition,
        {"recognize": "recognize", "analyze": "analyze"},
    )

    g.add_edge("analyze", "validate")
    g.add_edge("validate", "ask_user")
    g.add_edge("ask_user", "apply_feedback")
    g.add_conditional_edges(
        "apply_feedback",
        should_continue_chat,
        {"ask_user": "ask_user", END: END},
    )

    return g.compile(checkpointer=checkpointer)


# ---------------------------
# External invocation (async)
# ---------------------------


async def invoke_graph(
    uploaded_file,  # Streamlit UploadedFile
    app_config: AppConfig,
    callables: list[Any],
    thread_id: str,
    checkpointer: BaseCheckpointSaver[str],
) -> dict[str, Any]:

    # Persist input to in-memory blob store; returns mem://file/<id>
    input_uri = InputProcessor.persist_input(uploaded_file)

    initial_state: GState = {
        "input_uri": input_uri,
        "app_config": as_dict(app_config),
        "session_id": thread_id,
    }

    graph_runnable = create_document_processing_graph(checkpointer)

    config: RunnableConfig = {
        "callbacks": callables,
        "configurable": {"thread_id": thread_id, "session_id": thread_id},
    }
    return await graph_runnable.ainvoke(initial_state, config=config)
