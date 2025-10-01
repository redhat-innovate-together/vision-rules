import traceback
from typing import Any, TypedDict

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt

from src import InputLike
from src.config import AppConfig, ModelParams, app_config_from_dict, as_dict
from src.input_processor import InputProcessor
from src.model_discovery import DiscoveredModel
from src.output_processor import parse_vlm_sections
from src.prompts import get_prompt

# ---------------------------
# Serializable graph state
# ---------------------------


class GState(TypedDict, total=False):
    # inputs
    input_uri: str  # db://file/<id>

    # configuration (JSON-serializable only)
    app_config: dict[str, Any]
    session_id: str

    # extraction
    description: str
    details: dict[str, Any]
    image_uri: str

    # analysis
    analysis: str
    analysis_complete: bool
    analysis_prompt_used: str
    analysis_system_used: str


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
# Receipt extraction node
# ---------------------------


async def vlm_recognition_node(state: GState, config: RunnableConfig) -> GState:
    sid = _get_session_id(config)
    app_cfg = app_config_from_dict(state["app_config"])
    vlm_llm = ai_chat(
        app_cfg.available_models.find_model(
            app_cfg.vlm.provider, app_cfg.vlm.host, app_cfg.vlm.model_id
        ),
        app_cfg.vlm.params,
    )
    llm_with_hist = with_history(vlm_llm)

    uri = InputProcessor.to_image_uri(state["input_uri"], sid, scale=2.0)
    vlm_prompt = get_prompt(app_cfg, "vlm", language=app_cfg.selected_language)
    content: list[dict[str, Any]] = [{"type": "text", "text": vlm_prompt}]
    if uri:
        b64 = InputProcessor.uri_to_base64(uri)
        content.append(
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
        )
    turn = HumanMessage(content=content)
    msg = await llm_with_hist.ainvoke([turn], config=config)
    content_str = msg.content if isinstance(msg.content, str) else str(msg.content)
    description_text, details = parse_vlm_sections(content_str)

    result: GState = {"description": description_text, "image_uri": uri}
    if details is not None:
        result["details"] = details
    return result


# ---------------------------
# Analysis node
# ---------------------------


async def analyze(state: GState, config: RunnableConfig) -> GState:
    app_cfg = app_config_from_dict(state["app_config"])
    reasoning_llm = ai_chat(
        app_cfg.available_models.find_model(
            app_cfg.reasoning.provider, app_cfg.reasoning.host, app_cfg.reasoning.model_id
        ),
        app_cfg.reasoning.params,
    )
    # Intentionally do NOT use history for the reasoning step to avoid resending images

    description = state.get("description", "")
    details = state.get("details")

    if description:
        content = description
        if details:
            try:
                # append compact JSON block for structured details
                import json as _json

                content = f"{content}\n\n<details>\n{_json.dumps(details, ensure_ascii=False)}\n</details>"
            except Exception:
                pass
        analysis_prompt = get_prompt(
            app_cfg, "analysis", language=app_cfg.selected_language, content=content
        )
    else:
        analysis_prompt = (
            "Document processing completed but no text was extracted. "
            "Please check the document format."
        )

    analysis_system = get_prompt(
        app_cfg, "analysis-system", language=app_cfg.selected_language
    )
    messages = [
        SystemMessage(content=analysis_system),
        HumanMessage(content=analysis_prompt),
    ]

    try:
        # Pass through config so callbacks receive streaming events during analysis
        response = await reasoning_llm.ainvoke(messages, config=config)
        analysis_result = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
        # Append the reasoning exchange to history for downstream steps
        hist = get_session_history(config)
        await hist.aadd_messages(
            [HumanMessage(content=analysis_prompt), AIMessage(content=analysis_result)]
        )
        return {
            "analysis": analysis_result,
            "analysis_complete": True,
            "analysis_prompt_used": analysis_prompt,
            "analysis_system_used": analysis_system,
        }
    except Exception as e:
        # Return concise message by default; include traceback when debug_mode is enabled
        if app_cfg.debug_mode:
            debug_details = traceback.format_exc()
            message = f"Analysis failed: {e.__class__.__name__}: {e}\n\n<debug>\n{debug_details}\n</debug>"
        else:
            message = f"Analysis failed. {str(e)}."
        return {"analysis": message, "analysis_complete": False}


# ---------------------------
# User interactions nodes
# ---------------------------
async def ask_user_node(state: GState, config: RunnableConfig) -> GState:
    return {}


async def apply_feedback_node(state: GState, config: RunnableConfig) -> GState:
    return {}


# ---------------------------
# Routing helpers / graph
# ---------------------------


def create_document_processing_graph(
    checkpointer: BaseCheckpointSaver[str],
) -> CompiledStateGraph[GState, None, GState, GState]:
    g = StateGraph(GState)

    # nodes
    g.add_node("bootstrap", bootstrap)
    g.add_node("extract_vlm", vlm_recognition_node)

    g.add_node("analyze", analyze)
    g.add_node("ask_user", ask_user_node)
    g.add_node("apply_feedback", apply_feedback_node)

    # flow
    g.add_edge(START, "bootstrap")
    g.add_edge("bootstrap", "extract_vlm")
    g.add_edge("extract_vlm", "analyze")
    g.add_edge("analyze", "ask_user")
    g.add_edge("ask_user", "apply_feedback")
    g.add_edge("apply_feedback", END)

    return g.compile(checkpointer=checkpointer)


# ---------------------------
# External invocation (async)
# ---------------------------


async def invoke_graph(
    uploaded_file: InputLike,
    app_config: AppConfig,
    callables: list[Any],
    thread_id: str,
    checkpointer: BaseCheckpointSaver[str] = InMemorySaver(),
) -> dict[str, Any]:

    # Persist input to blob store; returns mem://file/<id> (default) or db://file/<id>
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
