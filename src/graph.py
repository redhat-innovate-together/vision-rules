# pip install langgraph langchain-ollama pillow docling pypdfium2
from typing import TypedDict, Literal, Any
from PIL import Image
from langchain_core.callbacks import Callbacks
from langchain_core.runnables import RunnableConfig
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage

from src.config import AppConfig, ModelParams, app_config_from_dict, as_dict
from src.input_processor import InputProcessor
from src import InputLike
from src.model_discovery import DiscoveredModel
from src.services import DoclingOcrService, DoclingVlmService
from src.prompts import get_prompt


class GState(TypedDict, total=False):
    # inputs
    input: InputLike
    messages: list[BaseMessage]

    # configuration
    app_config: dict[str, Any]

    # produced
    text: str
    images: list[Image.Image]
    analysis: str
    analysis_complete: bool

    # review
    qc_score: float
    needs_review: bool
    review: dict[str, Any]  # {approved: bool, notes: str, patch: {...}}

    # misc
    meta: dict[str, Any]
    markdown: str  # used by apply_feedback_node
    analysis_prompt_used: str
    analysis_system_used: str


def ai_chat(
    model_info: DiscoveredModel,
    model_params: ModelParams,
) -> ChatOpenAI:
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


# ---------------------------
# Extraction strategy NODES
# ---------------------------


async def extract_docling_ocr_node(state: GState) -> GState:
    converter = DoclingOcrService()
    text, images = converter.convert(state["input"])
    return {**state, "text": text, "images": images}


async def extract_docling_vlm_node(state: GState) -> GState:
    app_cfg = app_config_from_dict(state["app_config"])
    language = app_cfg.selected_language

    # resolve model from app config
    vlm_model_location = app_cfg.vlm
    vlm_model_config = app_cfg.available_models.find_model(
        vlm_model_location.provider,
        vlm_model_location.host,
        vlm_model_location.model_id,
    )

    # DoclingVlmService expects its own config
    svc_cfg = {
        "base_url": vlm_model_config.endpoint,
        "model_name": vlm_model_config.model_id,
        "api_key": vlm_model_location.params.api_key,
        "timeout": 120,
        "language": language,
    }
    converter = DoclingVlmService(config=svc_cfg, language=language)
    text, images = converter.convert(state["input"])
    return {**state, "text": text, "images": images}


async def vlm_recognition_node(state: GState, config: RunnableConfig) -> GState:
    app_cfg = app_config_from_dict(state["app_config"])
    language = app_cfg.selected_language

    # Build the VLM Runnable (ChatOpenAI)
    vlm_llm = ai_chat(
        app_cfg.available_models.find_model(
            app_cfg.vlm.provider, app_cfg.vlm.host, app_cfg.vlm.model_id
        ),
        app_cfg.vlm.params,
    )

    images = InputProcessor.to_images(state["input"])
    text_parts: list[str] = []

    for page_idx, img in enumerate(images, start=1):
        # prompt per page
        vlm_prompt = get_prompt(app_cfg, "vlm", language=language, page_idx=page_idx)
        message = HumanMessage(
            content=[
                {"type": "text", "text": vlm_prompt},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{InputProcessor.to_base64(img)[0]}"
                    },
                },
            ]
        )

        try:
            # IMPORTANT: pass `config` so callbacks propagate
            msg = await vlm_llm.ainvoke([message], config=config)
            text_parts.append(
                msg.content if isinstance(msg.content, str) else str(msg.content)
            )
        except Exception as e:
            emsg = str(e)
            if "api_key" in emsg.lower():
                raise ValueError(
                    f"API key error: {emsg}. Configure your API key in settings."
                )
            elif "vision" in emsg.lower() or "image" in emsg.lower():
                raise ValueError(
                    f"Vision model error: {emsg}. "
                    f"Use a vision-capable model or switch to 'docling->ocr' strategy."
                )
            else:
                raise RuntimeError(
                    f"Model invocation failed: {emsg}. Check your model configuration."
                )

    text = "\n\n".join(text_parts)
    return {**state, "text": text, "images": images}


# ---------------------------
# QC / Review nodes (unchanged)
# ---------------------------


async def auto_check_node(state: GState, config: RunnableConfig) -> GState:
    text = state.get("text", "")
    pages = state.get("meta", {}).get("pages", len(state.get("images", []) or []) or 1)
    length_ok = len(text) > 400 or pages > 1
    has_words = any(
        tok in text.lower()
        for tok in ["abstract", "introduction", "invoice", "total", "summary", "date"]
    )
    qc = 0.5 * (1.0 if length_ok else 0.0) + 0.5 * (1.0 if has_words else 0.0)
    needs = qc < 0.6
    return {**state, "qc_score": qc, "needs_review": needs}


async def human_review_node(state: GState, config: RunnableConfig) -> GState:
    return state


async def apply_feedback_node(state: GState, config: RunnableConfig) -> GState:
    review = state.get("review", {}) or {}
    if not review.get("approved", False):
        patch = review.get("patch", {})
        md = patch.get("markdown") or state.get("markdown", "")
        if not patch.get("markdown") and review.get("notes"):
            md = (md or "") + f"\n\n> Reviewer notes:\n{review['notes']}"
        return {**state, "markdown": md}
    return state


# ---------------------------
# Chat-oriented nodes (ensure we pass `config` through when invoking LLMs)
# ---------------------------


async def bootstrap(state: GState, config: RunnableConfig) -> GState:
    app_cfg = app_config_from_dict(state["app_config"])
    messages = state.get("messages", [])
    language = app_cfg.selected_language

    if not messages or not isinstance(messages[0], SystemMessage):
        system_content = get_prompt(app_cfg, "bootstrap-system", language=language)
        messages = [SystemMessage(content=system_content)] + messages

    return {**state, "messages": messages}


async def analyze(state: GState, config: RunnableConfig) -> GState:
    app_cfg = app_config_from_dict(state["app_config"])
    language = app_cfg.selected_language

    # Build the VLM Runnable (ChatOpenAI)
    reasoning_llm = ai_chat(
        app_cfg.available_models.find_model(
            app_cfg.reason.provider, app_cfg.reason.host, app_cfg.reason.model_id
        ),
        app_cfg.vlm.params,
    )
    text = state.get("text", "")
    images = state.get("images", [])
    language = app_cfg.selected_language

    if not reasoning_llm:
        return {**state, "analysis": "No model available for analysis"}

    if text:
        analysis_prompt = get_prompt(
            app_cfg,
            "analysis",
            language=language,
            content=text,
            image_count=len(images),
        )
    else:
        analysis_prompt = (
            "Document processing completed but no text was extracted. "
            "Please check the document format and processing strategy."
        )

    try:
        analysis_system = get_prompt(app_cfg, "analysis-system", language=language)
        response = await reasoning_llm.ainvoke(
            [
                SystemMessage(content=analysis_system),
                HumanMessage(content=analysis_prompt),
            ],
            config=config,
        )
        analysis_result = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )
        return {
            **state,
            "analysis": analysis_result,
            "analysis_complete": True,
            "analysis_prompt_used": analysis_prompt,
            "analysis_system_used": analysis_system,
        }
    except Exception as e:
        return {
            **state,
            "analysis": f"Analysis failed: {str(e)}",
            "analysis_complete": False,
        }


# ---------------------------
# Routing helpers / graph
# ---------------------------


def _strategy_from_state(state: GState) -> str:
    app_cfg = app_config_from_dict(state["app_config"])
    return (
        app_cfg.strategy
    )  # expected: "docling->ocr" | "docling->vlm" | "docling+vlm" | "vlm"


async def route_extract_node(state: GState, config: RunnableConfig) -> GState:
    # pass-through; routing is done in add_conditional_edges using _strategy_from_state
    return state


def create_document_processing_graph():
    g = StateGraph(GState)

    # extraction strategy nodes
    g.add_node("route_extract", route_extract_node)
    g.add_node("extract_docling_ocr", extract_docling_ocr_node)
    g.add_node("extract_docling_vlm", extract_docling_vlm_node)
    g.add_node("extract_vlm", vlm_recognition_node)

    # post-extract nodes
    g.add_node("analyze", analyze)
    g.add_node("auto_check", auto_check_node)
    g.add_node("human_review", human_review_node)
    g.add_node("apply_feedback", apply_feedback_node)

    # start -> router
    g.add_edge(START, "route_extract")

    # route by app_config.strategy
    def _route(state: GState) -> str:
        strategy = _strategy_from_state(state)
        if strategy == "docling->ocr":
            return "extract_docling_ocr"
        if strategy == "docling->vlm":
            return "extract_docling_vlm"
        if strategy == "docling+vlm":
            # first OCR, then VLM post-pass: branch to OCR, and wire OCR -> VLM below
            return "extract_docling_ocr"
        if strategy == "vlm":
            return "extract_vlm"
        # default fallback
        return "extract_docling_ocr"

    g.add_conditional_edges(
        "route_extract",
        _route,
        {
            "extract_docling_ocr": "extract_docling_ocr",
            "extract_docling_vlm": "extract_docling_vlm",
            "extract_vlm": "extract_vlm",
        },
    )

    # If docling+vlm, run OCR then VLM (reuse same VLM node)
    # For other strategies, edges from extract_* go straight to analyze.
    def _after_extract(state: GState) -> str:
        strategy = _strategy_from_state(state)
        return "extract_vlm" if strategy == "docling+vlm" else "analyze"

    for node in ["extract_docling_ocr", "extract_docling_vlm", "extract_vlm"]:
        g.add_conditional_edges(
            node, _after_extract, {"extract_vlm": "extract_vlm", "analyze": "analyze"}
        )

    g.add_edge("analyze", "auto_check")
    g.add_conditional_edges(
        "auto_check",
        lambda s: "human_review" if s.get("needs_review") else "apply_feedback",
        {"human_review": "human_review", "apply_feedback": "apply_feedback"},
    )
    g.add_edge("human_review", "apply_feedback")
    g.add_edge("apply_feedback", END)

    return g.compile()


# ---------------------------
# External invocation (async)
# ---------------------------


async def invoke_graph(
    uploaded_file,
    app_config: AppConfig,
    callables,
    thread_id: str = None,
):
    if not isinstance(callables, list):
        raise TypeError("callables must be a list")

    initial_state: GState = {
        "input": uploaded_file,
        "messages": [],
        "app_config": as_dict(app_config),
    }

    graph_runnable = create_document_processing_graph()

    try:
        config: RunnableConfig = {
            "callbacks": callables,  # <-- per-run; propagates everywhere
            "configurable": {
                "thread_id": thread_id or f"doc_processing_{hash(str(uploaded_file))}"
            },
            # You can also add "tags"/"metadata" here if you want them on every node
        }
        result = await graph_runnable.ainvoke(initial_state, config=config)
        return result
    except Exception as e:
        raise e
        return {
            "error": str(e),
            "analysis": f"Error during document processing: {str(e)}",
            "analysis_complete": False,
        }
