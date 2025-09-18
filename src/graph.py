# pip install langgraph langchain-ollama pillow docling pypdfium2
from typing import TypedDict, Literal, Any
from PIL import Image
from langchain_core.callbacks import Callbacks
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from src.input_processor import InputProcessor


from src import InputLike
from src.services import DoclingOcrService, DoclingVlmService
from src.prompts import get_prompt

Strategy = Literal["docling->ocr", "docling->vlm", "docling+vlm", "vlm"]


class GState(TypedDict, total=False):
    # inputs
    input: InputLike
    strategy: Strategy
    messages: list[BaseMessage]  # Chat messages
    language: str  # Language code ('cz' or 'en')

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
    model: ChatOpenAI


Strategy = Literal["docling->ocr", "docling->vlm", "docling+vlm", "vlm"]


async def vlm_recognition(
    model: ChatOpenAI,
    image: Image,
    page_idx: int,
    language: str = "cz",
    callbacks: Callbacks = None,
) -> str:
    """Perform VLM recognition on an image using language-specific prompts."""

    # Validate that model has necessary configuration for VLM
    if not (hasattr(model, "openai_api_key") and model.openai_api_key) and not (
        hasattr(model, "client") and model.client and hasattr(model.client, "api_key")
    ):
        raise ValueError(
            "API key is required for VLM recognition. Please configure your API key in the UI settings."
        )

    # Get the VLM prompt for the specific language
    vlm_prompt = get_prompt("vlm", language, page_idx=page_idx)

    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": vlm_prompt,
            },
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{InputProcessor.to_base64(image)[0]}"
                },
            },
        ]
    )

    config = {"callbacks": callbacks} if callbacks else {}

    try:
        msg = await model.ainvoke([message], config=config)
        return msg.content if isinstance(msg.content, str) else str(msg.content)
    except Exception as e:
        error_msg = str(e)
        if "api_key" in error_msg.lower():
            raise ValueError(
                f"API key error: {error_msg}. "
                f"Please configure your API key in the UI settings."
            )
        elif "vision" in error_msg.lower() or "image" in error_msg.lower():
            raise ValueError(
                f"Vision model error: {error_msg}. "
                f"Please use a vision-capable model or switch to 'docling->ocr' strategy."
            )
        else:
            raise RuntimeError(
                f"Model invocation failed: {error_msg}. "
                f"Please check your model configuration."
            )


# -------- nodes --------
async def extract_node(state: GState) -> GState:
    strategy = state["strategy"]
    input = state["input"]
    model = state["model"]
    text = ""
    images = []

    if strategy == "docling->ocr" or strategy == "docling+vlm":
        converter = DoclingOcrService()
        text, images = converter.convert(input)
        return {**state, "text": text, "images": images}

    if strategy == "docling->vlm":
        language = state.get("language", "cz")

        # Extract configuration from the model for DoclingVlmService
        base_url = model.base_url or "http://localhost:11434"
        # Clean up base_url - remove /v1 or /v1beta/openai suffixes
        if base_url.endswith("/v1"):
            base_url = base_url.rstrip("/v1")
        elif base_url.endswith("/v1beta/openai"):
            base_url = base_url.rstrip("/v1beta/openai")

        config = {
            "base_url": base_url,
            "model_name": model.model_name,
            "api_key": model.api_key or "not-needed",
            "timeout": 120,
            "language": language,
        }

        converter = DoclingVlmService(config=config, language=language)
        text, images = converter.convert(input)
        return {**state, "text": text, "images": images}

    if strategy == "vlm":
        images = InputProcessor.to_images(input)
        language = state.get("language", "cz")
        text_parts = []
        for i, img in enumerate(images, 1):
            # Callbacks are passed through the graph execution config
            result = await vlm_recognition(model, img, i, language)
            text_parts.append(result)
        text = "\n\n".join(text_parts)
        return {**state, "text": text, "images": images}

    return END


async def auto_check_node(s: GState) -> GState:
    """Tiny heuristic; replace with your real QC."""
    text = s.get("text", "")
    pages = s.get("meta", {}).get("pages", 1)
    length_ok = len(text) > 400 or pages > 1
    has_words = any(
        tok in text.lower()
        for tok in ["abstract", "introduction", "invoice", "total", "summary", "date"]
    )
    qc = 0.5 * (1.0 if length_ok else 0.0) + 0.5 * (1.0 if has_words else 0.0)
    needs = qc < 0.6
    return {**s, "qc_score": qc, "needs_review": needs}


async def human_review_node(s: GState) -> GState:
    """This node expects external input to populate s['review']."""
    # No work here. You’ll pause before this node and resume the run with {"review": {...}}
    return s


async def apply_feedback_node(s: GState) -> GState:
    """Merge user's patch/notes."""
    review = s.get("review", {}) or {}
    if not review.get("approved", False):
        # allow a simple patch: replace markdown or append notes
        patch = review.get("patch", {})
        md = patch.get("markdown") or s.get("markdown", "")
        if not patch.get("markdown") and review.get("notes"):
            md = (md or "") + f"\n\n> Reviewer notes:\n{review['notes']}"
        return {**s, "markdown": md}
    return s


# -------- chat-oriented nodes for langchain integration --------
async def bootstrap(s: GState) -> GState:
    """Bootstrap node with SystemMessage at the beginning."""
    messages = s.get("messages", [])
    language = s.get("language", "cz")

    # Add system message if not already present
    if not messages or not isinstance(messages[0], SystemMessage):
        system_content = get_prompt("bootstrap-system", language)
        system_msg = SystemMessage(content=system_content)
        messages = [system_msg] + messages

    return {**s, "messages": messages}


async def analyze(s: GState) -> GState:
    """Analyze and summarize the extracted document content."""
    text = s.get("text", "")
    images = s.get("images", [])
    model = s.get("model")
    language = s.get("language", "cz")

    if not model:
        return {**s, "analysis": "No model available for analysis"}

    # Create analysis prompt based on available content
    if text:
        analysis_prompt = get_prompt(
            "analysis", language, content=text, image_count=len(images)
        )
    else:
        analysis_prompt = "Document processing completed but no text was extracted. Please check the document format and processing strategy."

    try:
        # Add system message for analysis context
        analysis_system = get_prompt("analysis-system", language)
        system_message = SystemMessage(content=analysis_system)
        analysis_message = HumanMessage(content=analysis_prompt)

        response = await model.ainvoke([system_message, analysis_message])
        analysis_result = (
            response.content
            if isinstance(response.content, str)
            else str(response.content)
        )

        return {
            **s,
            "analysis": analysis_result,
            "analysis_complete": True,
            "analysis_prompt_used": analysis_prompt,
            "analysis_system_used": analysis_system,
        }
    except Exception as e:
        return {
            **s,
            "analysis": f"Analysis failed: {str(e)}",
            "analysis_complete": False,
        }


# -------- document processing graph --------
def create_document_processing_graph(llm: ChatOpenAI):
    """Create a graph for document processing with optional dynamic model."""
    doc_graph = StateGraph(GState)
    doc_graph.add_node("extract", extract_node)
    doc_graph.add_node("analyze", analyze)
    doc_graph.add_node("auto_check", auto_check_node)
    doc_graph.add_node("human_review", human_review_node)
    doc_graph.add_node("apply_feedback", apply_feedback_node)

    doc_graph.add_edge(START, "extract")
    # extract_node handles all strategies internally, so always go to analyze
    doc_graph.add_edge("extract", "analyze")
    doc_graph.add_edge("analyze", "auto_check")
    doc_graph.add_conditional_edges(
        "auto_check",
        lambda s: "human_review" if s.get("needs_review") else "apply_feedback",
        {"human_review": "human_review", "apply_feedback": "apply_feedback"},
    )
    doc_graph.add_edge("human_review", "apply_feedback")
    doc_graph.add_edge("apply_feedback", END)

    # Don't use checkpointer for now to avoid serialization issues
    return doc_graph.compile()


# Function to invoke the compiled graph externally (async)
async def invoke_graph(
    uploaded_file,
    strategy,
    model,
    callables,
    thread_id: str = None,
    language: str = "cz",
):
    """Invoke the graph with callbacks for token consumption tracking."""
    # Ensure the callables parameter is a list as you can have multiple callbacks
    if not isinstance(callables, list):
        raise TypeError("callables must be a list")

    # Create a graph instance with the provided model
    graph_runnable = create_document_processing_graph(model)

    # Create initial state for document processing
    initial_state = {
        "input": uploaded_file,
        "strategy": strategy or "docling->ocr",
        "model": model,
        "messages": [],
        "language": language,
    }

    # Invoke the graph with the initial state and callback configuration
    # Include thread_id for checkpointer compatibility
    try:
        config = {
            "callbacks": callables,
            "configurable": {
                "thread_id": thread_id or f"doc_processing_{hash(str(uploaded_file))}"
            },
        }
        result = await graph_runnable.ainvoke(
            initial_state,
            config=config,
        )
        return result
    except Exception as e:
        # Return error information that can be processed by the UI
        return {
            "error": str(e),
            "analysis": f"Error during document processing: {str(e)}",
            "analysis_complete": False,
        }
