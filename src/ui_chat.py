import asyncio
from typing import Optional
from langchain_openai import ChatOpenAI
from langfuse.langchain import CallbackHandler
import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage

from src import DEFAULT_MAX_TOKENS
from src.graph import invoke_graph
from src.st_cb import StreamlitCallbackHandler, MetricsCallback


def configure_model(
    provider: str,
    model_info: dict,
    temperature: float,
    api_key: str,
    max_tokens: int = DEFAULT_MAX_TOKENS,
):
    """Create model configuration based on provider and model info."""
    base_url = model_info["endpoint"]
    model_name = model_info["model_id"]

    # Provider-specific configurations
    if provider == "openai":
        return ChatOpenAI(
            base_url=f"{base_url}/v1",
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=True,
            stream_usage=True,
        )
    elif provider == "gemini":
        return ChatOpenAI(
            base_url=f"{base_url}/v1beta/openai",
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=True,
            stream_usage=True,
        )
    else:
        # Local providers (ollama, mlx, etc.) typically don't need API keys
        return ChatOpenAI(
            base_url=f"{base_url}/v1",
            api_key="not-needed",
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=True,
            stream_usage=True,
        )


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
) -> None:
    """
    Display the analysis results from the graph processing.

    Args:
        result: Result dictionary from graph processing
        filename: Original filename for downloads
        processing_container: Container to clear before showing results
    """
    # Clear previous processing content
    if processing_container:
        processing_container.empty()

    # Check if processing was successful
    if result.get("error"):
        st.error(f"Processing failed: {result['error']}")
        return

    st.success("Document analysis complete!")

    # Get results from the graph state
    text = result.get("text", "")
    analysis = result.get("analysis", "")
    images = result.get("images", [])
    strategy = result.get("strategy", "unknown")
    analysis_complete = result.get("analysis_complete", False)

    # Display results in tabs
    tab1, tab2, tab3 = st.tabs(["🔍 Analysis", "📝 Extracted Text", "🖼️ Images"])

    with tab1:
        st.subheader("Document Analysis")
        if analysis_complete and analysis:
            st.markdown(analysis)

            # Download button for analysis
            st.download_button(
                label="Download Analysis",
                data=analysis,
                file_name=f"{filename.replace('.pdf', '')}-analysis.md",
                mime="text/markdown",
            )
        else:
            st.warning("Analysis not completed or unavailable")

    with tab2:
        st.subheader(f"Extracted Text (Strategy: {strategy})")
        if text:
            st.markdown(text)

            # Download button for extracted text
            st.download_button(
                label="Download Extracted Text",
                data=text,
                file_name=f"{filename.replace('.pdf', '')}-extracted.md",
                mime="text/markdown",
            )
        else:
            st.warning("No text was extracted from the document")

    with tab3:
        st.subheader("Extracted Images")
        if images:
            st.write(f"Found {len(images)} images in the document:")
            for i, img in enumerate(images, 1):
                st.image(img, caption=f"Image {i}", width="stretch")
        else:
            st.info("No images were extracted from the document")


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
        st.rerun()


# Main chat interface
st.title("💬 Receipts Analyzer")
st.markdown(
    "Process your invoices and receipts with LLMs according to the rules defined in natural language."
)

# Show selected model info
if (
    st.session_state["selected_provider"]
    and st.session_state["selected_model"]
    and st.session_state["selected_host"]
):
    st.info(
        f"🤖 Using: **{st.session_state['selected_model']['model_id']}** from **{st.session_state['selected_provider']}** ({st.session_state['selected_model']['host']})"
    )

    # Show selected language and whether overrides exist
    selected_lang = st.session_state.get("selected_language", "cz")
    overrides = st.session_state.get("custom_prompts", {}).get(selected_lang, {})
    st.caption(
        f"Language: {('Czech' if selected_lang == 'cz' else 'English')} · Custom prompts: {'yes' if overrides else 'no'}"
    )

    model = configure_model(
        st.session_state["selected_provider"],
        st.session_state["selected_model"],
        st.session_state["temperature"],
        st.session_state["api_key"],
        st.session_state["max_tokens"],
    )

    # Upload file
    uploaded_file = st.file_uploader("Upload a PDF or PNG file", type=["pdf", "png"])
    if uploaded_file:
        st.info(f"Uploaded: {uploaded_file.name} ({uploaded_file.size} bytes)")

    # Strategy selection
    strategy = st.selectbox(
        "Select processing strategy:",
        ["docling->ocr", "vlm", "docling+vlm"],
        index=0,
        help="Choose how to process the document",
    )

    # Process button
    if st.button("Process file", type="primary") and uploaded_file is not None:

        # Process the AI's response and handles graph events using the callback mechanism
        with st.container() as processing_container:
            try:
                # Create callback handlers
                st_callback = StreamlitCallbackHandler(
                    chat_container=processing_container
                )
                metrics_callback = MetricsCallback()
                langfuse_handler = CallbackHandler()

                with st.spinner("Processing document..."):
                    result = asyncio.run(
                        invoke_graph(
                            uploaded_file,
                            strategy,
                            model,
                            [st_callback, metrics_callback, langfuse_handler],
                            language=st.session_state.get("selected_language", "cz"),
                        )
                    )

                # Get metrics from callback
                metrics = metrics_callback.get_metrics()
                st_callback.stop_spinner("Processing completed", state="complete")

                # Display the analysis results
                display_analysis_results(
                    result, uploaded_file.name, processing_container
                )

                # Display metrics information
                if metrics and metrics.get("metrics_summary"):
                    st.caption(metrics.get("metrics_summary"))

                # Debug: show which prompts were used
                with st.expander("Show prompts used"):
                    if result.get("analysis_system_used"):
                        st.markdown("**analysis-system**")
                        st.code(result["analysis_system_used"])
                    if result.get("analysis_prompt_used"):
                        st.markdown("**analysis**")
                        st.code(result["analysis_prompt_used"])

                # Store analysis in session state for chat
                if result.get("analysis"):
                    analysis_msg = AIMessage(
                        content=f"Document analysis: {result['analysis']}"
                    )
                    analysis_msg.metrics = metrics
                    st.session_state["messages"].append(analysis_msg)

            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st_callback.stop_spinner("Failed", state="error")
                st.session_state["messages"].append(AIMessage(content=error_msg))

else:
    st.info(
        "⚠️ Please select and configure a model in the settings page to start chatting."
    )

    # Show existing messages even when no model is selected
    for msg in st.session_state["messages"]:
        display_message(msg)
