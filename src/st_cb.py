# streamlit_cb.py
import json
import time
from typing import Any

import streamlit as st
from langchain.callbacks.base import BaseCallbackHandler

# Streamlit context helpers (version-safe)
try:
    from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
except Exception:
    get_script_run_ctx = add_script_run_ctx = None


def _pretty_json(x: Any) -> str:
    try:
        if isinstance(x, str):
            return json.dumps(json.loads(x), indent=2, ensure_ascii=False)
        return json.dumps(x, indent=2, ensure_ascii=False)
    except Exception:
        return str(x)


class StreamlitCallbackHandler(BaseCallbackHandler):
    """
    Streamlit callback handler with configurable verbosity levels.

    Modes:
    - 'minimal': High-level step indicators with timing (e.g., "Extracting with VLM... (2.3s)")
    - 'full': Same status messages as minimal, plus streaming tokens and tool calls
    """

    def __init__(
        self,
        chat_container: st.delta_generator.DeltaGenerator = None,
        mode: str = "minimal",
    ):
        # capture ctx from the main Streamlit thread
        self._ctx = get_script_run_ctx() if get_script_run_ctx else None
        self.mode = mode  # 'minimal' or 'full'

        # Pre-create UI anchors in the main thread
        self.chat_container = chat_container or st.chat_message("assistant")
        with self.chat_container:
            self._status_placeholder = st.empty()
            if mode == "full":
                self._ai_placeholder = st.empty()
                self._tools_area = st.container()

        self._ai_buf = []
        self._tool_blocks: dict[str, dict[str, Any]] = {}
        self._should_clear_buffer = False
        self._current_step = ""
        self._phase_start_time = None

    def _ensure_ctx(self):
        # Bind this (possibly worker) thread to Streamlit run ctx
        if add_script_run_ctx and self._ctx:
            try:
                add_script_run_ctx(ctx=self._ctx)
            except Exception:
                pass

    def update_status(self, message: str, start_timer: bool = True):
        """Update high-level status message with optional timing."""
        self._ensure_ctx()
        self._current_step = message
        if start_timer:
            self._phase_start_time = time.time()
        self._refresh_status_with_timer()

    def _format_elapsed_time(self) -> str:
        """Format elapsed time since phase started."""
        if self._phase_start_time is None:
            return ""
        elapsed = time.time() - self._phase_start_time
        if elapsed < 1:
            return f"{elapsed*1000:.0f}ms"
        elif elapsed < 60:
            return f"{elapsed:.1f}s"
        else:
            mins = int(elapsed // 60)
            secs = elapsed % 60
            return f"{mins}m {secs:.1f}s"

    def _refresh_status_with_timer(self):
        """Refresh the current status message with updated timer."""
        if self._current_step and self._phase_start_time:
            elapsed = self._format_elapsed_time()
            self._status_placeholder.info(f"🔄 {self._current_step} ({elapsed})")
        elif self._current_step:
            self._status_placeholder.info(f"🔄 {self._current_step}")

    def complete_phase(self, message: str):
        """Mark phase as complete with total time."""
        self._ensure_ctx()
        elapsed = self._format_elapsed_time()
        self._status_placeholder.success(f"✅ {message} ({elapsed})")

    # ---- Chain/Node events for graph execution tracking ----
    def on_chain_start(
        self, serialized: dict[str, Any] = None, inputs: dict[str, Any] = None, *, run_id=None, name=None, tags=None, metadata=None, **kwargs
    ):
        """Track when graph nodes start."""
        self._ensure_ctx()

        # Use the 'name' parameter which contains the node name from add_node()
        run_name = name or ""

        # Map node names to user-friendly messages
        if "prepare_input" in run_name:
            self.update_status("Preparing image segments")
        elif "recognize" in run_name:
            # Try to get segment info from inputs if available
            segment_info = ""
            if inputs and isinstance(inputs, dict):
                current = inputs.get("current_segment", 0)
                total = inputs.get("total_segments", 1)
                if total > 1:
                    segment_info = f" ({current + 1}/{total})"
            self.update_status(f"Recognizing content from image{segment_info}")
        elif "analyze" in run_name:
            self.update_status("Merging recognized segments")
        elif "validate" in run_name:
            self.update_status("Validating against rules")
        elif "bootstrap" in run_name:
            self.update_status("Initializing session")

    def on_chain_end(self, outputs: dict[str, Any] = None, *_, **__):
        """Track when graph nodes complete."""
        # Refresh timer one last time for this phase
        self._ensure_ctx()
        self._refresh_status_with_timer()

    # ---- LLM (AI) ----
    def on_llm_start(self, serialized=None, *_, **__):
        self._ensure_ctx()
        # Update timer display on LLM start
        self._refresh_status_with_timer()

        # Mark that we should clear on the first new token (for full mode)
        if self.mode == "full":
            self._should_clear_buffer = True

    def on_llm_new_token(self, token: str, *_, **__):
        self._ensure_ctx()

        # Track token in buffer
        self._ai_buf.append(token)

        # Update timer periodically (every ~10 tokens to avoid too frequent updates)
        if len(self._ai_buf) % 10 == 0:
            self._refresh_status_with_timer()

        # In full mode, also show streamed tokens
        if self.mode == "full":
            # Clear buffer on first token of a new LLM call
            if self._should_clear_buffer:
                self._ai_buf = []
                self._ai_buf.append(token)
                self._should_clear_buffer = False

            self._ai_placeholder.write("".join(self._ai_buf))

    def on_llm_end(self, *_, **__):
        self._ensure_ctx()
        # Final timer update when LLM completes
        self._refresh_status_with_timer()

        # In full mode, also display final buffer
        if self.mode == "full":
            self._ai_placeholder.write("".join(self._ai_buf))

    def on_llm_error(self, error: Exception, *_, **__):
        self._ensure_ctx()
        # Show error in status for both modes
        self._status_placeholder.error(f"❌ Error: {str(error)}")

        # In full mode, also show in AI placeholder
        if self.mode == "full":
            self._ai_placeholder.error(str(error))

    # ---- ChatModel (explicit hooks for ChatOpenAI et al.) ----
    def on_chat_model_start(self, serialized=None, *_, **__):
        # Mirror LLM start behavior to support chat model callbacks
        self.on_llm_start(serialized=serialized)

    def on_chat_model_stream(self, chunk, *_, **__):
        # Extract token/content from chunk and reuse LLM new token behavior
        token = getattr(chunk, "content", None)
        if not isinstance(token, str):
            # Fallbacks some providers use
            token = getattr(chunk, "delta", "") or ""
            token = str(token)
        self.on_llm_new_token(token)

    def on_chat_model_end(self, *_, **__):
        self.on_llm_end()

    def on_chat_model_error(self, error: Exception, *_, **__):
        self.on_llm_error(error)

    # ---- Tools ----
    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, run_id: str, *_, **__
    ):
        if self.mode != "full":
            return  # Only show tool details in full mode

        self._ensure_ctx()
        name = serialized.get("name") or "tool"
        with self._tools_area:
            exp = st.expander(f"🛠️ {name}", expanded=False)
            with exp:
                st.caption("Arguments")
                st.code(_pretty_json(input_str), language="json")
                st.caption("Result")
                res_ph = st.empty()
        self._tool_blocks[run_id] = {"name": name, "res_ph": res_ph}

    def on_tool_end(self, output: str, run_id: str, *_, **__):
        if self.mode != "full":
            return

        self._ensure_ctx()
        blk = self._tool_blocks.get(run_id)
        if blk:
            blk["res_ph"].code(_pretty_json(output), language="json")

    def on_tool_error(self, error: Exception, run_id: str, *_, **__):
        if self.mode != "full":
            return

        self._ensure_ctx()
        blk = self._tool_blocks.get(run_id)
        if blk:
            blk["res_ph"].error(str(error))


class MetricsCallback(BaseCallbackHandler):
    def __init__(self):
        self.reset()

    def reset(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.llm_calls = 0
        self.start_time = None
        self.end_time = None
        self.response_time = 0.0

    # ---- chain timing hooks ----
    def on_chain_start(self, *_args, **_kwargs):
        if not self.start_time:
            self.start_time = time.time()

    def on_chain_end(self, *_args, **_kwargs):
        if self.start_time:
            self.end_time = time.time()
            self.response_time = self.end_time - self.start_time

    def on_chain_error(self, *_args, **_kwargs):
        if self.start_time:
            self.end_time = time.time()
            self.response_time = self.end_time - self.start_time

    # ---- start hooks (both LLM & Chat) ----
    def on_llm_start(self, *_args, **_kwargs):
        self.llm_calls += 1

    def on_chat_model_start(self, *_args, **_kwargs):
        self.llm_calls += 1

    # ---- end hooks (both LLM & Chat) ----
    def on_llm_end(self, response, *_args, **_kwargs):
        self._accumulate_usage(response)

    def on_chat_model_end(self, response, *_args, **_kwargs):
        self._accumulate_usage(response)

    def on_llm_error(self, *_args, **_kwargs):
        pass

    def on_chat_model_error(self, *_args, **_kwargs):
        pass

    def _accumulate_usage(self, response):
        usage = MetricsCallback.extract_usage(response)
        self.prompt_tokens += usage.get("input_tokens", 0) or 0
        self.completion_tokens += usage.get("output_tokens", 0) or 0
        self.total_tokens += usage.get("total_tokens", 0) or 0

    @staticmethod
    def extract_usage(response) -> dict[str, int]:
        """
        Be liberal in what we accept:
        - response.llm_output["token_usage"] or ["usage"]
        - first generation's generation_info.{token_usage|usage}
        - first generation message's response_metadata.{token_usage|usage}
        """

        # 1) provider/runner-level

        lo = getattr(response, "llm_output", {}) or {}
        usage = lo.get("token_usage") or lo.get("usage")
        if usage:
            return usage

        # 2) generation-level + message-level (Gemini puts it here)
        gens = getattr(response, "generations", None)
        if gens:
            first = gens[0][0] if isinstance(gens[0], list) else gens[0]

            # (a) generation_info
            info = getattr(first, "generation_info", {}) or {}
            usage = info.get("token_usage") or info.get("usage")
            if usage:
                return usage

            # (b) message.response_metadata
            msg = getattr(first, "message", None)
            if msg is not None:
                meta = getattr(msg, "response_metadata", {}) or {}
                usage = meta.get("token_usage") or meta.get("usage")
                if usage:
                    return usage

                # (c) **Gemini-specific**: message.usage_metadata
                usage = getattr(msg, "usage_metadata", {}) or {}
                if usage:
                    return usage

        return {}

    @staticmethod
    def format_time(response_time: float) -> str:
        """Format response time into a human-readable string."""
        if response_time < 1:
            return f"⚡ {response_time*1000:.0f}ms"
        elif response_time < 60:
            return f"⏱️ {response_time:.1f}s"
        else:
            mins = int(response_time // 60)
            secs = response_time % 60
            return f"⏰ {mins}m {secs:.1f}s"

    @staticmethod
    def format_tokens(num: int) -> str:
        """Format numbers with k/M notation for better readability."""
        if num >= 1_000_000:
            return f"{num/1_000_000:.2f}M"
        elif num >= 1_000:
            return f"{num/1_000:.1f}k"
        else:
            return str(num)

    def get_usage_summary(self) -> str:
        total = MetricsCallback.format_tokens(self.total_tokens)
        prompt = MetricsCallback.format_tokens(self.prompt_tokens)
        completion = MetricsCallback.format_tokens(self.completion_tokens)
        calls = self.llm_calls
        return f"Total: {total}, Prompt: {prompt}, Completion: {completion} ({calls} calls)"

    def get_metrics_summary(self) -> str:
        """Get a complete summary including timing and token usage."""
        timing = MetricsCallback.format_time(self.response_time)
        usage = self.get_usage_summary()
        return f"{timing}, tokens used: {usage}"

    def get_usage(self) -> dict[str, int]:
        return {
            "total_tokens": self.total_tokens,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "llm_calls": self.llm_calls,
        }

    def get_metrics(self) -> dict:
        """Get complete metrics including timing and token usage."""
        return {
            "metrics_summary": self.get_metrics_summary(),
            "response_time": self.response_time,
            **self.get_usage(),
        }
