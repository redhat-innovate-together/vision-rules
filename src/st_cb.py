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
    AI tokens stream plainly; tool calls/results go into collapsed expanders.
    Works even if callbacks fire on a worker thread.
    """

    def __init__(self, chat_container: st.delta_generator.DeltaGenerator = None):
        # capture ctx from the main Streamlit thread
        self._ctx = get_script_run_ctx() if get_script_run_ctx else None

        # Pre-create UI anchors in the main thread
        self.chat_container = chat_container or st.chat_message("assistant")
        with self.chat_container:
            self._spinner_placeholder = st.empty()
            self._ai_placeholder = st.empty()
            self._tools_area = st.container()
        self._ai_buf = []
        self._tool_blocks: dict[str, dict[str, Any]] = {}
        self._should_clear_buffer = False

    def _ensure_ctx(self):
        # Bind this (possibly worker) thread to Streamlit run ctx
        if add_script_run_ctx and self._ctx:
            try:
                add_script_run_ctx(ctx=self._ctx)
            except Exception:
                pass

    def _start_spinner(self):
        self._ensure_ctx()
        self._status = self._spinner_placeholder.status("Thinking...", expanded=False)

    def stop_spinner(self, msg: str, state="complete"):
        self._ensure_ctx()
        if hasattr(self, "_status") and self._status:
            self._status.update(label=f"{msg}", state=state)

    # ---- LLM (AI) ----
    def on_llm_start(self, *_, **__):
        self._ensure_ctx()
        # Don't clear the buffer immediately - let users read the previous content
        # Mark that we should clear on the first new token
        self._should_clear_buffer = True
        self._start_spinner()

    def on_llm_new_token(self, token: str, *_, **__):
        self._ensure_ctx()
        # Clear buffer on first token of a new LLM call
        if self._should_clear_buffer:
            self._ai_buf = []
            self._should_clear_buffer = False

        self._ai_buf.append(token)
        self._ai_placeholder.write("".join(self._ai_buf))

    def on_llm_end(self, *_, **__):
        self._ensure_ctx()
        self._ai_placeholder.write("".join(self._ai_buf))

    def on_llm_error(self, error: Exception, *_, **__):
        self._ensure_ctx()
        self._ai_placeholder.error(str(error))

    # ---- ChatModel (explicit hooks for ChatOpenAI et al.) ----
    def on_chat_model_start(self, *_, **__):
        # Mirror LLM start behavior to support chat model callbacks
        self.on_llm_start()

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
        self._ensure_ctx()
        blk = self._tool_blocks.get(run_id)
        if blk:
            blk["res_ph"].code(_pretty_json(output), language="json")

    def on_tool_error(self, error: Exception, run_id: str, *_, **__):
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
