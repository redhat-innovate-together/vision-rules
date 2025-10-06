import re
from typing import Dict

import streamlit as st

from src.config import get_config, sync_config
from src.prompts import DEFAULT_PROMPTS

st.title("Prompts & Language")

lang_names = {"cz": "Czech", "en": "English"}

# Handle reset flag before any widgets are created
if st.session_state.get("_reset_prompts_flag"):
    reset_lang = st.session_state.get("_reset_prompts_lang")
    if reset_lang:
        # Reset custom prompts in config
        cfg = get_config()
        curr = cfg.custom_prompts
        if reset_lang in curr:
            curr.pop(reset_lang)
            cfg.custom_prompts = curr

        # Reset session state values for text areas
        default_lang_prompts = DEFAULT_PROMPTS.get(reset_lang, {})
        for key in default_lang_prompts.keys():
            session_key = f"ta_{reset_lang}_{key}"
            if session_key in st.session_state:
                del st.session_state[session_key]

    # Clear flags
    del st.session_state["_reset_prompts_flag"]
    if "_reset_prompts_lang" in st.session_state:
        del st.session_state["_reset_prompts_lang"]
    st.rerun()

cfg = get_config()
language = st.selectbox(
    "Select language:",
    options=list(lang_names.keys()),
    index=[*lang_names].index(cfg.selected_language),
    format_func=lambda x: lang_names.get(x, x),
    help="This language is used across the app (chat and analysis).",
    key="selected_language",
    on_change=lambda: sync_config(
        "selected_language", st.session_state["selected_language"]
    ),
)

st.subheader("Edit prompt templates")
st.caption(
    "Templates must keep variable placeholders like {today}, {content}, {segments}, {num_segments}, {segment_hint}, {current_segment}, {total_segments}. Changes are saved automatically."
)


def missing_vars(default_text: str, new_text: str) -> list[str]:
    """Check for missing variable placeholders."""
    pattern = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
    req = set(pattern.findall(default_text))
    got = set(pattern.findall(new_text))
    return sorted(list(req - got))


def estimate_text_area_height(
    text: str,
    *,
    min_height_px: int = 200,
    max_height_px: int = 600,
    chars_per_line: int = 92,
    line_height_px: int = 22,
) -> int:
    """Estimate a sensible height for a Streamlit text_area based on content.

    Counts visual lines by wrapping long lines to `chars_per_line` and multiplies
    by `line_height_px`, clamped between `min_height_px` and `max_height_px`.
    """
    logical_lines: list[str] = text.splitlines() or [""]
    wrapped_lines: int = 0
    for line in logical_lines:
        length: int = len(line)
        visual_lines: int = max(1, (length + chars_per_line - 1) // chars_per_line)
        wrapped_lines += visual_lines

    buffered_lines: int = wrapped_lines + 1
    estimated_height: int = buffered_lines * line_height_px
    return max(min_height_px, min(max_height_px, estimated_height))


def validate_and_save_prompts(current_language: str) -> None:
    """Validate all prompts and save if valid."""
    cfg = get_config()
    default_lang_prompts = DEFAULT_PROMPTS.get(current_language, {})

    # Collect current values from session state
    updated: Dict[str, str] = {}
    for key in default_lang_prompts.keys():
        session_key = f"ta_{current_language}_{key}"
        if session_key in st.session_state:
            updated[key] = st.session_state[session_key]

    # Validate all prompts
    problems: list[str] = []
    for key, default_text in default_lang_prompts.items():
        if key in updated:
            missing = missing_vars(default_text, updated[key])
            if missing:
                problems.append(f"`{key}` missing variables: {', '.join(missing)}")

    # Save if valid
    if not problems:
        curr = cfg.custom_prompts
        curr_lang = curr.get(current_language, {})
        curr_lang.update(updated)
        curr[current_language] = curr_lang
        cfg.custom_prompts = curr


default_lang_prompts: Dict[str, str] = DEFAULT_PROMPTS.get(language, {})
user_lang_prompts: Dict[str, str] = get_config().custom_prompts.get(language, {})

# Build editable map with defaults overlaid by user edits
editable_prompts: Dict[str, str] = {**default_lang_prompts, **user_lang_prompts}

tabs = st.tabs(list(editable_prompts.keys()) or ["info"])

if not editable_prompts:
    with tabs[0]:
        st.info("No prompts available for this language.")
else:
    # Track validation issues
    validation_issues: Dict[str, list[str]] = {}

    for (prompt_key, _), tab in zip(editable_prompts.items(), tabs):
        with tab:
            st.write(f"Template key: `{prompt_key}`")
            # Compute dynamic height based on current session value
            session_key = f"ta_{language}_{prompt_key}"
            current_value: str = st.session_state.get(
                session_key, editable_prompts[prompt_key]
            )
            dynamic_height: int = estimate_text_area_height(current_value)
            value = st.text_area(
                label=f"{prompt_key}",
                value=editable_prompts[prompt_key],
                height=dynamic_height,
                key=session_key,
                on_change=lambda: validate_and_save_prompts(language),
            )

            # Show validation warning if variables are missing
            if prompt_key in default_lang_prompts:
                missing = missing_vars(default_lang_prompts[prompt_key], value)
                if missing:
                    st.warning(f"⚠️ Missing required variables: {', '.join(missing)}")
                    validation_issues[prompt_key] = missing

    # Show overall status
    if validation_issues:
        st.error(
            f"⚠️ {len(validation_issues)} prompt(s) have validation issues. Fix missing variables to enable auto-save."
        )
    else:
        st.success("✓ All prompts valid. Changes saved automatically.")

    # Reset button
    if st.button("Reset to defaults", type="secondary"):
        # Set flag to trigger reset on next rerun
        st.session_state["_reset_prompts_flag"] = True
        st.session_state["_reset_prompts_lang"] = language
        st.rerun()
