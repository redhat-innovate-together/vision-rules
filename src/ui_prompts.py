from typing import Dict

import streamlit as st

from src.prompts import DEFAULT_PROMPTS


st.title("Prompts & Language")


def ensure_session_defaults() -> None:
    if "selected_language" not in st.session_state:
        st.session_state["selected_language"] = "cz"
    if "custom_prompts" not in st.session_state:
        st.session_state["custom_prompts"] = {}


ensure_session_defaults()

lang_names = {"cz": "Czech", "en": "English"}

language = st.selectbox(
    "Select language:",
    options=list(lang_names.keys()),
    index=[*lang_names].index(st.session_state.get("selected_language", "cz")),
    format_func=lambda x: lang_names.get(x, x),
    help="This language is used across the app (chat and analysis).",
)

if language != st.session_state.get("selected_language"):
    st.session_state["selected_language"] = language


st.subheader("Edit prompt templates")
st.caption(
    "Templates must keep variable placeholders like {today}, {content}, {image_count}, {page_idx}."
)

default_lang_prompts: Dict[str, str] = DEFAULT_PROMPTS.get(language, {})
user_lang_prompts: Dict[str, str] = st.session_state.get("custom_prompts", {}).get(
    language, {}
)

# Build editable map with defaults overlaid by user edits
editable_prompts: Dict[str, str] = {**default_lang_prompts, **user_lang_prompts}

tabs = st.tabs(list(editable_prompts.keys()) or ["info"])

if not editable_prompts:
    with tabs[0]:
        st.info("No prompts available for this language.")
else:
    updated: Dict[str, str] = {}
    for (prompt_key, _), tab in zip(editable_prompts.items(), tabs):
        with tab:
            st.write(f"Template key: `{prompt_key}`")
            value = st.text_area(
                label=f"{prompt_key}",
                value=editable_prompts[prompt_key],
                height=220,
                key=f"ta_{language}_{prompt_key}",
            )
            updated[prompt_key] = value

    # Validate placeholders are preserved where present in defaults
    def missing_vars(default_text: str, new_text: str) -> list[str]:
        import re

        pattern = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_]*)\}")
        req = set(pattern.findall(default_text))
        got = set(pattern.findall(new_text))
        return sorted(list(req - got))

    problems: list[str] = []
    for key, default_text in default_lang_prompts.items():
        if key in updated:
            missing = missing_vars(default_text, updated[key])
            if missing:
                problems.append(f"`{key}` missing variables: {', '.join(missing)}")

    cols = st.columns([1, 1])
    with cols[0]:
        if st.button("Save changes", type="primary"):
            if problems:
                st.error("Cannot save. Fix missing variables:\n" + "\n".join(problems))
            else:
                curr = st.session_state.get("custom_prompts", {})
                curr_lang = curr.get(language, {})
                curr_lang.update(updated)
                curr[language] = curr_lang
                st.session_state["custom_prompts"] = curr
                st.success("Saved prompt edits for this language.")

    with cols[1]:
        if st.button("Reset to defaults", type="secondary"):
            curr = st.session_state.get("custom_prompts", {})
            if language in curr:
                curr.pop(language)
                st.session_state["custom_prompts"] = curr
            # Also reset text areas immediately
            for key in default_lang_prompts.keys():
                st.session_state[f"ta_{language}_{key}"] = default_lang_prompts[key]
            st.success("Restored defaults for this language.")
