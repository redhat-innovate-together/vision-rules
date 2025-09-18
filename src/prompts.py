"""Session-aware prompts accessor.

This module loads default templates from YAML and overlays any user-edited
templates stored in `st.session_state['custom_prompts']`.
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import streamlit as st
import yaml


def _load_default_prompts() -> Dict[str, Dict[str, str]]:
    current_dir = Path(__file__).parent
    yaml_path = current_dir / "prompts.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(f"Prompts file not found: {yaml_path}")

    try:
        with open(yaml_path, "r", encoding="utf-8") as file:
            return yaml.safe_load(file)
    except yaml.YAMLError as e:
        raise yaml.YAMLError(f"Error parsing prompts.yaml: {e}") from e


# Load default prompts from YAML
DEFAULT_PROMPTS: Dict[str, Dict[str, str]] = _load_default_prompts()


def _merge_prompts(
    defaults: Dict[str, Dict[str, str]], overrides: Dict[str, Dict[str, str]] | None
) -> Dict[str, Dict[str, str]]:
    merged: Dict[str, Dict[str, str]] = {
        lang: prompts.copy() for lang, prompts in defaults.items()
    }
    if not overrides:
        return merged
    for lang, lang_prompts in overrides.items():
        if lang not in merged:
            merged[lang] = {}
        merged[lang].update(lang_prompts or {})
    return merged


def get_prompt(prompt_type: str, language: str = "cz", **kwargs: Any) -> str:
    """Return a formatted prompt using session-edited templates if available.

    Args:
        prompt_type: Template key (e.g. 'vlm', 'analysis', 'bootstrap-system').
        language: Language code ('cz' or 'en').
        **kwargs: Values to format into the template (must preserve {variables}).

    Raises:
        KeyError: If language or prompt_type is unknown.
    """
    if prompt_type == "docling->ocr":
        return ""

    custom_prompts: Dict[str, Dict[str, str]] | None = st.session_state.get(
        "custom_prompts"
    )
    prompts_by_lang = _merge_prompts(DEFAULT_PROMPTS, custom_prompts)

    if language not in prompts_by_lang:
        raise KeyError(
            f"Language '{language}' not supported. Available: {list(prompts_by_lang.keys())}"
        )

    prompts = prompts_by_lang[language]
    if prompt_type not in prompts:
        raise KeyError(
            f"Prompt type '{prompt_type}' not found in {language} prompts. Available: {list(prompts.keys())}"
        )

    params = {"today": datetime.now().strftime("%Y-%m-%d"), **kwargs}
    template = prompts[prompt_type]
    return template.format(**params)
