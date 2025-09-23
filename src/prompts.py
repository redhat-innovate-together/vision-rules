"""Session-aware prompts accessor.

This module loads default templates from YAML and overlays any user-edited
templates stored in `st.session_state['custom_prompts']`.
"""

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict

import streamlit as st
import yaml

from src.config import AppConfig


def _load_json_schema() -> Dict[str, Any]:
    current_dir = Path(__file__).parent
    json_path = current_dir / "schema.json"
    with open(json_path, "r", encoding="utf-8") as file:
        return json.load(file)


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


def get_prompt(
    app_config: AppConfig, prompt_type: str, language: str = "cz", **kwargs: Any
) -> str:

    custom_prompts: Dict[str, Dict[str, str]] | None = app_config.custom_prompts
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

    params = {
        "today": datetime.now().strftime("%Y-%m-%d"),
        "json_schema": json.dumps(_load_json_schema()),
        **kwargs,
    }
    template = prompts[prompt_type]
    return template.format(**params)
