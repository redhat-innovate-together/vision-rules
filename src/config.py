from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Literal, Optional

import streamlit as st

from src import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from src.model_discovery import (
    EXCLUDE_MODELS,
    DiscoveredModel,
    DiscoveryResult,
    openai_api_base_url,
)
from glom import assign


@dataclass
class ModelParams:
    max_tokens: int = DEFAULT_MAX_TOKENS
    temperature: float = DEFAULT_TEMPERATURE
    api_key: Optional[str] = None


@dataclass
class ModelSelection:
    provider: Optional[str] = None
    host: Optional[str] = None
    model_id: Optional[str] = None
    params: ModelParams = field(default_factory=ModelParams)


@dataclass
class AppConfig:
    enable_local_model_scan: bool = False
    available_models: DiscoveryResult | None = None
    debug_mode: bool = True

    # models setup
    vlm: ModelSelection = field(default_factory=ModelSelection)
    reason: ModelSelection = field(default_factory=ModelSelection)
    exclude_models: list[str] = field(default_factory=lambda: list(EXCLUDE_MODELS))
    strategy: Literal["docling->ocr", "docling->vlm", "docling+vlm", "vlm"] = "vlm"

    # UI and prompts
    selected_language: str = "cz"
    custom_prompts: Dict[str, Dict[str, str]] = field(default_factory=dict)


def get_config() -> AppConfig:
    """Get or initialize AppConfig in session state."""
    if "config" not in st.session_state:
        st.session_state.config = AppConfig()
    return st.session_state.config


def sync_config(field: str, value: Any) -> None:
    """Set any AppConfig attribute using a dotted path (glom.assign)."""
    cfg = get_config()
    assign(cfg, field, value)


def ensure_messages_list() -> None:
    """Ensure chat messages list is present for chat page."""
    if "messages" not in st.session_state:
        st.session_state["messages"] = []


def has_configured_models() -> bool:
    """Check if there are configured models."""
    cfg = get_config()
    return (
        cfg.available_models is not None
        and cfg.vlm.provider is not None
        and cfg.vlm.host is not None
        and cfg.vlm.model_id is not None
        and cfg.reason.provider is not None
        and cfg.reason.host is not None
        and cfg.reason.model_id is not None
        and cfg.available_models.find_model(
            cfg.vlm.provider, cfg.vlm.host, cfg.vlm.model_id
        )
        and cfg.available_models.find_model(
            cfg.reason.provider, cfg.reason.host, cfg.reason.model_id
        )
    )


def as_dict(config: AppConfig) -> dict[str, Any]:
    """Return AppConfig as plain dict.

    Flattens available_models to a plain list of DiscoveredModel dicts to keep
    the output JSON-friendly and stable.
    """
    data = asdict(config)
    if config.available_models is not None:
        data["available_models"] = [asdict(m) for m in config.available_models.models]
    return data


def model_params_from_dict(data: dict[str, Any]) -> ModelParams:
    """Build ModelParams from a plain dict."""
    return ModelParams(
        max_tokens=int(data.get("max_tokens", DEFAULT_MAX_TOKENS)),
        temperature=float(data.get("temperature", DEFAULT_TEMPERATURE)),
        api_key=data.get("api_key"),
    )


def model_selection_from_dict(data: dict[str, Any]) -> ModelSelection:
    """Build ModelSelection from a plain dict using current keys only.

    Expected keys: "provider", "host", "model_id", and nested "params".
    Missing keys default to None or defaults inside ModelParams.
    """
    provider = data.get("provider")
    host = data.get("host")
    model_id = data.get("model_id")
    params = model_params_from_dict(data.get("params", {}))
    return ModelSelection(
        provider=provider, host=host, model_id=model_id, params=params
    )


def model_from_dict(data: dict[str, Any]) -> DiscoveredModel:
    """Build DiscoveredModel from a plain dict."""
    return DiscoveredModel(
        host=data.get("host"),
        model_id=data.get("model_id"),
        provider=data.get("provider"),
        endpoint=data.get("endpoint"),
        openai_api_base_url=data.get("openai_api_base_url"),
    )


def app_config_from_dict(data: dict[str, Any]) -> AppConfig:
    """Reconstruct AppConfig from a dict produced by as_dict().

    - available_models is not reconstructed here (non-serializable); set separately.
    - Unknown keys are ignored.
    """
    cfg = AppConfig()
    cfg.enable_local_model_scan = bool(data.get("enable_local_model_scan", False))
    cfg.debug_mode = bool(data.get("debug_mode", True))
    cfg.selected_language = str(data.get("selected_language", cfg.selected_language))
    cfg.custom_prompts = dict(data.get("custom_prompts", {}))
    cfg.exclude_models = list(data.get("exclude_models", cfg.exclude_models))
    cfg.strategy = str(data.get("strategy", cfg.strategy))

    cfg.vlm = model_selection_from_dict(data.get("vlm", {}))
    cfg.reason = model_selection_from_dict(data.get("reason", {}))

    # Reconstruct available_models from a flat list of DiscoveredModel-like dicts
    available = data.get("available_models")
    if isinstance(available, list):
        models = [model_from_dict(item) for item in available]
        cfg.available_models = DiscoveryResult(models=models)
    else:
        cfg.available_models = None
    return cfg
