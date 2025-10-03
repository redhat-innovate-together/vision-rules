from __future__ import annotations

from dataclasses import MISSING, asdict, dataclass, field, fields
from typing import Any, Dict, Optional, get_type_hints

import streamlit as st

from src import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE
from src.model_discovery import EXCLUDE_MODELS, DiscoveredModel, DiscoveryResult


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
    debug_mode: bool = False

    # models setup
    vlm: ModelSelection = field(default_factory=ModelSelection)
    reasoning: ModelSelection = field(default_factory=ModelSelection)
    exclude_models: list[str] = field(default_factory=lambda: list(EXCLUDE_MODELS))

    # processing configuration
    segment_size: int = 512  # Image segment size in pixels (128-2048)

    # UI and prompts
    selected_language: str = "cz"
    custom_prompts: Dict[str, Dict[str, str]] = field(default_factory=dict)


def get_config() -> AppConfig:
    """Get or initialize AppConfig in session state."""
    if "config" not in st.session_state:
        st.session_state.config = AppConfig()
    return st.session_state.config


def sync_config(field: str, value: Any) -> None:
    """Set any AppConfig attribute using a dotted path with auto-vivification.

    Automatically creates intermediate objects if they don't exist or are None,
    preserving dataclass defaults (e.g., max_tokens, temperature).

    Examples:
        sync_config("vlm.params.api_key", "key123")  # Creates ModelParams with defaults
        sync_config("vlm.provider", "openai")        # Simple assignment

    Args:
        field: Dotted path like "vlm.params.api_key"
        value: Value to set at the path
    """
    cfg = get_config()

    # Split the path and navigate to the parent object
    parts = field.split(".")
    obj = cfg
    parent_obj = None

    # Navigate to the parent of the target attribute, creating objects as needed
    for i, part in enumerate(parts[:-1]):
        parent_obj = obj
        next_obj = getattr(obj, part, None)

        # If the intermediate object doesn't exist or is None, create it
        if next_obj is None:
            # Get the field definition from the parent dataclass
            field_info = None
            for f in fields(parent_obj.__class__):
                if f.name == part:
                    field_info = f
                    break

            if field_info is None:
                raise AttributeError(
                    f"Cannot set '{field}': attribute '{part}' does not exist in {parent_obj.__class__.__name__}"
                )

            # Create new instance based on field definition
            if field_info.default is not MISSING:
                # Use the default value
                next_obj = field_info.default
            elif field_info.default_factory is not MISSING:
                # Call the default_factory to create the object
                next_obj = field_info.default_factory()
            else:
                # Try to get the type and instantiate it
                type_hints = get_type_hints(parent_obj.__class__)
                field_type = type_hints.get(part)

                # Handle Optional types
                if (
                    hasattr(field_type, "__origin__")
                    and field_type.__origin__ is type(None)
                    or type(None)
                ):
                    # Extract the actual type from Optional[Type]
                    if hasattr(field_type, "__args__"):
                        field_type = field_type.__args__[0]

                # Try to instantiate the type
                try:
                    next_obj = field_type()
                except Exception:
                    raise ValueError(
                        f"Cannot auto-create '{part}' in path '{field}': no default and cannot instantiate {field_type}"
                    )

            # Set the newly created object on the parent
            setattr(parent_obj, part, next_obj)

        obj = next_obj

    # Set the final attribute
    setattr(obj, parts[-1], value)


def has_configured_models() -> bool:
    """Check if there are configured models."""
    cfg = get_config()
    # Basic presence of required fields for both models
    vlm_present = (
        cfg.vlm.provider is not None
        and cfg.vlm.host is not None
        and cfg.vlm.model_id is not None
    )
    reasoning_present = (
        cfg.reasoning.provider is not None
        and cfg.reasoning.host is not None
        and cfg.reasoning.model_id is not None
    )

    if not (vlm_present and reasoning_present):
        return False

    # For non-manual providers, verify the selection exists in discovered models (if available)
    if cfg.vlm.provider != "manual":
        if cfg.available_models is None:
            return False
        if not cfg.available_models.find_model(
            cfg.vlm.provider, cfg.vlm.host, cfg.vlm.model_id
        ):
            return False

    if cfg.reasoning.provider != "manual":
        if cfg.available_models is None:
            return False
        if not cfg.available_models.find_model(
            cfg.reasoning.provider, cfg.reasoning.host, cfg.reasoning.model_id
        ):
            return False

    return True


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
    cfg.debug_mode = bool(data.get("debug_mode", False))
    cfg.segment_size = int(data.get("segment_size", cfg.segment_size))
    cfg.selected_language = str(data.get("selected_language", cfg.selected_language))
    cfg.custom_prompts = dict(data.get("custom_prompts", {}))
    cfg.exclude_models = list(data.get("exclude_models", cfg.exclude_models))

    cfg.vlm = model_selection_from_dict(data.get("vlm", {}))
    cfg.reasoning = model_selection_from_dict(data.get("reasoning", {}))

    # Reconstruct available_models from a flat list of DiscoveredModel-like dicts
    available = data.get("available_models")
    if isinstance(available, list):
        models = [model_from_dict(item) for item in available]
        cfg.available_models = DiscoveryResult(models=models)
    else:
        cfg.available_models = None
    return cfg
