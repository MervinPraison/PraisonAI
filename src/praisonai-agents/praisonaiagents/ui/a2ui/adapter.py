"""
Thin adapter over Google's a2ui-agent-sdk (optional dependency).

Install: pip install praisonaiagents[a2ui]
Spec: https://github.com/google/A2UI
"""

from __future__ import annotations

import importlib.util
from typing import Any, Dict, List, Optional, Union

from praisonaiagents.ui.protocols import A2UI_LEGACY_MIME_TYPE, a2ui_mime_type_for, is_a2ui_mime_type


_A2UI_INSTALL_HINT = (
    "A2UI support requires the optional dependency. "
    "Install with: pip install praisonaiagents[a2ui]"
)


def _import(name: str):
    try:
        import importlib

        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(
            f"{_A2UI_INSTALL_HINT} "
            f"(failed to import '{name}'; "
            "if already installed, ensure a2a-sdk>=0.3.0,<1.0.0 and not a2a-sdk 1.x)"
        ) from exc


class _LocalA2uiPart:
    """Part shape used when the A2A helper module is not installed.

    ``a2ui-agent-sdk`` 0.12 moved ``a2ui.a2a`` into a separate package.
    """

    def __init__(self, data: Union[Dict[str, Any], List[Dict[str, Any]]]) -> None:
        messages = data if isinstance(data, list) else data.get("messages", [data])
        mime_type = a2ui_mime_type_for(messages)
        # Since v0.9 the data is the list of messages. v0.8 has one message per part.
        self.data = data if mime_type == A2UI_LEGACY_MIME_TYPE else messages
        self.metadata = {"mimeType": mime_type}
        self.root = self


def _a2a_parts():
    """Return the 0.2.x A2A helper module, or None when that layout is absent."""
    if importlib.util.find_spec("a2ui") is None:
        raise ImportError(_A2UI_INSTALL_HINT)
    parts = "a2ui.a2a.parts"
    try:
        spec = importlib.util.find_spec(parts)
    except ModuleNotFoundError as exc:
        if exc.name not in ("a2ui.a2a", parts):
            raise
        return None
    return _import(parts) if spec is not None else None


def create_a2ui_part(a2ui_data: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Any:
    """Wrap A2UI payload for A2A transport."""
    parts = _a2a_parts()
    local = _LocalA2uiPart(a2ui_data)
    if parts is None:
        return local
    # This helper builds a part of A2A 0.3, whose data must be an object.
    part = parts.create_a2ui_part({"messages": local.data} if isinstance(local.data, list) else local.data)
    metadata = getattr(getattr(part, "root", part), "metadata", None)
    if isinstance(metadata, dict):  # the SDK's label differs between its releases for the same messages
        metadata["mimeType"] = local.metadata["mimeType"]
    return part


def is_a2ui_part(part: Any) -> bool:
    """Return True if an A2A part contains A2UI data."""
    root = getattr(part, "root", part)
    metadata = getattr(root, "metadata", None) or {}
    if isinstance(metadata, dict) and is_a2ui_mime_type(metadata.get("mimeType")):
        return True
    parts = _a2a_parts()
    if parts is None:
        return False
    return parts.is_a2ui_part(part)


def parse_a2ui_response(text: str) -> List[Any]:
    """Parse and split LLM text into A2A parts (text + validated A2UI JSON)."""
    parser = _import("a2ui.parser.parser")
    return parser.parse_response(text)


def get_schema_manager(
    version: str = "0.9",
    catalogs: Optional[List[Any]] = None,
    accepts_inline_catalogs: bool = False,
) -> Any:
    """Create an A2uiSchemaManager for LLM system prompts and validation."""
    constants = _import("a2ui.schema.constants")
    manager = _import("a2ui.schema.manager")
    basic = _import("a2ui.basic_catalog.provider")

    version_const = constants.VERSION_0_9 if version == "0.9" else version
    catalog_configs = catalogs
    if catalog_configs is None:
        catalog_configs = [basic.BasicCatalog.get_config(version=version_const)]

    return manager.A2uiSchemaManager(
        version=version_const,
        catalogs=catalog_configs,
        accepts_inline_catalogs=accepts_inline_catalogs,
    )


def generate_a2ui_system_prompt(
    role_description: str,
    workflow_description: str = "",
    ui_description: str = "",
    *,
    version: str = "0.9",
    include_schema: bool = True,
    include_examples: bool = True,
) -> str:
    """Build an LLM system prompt with embedded A2UI schema and examples."""
    schema_manager = get_schema_manager(version=version)
    return schema_manager.generate_system_prompt(
        role_description=role_description,
        workflow_description=workflow_description,
        ui_description=ui_description,
        include_schema=include_schema,
        include_examples=include_examples,
    )
