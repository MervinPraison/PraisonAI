"""Shared reading of LiteLLM responses."""

from types import SimpleNamespace
from typing import Any


def as_object(value: Any) -> Any:
    """Return ``value`` with every dict readable by attribute.

    LiteLLM's vector store calls answer with TypedDicts, which are plain dicts:
    ``getattr(response, 'id', '')`` on one is always ``''``.
    """
    if isinstance(value, dict):
        return SimpleNamespace(**{key: as_object(item) for key, item in value.items()})
    if isinstance(value, list):
        return [as_object(item) for item in value]
    return value
