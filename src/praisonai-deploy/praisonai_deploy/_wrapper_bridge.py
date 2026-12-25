"""Lazy access from praisonai-deploy to optional praisonai wrapper modules."""

from __future__ import annotations

import importlib
from typing import Any


def wrapper_available() -> bool:
    try:
        import praisonai  # noqa: F401
        return True
    except ImportError:
        return False


def import_wrapper_module(name: str) -> Any:
    if not wrapper_available():
        raise ImportError(
            f"Optional wrapper module {name!r} requires the praisonai package. "
            "Install with: pip install praisonai"
        )
    return importlib.import_module(name)
