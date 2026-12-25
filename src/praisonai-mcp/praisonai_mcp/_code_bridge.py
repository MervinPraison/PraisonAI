"""Lazy access from praisonai-mcp to optional praisonai-code modules."""

from __future__ import annotations

import importlib
from contextlib import contextmanager
from typing import Any, Iterator

from praisonai_mcp._bootstrap import ensure_praisonai_code


def code_available() -> bool:
    ensure_praisonai_code()
    try:
        import praisonai_code  # noqa: F401
        return True
    except ImportError:
        return False


def import_code_module(name: str) -> Any:
    ensure_praisonai_code()
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ImportError(
            f"Optional code module {name!r} requires praisonai-code. "
            "Install with: pip install praisonai-code"
        ) from exc


@contextmanager
def user_permissions() -> Iterator[None]:
    """Apply the permission rules of the user's config to every agent built meanwhile.

    praisonai-code reads them when the first agent is built. Without it they are
    not applied, and a warning says so if the config has any.
    """
    try:
        rules = import_code_module("praisonai_code.cli.features._approval_bridge").user_permissions_for_call
    except (ImportError, AttributeError):  # not installed, or an older release
        try:
            from praisonaiagents.permissions.user_rules import set_user_permissions, unread_user_permissions
        except ImportError:  # older core
            yield
            return
        previous = set_user_permissions(unread_user_permissions)
        try:
            yield
        finally:
            set_user_permissions(previous)
    else:
        with rules():
            yield
