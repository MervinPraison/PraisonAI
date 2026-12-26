"""Lazy access from praisonai-bot to optional praisonai-code modules."""

from __future__ import annotations

import importlib
from typing import Any

from praisonai_bot._bootstrap import ensure_praisonai_code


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


def apply_user_permissions(ctx: Any) -> None:
    """Apply the permission rules of the user's config until the command of ``ctx`` ends.

    praisonai-code reads them when the first agent is built. Without it they are
    not applied, and a warning says so if the config has any.
    """
    try:
        apply = import_code_module("praisonai_code.cli.features._approval_bridge").apply_user_permissions
    except (ImportError, AttributeError):  # not installed, or an older release
        try:
            from praisonaiagents.permissions.user_rules import set_user_permissions, unread_user_permissions
        except ImportError:  # older core
            return
        previous = set_user_permissions(unread_user_permissions)
        ctx.call_on_close(lambda: set_user_permissions(previous))
    else:
        apply(ctx=ctx)
