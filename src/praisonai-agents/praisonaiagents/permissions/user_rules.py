"""Permission rules the user gave this process (command-line flags, config file).

Every permission manager checks them next to its own rules. Kept apart from the
manager so a host can register rules without loading the permission engine.
"""

import threading
from typing import Any, Callable, Dict, Optional, Union

Rules = Union[Dict[str, Any], Callable[[], Optional[Dict[str, Any]]]]

_rules: Rules = {}  # empty unless a host sets them
_lock = threading.RLock()
_approve = True


def set_user_permissions(permissions_config: Optional[Rules]) -> Rules:
    """Set the pattern->action rules of every agent built in this process, in any thread.

    A callable is called once, when the first agent needs the rules. Returns
    the previous rules so a host can restore them.
    """
    global _rules
    rules = permissions_config if callable(permissions_config) else dict(permissions_config or {})
    with _lock:
        previous, _rules = _rules, rules
    return previous


def get_user_permissions() -> Dict[str, Any]:
    """Return the rules set with :func:`set_user_permissions`."""
    global _rules
    with _lock:  # agents built meanwhile in other threads wait for the rules
        if callable(_rules):
            _rules = dict(_rules() or {})
        return dict(_rules)


def let_user_rules_approve(approve: bool) -> bool:
    """Set whether an ``allow`` rule of the user answers the default approval of a tool.

    A host whose agents take calls from other people sets it to ``False``. It
    holds for every agent of the process, also one that is already built or that
    another agent hands off to, and for every thread; ``deny`` and ``ask`` rules
    are not affected. Returns the previous value.
    """
    global _approve
    previous, _approve = _approve, bool(approve)
    return previous


def user_rules_approve() -> bool:
    """Return the value set with :func:`let_user_rules_approve`."""
    return _approve


def unread_user_permissions() -> Dict[str, Any]:
    """Rules of a host that cannot read those of the user's config: none, and a warning if it has any."""
    import os
    from pathlib import Path

    from .._logging import get_logger
    from ..config.loader import _load_config, _parse_config_file

    content, path = os.environ.get("PRAISONAI_CONFIG_CONTENT"), os.environ.get("PRAISONAI_CONFIG")
    if content:
        declared = "permissions" in content
    else:
        declared = (_parse_config_file(Path(path).expanduser()) if path else _load_config()).get("permissions")
    if declared:
        get_logger(__name__).warning(
            "The permission rules in your config are not applied: install or upgrade praisonai-code to use them.")
    return {}
