"""Permission rules the user gave this process (command-line flags, config file), and the operator's.

Every permission manager checks them next to its own rules. Kept apart from the
manager so a host can register rules without loading the permission engine.
"""

import os
import threading
from typing import Any, Callable, Dict, List, Optional, Union

Rules = Union[Dict[str, Any], Callable[[], Optional[Dict[str, Any]]]]

#: Read if it exists, in addition to the file that ``PRAISONAI_SYSTEM_POLICY`` names.
OPERATOR_POLICY_PATH = "/etc/praisonai/policy.yml"
#: What a rule of an operator policy may hold.
_POLICY_FIELDS = {"action": str, "description": str, "is_regex": bool, "priority": (int, float),
                  "agent_name": str, "enabled": bool}

_rules: Rules = {}  # empty unless a host sets them
_policies: Optional[List[Dict[str, Any]]] = None  # the operator's rules by file, once read
_lock = threading.RLock()
_approve = True


def get_operator_rules() -> Dict[str, Any]:
    """Return the ``deny`` rules of the operator, which no rule, saved answer or mode of an agent lifts.

    They come from ``/etc/praisonai/policy.yml`` and the file that
    ``PRAISONAI_SYSTEM_POLICY`` names, read once per process. Where both have a
    rule for a pattern, both hold and this shows the first. Raises
    ``ValueError`` for a policy that cannot be applied in full.
    """
    return {pattern: rule for rules in reversed(_operator_policies()) for pattern, rule in rules.items()}


def _operator_policies() -> List[Dict[str, Any]]:
    """The rules of each policy file."""
    global _policies
    with _lock:
        if _policies is None:
            named = os.environ.get("PRAISONAI_SYSTEM_POLICY")
            read = [_read_policy(OPERATOR_POLICY_PATH, optional=True)]
            if named:
                read.append(_read_policy(os.path.expanduser(named)))
            _policies = read
        return _policies


def _read_policy(path: str, optional: bool = False) -> Dict[str, Any]:
    """The rules of one policy file; ``{}`` only if it is *optional* and does not exist."""
    try:
        with open(path, "rb") as file:
            text = file.read()
    except (OSError, ValueError) as e:
        folder = os.path.dirname(path)
        # In this order: a link's target may appear at any time, and a file that is there now is not absent.
        present = (os.path.islink(folder) and not os.path.exists(folder)) or os.path.lexists(path)
        if optional and isinstance(e, (FileNotFoundError, NotADirectoryError)) and not present:
            return {}
        raise ValueError(f"The operator policy {path} cannot be read: {e}") from e

    import yaml

    from .rules import PermissionRule

    class Loader(yaml.SafeLoader):
        def construct_mapping(self, node, deep=False):
            mapping = super().construct_mapping(node, deep)
            if len(mapping) != len(node.value):  # YAML would keep the last one only
                raise ValueError(f"a key is given twice in the block at line {node.start_mark.line + 1}")
            return mapping

    where = path
    try:
        policy = yaml.load(text, Loader=Loader)  # a SafeLoader
        if not isinstance(policy, dict) or list(policy) != ["permissions"]:
            raise ValueError("it must hold a 'permissions' block and nothing else")
        rules = policy["permissions"]
        if not rules or not isinstance(rules, dict):
            raise ValueError("'permissions' must map patterns to deny")
        for pattern, rule in rules.items():
            where = f"{path}, pattern {pattern!r}"
            fields = {"action": None, **rule} if isinstance(rule, dict) else {"action": rule}
            for name, value in fields.items():
                if name not in _POLICY_FIELDS:
                    raise ValueError(f"unknown key {name!r}")
                if not isinstance(value, _POLICY_FIELDS[name]):
                    raise ValueError(f"{name!r} is missing or has the wrong type: {value!r}")
            if fields["action"].strip().lower() != "deny":
                raise ValueError(f"only 'deny' is accepted here, got {fields['action']!r}")
            if not PermissionRule.from_config(pattern, **fields).pattern.strip():
                raise ValueError("a pattern must not be empty")
    except Exception as e:  # PyYAML raises other types too, such as KeyError for ``!!bool x``
        raise ValueError(f"The operator policy {where} is not valid: {e}") from e
    return rules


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
