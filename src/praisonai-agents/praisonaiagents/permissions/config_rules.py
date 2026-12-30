"""Reads the permission rules that a user writes in a file, the config, the command line or Python.

All routes use :func:`read_permission_rules`, so each accepts the same forms, and
a rule that cannot be read stops the run instead of being left out.
"""

from typing import Any, Dict, List

from ..errors import PraisonAIError

ACTIONS = ("allow", "ask", "deny")
FIELDS = ("action", "description", "is_regex", "priority", "agent_name", "enabled", "id", "created_at")
ACCEPTED = ("Write 'pattern: allow|deny|ask' lines, or 'allow:', 'deny:' and 'ask:' lists of patterns, "
            "or 'default:' with 'rules:', a list of {pattern, action} or such lines.")


class PermissionRulesError(ValueError, PraisonAIError):
    """Permission rules that cannot be read. ``entry`` is the text of the one at fault, if there is one."""

    def __init__(self, message: str, entry: Any = None):
        super().__init__(message)
        self.entry = entry


def read_permission_rules(value: Any) -> Dict[str, Any]:
    """Return the rules in *value* as an ordered mapping of patterns to actions.

    Accepts these forms, also inside a ``permissions:`` block and next to each other:

    - ``{"bash:git *": "allow", "bash:rm *": {"action": "deny", "description": "..."}}``
    - ``{"allow": ["read:*"], "deny": ["bash:rm *"], "ask": "bash:*"}``, in which the order does not
      count: a narrower pattern goes before a broader one, else the stricter action first
    - ``{"default": "ask", "rules": [{"pattern": "bash:git *", "action": "allow"}]}``, where ``rules``
      may also map patterns to actions. It goes before the plain patterns next to it

    Raises:
        PermissionRulesError: for anything else, an unknown action above all
    """
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise PermissionRulesError(
            f"'permissions' must map patterns to allow, deny or ask, got {type(value).__name__}. {ACCEPTED}")
    if set(value) == {"permissions"} and not isinstance(value["permissions"], str):
        return read_permission_rules(value["permissions"])

    rules: Dict[str, Any] = {}
    lists: Dict[str, List[str]] = {}
    default = None
    for pattern, rule in sorted(value.items(), key=lambda item: item[0] != "rules"):
        if pattern == "default":
            default = None if rule is None else _checked(pattern, rule)
        elif pattern == "rules" and (rule is None or isinstance(rule, list) or _is_block(rule)):
            listed_rules = {k: _checked(k, r) for k, r in rule.items()} if isinstance(rule, dict) else _items(rule or ())
            for name, listed in listed_rules.items():
                if name not in rules or _stricter(listed, rules[name]):
                    rules[name] = listed
        elif pattern in ACTIONS and not ("action" in rule if isinstance(rule, dict) else _action(rule) in ACTIONS):
            lists[pattern] = _patterns(pattern, rule)
        else:
            listed = _checked(pattern, rule)
            if pattern not in rules or _stricter(listed, rules[pattern]):
                rules[pattern] = listed
    for action in reversed(ACTIONS):
        for pattern in lists.get(action, ()):
            rules = _placed(rules, pattern, action)
    if default is not None and not _in_force(rules.get("*")):
        rules.pop("*", None)
        rules["*"] = default  # last: the first matching rule decides
    return rules


def _is_block(rule: Any) -> bool:
    """Whether *rule* is a mapping of patterns, not the fields of one rule."""
    return isinstance(rule, dict) and "action" not in rule


def _in_force(rule: Any) -> bool:
    return bool(rule.get("enabled", True) if isinstance(rule, dict) else rule)


def _action(rule: Any) -> Any:
    return rule.strip().lower() if isinstance(rule, str) else rule


def _checked(pattern: Any, rule: Any) -> Any:
    """*rule* for *pattern* if it can be read, a plain action in lower case."""
    from .rules import PermissionRule

    if not isinstance(pattern, str):  # YAML reads ``on:`` as True and ``404:`` as a number
        raise PermissionRulesError(
            f"A pattern in 'permissions' must be text, got {pattern!r}. Put it in quotes.", pattern)
    fields = rule if isinstance(rule, dict) else {"action": rule}
    if unknown := [name for name in fields if name not in FIELDS]:  # ``acton: deny`` would only ask
        raise PermissionRulesError(
            f"The permission rule for {pattern!r} has the unknown field {unknown[0]!r}. {ACCEPTED}", pattern)
    action = _action(fields.get("action", "ask"))
    if action not in ACTIONS:
        raise PermissionRulesError(
            f"The permission rule for {pattern!r} has the action {action!r}, "
            f"which must be allow, deny or ask. {ACCEPTED}", pattern)
    # An ask or deny also holds where its agent_name or priority cannot be read.
    names = ("is_regex", "agent_name", "priority") if action == "allow" else ("is_regex",)
    try:
        PermissionRule.from_config(pattern, action, **{n: fields[n] for n in names if fields.get(n) is not None})
    except (TypeError, ValueError) as e:
        raise PermissionRulesError(f"The permission rule for {pattern!r} cannot be read: {e}", pattern) from None
    return rule if isinstance(rule, dict) else action


def _items(entries: Any) -> Dict[str, Any]:
    """The entries of a ``rules:`` list that are in force, by pattern."""
    rules: Dict[str, Any] = {}
    for item in entries:
        if not isinstance(item, dict) or not item.get("pattern") or "action" not in item:
            raise PermissionRulesError(
                f"Each entry of 'rules' needs a pattern and an action, got {item!r}. {ACCEPTED}",
                item.get("pattern") if isinstance(item, dict) else item)
        pattern = item["pattern"]
        rule = _checked(pattern, {k: v for k, v in item.items() if k != "pattern"})
        if not item.get("enabled", True):
            continue
        if rules.setdefault(pattern, rule) != rule:
            raise PermissionRulesError(f"'rules' has two different rules for {pattern!r}.", pattern)
    return rules


def _stricter(rule: Any, other: Any) -> bool:
    """Whether *rule* permits less than *other*; one that is not in force gives way to any other."""
    from .manager import _action_of

    rank = {None: -1, **{action: i for i, action in enumerate(ACTIONS)}}
    return rank[_action_of(rule)] > rank[_action_of(other)]


def _patterns(action: str, value: Any) -> List[str]:
    """The patterns of an ``allow:``, ``deny:`` or ``ask:`` list; one alone may stand without the list."""
    patterns = [value] if isinstance(value, str) else [] if value is None else value
    if not isinstance(patterns, (list, tuple)):
        raise PermissionRulesError(f"'{action}' must list patterns, got {value!r}. {ACCEPTED}", action)
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern.strip():
            raise PermissionRulesError(
                f"'{action}' must list patterns as text, got {pattern!r}. Put it in quotes.", pattern)
    return list(patterns)


def _placed(rules: Dict[str, Any], pattern: str, action: str) -> Dict[str, Any]:
    """*rules* with one more, of which the first match decides, at the place its meaning asks for."""
    from .manager import _covers, _may_overlap

    keys = list(rules)
    if pattern in rules:
        return {**rules, pattern: action} if _stricter(action, rules[pattern]) else rules
    at = next((i for i, k in enumerate(keys) if _covers(k, rules[k], pattern) or (
        _stricter(action, rules[k]) and _may_overlap(k, rules[k], pattern, None)
        and not _covers(pattern, None, k))), len(keys))
    first = [k for k in keys[at:] if _stricter(rules[k], action)
             and not _covers(k, rules[k], pattern) and _may_overlap(k, rules[k], pattern, None)]
    return {**{k: rules[k] for k in [*keys[:at], *first]}, pattern: action, **rules}
