"""Request building and reply reading shared by the sync and async capability functions."""

from typing import Any, Dict, Optional


def call_kwargs(
    required: Dict[str, Any],
    optional: Dict[str, Any],
    extra: Dict[str, Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Arguments for LiteLLM: ``optional`` ones only when set, ``extra`` over both, ``metadata`` over all."""
    options = {**required, **{name: value for name, value in optional.items() if value}, **extra}
    if metadata:
        options['metadata'] = metadata
    return options


def list_items(response: Any) -> list:
    """The items of a list reply, or an empty list when the reply holds no list."""
    data = getattr(response, 'data', response)
    return data if isinstance(data, list) else []


def token_usage(response: Any) -> Optional[Dict[str, int]]:
    """The token counts of a chat or text completion, or None when the reply has none."""
    usage = getattr(response, 'usage', None)
    if not usage:
        return None
    return {name: getattr(usage, name, 0) for name in ('prompt_tokens', 'completion_tokens', 'total_tokens')}
