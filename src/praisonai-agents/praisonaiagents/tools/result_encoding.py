"""One encoding for tool results sent to the model.

Every tool loop (sync, async, streaming, durable; native OpenAI and LiteLLM)
encodes a result here, so the model reads the same JSON whichever path ran.
"""

import collections
import dataclasses
import datetime
import enum
import functools
import json
from typing import Any

#: Content sent for a tool that returned ``None``.
EMPTY_TOOL_RESULT = "Function returned an empty output"


_PLAIN = frozenset({str, int, float, bool, type(None)})


@functools.lru_cache(maxsize=256)
def _model_repr(cls: type) -> tuple:
    """A Pydantic class's ``repr=False`` names, and its computed fields that may nest more."""
    computed = {n: d.info for n, d in cls.__pydantic_decorators__.computed_fields.items()}
    hidden = {n: True for n, f in (*cls.model_fields.items(), *computed.items()) if not f.repr}
    return hidden, [n for n, f in computed.items() if f.repr and f.return_type not in _PLAIN]


def hidden_fields(value: Any) -> Any:
    """``model_dump(exclude=...)`` for the ``repr=False`` fields inside ``value``, or None.

    Pydantic dumps nested models and dataclasses itself, so they never reach
    ``encode_leaf``. Raises ``ValueError`` when Pydantic could not leave such a
    field out; the result is then sent as text, which does not hold it.
    """
    cls = type(value)
    if isinstance(value, (set, frozenset)):  # has no index to exclude by
        if any(type(v) not in _PLAIN and hidden_fields(v) for v in value):
            raise ValueError("a set holds fields hidden from repr")
        return None
    found = {}
    root = False
    if isinstance(value, dict):
        items = value.items()
    elif isinstance(value, (list, tuple, collections.deque)):
        items = enumerate(value)
    elif hasattr(cls, "__pydantic_decorators__") and hasattr(cls, "model_fields"):
        hidden, computed = _model_repr(cls)
        root = getattr(cls, "__pydantic_root_model__", False)
        if not root:  # its repr always shows the root
            found.update(hidden)
        items = vars(value).items()
        if computed or value.__pydantic_extra__:
            items = [*items, *(value.__pydantic_extra__ or {}).items(),
                     *((n, getattr(value, n)) for n in computed)]
    elif dataclasses.is_dataclass(cls):
        fields = dataclasses.fields(cls)
        found.update({f.name: True for f in fields if not f.repr})
        items = [(f.name, getattr(value, f.name, None)) for f in fields if f.repr]
    else:
        return None
    for key, item in items:
        if type(item) not in _PLAIN and key not in found:
            nested = hidden_fields(item)
            if nested:
                found[key] = nested
    # A root model is dumped as its root, without a level of its own.
    return found.get("root") if root else found or None


def encode_leaf(value: Any) -> Any:
    """``json.dumps`` ``default`` hook for values a tool may return that are not JSON."""
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):  # Pydantic
        hidden = hidden_fields(value)
        return model_dump(mode="json", exclude=hidden) if hidden else model_dump(mode="json")
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        # Not ``asdict``: it raises on ``init=False`` fields that were never set.
        # ``repr=False`` marks a field its author keeps out of text output.
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)
                if f.repr and hasattr(value, f.name)}
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, enum.Enum):
        return value.value
    return str(value)


# Kept, so a tool call does not build an encoder of its own; it holds no state.
_encode = json.JSONEncoder(default=encode_leaf, ensure_ascii=False).encode


def dump_tool_json(value: Any) -> str:
    """JSON text for ``value``, with text in any language kept as written."""
    text = _encode(value)
    if text.isascii():
        return text
    # A lone surrogate cannot be sent as UTF-8; only that character is escaped.
    return text.encode("utf-8", "backslashreplace").decode("utf-8")


def serialize_tool_result(result: Any) -> str:
    """Return the model-facing content for a tool result.

    A result that is already JSON is unchanged. One that JSON cannot hold at
    all (tuple keys, a cycle) is sent as ``{"result": "<text>"}`` so a finished
    tool call still reaches the model.
    """
    if result is None:
        return EMPTY_TOOL_RESULT
    try:
        return dump_tool_json(result)
    except (TypeError, ValueError, RecursionError):
        return dump_tool_json({"result": str(result)})
