"""One encoding for tool results sent to the model.

Every tool loop (sync, async, streaming, durable; native OpenAI and LiteLLM)
encodes a result here, so the model reads the same JSON whichever path ran.
"""

import dataclasses
import datetime
import enum
import json
from typing import Any

#: Content sent for a tool that returned ``None``.
EMPTY_TOOL_RESULT = "Function returned an empty output"


def encode_leaf(value: Any) -> Any:
    """``json.dumps`` ``default`` hook for values a tool may return that are not JSON."""
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):  # Pydantic
        return model_dump(mode="json")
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
