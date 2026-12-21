"""One serialiser for tool results sent to the model.

Tool results reach the model as the content of a ``role: "tool"`` message.
Each execution loop used to keep its own copy of the encoding, and the copies
drifted: the same result was sent as JSON, as a Python ``repr``, or wrapped in
``{"result": "<repr>"}`` depending on whether the run went through
``start()``, ``stream=True`` or ``astart()``. A single non-JSON leaf (a
Pydantic model, a ``datetime``, a ``set``) collapsed the whole value into a
Python ``repr`` on the paths that fell back to ``str()``.

``serialize_tool_result`` is the single encoding every path calls: JSON where
the value is JSON, a ``default`` hook for the common non-JSON leaves, and a
fixed sentence for ``None`` so an empty result reads the same everywhere.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import json
from typing import Any

#: Content sent for a tool that returned ``None``. One sentence, one place.
EMPTY_TOOL_RESULT = "Function returned an empty output"


def _default(o: Any) -> Any:
    """Encode the non-JSON leaves a tool may legitimately return."""
    # Pydantic v2 models (and anything else with a JSON dump hook).
    model_dump = getattr(o, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="json")
        except (TypeError, ValueError):
            return str(o)
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return dataclasses.asdict(o)
    if isinstance(o, (datetime.datetime, datetime.date, datetime.time)):
        return o.isoformat()
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=repr)
    if isinstance(o, (bytes, bytearray)):
        return bytes(o).decode("utf-8", "replace")
    if isinstance(o, enum.Enum):
        return o.value
    return str(o)


def serialize_tool_result(result: Any) -> str:
    """Return the model-facing content for a tool result.

    ``None`` becomes :data:`EMPTY_TOOL_RESULT`, strings pass through unchanged,
    and everything else is JSON with :func:`_default` for non-JSON leaves. The
    ``default`` hook only fires for leaves that are not already JSON, so a
    result that serialises cleanly is byte-for-byte unchanged.
    """
    if result is None:
        return EMPTY_TOOL_RESULT
    if isinstance(result, str):
        return result
    return json.dumps(result, default=_default, ensure_ascii=False)
