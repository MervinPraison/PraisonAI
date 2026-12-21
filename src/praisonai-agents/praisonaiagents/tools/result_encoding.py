"""One serialiser for tool results sent to the model.

Tool results reach the model as the content of a ``role: "tool"`` message.
Each execution loop used to keep its own copy of the encoding, and the copies
drifted: the same result was sent as JSON, as a Python ``repr``, or wrapped in
``{"result": "<repr>"}`` depending on whether the run went through
``start()``, ``stream=True`` or ``astart()``. A single non-JSON leaf (a
Pydantic model, a ``datetime``, a ``set``) collapsed the whole value into a
Python ``repr`` on the paths that fell back to ``str()``.

``serialize_tool_result`` is the single encoding every path calls: JSON for
every value, a ``default`` hook for the common non-JSON leaves, and a fixed
sentence for ``None`` so an empty result reads the same everywhere. A result
that already serialises is byte-for-byte unchanged on the sync path; when the
JSON encoding cannot represent a value at all, the text fallback keeps the
result deliverable instead of failing the turn.
"""

from __future__ import annotations

import dataclasses
import datetime
import enum
import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

#: Content sent for a tool that returned ``None``. One sentence, one place.
EMPTY_TOOL_RESULT = "Function returned an empty output"


def _encode_dataclass(o: Any) -> Any:
    """Encode a dataclass instance, omitting fields that were never set.

    ``dataclasses.asdict`` raises ``AttributeError`` on ``init=False`` fields
    that were not assigned (e.g. a ``later`` field populated lazily), which
    would fail the whole encoding. Fields that do hold a value -- including
    ``init=False`` fields set by ``__post_init__`` or with a default -- are
    kept; only fields with no attribute at all are omitted. JSON-native field
    values stay as they are; nested dataclasses are encoded recursively and
    other leaves go through :func:`_default`.
    """
    encoded: dict[str, Any] = {}
    for field in dataclasses.fields(o):
        if not hasattr(o, field.name):
            continue
        value = getattr(o, field.name)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            value = _encode_dataclass(value)
        elif not isinstance(value, (str, int, float, bool, type(None), list, tuple, dict)):
            value = _default(value)
        encoded[field.name] = value
    return encoded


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
        return _encode_dataclass(o)
    if isinstance(o, (datetime.datetime, datetime.date, datetime.time)):
        return o.isoformat()
    if isinstance(o, (set, frozenset)):
        return sorted(o, key=repr)
    if isinstance(o, (bytes, bytearray)):
        # Lossless repr (``b'...'`` with escapes): decoding with replacement
        # made distinct binary receipts indistinguishable (review).
        return str(o)
    if isinstance(o, enum.Enum):
        return o.value
    return str(o)


def serialize_tool_result(result: Any, *, strict: bool = False) -> str:
    """Return the model-facing content for a tool result.

    ``None`` becomes :data:`EMPTY_TOOL_RESULT`; every other value is JSON with
    :func:`_default` for non-JSON leaves, so a result that serialises cleanly
    is byte-for-byte unchanged on the sync path. If the JSON encoding cannot
    represent the value at all (for example a dict with tuple keys), the text
    fallback keeps the result deliverable instead of turning a completed tool
    call into a delivery failure.

    ``strict=True`` re-raises the encoding error instead of falling back to
    text, for callers that need to tell a JSON receipt from a text fallback
    (the native OpenAI media handoff, review).
    """
    if result is None:
        return EMPTY_TOOL_RESULT
    try:
        return json.dumps(result, default=_default)
    except (TypeError, ValueError, RecursionError) as exc:
        if strict:
            raise
        # ``RecursionError`` covers recursive dataclasses / self-referential
        # containers the encoder cannot represent as JSON.
        logger.warning("Tool result is not JSON-encodable, falling back to text: %s", exc)
        return str(result)
