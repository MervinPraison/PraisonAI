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
import types
from typing import Any

#: Content sent for a tool that returned ``None``.
EMPTY_TOOL_RESULT = "Function returned an empty output"


_PLAIN = frozenset({str, int, float, bool, type(None)})
_LISTS = (list, tuple, set, frozenset, collections.deque)
_UNSET = object()


@dataclasses.dataclass
class _Shape:
    """What the author of a Pydantic model or dataclass shows and hides."""

    names: tuple  # (name, exclude_if) of the fields to send
    hidden: set  # ``repr=False`` names
    computed: dict  # visible computed fields: may the value hold more than plain data?
    text: list  # ``repr`` and ``str``, where the class replaces the generated one


def _code(method: Any) -> tuple:
    """What all generated dataclass reprs share: the wrapper's code, and the file of what it wraps.

    From Python 3.13 the wrapper alone is ``reprlib.recursive_repr``, which an author may use too.
    """
    wrapped = getattr(getattr(method, "__wrapped__", None), "__code__", None)
    return getattr(method, "__code__", None), getattr(wrapped, "co_filename", None)


def _lists_every_field(cls: type, name: str) -> bool:
    """True for a text method that Python or the library made, not the class's author."""
    method = getattr(cls, name, object.__str__)
    return (isinstance(method, types.WrapperDescriptorType)  # of ``object`` or an exception: no fields in it
            or _code(method) == _code(_Shape.__repr__)
            or (getattr(method, "__module__", None) or "").split(".")[0] in ("pydantic", "openai", "sqlmodel"))


@functools.lru_cache(maxsize=256)
def _shape(cls: type) -> Any:
    """The ``_Shape`` of a Pydantic model or dataclass; None for any other class."""
    if not (dataclasses.is_dataclass(cls) or hasattr(cls, "__pydantic_fields__")):
        return None
    fields = [(f.name, f) for f in (dataclasses.fields(cls) if dataclasses.is_dataclass(cls) else ())]
    fields += getattr(cls, "__pydantic_fields__", {}).items()
    hidden, computed = {n for n, f in fields if not f.repr}, {}
    if getattr(cls, "__pydantic_root_model__", False):
        hidden = set()  # its text always shows the root
    elif hasattr(cls, "__pydantic_decorators__"):
        made = cls.__pydantic_decorators__
        # A serializer of its own decides how a computed field reads.
        formatted = {n for d in made.field_serializers.values() for n in d.info.fields}
        infos = {n: d.info for n, d in made.computed_fields.items()}
        hidden.update(n for n, i in infos.items() if not i.repr)
        computed = {n: not (made.model_serializers or formatted & {n, "*"} or i.return_type in _PLAIN)
                    for n, i in infos.items() if i.repr}
    unsent = hidden.union(n for n, f in fields if getattr(f, "exclude", None))
    names = {n: getattr(f, "exclude_if", None) for n, f in fields if n not in unsent}
    text = [f for f, methods in ((repr, ("__repr__",)), (str, ("__str__", "__repr_args__", "__repr_str__")))
            if not all(_lists_every_field(cls, m) for m in methods)]
    return _Shape(tuple(names.items()), hidden, computed, text)


def _shown_fields(value: Any, shape: _Shape) -> dict:
    # Not ``asdict``: it raises on ``init=False`` fields that were never set.
    shown = {n: v for n, skip in shape.names
             if (v := getattr(value, n, _UNSET)) is not _UNSET and not (skip and skip(v))}
    shown.update(getattr(value, "__pydantic_extra__", None) or {})
    return shown


def hides_fields(value: Any) -> bool:
    """True if Pydantic's dump of ``value`` could show what the text of a class in it does not."""
    cls = type(value)
    if cls in _PLAIN:
        return False
    if isinstance(value, dict):
        return any(map(hides_fields, value.values())) or any(map(hides_fields, value))
    if isinstance(value, _LISTS):
        return any(map(hides_fields, value))
    shape = _shape(cls)
    return shape is not None and (
        bool(shape.hidden or shape.text) or any(shape.computed.values())
        or any(map(hides_fields, _shown_fields(value, shape).values())))


def own_text(value: Any, top: bool = False) -> Any:
    """The text of a model or dataclass whose class writes its own, else None.

    As in Python, a whole result reads as its ``str`` and a value inside it as its ``repr``.
    """
    shape = _shape(type(value))
    return shape.text[-1 if top else 0](value) if shape and shape.text else None


def _with_json_keys(value: Any) -> Any:
    """``value`` with dict keys JSON can hold: Pydantic converts them, ``json`` raises."""
    if isinstance(value, dict):
        return {k if type(k) in _PLAIN else str(encode_leaf(k)): _with_json_keys(v) for k, v in value.items()}
    return [_with_json_keys(v) for v in value] if isinstance(value, (list, tuple)) else value


def _encode_model(value: Any) -> Any:
    """A Pydantic model without what is hidden in it.

    ``model_dump`` writes a whole tree by itself, so a field that hides
    something is returned as it is: the JSON encoder then asks for it in turn.
    """
    cls = type(value)
    shape = _shape(cls)
    shown = _shown_fields(value, shape)
    raw = {n: _with_json_keys(v) for n, v in shown.items() if hides_fields(v)}
    if cls.__pydantic_root_model__ and raw:
        return raw["root"]
    # Read once: a computed field may consume what it reads.
    raw.update((n, _with_json_keys(getattr(value, n))) for n, nests in shape.computed.items() if nests)
    exclude = shape.hidden.union(raw)
    if not exclude:
        return value.model_dump(mode="json")
    data = value.model_dump(mode="json", exclude=exclude)
    if cls.__pydantic_decorators__.model_serializers:  # its output is not subject to ``exclude``
        if not isinstance(data, dict):
            return shown
        data = {n: v for n, v in data.items() if n in shown or n in shape.computed}
    return {**data, **raw}


def encode_leaf(value: Any, top: bool = False) -> Any:
    """``json.dumps`` ``default`` hook for values a tool may return that are not JSON."""
    shape = _shape(type(value))
    if shape is not None:
        if shape.text:
            return own_text(value, top)
        if hasattr(value, "__pydantic_root_model__"):
            return _encode_model(value)
        return _shown_fields(value, shape)
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=repr)
    if isinstance(value, collections.deque):
        return list(value)
    if isinstance(value, enum.Enum):
        return value.value
    text = str(value)
    # Python prints a value inside a result as its ``repr``, which may show less.
    # The default ``repr`` is only an address, so there the class's own text is used.
    if top or type(value).__repr__ is object.__repr__ or text and text in repr(value):
        return text
    return repr(value)


_JSON = (str, dict, list, tuple, int, float, type(None))

# Kept, so a tool call does not build an encoder of its own; it holds no state.
_encode = json.JSONEncoder(default=encode_leaf, ensure_ascii=False).encode


def dump_tool_json(value: Any) -> str:
    """JSON text for ``value``, with text in any language kept as written."""
    if not isinstance(value, _JSON):
        value = encode_leaf(value, top=True)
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
