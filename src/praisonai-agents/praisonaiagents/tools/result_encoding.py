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
    hidden: set  # ``repr=False`` names, and the keys Pydantic writes them under
    computed: dict  # visible computed fields: may the value hold more than plain data?
    aliases: dict  # name of a field by the key Pydantic writes it under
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
    made = getattr(cls, "__pydantic_decorators__", None)
    computed = {n: d.info for n, d in made.computed_fields.items()} if made else {}
    # The text of a root model always shows the root.
    hidden = set() if getattr(cls, "__pydantic_root_model__", False) else {
        n for n, f in (*fields, *computed.items()) if not f.repr}
    unsent = hidden.union(n for n, f in fields if getattr(f, "exclude", None))
    names = {n: getattr(f, "exclude_if", None) for n, f in fields if n not in unsent}
    config = getattr(cls, "model_config", None) or getattr(cls, "__pydantic_config__", None) or {}
    aliases = {}
    if config.get("serialize_by_alias"):
        aliases = {getattr(f, "serialization_alias", None): n for n, f in fields}
        aliases.update((i.alias, n) for n, i in computed.items())
    text = [f for f, methods in ((repr, ("__repr__",)), (str, ("__str__", "__repr_args__", "__repr_str__")))
            if not all(_lists_every_field(cls, m) for m in methods)]
    return _Shape(tuple(names.items()), hidden.union(k for k, n in aliases.items() if n in hidden),
                  {n: i.return_type not in _PLAIN for n, i in computed.items() if i.repr}, aliases, text)


def _shown_fields(value: Any, shape: _Shape) -> dict:
    # Not ``asdict``: it raises on ``init=False`` fields that were never set.
    shown = {n: v for n, skip in shape.names
             if (v := getattr(value, n, _UNSET)) is not _UNSET and not (skip and skip(v))}
    shown.update(getattr(value, "__pydantic_extra__", None) or {})
    return shown


def _shapes(value: Any) -> Any:
    """The ``_Shape`` of each model and dataclass in ``value``."""
    cls = type(value)
    if cls in _PLAIN:
        return
    if isinstance(value, dict):
        inside = (*value, *value.values())
    elif isinstance(value, _LISTS):
        inside = value
    elif (shape := _shape(cls)) is None:
        return
    else:
        yield shape
        inside = [*_shown_fields(value, shape).values()]
        inside += [getattr(value, n) for n, nests in shape.computed.items() if nests]
    for item in inside:
        yield from _shapes(item)


def hides_fields(value: Any) -> bool:
    """True if Pydantic's dump of ``value`` could show what the text of a class in it does not."""
    return any(shape.hidden or shape.text for shape in _shapes(value))


def own_text(value: Any, top: bool = False) -> Any:
    """The text of a model or dataclass whose class writes its own, else None.

    As in Python, a whole result reads as its ``str`` and a value inside it as its ``repr``.
    """
    shape = _shape(type(value))
    return shape.text[-1 if top else 0](value) if shape and shape.text else None


def _drop_keys(data: Any, names: set) -> Any:
    if isinstance(data, dict):
        return {k: _drop_keys(v, names) for k, v in data.items() if k not in names}
    return [_drop_keys(v, names) for v in data] if isinstance(data, list) else data


def _wrote_itself(value: Any, data: Any) -> bool:
    """False where a parent's serializer or a declared type made ``data`` something else."""
    from pydantic import TypeAdapter
    try:
        return repr(data) == repr(TypeAdapter(Any).dump_python(value, mode="json"))  # NaN has no equal
    except ValueError:  # JSON cannot hold it: a parent replaced it
        return False


def _without_hidden(value: Any, data: Any) -> Any:
    """``data``, which Pydantic wrote for ``value``, less what the text of a class in ``value`` leaves out.

    It only takes away, so a parent's serializer, a declared type and an alias keep their effect.
    """
    if not hides_fields(value):
        return data
    shape = _shape(type(value))
    hidden = set().union(*(s.hidden for s in _shapes(value)))
    if shape and shape.text and _wrote_itself(value, data):
        return own_text(value)
    if getattr(value, "__pydantic_root_model__", False):
        return _without_hidden(value.root, data)
    if shape and isinstance(data, dict):
        shown, out = _shown_fields(value, shape), {}
        for key, item in data.items():
            name = shape.aliases.get(key, key)
            if key in shape.hidden:
                continue
            if name in shown:
                out[key] = _without_hidden(shown[name], item)
            elif name in shape.computed:
                out[key] = _without_hidden(getattr(value, name), item) if shape.computed[name] else item
            elif not _wrote_itself(value, data):  # else a key that only the class's own serializer knows
                out[key] = _drop_keys(item, hidden)
        return out
    if shape and isinstance(data, str):  # a serializer made one text of it
        for secret in (getattr(value, name, None) for name in shape.hidden):
            data = data.replace(secret, "***") if secret and isinstance(secret, str) else data
        return data
    if isinstance(value, dict) and isinstance(data, dict) and len(value) == len(data):
        return {k: _without_hidden(v, d) for v, (k, d) in zip(value.values(), data.items())}
    if isinstance(value, _LISTS) and isinstance(data, list) and len(value) == len(data):
        return [_without_hidden(v, d) for v, d in zip(value, data)]
    return _drop_keys(data, hidden)


def encode_leaf(value: Any, top: bool = False) -> Any:
    """``json.dumps`` ``default`` hook for values a tool may return that are not JSON."""
    shape = _shape(type(value))
    if shape is not None:
        if shape.text:
            return own_text(value, top)
        if hasattr(value, "__pydantic_root_model__"):
            return _without_hidden(value, value.model_dump(mode="json"))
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
