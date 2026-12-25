"""One encoding for tool results sent to the model.

Every tool loop (sync, async, streaming, durable; native OpenAI and LiteLLM)
encodes a result here, so the model reads the same JSON whichever path ran.
"""

import collections
import contextlib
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
_same = json.JSONEncoder(sort_keys=True).encode  # one text for equal data, also for NaN


@dataclasses.dataclass
class _Shape:
    """What the author of a Pydantic model or dataclass shows and hides."""

    names: tuple  # (name, exclude_if) of the fields to send
    nested: tuple  # fields and computed fields to send that may hold more than plain data
    hidden: dict  # name of a ``repr=False`` field by each key it may be written under
    keys: dict  # by each key Pydantic writes: is its field hidden?
    text: list  # ``repr`` and ``str``, where the class replaces the generated one
    rewrites: bool  # has a ``model_serializer``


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
    fields = [(f.name, f, f.type) for f in (dataclasses.fields(cls) if dataclasses.is_dataclass(cls) else ())]
    fields += [(n, f, f.annotation) for n, f in getattr(cls, "__pydantic_fields__", {}).items()]
    made = getattr(cls, "__pydantic_decorators__", None)
    every = fields + [(n, d.info, d.info.return_type) for n, d in (made.computed_fields.items() if made else ())]
    excluded = {n for n, f, _ in fields if getattr(f, "exclude", None)}
    # The text of a root model always shows the root.
    hidden = {n for n, f, _ in every if not f.repr and not getattr(cls, "__pydantic_root_model__", False)}
    alias = {n: getattr(f, "serialization_alias", getattr(f, "alias", None)) or n for n, f, _ in every}
    config = getattr(cls, "model_config", None) or getattr(cls, "__pydantic_config__", None) or {}
    text = [f for f, methods in ((repr, ("__repr__",)), (str, ("__str__", "__repr_args__", "__repr_str__")))
            if not all(_lists_every_field(cls, m) for m in methods)]
    return _Shape(
        names=tuple({n: getattr(f, "exclude_if", None) for n, f, _ in fields if n not in hidden | excluded}.items()),
        nested=tuple({n for n, _, kind in every if kind not in [*_PLAIN]} - hidden - excluded),
        hidden={key: n for n in hidden for key in (n, alias[n])},
        keys={alias[n] if config.get("serialize_by_alias") else n: n in hidden for n in alias if n not in excluded},
        text=text, rewrites=bool(made and made.model_serializers))


def _shown_fields(value: Any, shape: _Shape) -> dict:
    # Not ``asdict``: it raises on ``init=False`` fields that were never set.
    shown = {n: v for n, skip in shape.names
             if (v := getattr(value, n, _UNSET)) is not _UNSET and not (skip and skip(v))}
    shown.update(getattr(value, "__pydantic_extra__", None) or {})
    return shown


def _parts(value: Any) -> Any:
    """Each dict (with None), model and dataclass (with its ``_Shape``) in ``value``."""
    cls = type(value)
    if cls in _PLAIN:
        return
    inside = value if isinstance(value, _LISTS) else ()
    if isinstance(value, dict):
        yield value, None
        inside = (*value, *value.values())
    elif shape := _shape(cls):
        yield value, shape
        inside = [getattr(value, n, None) for n in shape.nested]
        inside += (getattr(value, "__pydantic_extra__", None) or {}).values()
    for item in inside:
        yield from _parts(item)


def hides_fields(value: Any) -> bool:
    """True if Pydantic's dump of ``value`` could show what the text of a class in it does not."""
    return any(shape and (shape.hidden or shape.text) for _, shape in _parts(value))


def own_text(value: Any, top: bool = False) -> Any:
    """The text of a model or dataclass whose class writes its own, else None.

    As in Python, a whole result reads as its ``str`` and a value inside it as its ``repr``.
    """
    shape = _shape(type(value))
    return shape.text[-1 if top else 0](value) if shape and shape.text else None


def _without_hidden(value: Any, data: Any) -> Any:
    """``data``, which Pydantic wrote for ``value``, less what the text of a class in ``value`` leaves out.

    A dict with exactly the keys that one class writes loses that class's hidden ones. Any other
    dict loses an entry with both the key and the value of a hidden field. Where a piece stands
    does not matter, so serializers, declared types and aliases keep their effect.
    """
    if not hides_fields(value):
        return data
    from pydantic_core import SchemaSerializer, core_schema
    dump = functools.partial(SchemaSerializer(core_schema.any_schema()).to_python, mode="json", warnings=False)
    texts, kinds, holders = {}, {}, {}  # by the dump they replace; by the keys of a dict; by hidden key
    for item, shape in _parts(value):
        keys, hidden = (shape.keys, shape.hidden) if shape else (dict.fromkeys(item, False), {})
        for key, name in hidden.items():
            holders.setdefault(key, []).append((item, name))
        if shape and (shape.text or shape.rewrites and hidden):
            text = own_text(item)
            with contextlib.suppress(ValueError):  # JSON cannot hold it: a parent replaced it
                own = dump(item)
                secrets = [v for n in hidden.values() if (v := getattr(item, n, None)) and isinstance(v, str)]
                if isinstance(own, dict):
                    keys = {k: shape.keys.get(k, k in hidden or v in secrets) for k, v in own.items()}
                elif isinstance(own, str) and text is None:
                    text = functools.reduce(lambda t, secret: t.replace(secret, "***"), secrets, own)
                # Only where the text hides something: other pieces may be the same ``[]`` or number.
                if text is not None and own and (isinstance(own, (dict, list)) or str(own) not in text):
                    texts.setdefault(_same(own), []).append(text)
        kinds[frozenset(keys)] = keys if kinds.get(frozenset(keys), keys) == keys else None  # two disagree

    @functools.lru_cache(maxsize=None)
    def written(key):
        found = set()
        for item, name in holders[key]:
            for read in (lambda: dump(getattr(item, name)), lambda: dump(item, include={name})[key]):
                with contextlib.suppress(AttributeError, KeyError, TypeError, ValueError):
                    found.add(_same(read()))
        return found

    def clean(part):
        if texts and (known := texts.get(_same(part))):
            return known.pop(0) if len(known) > 1 else known[0]
        if not isinstance(part, dict):
            return [clean(p) for p in part] if isinstance(part, list) else part
        keys = kinds.get(frozenset(part))
        return {k: clean(v) for k, v in part.items()
                if not (keys[k] if keys else k in holders and _same(v) in written(k))}

    return clean(data)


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
