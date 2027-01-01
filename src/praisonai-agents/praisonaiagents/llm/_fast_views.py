"""Attribute views over a chat completion's or response's JSON for the fast path.

Reading a field never imports openai, and neither does a plain ``model_dump()``
of a choice, message or tool call (the tool loop's call). ``str``/``repr`` and
the other ``model_*`` methods build the real openai object the SDK would have
returned and delegate to it, so hooks and history see exactly what they see today.
Views cover the usual shape of a completion; :func:`parse_completion` returns
the real SDK object for anything else (logprobs, annotations, audio, ...).
:class:`ResponseView` does the same for the Responses API, reading only the fields
the agent loop needs from the JSON and every other field from the SDK object.
"""

# Fields every supported openai SDK (1.68.2 .. 3.x) declares per type: one missing
# from the JSON reads as None, as on the SDK object.
_FIELDS = {
    "ChatCompletion": ("id", "choices", "created", "model", "object", "service_tier", "system_fingerprint",
                       "usage"),
    "Choice": ("finish_reason", "index", "logprobs", "message"),
    "Message": ("content", "refusal", "role", "annotations", "audio", "function_call", "tool_calls"),
    "ToolCall": ("id", "function", "type"),  # the "function" variant; others use the SDK object
    "Function": ("arguments", "name"),
    "Usage": ("completion_tokens", "prompt_tokens", "total_tokens",
              "completion_tokens_details", "prompt_tokens_details"),
    "CompletionTokensDetails": ("accepted_prediction_tokens", "audio_tokens", "reasoning_tokens",
                                "rejected_prediction_tokens"),
    "PromptTokensDetails": ("audio_tokens", "cached_tokens"),
    # one chunk of a streamed chat completion
    "ChatCompletionChunk": ("id", "choices", "created", "model", "object", "service_tier", "system_fingerprint",
                            "usage"),
    "ChunkChoice": ("delta", "finish_reason", "index", "logprobs"),
    "Delta": ("content", "function_call", "refusal", "role", "tool_calls"),
    "DeltaToolCall": ("index", "id", "function", "type"),
    "DeltaFunction": ("arguments", "name"),
}
_FIELDS_SET = {k: frozenset(v) for k, v in _FIELDS.items()}
# Fields only newer SDKs declare: a missing one is read from the SDK object (None or AttributeError).
_LATER = {
    "ChatCompletion": frozenset(("metadata", "moderation")),
    "CompletionTokensDetails": frozenset(("text_tokens",)),
    "PromptTokensDetails": frozenset(("cache_write_tokens", "image_tokens", "text_tokens")),
    "ChatCompletionChunk": frozenset(("moderation", "obfuscation")),
    "Delta": frozenset(("audio",)),
}
_CHILD = {
    ("ChatCompletion", "choices"): "Choice", ("ChatCompletion", "usage"): "Usage",
    ("Choice", "message"): "Message", ("Message", "tool_calls"): "ToolCall",
    ("Message", "function_call"): "Function", ("ToolCall", "function"): "Function",
    ("Usage", "completion_tokens_details"): "CompletionTokensDetails",
    ("Usage", "prompt_tokens_details"): "PromptTokensDetails",
    ("Response", "output"): "OutputItem", ("Response", "usage"): "ResponseUsage",
    ("Response", "error"): "ResponseError", ("Response", "incomplete_details"): "IncompleteDetails",
    ("ResponseUsage", "input_tokens_details"): "InputTokensDetails",
    ("ResponseUsage", "output_tokens_details"): "OutputTokensDetails",
    ("OutputItem", "content"): "OutputPart",
    ("ResponseStreamEvent", "response"): "Response",
    ("ResponseStreamEvent", "item"): "OutputItem",
    ("ResponseStreamEvent", "part"): "OutputPart",
    ("ChatCompletionChunk", "choices"): "ChunkChoice", ("ChatCompletionChunk", "usage"): "Usage",
    ("ChunkChoice", "delta"): "Delta", ("Delta", "tool_calls"): "DeltaToolCall",
    ("Delta", "function_call"): "DeltaFunction", ("DeltaToolCall", "function"): "DeltaFunction",
}
_LISTS = frozenset((("ChatCompletion", "choices"), ("Message", "tool_calls"),
                    ("Response", "output"), ("OutputItem", "content"),
                    ("ChatCompletionChunk", "choices"), ("Delta", "tool_calls")))
# Precomputed child table per kind: ((field_name, child_kind, is_list), ...).
_CHILDREN_BY_KIND = {}
for (_parent, _name), _child in _CHILD.items():
    _CHILDREN_BY_KIND.setdefault(_parent, []).append((_name, _child, (_parent, _name) in _LISTS))
_CHILDREN_BY_KIND = {k: tuple(v) for k, v in _CHILDREN_BY_KIND.items()}
# Declared fields whose SDK type has no view here: a response with a value in one is
# returned as the SDK object.
_SDK_ONLY = {"ChatCompletion": ("moderation",), "Choice": ("logprobs",), "Message": ("annotations", "audio"),
             "ChatCompletionChunk": ("moderation",), "ChunkChoice": ("logprobs",), "Delta": ("audio",)}
# Response fields read from the JSON, whose value there is what the SDK object holds. Any other
# field (tools, reasoning, annotations, created_at, output_text, ...) is read from the SDK object.
_RESPONSE_FIELDS = {
    "Response": frozenset(("id", "error", "incomplete_details", "model", "object", "output", "status", "usage")),
    "ResponseError": frozenset(("code", "message")),
    "IncompleteDetails": frozenset(("reason",)),
    "ResponseUsage": frozenset(("input_tokens", "output_tokens", "total_tokens",
                                "input_tokens_details", "output_tokens_details")),
    "InputTokensDetails": frozenset(("cached_tokens",)),
    "OutputTokensDetails": frozenset(("reasoning_tokens",)),
    "OutputItem": frozenset(("type", "id", "status", "role", "content", "call_id", "name", "arguments")),
    "OutputPart": frozenset(("type", "text", "refusal")),
    "ResponseStreamEvent": frozenset(("type", "sequence_number", "response", "item", "part",
                                      "item_id", "output_index", "content_index", "summary_index",
                                      "delta", "text", "arguments", "name", "refusal",
                                      "code", "message", "param", "status", "input")),
}
# Which ResponseStreamEvent "type" tags carry each nested model field in every supported openai SDK
# (1.68.2 .. 3.x); newer event types fall through to _sdk_object() so older SDKs stay consistent.
# Kept as tuples (not sets) so unusual JSON with an unhashable "type" (e.g. a list) never raises TypeError.
_EVENT_CHILD_TYPES = {
    "response": ("response.created", "response.in_progress", "response.completed",
                 "response.failed", "response.incomplete"),
    "item": ("response.output_item.added", "response.output_item.done"),
    "part": ("response.content_part.added", "response.content_part.done"),
}
_BY_TYPE = frozenset(("OutputItem", "OutputPart", "ResponseStreamEvent"))  # unions: which fields exist depends on "type"
_DELEGATED = frozenset(("to_dict", "to_json"))
# Kinds whose declared fields are the same in every supported SDK, all the way down, so a
# plain model_dump() can be built from the JSON without importing openai (the tool loop calls it).
_NATIVE_DUMP = frozenset(("Choice", "Message", "ToolCall", "Function"))
_JSON_SCALARS = (str, int, float, bool, type(None))
_SCALAR_TYPES = frozenset(_JSON_SCALARS)
_MISSING = object()
_EMPTY_SET = frozenset()


def _viewable(node, kind):
    """True when every model-typed value under ``node`` has a view (else use the SDK object)."""
    if not isinstance(node, dict):
        return False
    sdk_only = _SDK_ONLY.get(kind)
    if sdk_only is not None:
        for name in sdk_only:
            if node.get(name) not in (None, []):
                return False
    if kind == "ToolCall" and node.get("type") != "function":
        return False  # openai 2+ builds another class for other tool call types
    children = _CHILDREN_BY_KIND.get(kind)
    if children is None:
        return True
    for name, child, is_list in children:
        if kind == "ResponseStreamEvent" and node.get("type") not in _EVENT_CHILD_TYPES[name]:
            continue
        value = node.get(name)
        if value is None:
            continue
        if is_list:
            if not isinstance(value, list):
                return False
            for v in value:
                if not _viewable(v, child):
                    return False
        elif not _viewable(value, child):
            return False
    return True


def parse_completion(data):
    """What the SDK returns for a chat completion's decoded JSON: a view when one fits."""
    return FastView(data) if _viewable(data, "ChatCompletion") else build_sdk_object(data)


def parse_chunk(data):
    """What the SDK yields for one event of a chat completion stream: a view when one fits."""
    if type(data) is dict and data.get("usage") is None and data.get("moderation") in (None, []):
        choices = data.get("choices")
        if type(choices) is list and len(choices) == 1:
            c0 = choices[0]
            if type(c0) is dict and c0.get("logprobs") in (None, []):
                delta = c0.get("delta")
                if (
                    type(delta) is dict
                    and delta.get("tool_calls") is None
                    and delta.get("function_call") is None
                    and delta.get("audio") in (None, [])
                ):
                    return _make_fast_chunk(data, c0, delta)
    if _viewable(data, "ChatCompletionChunk"):
        return FastView(data, "ChatCompletionChunk")
    from openai.types.chat import ChatCompletionChunk
    return build_sdk_object(data, ChatCompletionChunk)


def parse_response(data):
    """What the SDK returns for a Responses API answer's decoded JSON: a view when one fits."""
    if _viewable(data, "Response"):
        return ResponseView(data, "Response")
    from openai.types.responses import Response
    return build_sdk_object(data, Response)


def parse_response_event(data):
    """What the SDK yields for one event of a Responses API stream: a view when one fits."""
    if _viewable(data, "ResponseStreamEvent"):
        return ResponseView(data, "ResponseStreamEvent")
    from openai.types.responses import ResponseStreamEvent
    return build_sdk_object(data, ResponseStreamEvent)


def _models(annotation):
    """The pydantic model classes named anywhere in a field's type."""
    import typing
    import pydantic
    if isinstance(annotation, type) and issubclass(annotation, pydantic.BaseModel):
        return [annotation]
    return [m for arg in typing.get_args(annotation) for m in _models(arg)]


def _child_class(parent_cls, name):
    """The SDK model class of ``parent_cls.<name>`` (for a union, the function tool call)."""
    key = (parent_cls, name)
    cls = _CLASSES.get(key)
    if cls is None:
        found = _models(parent_cls.model_fields[name].annotation)
        cls = _CLASSES[key] = next((m for m in found if "function" in m.model_fields), found[0])
    return cls


_CLASSES = {}


def _item_type(annotation):
    """``X`` for a field typed ``List[X]`` or ``Optional[List[X]]``."""
    import typing
    if typing.get_origin(annotation) is list:
        return typing.get_args(annotation)[0]
    return next(filter(None, map(_item_type, typing.get_args(annotation))), None)


def _model_for(annotation, data):
    """The model class for ``data`` in a field's type: by its ``type`` tag in a union."""
    import typing
    found, tag = _models(annotation), data.get("type") if isinstance(data, dict) else None
    return next((m for m in found if "type" in m.model_fields
                 and tag in typing.get_args(m.model_fields["type"].annotation)), found[0])


def build_sdk_object(data, cls=None):
    """The object the openai SDK builds from this JSON (a ChatCompletion unless ``cls`` says otherwise)."""
    if cls is dict:
        return data
    if cls is None:
        from openai.types.chat import ChatCompletion
        cls = ChatCompletion
    try:
        from openai._models import construct_type
    except ImportError:  # a later SDK moved it: build the model through pydantic's public API
        cls = _model_for(cls, data)
        try:
            return cls.model_validate(data)
        except ValueError:  # construct_type never validates; keep a response it would have accepted
            return cls.model_construct(**data)
    return construct_type(type_=cls, value=data)


class FastView:
    """One node of a chat completion; not a dict, like the SDK's objects.

    Each view builds its own SDK object from its own JSON when one is needed
    (``str``, ``model_dump``, ...), so edits anywhere in the tree, list edits
    included, show up wherever the SDK object would show them.

    Views never point back up to their parent, so an answer holds no reference
    cycle and is freed as soon as it is dropped, without the garbage collector.
    """

    # _request_id is set on an answer only, as by the SDK; it is no field, so dumps leave it out
    # _origin is (parent's _origin, parent's JSON, parent's kind, field name); _lists holds
    # the lists handed out, so that in-place edits of them can be written back to _raw
    __slots__ = ("_raw", "_kind", "_origin", "_kids", "_lists", "_request_id")

    __hash__ = None  # unhashable, like the SDK's models

    def __init__(self, raw, kind="ChatCompletion", origin=None):
        _set = object.__setattr__
        _set(self, "_raw", raw)
        _set(self, "_kind", kind)
        _set(self, "_origin", origin)
        _set(self, "_kids", {})
        _set(self, "_lists", None)

    def _wrap(self, name, value):
        kind = _CHILD.get((self._kind, name))
        if kind is None:
            return value  # extras and non-model fields stay plain JSON, as on the SDK object
        origin = (self._origin, self._raw, self._kind, name)
        if isinstance(value, dict):
            return type(self)(value, kind, origin)
        if isinstance(value, list):
            items = [type(self)(v, kind, origin) if isinstance(v, dict) else v for v in value]
            self._hand_out(name, items)  # in-place edits reach model_dump()
            return items
        return value

    def _hand_out(self, name, items):
        if self._lists is None:
            object.__setattr__(self, "_lists", {})
        self._lists[name] = items

    def _flush(self):
        """Write in-place edits of handed-out lists, here and below, back to the JSON."""
        if self._lists is not None:
            for name, items in self._lists.items():
                old = self._raw.get(name)
                if not isinstance(old, list) or len(old) != len(items) \
                        or any(a is not (b._raw if isinstance(b, FastView) else b) for a, b in zip(old, items)):
                    self._raw[name] = [v._raw if isinstance(v, FastView) else v for v in items]
        for value in self._kids.values():
            if isinstance(value, FastView):
                value._flush()
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, FastView):
                        item._flush()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name == "model_dump" and self._kind in _NATIVE_DUMP:
            return self._model_dump
        if name.startswith("model_") or name in _DELEGATED:
            return getattr(self._sdk_object(), name)
        kids = self._kids
        cached = kids.get(name, _MISSING)
        if cached is not _MISSING:
            return cached
        val = self._raw.get(name, _MISSING)
        if val is not _MISSING:
            if type(val) not in _SCALAR_TYPES:
                val = self._wrap(name, val)
            kids[name] = val
            return val
        if name in _FIELDS_SET.get(self._kind, _EMPTY_SET):
            kids[name] = None
            return None
        if name in _LATER.get(self._kind, _EMPTY_SET):
            return getattr(self._sdk_object(), name)
        raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name in ("_request_id", "_kids", "_lists"):  # the last two: restored by copy and pickle
            return object.__setattr__(self, name, value)
        if name.startswith("_"):
            raise AttributeError(name)
        if self._lists is not None:
            self._lists.pop(name, None)  # the list handed out for it no longer counts
        self._raw[name] = value
        self._kids[name] = value  # read back as assigned, as on the SDK object

    def __reduce__(self):
        self._flush()
        # the child views go along, so that views copied or pickled together still share them
        state = {"_kids": self._kids, "_lists": self._lists}
        if hasattr(self, "_request_id"):
            state["_request_id"] = self._request_id
        return type(self), (self._raw, self._kind, self._origin), (None, state)

    def __copy__(self):
        """Shallow, like the SDK model's: own top-level fields, nested objects shared."""
        for name in self._raw:  # wrap nested objects now, so the copy shares them rather than re-wrapping
            if _CHILD.get((self._kind, name)) and name not in self._kids:
                getattr(self, name)
        self._flush()
        new = type(self)(dict(self._raw), self._kind, self._origin)  # same children: shared edits count
        object.__setattr__(new, "_kids", dict(self._kids))
        if hasattr(self, "_request_id"):
            new._request_id = self._request_id
        for name, value in new._kids.items():
            if isinstance(value, list) and _CHILD.get((self._kind, name)):
                new._hand_out(name, value)
        return new

    def __eq__(self, other):
        self._flush()
        if isinstance(other, FastView):
            other._flush()
            return self._kind == other._kind and self._raw == other._raw
        if type(other).__module__.startswith("openai."):
            return self._sdk_object() == other
        return NotImplemented

    def _model_dump(self, **kwargs):
        """``model_dump()`` as the SDK object returns it, built without importing openai.

        Only the plain call is built here; any argument goes to the SDK object.
        """
        if kwargs:
            return self._sdk_object().model_dump(**kwargs)
        self._flush()
        out = _native_dump(self)
        return self._sdk_object().model_dump() if out is _NO_NATIVE else out

    def _sdk_class(self):
        if self._origin is None and self._kind != "ChatCompletionChunk":
            return None  # ChatCompletion
        names, origin, root = [], self._origin, self._kind
        while origin is not None:
            origin, _, root, name = origin
            names.append(name)
        from openai.types import chat
        cls = getattr(chat, root)  # "ChatCompletion" or "ChatCompletionChunk"
        for name in reversed(names):
            cls = _child_class(cls, name)
        return cls

    def _sdk_object(self):
        # Built afresh each time: a list assigned to a field can be edited in place with no
        # signal back to the view, so a cached object could show stale fields.
        self._flush()
        built = build_sdk_object(to_sdk(self._raw), self._sdk_class())  # assigned views become SDK objects
        if hasattr(self, "_request_id"):
            built._request_id = self._request_id
        return built

    def __repr__(self):
        return repr(self._sdk_object())

    def __str__(self):
        return str(self._sdk_object())


def _unpickle_fast_chunk(cls, raw, kind, slot_values, kids, lists, request_id):
    """Reconstruct a slotted chunk view for pickle / ``copy.deepcopy``."""
    obj = object.__new__(cls)
    _set = object.__setattr__
    _set(obj, "_raw", raw)
    _set(obj, "_kind", kind)
    _set(obj, "_origin", None)
    _set(obj, "_kids", kids)
    _set(obj, "_lists", lists)
    for k, v in slot_values:
        _set(obj, k, v)
    if request_id is not _MISSING:
        _set(obj, "_request_id", request_id)
    return obj


class _FastChunkNode(FastView):
    """Slotted fast-path base for standard chat completion stream chunks.

    Hot fields live directly in ``__slots__`` so streaming reads avoid
    ``__getattr__``, ``_kids``/``_lists`` dict allocations, and ``_origin``
    tuples while preserving the full :class:`FastView` contract.
    """

    __slots__ = ()
    _SLOT_FIELDS = frozenset()

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if self._kids is None:
            if name.startswith("model_") or name in _DELEGATED:
                return getattr(self._sdk_object(), name)
            val = self._raw.get(name, _MISSING)
            if val is not _MISSING:
                if type(val) in _SCALAR_TYPES:
                    return val
                object.__setattr__(self, "_kids", {})
                return FastView.__getattr__(self, name)
            if name in _FIELDS_SET.get(self._kind, _EMPTY_SET):
                return None
            if name in _LATER.get(self._kind, _EMPTY_SET):
                return getattr(self._sdk_object(), name)
            raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")
        return FastView.__getattr__(self, name)

    def __setattr__(self, name, value):
        if name in ("_request_id", "_kids", "_lists"):
            return object.__setattr__(self, name, value)
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._SLOT_FIELDS:
            object.__setattr__(self, name, value)
            if self._lists is not None:
                self._lists.pop(name, None)
            self._raw[name] = value
            if self._kids is not None:
                self._kids[name] = value
            return None
        if self._kids is None:
            object.__setattr__(self, "_kids", {})
        return FastView.__setattr__(self, name, value)

    def _flush(self):
        if self._kids is not None:
            FastView._flush(self)


class _FastDeltaView(_FastChunkNode):
    __slots__ = ("content", "tool_calls", "refusal")
    _SLOT_FIELDS = frozenset(("content", "tool_calls", "refusal"))

    def _sdk_class(self):
        from openai.types.chat import ChatCompletionChunk
        return _child_class(_child_class(ChatCompletionChunk, "choices"), "delta")

    def __copy__(self):
        self._flush()
        new = _new_obj(_FastDeltaView)
        _set_fv_raw(new, dict(self._raw))
        _set_fv_kind(new, "Delta")
        _set_fv_origin(new, None)
        _set_fv_kids(new, dict(self._kids) if self._kids is not None else None)
        _set_fv_lists(new, None)
        _set_fd_content(new, self.content)
        _set_fd_tool_calls(new, self.tool_calls)
        _set_fd_refusal(new, self.refusal)
        if hasattr(self, "_request_id"):
            new._request_id = self._request_id
        return new

    def __reduce__(self):
        self._flush()
        slots = (("content", self.content), ("tool_calls", self.tool_calls), ("refusal", self.refusal))
        return _unpickle_fast_chunk, (
            _FastDeltaView, self._raw, "Delta", slots,
            self._kids, self._lists, getattr(self, "_request_id", _MISSING),
        )


class _FastChunkChoiceView(_FastChunkNode):
    __slots__ = ("delta", "finish_reason")
    _SLOT_FIELDS = frozenset(("delta", "finish_reason"))

    def _flush(self):
        delta = self.delta
        if isinstance(delta, FastView):
            delta._flush()
        if self._kids is not None:
            FastView._flush(self)

    def _sdk_class(self):
        from openai.types.chat import ChatCompletionChunk
        return _child_class(ChatCompletionChunk, "choices")

    def __copy__(self):
        self._flush()
        new = _new_obj(_FastChunkChoiceView)
        _set_fv_raw(new, dict(self._raw))
        _set_fv_kind(new, "ChunkChoice")
        _set_fv_origin(new, None)
        _set_fv_kids(new, dict(self._kids) if self._kids is not None else None)
        _set_fv_lists(new, None)
        _set_fc_delta(new, self.delta)
        _set_fc_finish_reason(new, self.finish_reason)
        if hasattr(self, "_request_id"):
            new._request_id = self._request_id
        return new

    def __reduce__(self):
        self._flush()
        slots = (("delta", self.delta), ("finish_reason", self.finish_reason))
        return _unpickle_fast_chunk, (
            _FastChunkChoiceView, self._raw, "ChunkChoice", slots,
            self._kids, self._lists, getattr(self, "_request_id", _MISSING),
        )


class _FastChunkView(_FastChunkNode):
    __slots__ = ("choices", "usage")
    _SLOT_FIELDS = frozenset(("choices", "usage"))

    def _flush(self):
        items = self.choices
        if isinstance(items, list):
            old = self._raw.get("choices")
            if not isinstance(old, list) or len(old) != len(items) \
                    or any(a is not (b._raw if isinstance(b, FastView) else b) for a, b in zip(old, items)):
                self._raw["choices"] = [v._raw if isinstance(v, FastView) else v for v in items]
            for item in items:
                if isinstance(item, FastView):
                    item._flush()
        usage = self.usage
        if isinstance(usage, FastView):
            usage._flush()
        if self._kids is not None:
            FastView._flush(self)

    def __copy__(self):
        self._flush()
        new = _new_obj(_FastChunkView)
        _set_fv_raw(new, dict(self._raw))
        _set_fv_kind(new, "ChatCompletionChunk")
        _set_fv_origin(new, None)
        _set_fv_kids(new, dict(self._kids) if self._kids is not None else None)
        _set_fv_lists(new, None)
        _set_fk_choices(new, self.choices)
        _set_fk_usage(new, self.usage)
        if hasattr(self, "_request_id"):
            new._request_id = self._request_id
        return new

    def __reduce__(self):
        self._flush()
        slots = (("choices", self.choices), ("usage", self.usage))
        return _unpickle_fast_chunk, (
            _FastChunkView, self._raw, "ChatCompletionChunk", slots,
            self._kids, self._lists, getattr(self, "_request_id", _MISSING),
        )


_new_obj = object.__new__
_set_fv_raw = FastView._raw.__set__
_set_fv_kind = FastView._kind.__set__
_set_fv_origin = FastView._origin.__set__
_set_fv_kids = FastView._kids.__set__
_set_fv_lists = FastView._lists.__set__
_set_fd_content = _FastDeltaView.content.__set__
_set_fd_tool_calls = _FastDeltaView.tool_calls.__set__
_set_fd_refusal = _FastDeltaView.refusal.__set__
_set_fc_delta = _FastChunkChoiceView.delta.__set__
_set_fc_finish_reason = _FastChunkChoiceView.finish_reason.__set__
_set_fk_choices = _FastChunkView.choices.__set__
_set_fk_usage = _FastChunkView.usage.__set__


def _make_fast_chunk(raw, choice_raw, delta_raw):
    """Build a 3-node slotted view for a standard text/finish SSE chunk with zero dict allocations."""
    delta = _new_obj(_FastDeltaView)
    _set_fv_raw(delta, delta_raw)
    _set_fv_kind(delta, "Delta")
    _set_fv_origin(delta, None)
    _set_fv_kids(delta, None)
    _set_fv_lists(delta, None)
    _set_fd_content(delta, delta_raw.get("content"))
    _set_fd_tool_calls(delta, None)
    _set_fd_refusal(delta, delta_raw.get("refusal"))

    choice = _new_obj(_FastChunkChoiceView)
    _set_fv_raw(choice, choice_raw)
    _set_fv_kind(choice, "ChunkChoice")
    _set_fv_origin(choice, None)
    _set_fv_kids(choice, None)
    _set_fv_lists(choice, None)
    _set_fc_delta(choice, delta)
    _set_fc_finish_reason(choice, choice_raw.get("finish_reason"))

    chunk = _new_obj(_FastChunkView)
    _set_fv_raw(chunk, raw)
    _set_fv_kind(chunk, "ChatCompletionChunk")
    _set_fv_origin(chunk, None)
    _set_fv_kids(chunk, None)
    _set_fv_lists(chunk, None)
    _set_fk_choices(chunk, [choice])
    _set_fk_usage(chunk, None)
    return chunk


class ResponseView(FastView):
    """One node of a Responses API answer; see :data:`_RESPONSE_FIELDS`."""

    __slots__ = ()

    def __getattr__(self, name):
        raw, kind = self._raw, self._kind
        if name.startswith("_") or name in self._kids:
            return super().__getattr__(name)
        if name in _RESPONSE_FIELDS[kind]:
            if name in raw:
                if (name != "content" or raw.get("type") == "message") \
                        and (kind != "ResponseStreamEvent"
                             or (raw.get("type") in _EVENT_CHILD_TYPES[name] if name in _EVENT_CHILD_TYPES
                                 else not isinstance(raw[name], (dict, list)))):
                    return super().__getattr__(name)
            elif kind not in _BY_TYPE:
                return None
            elif kind == "OutputPart" and raw.get("type") in ("output_text", "refusal"):
                if name != ("text" if raw["type"] == "output_text" else "refusal"):
                    raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")
        value = getattr(self._sdk_object(), name)
        if name in raw and not isinstance(value, _JSON_SCALARS):
            raw[name] = self._kids[name] = value  # keep what was handed out, so edits to it count
        return value

    def __copy__(self):
        for name, value in list(self._raw.items()):  # as for nested views: hand these out now, to share them
            if isinstance(value, (dict, list)) and name not in self._kids:
                getattr(self, name)
        return super().__copy__()

    def __eq__(self, other):
        same = super().__eq__(other)
        if same is False and isinstance(other, ResponseView) and self._kind == other._kind:
            return self._sdk_object() == other._sdk_object()  # one side may hold SDK objects it handed out
        return same

    __hash__ = None

    def _sdk_class(self):
        return _response_class(self._origin, self._kind)


def _response_class(origin, kind="Response"):
    """The SDK class of the Responses API node found at ``origin``."""
    if origin is None:
        from openai.types import responses
        return getattr(responses, kind)
    above, parent_raw, parent_kind, name = origin
    # not from the parent's SDK object: building that builds this one, if it was assigned to the parent
    field = _model_for(_response_class(above, parent_kind), parent_raw).model_fields.get(name)
    if field is None:
        return dict
    return _item_type(field.annotation) if (parent_kind, name) in _LISTS else field.annotation


_NO_NATIVE = object()


def _native_dump(view):
    """Declared fields in SDK order (None when missing), then extras; ``_NO_NATIVE`` if unsure."""
    if view._kind not in _NATIVE_DUMP:
        return _NO_NATIVE
    raw, fields = view._raw, _FIELDS[view._kind]
    out = {}
    for name in fields + tuple(k for k in raw if k not in fields):
        if name in view._kids:
            value = view._kids[name]
        elif name in raw and _CHILD.get((view._kind, name)):
            value = getattr(view, name)  # wrap it, so it dumps with its own declared fields
        else:
            value = raw.get(name)
        value = _dump_value(value, view, name)
        if value is _NO_NATIVE:
            return _NO_NATIVE
        out[name] = value
    return out


def _dump_value(value, view, name):
    if isinstance(value, FastView):
        return _native_dump(value)
    if isinstance(value, _JSON_SCALARS):
        return value
    if isinstance(value, dict):
        if _CHILD.get((view._kind, name)):
            return _NO_NATIVE  # a model-typed field holding a plain dict: let the SDK decide
        items = {k: _dump_value(v, view, None) for k, v in value.items()}
        return _NO_NATIVE if _NO_NATIVE in items.values() else items
    if isinstance(value, list):
        child = _CHILD.get((view._kind, name))
        items = [_NO_NATIVE if child and isinstance(v, dict) else _dump_value(v, view, None) for v in value]
        return _NO_NATIVE if any(v is _NO_NATIVE for v in items) else items
    return _NO_NATIVE  # SDK objects and anything else: the SDK serialises them


def to_sdk(value):
    """``value`` with every view replaced by its SDK object (for requests the SDK sends)."""
    if isinstance(value, FastView):
        return value._sdk_object()
    if isinstance(value, dict):
        new = {k: to_sdk(v) for k, v in value.items()}
        return new if any(new[k] is not value[k] for k in value) else value
    if isinstance(value, (list, tuple)):
        new = [to_sdk(v) for v in value]
        return new if any(a is not b for a, b in zip(new, value)) else value
    return value
