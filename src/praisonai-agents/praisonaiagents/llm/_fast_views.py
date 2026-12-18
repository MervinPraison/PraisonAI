"""Attribute views over a chat completion's JSON for the opt-in fast path.

Reading a field never imports openai. ``str``/``repr``/``model_dump*`` build
the real openai object the SDK would have returned (lazily, once) and
delegate to it, so hooks and history see exactly what they see today.
Views cover the usual shape of a completion; :func:`parse_completion` returns
the real SDK object for anything else (logprobs, annotations, audio, ...).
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
}
# Fields only newer SDKs declare: a missing one is read from the SDK object (None or AttributeError).
_LATER = {
    "ChatCompletion": ("metadata", "moderation"),
    "CompletionTokensDetails": ("text_tokens",),
    "PromptTokensDetails": ("cache_write_tokens", "image_tokens", "text_tokens"),
}
_CHILD = {
    ("ChatCompletion", "choices"): "Choice", ("ChatCompletion", "usage"): "Usage",
    ("Choice", "message"): "Message", ("Message", "tool_calls"): "ToolCall",
    ("Message", "function_call"): "Function", ("ToolCall", "function"): "Function",
    ("Usage", "completion_tokens_details"): "CompletionTokensDetails",
    ("Usage", "prompt_tokens_details"): "PromptTokensDetails",
}
_LISTS = frozenset((("ChatCompletion", "choices"), ("Message", "tool_calls")))
# Declared fields whose SDK type has no view here: a response with a value in one is
# returned as the SDK object.
_SDK_ONLY = {"ChatCompletion": ("moderation",), "Choice": ("logprobs",), "Message": ("annotations", "audio")}
_DELEGATED = ("to_dict", "to_json")


def _viewable(node, kind):
    """True when every model-typed value under ``node`` has a view (else use the SDK object)."""
    if not isinstance(node, dict):
        return False
    if any(node.get(name) not in (None, []) for name in _SDK_ONLY.get(kind, ())):
        return False
    if kind == "ToolCall" and node.get("type") != "function":
        return False  # openai 2+ builds another class for other tool call types
    for (parent, name), child in _CHILD.items():
        value = node.get(name) if parent == kind else None
        if value is None:
            continue
        if (parent, name) in _LISTS:
            if not isinstance(value, list) or not all(_viewable(v, child) for v in value):
                return False
        elif not _viewable(value, child):
            return False
    return True


def parse_completion(data):
    """What the SDK returns for a chat completion's decoded JSON: a view when one fits."""
    return FastView(data) if _viewable(data, "ChatCompletion") else build_sdk_object(data)


class _Tree:
    """What a completion's views (and their shallow copies) share: an edit counter and handed-out lists."""

    __slots__ = ("version", "lists")

    def __init__(self):
        self.version, self.lists = 0, []  # lists: (JSON parent, name, list handed out)

    def flush(self):
        """Write in-place edits of handed-out lists back to the JSON."""
        for parent, name, items in self.lists:
            old = parent.get(name)
            if not isinstance(old, list) or len(old) != len(items) \
                    or any(a is not (b._raw if isinstance(b, FastView) else b) for a, b in zip(old, items)):
                parent[name] = [v._raw if isinstance(v, FastView) else v for v in items]
                self.version += 1

    def forget(self, parent, name):
        """``parent[name]`` was assigned: the list handed out for it no longer counts."""
        self.lists = [e for e in self.lists if not (e[0] is parent and e[1] == name)]

    def __reduce__(self):  # copies and pickles start a fresh tree (FastView.__reduce__ flushed it)
        return _Tree, ()


def _child_class(parent_cls, name):
    """The SDK model class of ``parent_cls.<name>`` (for a union, the function tool call)."""
    key = (parent_cls, name)
    cls = _CLASSES.get(key)
    if cls is None:
        import typing
        import pydantic

        def models(annotation):
            if isinstance(annotation, type) and issubclass(annotation, pydantic.BaseModel):
                return [annotation]
            return [m for arg in typing.get_args(annotation) for m in models(arg)]
        found = models(parent_cls.model_fields[name].annotation)
        cls = _CLASSES[key] = next((m for m in found if "function" in m.model_fields), found[0])
    return cls


_CLASSES = {}


def build_sdk_object(data, cls=None):
    """The object the openai SDK builds from this JSON (a ChatCompletion unless ``cls`` says otherwise)."""
    if cls is None:
        from openai.types.chat import ChatCompletion
        cls = ChatCompletion
    try:
        from openai._models import construct_type
    except ImportError:  # a later SDK moved it: build the model through pydantic's public API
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
    """

    __slots__ = ("_raw", "_kind", "_tree", "_origin", "_kids", "_cache")

    __hash__ = None  # unhashable, like the SDK's models

    def __init__(self, raw, kind="ChatCompletion", tree=None, origin=None):
        for name, value in (("_raw", raw), ("_kind", kind), ("_tree", tree or _Tree()),
                            ("_origin", origin), ("_kids", {}), ("_cache", (-1, None))):
            object.__setattr__(self, name, value)

    def _wrap(self, name, value):
        kind = _CHILD.get((self._kind, name))
        if kind is None:
            return value  # extras and non-model fields stay plain JSON, as on the SDK object
        origin = (self, name)
        if isinstance(value, dict):
            return FastView(value, kind, self._tree, origin)
        if isinstance(value, list):
            items = [FastView(v, kind, self._tree, origin) if isinstance(v, dict) else v for v in value]
            self._tree.lists.append((self._raw, name, items))  # in-place edits reach model_dump()
            return items
        return value

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        if name.startswith("model_") or name in _DELEGATED:
            return getattr(self._sdk_object(), name)
        kids = self._kids
        if name in kids:
            return kids[name]
        if name in self._raw:
            value = kids[name] = self._wrap(name, self._raw[name])
            return value
        if name in _FIELDS.get(self._kind, ()):
            return None
        if name in _LATER.get(self._kind, ()):
            return getattr(self._sdk_object(), name)
        raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name.startswith("_"):
            raise AttributeError(name)
        self._tree.forget(self._raw, name)
        self._raw[name] = value
        self._kids[name] = value  # read back as assigned, as on the SDK object
        self._tree.version += 1  # every SDK object built from this tree is stale

    def __reduce__(self):
        self._tree.flush()
        return FastView, (self._raw, self._kind, self._tree, self._origin)

    def __copy__(self):
        """Shallow, like the SDK model's: own top-level fields, nested objects shared."""
        self._tree.flush()
        new = FastView(dict(self._raw), self._kind, self._tree, self._origin)  # same tree: shared edits count
        object.__setattr__(new, "_kids", dict(self._kids))
        for name, value in new._kids.items():
            if isinstance(value, list) and _CHILD.get((self._kind, name)):
                self._tree.lists.append((new._raw, name, value))
        return new

    def __eq__(self, other):
        self._tree.flush()
        if isinstance(other, FastView):
            other._tree.flush()
            return self._kind == other._kind and self._raw == other._raw
        if type(other).__module__.startswith("openai."):
            return self._sdk_object() == other
        return NotImplemented

    def _sdk_class(self):
        if self._origin is None:
            return None  # ChatCompletion
        parent, name = self._origin
        parent_cls = parent._sdk_class()
        if parent_cls is None:
            from openai.types.chat import ChatCompletion
            parent_cls = ChatCompletion
        return _child_class(parent_cls, name)

    def _sdk_object(self):
        tree = self._tree
        tree.flush()
        version, obj = self._cache
        if version != tree.version or obj is None:
            obj = build_sdk_object(to_sdk(self._raw), self._sdk_class())  # assigned views become SDK objects
            object.__setattr__(self, "_cache", (tree.version, obj))
        return obj

    def __repr__(self):
        return repr(self._sdk_object())

    def __str__(self):
        return str(self._sdk_object())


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
