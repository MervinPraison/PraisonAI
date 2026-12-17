"""Attribute views over a chat completion's JSON for the opt-in fast path.

Reading a field never imports openai. ``str``/``repr``/``model_dump*`` build
the real openai object the SDK would have returned (lazily, once) and
delegate to it, so hooks and history see exactly what they see today.
"""

# Declared fields per openai type (a superset across supported SDK versions):
# a declared field missing from the JSON reads as None, as on the SDK object.
_FIELDS = {
    "ChatCompletion": ("id", "choices", "created", "model", "object", "metadata", "moderation",
                       "service_tier", "system_fingerprint", "usage"),
    "Choice": ("finish_reason", "index", "logprobs", "message"),
    "Message": ("content", "refusal", "role", "annotations", "audio", "function_call", "tool_calls"),
    "ToolCall": ("id", "function", "custom", "type"),
    "Function": ("arguments", "name"),
    "Usage": ("completion_tokens", "prompt_tokens", "total_tokens",
              "completion_tokens_details", "prompt_tokens_details"),
    "CompletionTokensDetails": ("accepted_prediction_tokens", "audio_tokens", "reasoning_tokens",
                                "rejected_prediction_tokens", "text_tokens"),
    "PromptTokensDetails": ("audio_tokens", "cache_write_tokens", "cached_tokens", "image_tokens", "text_tokens"),
}
_CHILD = {
    ("ChatCompletion", "choices"): "Choice", ("ChatCompletion", "usage"): "Usage",
    ("Choice", "message"): "Message", ("Message", "tool_calls"): "ToolCall",
    ("Message", "function_call"): "Function", ("ToolCall", "function"): "Function",
    ("Usage", "completion_tokens_details"): "CompletionTokensDetails",
    ("Usage", "prompt_tokens_details"): "PromptTokensDetails",
}
_DELEGATED = ("to_dict", "to_json")


def build_sdk_object(data):
    """The object the openai SDK builds from a chat completion's JSON."""
    from openai._models import construct_type
    from openai.types.chat import ChatCompletion
    return construct_type(type_=ChatCompletion, value=data)


class FastView:
    """One node of a chat completion; not a dict, like the SDK's objects."""

    __slots__ = ("_raw", "_kind", "_tree", "_path", "_kids")

    def __init__(self, raw, kind="ChatCompletion", tree=None, path=()):
        for name, value in (("_raw", raw), ("_kind", kind), ("_tree", tree or [raw, None]),
                            ("_path", path), ("_kids", {})):
            object.__setattr__(self, name, value)

    def _wrap(self, name, value):
        kind = _CHILD.get((self._kind, name))
        declared = name in _FIELDS.get(self._kind, ())
        if not declared:
            return value  # undeclared extras stay plain JSON, as on the SDK object
        path = self._path + (name,)
        if isinstance(value, dict):
            return FastView(value, kind, self._tree, path)
        if isinstance(value, list):
            return [FastView(v, kind, self._tree, path + (i,)) if isinstance(v, dict) else v
                    for i, v in enumerate(value)]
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
        raise AttributeError(f"{type(self).__name__!s} object has no attribute {name!r}")

    def __setattr__(self, name, value):
        if name.startswith("_"):
            raise AttributeError(name)
        self._raw[name] = value
        self._kids.pop(name, None)
        self._tree[1] = None  # rebuild the SDK object on the next str()/model_dump()

    def _sdk_object(self):
        tree = self._tree
        if tree[1] is None:
            tree[1] = build_sdk_object(tree[0])
        node = tree[1]
        for step in self._path:
            node = node[step] if isinstance(step, int) else getattr(node, step)
        return node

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
