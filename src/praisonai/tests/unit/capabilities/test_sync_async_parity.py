"""A capability function and its async twin send the same request and read the reply in the same way."""

import asyncio
import importlib.util
import inspect
import io
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import praisonai.capabilities as capabilities

_MODULES = (
    "assistants", "audio", "batches", "completions", "files", "fine_tuning", "images", "messages",
    "moderations", "ocr", "passthrough", "rag", "rerank", "responses", "vector_store_files", "vector_stores",
)


def _load(name):
    """A private copy: a normal import of ``ocr.py`` replaces the function ``ocr`` in the package."""
    path = Path(capabilities.__file__).with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"praisonai.capabilities._parity_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FUNCTIONS = {
    name: function for module in map(_load, _MODULES) for name, function in vars(module).items()
    if name in capabilities.__all__ and inspect.isfunction(function)
}
_PAIRS = [name for name in _FUNCTIONS if f"a{name}" in _FUNCTIONS]

_COUNTS = {name: number for number, name in enumerate((
    "total", "completed", "failed", "in_progress", "cancelled", "total_tokens",
    "prompt_tokens", "completion_tokens", "input_tokens", "output_tokens"), 1)}
_ITEM = NS(
    id="i", object="o", status="s", created_at=1, name="n", model="m", tools=["t"], type="text", text="words",
    url="u", b64_json="b", revised_prompt="r", index=2, relevance_score=0.5, document="d", score=0.7, markdown="# d",
    flagged=True, categories=NS(hate=True), category_scores=NS(hate=0.9), error=NS(code="c", message="e"),
    request_counts=NS(**_COUNTS), file_counts=NS(**_COUNTS), content=[NS(type="text", text="words"), NS()],
)
_MESSAGE = NS(role="assistant", content="hi", tool_calls=[NS(id="t", function=NS(name="f")), NS(function=NS())])
_FULL = NS(**{
    **vars(_ITEM), "data": [_ITEM, NS()], "results": [_ITEM, NS()], "pages": [_ITEM, NS()], "output": [_ITEM, NS()],
    "choices": [NS(message=_MESSAGE, finish_reason="stop", text="hi")], "usage": NS(**_COUNTS), "deleted": False,
    "usage_info": NS(pages_processed=1), "content": b"bytes", "headers": {"h": "1"}, "json": lambda: {"j": 1},
})
_REPLIES = {
    "full": _FULL, "bare": NS(choices=[]), "no message": NS(choices=[NS(message=None)], usage=None),
    "dict": {"id": "i"}, "list": [_ITEM, NS()], "none": None, "error": ValueError("refused"),
    "no route": AttributeError("no such route"),
}

_URL = NS(netloc=b"h", host="h", copy_with=lambda host: host)
_REQUIRED = {"messages": [{"role": "user", "content": "hi"}], "documents": ["one", "two"], "model": "m",
             "document": "https://example.com/a.png", "audio": b"a", "file": b"f", "image": b"i"}
_GIVEN = {
    "model": "openai/dall-e-3", "api_base": "https://93.184.216.34/v1", "api_key": "key", "temperature": 0.5,
    "documents": ["one", "two"], "pages": [1], "headers": {"a": "b"}, "json_data": {"k": 1}, "response_format": "url",
}


def _arguments(function, case):
    arguments = {}
    for name, parameter in inspect.signature(function).parameters.items():
        if parameter.kind is parameter.VAR_KEYWORD:
            continue
        if parameter.default is parameter.empty:
            arguments[name] = _REQUIRED.get(name, "text")
        elif case == "given" and parameter.default is None:
            arguments[name] = _GIVEN.get(name, {"k": name})
        elif case == "given":
            arguments[name] = _GIVEN.get(name, parameter.default)
        elif case == "empty" and parameter.default is None:
            arguments[name] = ""
    if case == "given":
        arguments["custom"] = 1
        arguments.setdefault("metadata", {"from": "extra"})
    return arguments


def _call(monkeypatch, function, arguments, reply):
    """What litellm and httpx are sent, in order, and what ``function`` returns or raises."""
    sent = []

    def answer(name, options):
        sent.append((name, list(options.items())))
        if isinstance(reply, Exception):
            raise reply
        return reply

    class Litellm(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__") or name in ("api_base", "use_litellm_proxy"):
                raise AttributeError(name)
            if not name.startswith("a"):
                return lambda **options: answer(name, options)

            async def call(**options):
                return answer(name[1:], options)
            return call

    class Client:
        def build_request(self, *args, **options):
            sent.append((args, options))
            return NS(headers={}, extensions={}, url=_URL)

        def send(self, request, follow_redirects):
            sent.append((request.headers, request.url, follow_redirects))
            return NS(headers={"content-type": "text/plain"}, text="page", status_code=202)

    class AsyncClient(Client):
        async def send(self, *args, **options):
            return super().send(*args, **options)

    litellm, vector_stores = Litellm("litellm"), Litellm("litellm.vector_stores")
    litellm.vector_stores = vector_stores
    monkeypatch.setitem(sys.modules, "litellm", litellm)
    monkeypatch.setitem(sys.modules, "litellm.vector_stores", vector_stores)
    monkeypatch.setitem(function.__globals__, "_get_sync_client", Client)
    monkeypatch.setitem(function.__globals__, "_get_async_client", AsyncClient)
    try:
        result = function(**arguments)
        return sent, asyncio.run(result) if inspect.iscoroutine(result) else result
    except Exception as error:
        return sent, (type(error), str(error))


@pytest.mark.parametrize("name", _PAIRS)
@pytest.mark.parametrize("case", ["required", "given", "empty"])
def test_twins_send_the_same_request_and_return_the_same_result(monkeypatch, name, case):
    function, twin = _FUNCTIONS[name], _FUNCTIONS[f"a{name}"]
    for label, reply in _REPLIES.items():
        sync = _call(monkeypatch, function, _arguments(function, case), reply)
        assert _call(monkeypatch, twin, _arguments(twin, case), reply) == sync, label
        if name not in ("count_tokens", "rag_query"):
            options = dict(sync[0][0][1])
            assert ("custom" in options, options.get("api_key", "not sent")) == (
                (True, "key") if case == "given" else (False, "not sent"))


def test_all_pairs_are_covered():
    assert len(_PAIRS) >= 32


@pytest.mark.parametrize("name,argument", [("file_create", "file"), ("transcribe", "audio"), ("image_edit", "image")])
@pytest.mark.parametrize("prefix", ["", "a"])
def test_a_file_that_was_opened_is_closed_also_after_an_error(monkeypatch, name, argument, prefix):
    function, handle = _FUNCTIONS[prefix + name], io.BytesIO(b"data")
    monkeypatch.setitem(function.__globals__, "open", lambda path, mode: handle)
    sent, result = _call(monkeypatch, function, {**_arguments(function, "required"), argument: "a.bin"},
                         ValueError("refused"))
    assert handle in dict(sent[-1][1]).values() and handle.closed
    assert result == (ValueError, "refused")


@pytest.mark.parametrize("prefix", ["", "a"])
def test_defaults_that_differ_between_similar_functions(monkeypatch, prefix):
    def result(name, reply):
        function = _FUNCTIONS[prefix + name]
        return _call(monkeypatch, function, _arguments(function, "required"), reply)[1]

    assert result("file_delete", NS()) is True
    assert result("vector_store_file_delete", NS()) is False
    assert result("image_generate", _FULL)[0].revised_prompt == "r"
    assert result("image_edit", _FULL)[0].revised_prompt is None
