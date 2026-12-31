"""
Regression tests for adapter → core API bindings (issue #4304).

The knowledge/hooks/session/tools/eval/workflow/audio/guardrails/ocr/a2a/
containers/skills/realtime adapters called core/wrapper APIs that did not
exist or had different signatures, so they failed at attribute lookup or
argument binding *before any I/O*. 24 of them returned ``"isError": false``
and 9 reported an installed, working module as "not available".

Unlike ``test_memory_adapter_api.py`` (which installs a *hand-written fake*
exposing whatever API the adapter wants and so would pass through a second
drift), these tests bind against **real core** — the installed
``praisonaiagents`` / ``praisonai`` packages — so any future rename on core
that the adapter does not track will fail here.

A "binding failure" is a message that proves the call never reached real I/O:
``object has no attribute``, ``unexpected keyword argument``,
``missing … positional argument``, ``cannot import name``,
``is not callable``, or a false ``… not available`` for an installed module.
Network/credential/runtime errors are *allowed* — they prove the call bound
and executed.
"""

from typing import Dict, List, Optional

import pytest

pytest.importorskip("praisonaiagents")


# Substrings that prove the adapter never bound to a real callable.
_BINDING_FAILURE_MARKERS = (
    "has no attribute",
    "unexpected keyword argument",
    "missing 1 required positional argument",
    "missing 2 required positional arguments",
    "cannot import name",
    "object is not callable",
    "'module' object is not callable",
    "not available",
    "not installed",
    "takes no arguments",
)


def _assert_bound(out: str) -> None:
    assert isinstance(out, str)
    lowered = out.lower()
    for marker in _BINDING_FAILURE_MARKERS:
        assert marker not in lowered, f"binding failure surfaced: {out!r}"


@pytest.fixture
def isolated_registry():
    """Give each test a fresh tool/resource registry bound to real core."""
    import praisonai_mcp.mcp_server.registry as reg
    from praisonai_mcp.mcp_server.registry import (
        MCPToolRegistry,
        MCPResourceRegistry,
    )

    saved_tool = reg._tool_registry
    saved_resource = reg._resource_registry
    reg._tool_registry = MCPToolRegistry()
    reg._resource_registry = MCPResourceRegistry()
    try:
        yield reg
    finally:
        reg._tool_registry = saved_tool
        reg._resource_registry = saved_resource


def _tool(reg, name):
    tool = reg._tool_registry.get(name)
    assert tool is not None, f"tool not registered: {name}"
    return tool.handler


def _resource(reg, uri):
    resource = reg._resource_registry.get(uri)
    assert resource is not None, f"resource not registered: {uri}"
    return resource.handler


# --------------------------------------------------------------------------
# knowledge.*  (add / query / list / clear / stats)
# --------------------------------------------------------------------------
def test_knowledge_adapter_binds_to_real_core(isolated_registry):
    from praisonai_mcp.mcp_server.adapters.knowledge import register_knowledge_tools

    register_knowledge_tools()
    reg = isolated_registry

    _assert_bound(_tool(reg, "praisonai.knowledge.query")(query="hello"))
    _assert_bound(_tool(reg, "praisonai.knowledge.list")())
    _assert_bound(_tool(reg, "praisonai.knowledge.stats")())
    _assert_bound(_tool(reg, "praisonai.knowledge.clear")())


# --------------------------------------------------------------------------
# hooks.* / session.* / tools.* / eval.*  (cli_tools adapter)
# --------------------------------------------------------------------------
def test_hooks_adapter_binds_to_real_core(isolated_registry):
    from praisonai_mcp.mcp_server.adapters.cli_tools import register_cli_tools

    register_cli_tools()
    reg = isolated_registry

    _assert_bound(_tool(reg, "praisonai.hooks.list")())
    _assert_bound(_tool(reg, "praisonai.hooks.stats")())


def test_session_adapter_binds_to_real_core(isolated_registry):
    from praisonai_mcp.mcp_server.adapters.cli_tools import register_cli_tools

    register_cli_tools()
    reg = isolated_registry

    _assert_bound(_tool(reg, "praisonai.session.list")())
    _assert_bound(_tool(reg, "praisonai.session.info")(session_id="nope"))
    _assert_bound(_tool(reg, "praisonai.session.delete")(session_id="nope"))


def test_tools_adapter_binds_to_real_core(isolated_registry):
    from praisonai_mcp.mcp_server.adapters.cli_tools import register_cli_tools

    register_cli_tools()
    reg = isolated_registry

    _assert_bound(_tool(reg, "praisonai.tools.list")())
    _assert_bound(_tool(reg, "praisonai.tools.info")(tool_name="nope"))
    _assert_bound(_tool(reg, "praisonai.tools.search")(query="x"))


# --------------------------------------------------------------------------
# resources: memory/sessions & knowledge/sources
# --------------------------------------------------------------------------
def test_resources_bind_to_real_core(isolated_registry):
    from praisonai_mcp.mcp_server.adapters.resources import register_mcp_resources

    register_mcp_resources()
    reg = isolated_registry

    sessions = _resource(reg, "praisonai://memory/sessions")()
    assert "error" not in sessions or "not available" not in str(sessions["error"]).lower()

    sources = _resource(reg, "praisonai://knowledge/sources")()
    assert "error" not in sources or "has no attribute" not in str(sources.get("error", "")).lower()


# --------------------------------------------------------------------------
# Wrapper-backed capabilities: the adapter's kwargs must bind against the
# real ``praisonai.capabilities`` callables (no ``unexpected keyword`` /
# ``missing positional``). We bind the signature rather than execute I/O.
# --------------------------------------------------------------------------
import inspect  # noqa: E402


def _bind_ok(module: str, attr: str, **kwargs):
    """Resolve the real wrapper callable and assert kwargs bind to it."""
    from praisonai_mcp._wrapper_bridge import wrapper_callable

    fn = wrapper_callable(module, attr)
    sig = inspect.signature(fn)
    # Raises TypeError if a kwarg name is wrong or a required positional
    # (that the adapter never supplies) is missing.
    sig.bind(**kwargs)


@pytest.mark.parametrize(
    "attr,kwargs",
    [
        ("transcribe", {"audio": "x", "model": "whisper-1", "language": None}),
        ("speech", {"text": "hi", "voice": "alloy"}),
        ("apply_guardrail", {"content": "x", "guardrail_name": "default"}),
        ("ocr", {"document": "x", "model": "gpt-4o"}),
        ("a2a_send", {"target_agent": "url", "message": "hi"}),
        ("container_file_read", {"container_id": "c", "path": "p"}),
        ("container_file_write", {"container_id": "c", "path": "p", "content": "x"}),
        ("skill_load", {"skill_name": "s"}),
        ("realtime_send", {"session_id": "s", "event_type": "e"}),
    ],
)
def test_wrapper_capability_kwargs_bind_to_real_callable(attr, kwargs):
    pytest.importorskip("praisonai")
    _bind_ok("praisonai.capabilities", attr, **kwargs)


def test_default_models_reach_the_capability(isolated_registry, monkeypatch):
    """OCR needs an OCR model; the research agent and assistants use the SDK default."""
    import praisonaiagents
    from praisonai_mcp.mcp_server.adapters import agents, extended_capabilities

    calls = {}
    monkeypatch.setattr(
        extended_capabilities, "_cap",
        lambda name: lambda **kwargs: calls.setdefault(name, kwargs),
    )

    class _Agent:
        def __init__(self, **kwargs):
            calls["agent"] = kwargs

        def start(self, prompt):
            return "ok"

    monkeypatch.setattr(praisonaiagents, "Agent", _Agent)
    extended_capabilities.register_extended_capability_tools()
    agents.register_agent_tools()

    _tool(isolated_registry, "praisonai.ocr")(image_path="https://example.com/a.png")
    _tool(isolated_registry, "praisonai.assistants.create")(name="n", instructions="i")
    assert _tool(isolated_registry, "praisonai.research.run")(topic="t") == "ok"

    assert calls["ocr"]["model"] == "mistral/mistral-ocr-latest"
    assert calls["assistant_create"]["model"] == "gpt-6-luna"
    assert calls["agent"]["llm"] == "gpt-6-luna"


def test_video_tool_shows_the_google_setup_message(isolated_registry, monkeypatch):
    """A missing provider package is not the same as a missing video capability."""
    from praisonai_mcp.mcp_server.adapters import extended_capabilities

    def generate(**kwargs):
        raise ImportError("pip install google-auth")

    monkeypatch.setattr(extended_capabilities, "_cap", lambda name: generate)
    extended_capabilities.register_extended_capability_tools()

    answer = _tool(isolated_registry, "praisonai.videos.generate")(prompt="a cat")
    assert "pip install google-auth" in answer


_EXTENDED = {  # tool prefix -> what it calls itself when the wrapper is missing
    "files": "File operations", "batches": "Batch operations",
    "vector_stores": "Vector store operations", "ocr": "OCR", "assistants": "Assistants",
    "fine_tuning": "Fine-tuning", "a2a": "A2A", "containers": "Containers",
    "skills": "Skills", "realtime": "Realtime", "videos": "Video generation",
}


def test_extended_tools_answer_every_failure_as_text(isolated_registry, monkeypatch):
    import inspect

    from praisonai_mcp.mcp_server.adapters import extended_capabilities

    extended_capabilities.register_extended_capability_tools()
    tools = isolated_registry._tool_registry.list_all()
    assert len(tools) == 27
    for tool in tools:
        parameters = inspect.signature(tool.handler).parameters
        required = [n for n, p in parameters.items() if p.default is p.empty]
        assert list(tool.input_schema["properties"]) == list(parameters)
        assert tool.input_schema.get("required", []) == required
        arguments = {name: "v" for name in required}

        def missing(name):
            raise ImportError(name)

        def broken(**kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(extended_capabilities, "_cap", missing)
        what = _EXTENDED[tool.name.split(".")[1]]
        assert tool.handler(**arguments) == f"Error: {what} not available"
        monkeypatch.setattr(extended_capabilities, "_cap", lambda name: broken)
        assert tool.handler(**arguments) == "Error: boom"
        with pytest.raises(TypeError, match="unexpected keyword argument 'nope'"):
            tool.handler(**arguments, nope=1)


@pytest.mark.parametrize("arguments, model, seconds", [
    ({}, None, "4"),
    ({"model": "runwayml/gen4_turbo"}, "runwayml/gen4_turbo", None),
    ({"model": "runwayml/gen4_turbo", "duration": 5}, "runwayml/gen4_turbo", "5"),
    ({"duration": 8}, None, "8"),
])
def test_video_tool_follows_the_length_rule_of_video_generate(
    isolated_registry, monkeypatch, arguments, model, seconds
):
    """Only a call that names neither a model nor a length asks for 4 seconds."""
    pytest.importorskip("praisonai")
    litellm = pytest.importorskip("litellm")
    from praisonai_mcp.mcp_server.adapters import extended_capabilities
    from praisonaiagents import VideoAgent

    sent = {}
    monkeypatch.setattr(litellm, "video_generation", lambda **kwargs: sent.update(kwargs))
    extended_capabilities.register_extended_capability_tools()
    answer = _tool(isolated_registry, "praisonai.videos.generate")(prompt="a cat", **arguments)

    assert not answer.startswith("Error"), answer
    assert sent["model"] == (model or VideoAgent.DEFAULT_MODEL)
    assert sent.get("seconds") == seconds


def test_video_tool_schema_names_the_defaults(isolated_registry):
    from praisonai_mcp.mcp_server.adapters import extended_capabilities
    from praisonaiagents import VideoAgent

    extended_capabilities.register_extended_capability_tools()
    schema = isolated_registry._tool_registry.get("praisonai.videos.generate").input_schema
    assert schema["required"] == ["prompt"]
    assert schema["properties"]["duration"]["type"] == "integer"
    assert schema["properties"]["model"]["type"] == "string"
    assert VideoAgent.DEFAULT_MODEL in schema["properties"]["model"]["description"]
    assert "4 without a model" in schema["properties"]["duration"]["description"]


@pytest.mark.parametrize("hint, kind", [
    (Optional[int], "integer"), (Optional[bool], "boolean"), (Optional[str], "string"),
    (Optional[List[str]], "array"), (Optional[Dict[str, int]], "object"),
    (Dict[str, int], "object"), (List[str], "array"), (int, "integer"),
])
def test_optional_arguments_keep_their_type_in_the_schema(isolated_registry, hint, kind):
    assert isolated_registry._tool_registry._type_to_json_schema(hint)["type"] == kind


def test_generators_signatures_accept_adapter_args():
    """AgentsGenerator needs config_list; AutoGenerator takes pattern in ctor."""
    pytest.importorskip("praisonai")
    from praisonai_mcp._wrapper_bridge import wrapper_callable

    AgentsGenerator = wrapper_callable("praisonai.agents_generator", "AgentsGenerator")
    inspect.signature(AgentsGenerator.__init__).bind(
        None, agent_file="a.yaml", framework="praisonai", config_list=[]
    )

    AutoGenerator = wrapper_callable("praisonai.auto", "AutoGenerator")
    inspect.signature(AutoGenerator.__init__).bind(
        None, topic="t", pattern="sequential"
    )
    # generate() takes no ``pattern`` kwarg
    inspect.signature(AutoGenerator.generate).bind(None)


def test_knowledge_query_forwards_limit_to_core():
    """The advertised ``limit`` must reach ``Knowledge.search`` (issue #4304)."""
    pytest.importorskip("praisonaiagents")
    from praisonaiagents.knowledge import Knowledge

    inspect.signature(Knowledge.search).bind(None, "q", limit=7)


def test_a2a_send_forwards_task_id():
    """``task_id`` must reach ``a2a_send`` (via **kwargs), not be discarded."""
    pytest.importorskip("praisonai")
    from praisonai_mcp._wrapper_bridge import wrapper_callable

    fn = wrapper_callable("praisonai.capabilities", "a2a_send")
    inspect.signature(fn).bind(target_agent="url", message="hi", task_id="t-1")


def test_realtime_send_maps_message_to_data():
    """The realtime message must bind to ``data`` with a real ``event_type``."""
    pytest.importorskip("praisonai")
    from praisonai_mcp._wrapper_bridge import wrapper_callable

    fn = wrapper_callable("praisonai.capabilities", "realtime_send")
    inspect.signature(fn).bind(
        session_id="s", event_type="conversation.item.create", data="hello"
    )


def test_eval_evaluators_exist_and_accept_adapter_args():
    pytest.importorskip("praisonaiagents")
    from praisonaiagents.eval import AccuracyEvaluator, PerformanceEvaluator

    inspect.signature(AccuracyEvaluator.__init__).bind(
        None, agent=object(), input_text="i", expected_output="e", num_iterations=3
    )
    inspect.signature(PerformanceEvaluator.__init__).bind(
        None, func=lambda: None, num_iterations=10
    )


# --------------------------------------------------------------------------
# _handle_tools_call must flag ``"Error: …"`` string returns as isError:True.
# --------------------------------------------------------------------------
import asyncio  # noqa: E402


def _call_tool(server, name):
    return asyncio.run(server._handle_tools_call({"name": name, "arguments": {}}))


def test_error_string_return_sets_iserror_true():
    from praisonai_mcp.mcp_server.registry import MCPToolRegistry, register_tool
    from praisonai_mcp.mcp_server.server import MCPServer
    import praisonai_mcp.mcp_server.registry as reg

    registry = MCPToolRegistry()
    saved = reg._tool_registry
    reg._tool_registry = registry
    try:
        @register_tool("test.fails")
        def fails() -> str:
            return "Error: something went wrong"

        @register_tool("test.ok")
        def ok() -> str:
            return "all good"
    finally:
        reg._tool_registry = saved

    server = MCPServer(tool_registry=registry)

    failed = _call_tool(server, "test.fails")
    assert failed["isError"] is True

    good = _call_tool(server, "test.ok")
    assert good["isError"] is False
