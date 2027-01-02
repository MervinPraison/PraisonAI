"""Unit tests for Tier 1 LLM provider registry (TRI-99)."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from praisonaiagents import Agent
from praisonaiagents.llm.provider_registry import (
    _reset_provider_registry,
    get_llm_provider,
    has_llm_provider,
    list_llm_providers,
    register_llm_provider,
    resolve_llm_provider,
    unregister_llm_provider,
)


@pytest.fixture(autouse=True)
def _clean_registry():
    _reset_provider_registry()
    yield
    _reset_provider_registry()


def test_register_get_resolve_unregister_and_aliases():
    class EchoProvider:
        def __init__(self, model_id, config=None):
            self.model_id = model_id
            self.config = config

    register_llm_provider("echo", EchoProvider, aliases=["ec"])
    assert has_llm_provider("echo")
    assert has_llm_provider("ec")
    assert get_llm_provider("ECHO") is EchoProvider
    assert get_llm_provider("ec") is EchoProvider
    assert "echo" in list_llm_providers()

    inst = resolve_llm_provider("ec/v1", {"timeout": 5})
    assert isinstance(inst, EchoProvider)
    assert inst.model_id == "v1"
    assert inst.config == {"timeout": 5}

    with pytest.raises(ValueError, match="already registered"):
        register_llm_provider("echo", EchoProvider)

    assert unregister_llm_provider("echo") is True
    assert not has_llm_provider("echo")
    assert not has_llm_provider("ec")
    assert resolve_llm_provider("echo/v1") is None
    assert unregister_llm_provider("echo") is False


def test_agent_uses_registered_provider_with_get_response_sync_and_async(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {}

    class CustomBackend:
        def __init__(self, model_id, config=None):
            self.model_id = model_id
            self.config = config
            seen["init"] = (model_id, config)

        def get_response(self, prompt="", **kwargs):
            seen["sync_prompt"] = prompt
            return f"sync:{self.model_id}:{prompt}"

        async def get_response_async(self, prompt="", **kwargs):
            seen["async_prompt"] = prompt
            return f"async:{self.model_id}:{prompt}"

    register_llm_provider("mybackend", CustomBackend)
    agent = Agent(
        name="custom-agent",
        instructions="Be brief.",
        model="mybackend/fast-1",
        api_key="sk-custom",
        output="silent",
    )

    assert agent.chat("hello") == "sync:fast-1:hello"
    assert asyncio.run(agent.achat("world")) == "async:fast-1:world"
    assert seen["init"] == ("fast-1", {"api_key": "sk-custom"})


def test_agent_uses_registered_provider_with_get_client_openai_style(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="client-reply"))]
            )

    class FakeClient:
        def __init__(self):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    class ClientProvider:
        def __init__(self, model_id, config=None):
            self.model_id = model_id
            self.config = config

        def get_client(self):
            return FakeClient()

    register_llm_provider("clientprov", ClientProvider)
    agent = Agent(
        name="client-agent",
        instructions="Be brief.",
        model="clientprov/m-42",
        output="silent",
    )

    assert agent.chat("ping") == "client-reply"
    assert asyncio.run(agent.achat("ping2")) == "client-reply"
    assert calls[0]["model"] == "m-42"
    assert any(m["content"] == "ping" for m in calls[0]["messages"])


def test_agent_uses_registered_provider_with_sync_only_get_response_in_achat(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class SyncOnlyProvider:
        def __init__(self, model_id, config=None):
            self.model_id = model_id

        def get_response(self, prompt="", **kwargs):
            return f"sync-only:{self.model_id}:{prompt}"

    register_llm_provider("synconly", SyncOnlyProvider)
    agent = Agent(
        name="sync-only-agent",
        instructions="Be brief.",
        model="synconly/m1",
        output="silent",
    )

    assert asyncio.run(agent.achat("hi")) == "sync-only:m1:hi"


def test_unregistered_provider_leaves_default_agent_path_intact():
    agent = Agent(name="default-agent", instructions="Be brief.", model="gpt-4o-mini", output="silent")
    assert agent._using_custom_llm is False
    assert resolve_llm_provider("openai/gpt-4o-mini") is None


def test_agent_uses_registered_provider_with_generate_surface(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class CloudflareLikeProvider:
        def __init__(self, model_id, config=None):
            self.model_id = model_id

        def generate(self, prompt):
            return f"cf:{self.model_id}:{prompt}"

    register_llm_provider("cloudflare", CloudflareLikeProvider, aliases=["cf"])
    agent = Agent(name="cf-agent", instructions="Be brief.", model="cf/workers-ai", output="silent")
    first = agent.chat("hello")
    assert "Be brief." in first and "hello" in first
    second = asyncio.run(agent.achat("async-hi"))
    assert "Be brief." in second and "hello" in second and "async-hi" in second


def test_lazy_exports_from_praisonaiagents_llm():
    import praisonaiagents.llm as llm_pkg

    assert llm_pkg.register_llm_provider is register_llm_provider
    assert llm_pkg.unregister_llm_provider is unregister_llm_provider
    assert llm_pkg.get_llm_provider is get_llm_provider
    assert llm_pkg.resolve_llm_provider is resolve_llm_provider


def test_registered_provider_init_error_propagates():
    class BrokenProvider:
        def __init__(self, model_id, config=None):
            raise RuntimeError("provider init boom")

    register_llm_provider("broken", BrokenProvider)
    agent = Agent(name="broken-agent", instructions="Be brief.", model="broken/v1", output="silent")
    with pytest.raises(RuntimeError, match="provider init boom"):
        _ = agent.llm_instance


def test_concurrent_registration_is_thread_safe():
    errors = []

    def worker(idx):
        try:
            name = f"prov-{idx}"
            register_llm_provider(name, lambda model_id, config=None, i=idx: (i, model_id))
            assert resolve_llm_provider(f"{name}/m") == (idx, "m")
            assert unregister_llm_provider(name) is True
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(5)
    assert errors == []


def test_registered_openai_client_forwards_tools_and_executes_tool_calls(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []

    def add(a: int, b: int) -> int:
        """Add two integers."""
        return a + b

    class ToolAwareCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            has_tool_msg = any(m.get("role") == "tool" for m in kwargs["messages"])
            if not has_tool_msg:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="",
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_add_1",
                                        function=SimpleNamespace(name="add", arguments='{"a": 2, "b": 3}'),
                                    )
                                ],
                            )
                        )
                    ]
                )
            tool_val = next(m["content"] for m in kwargs["messages"] if m.get("role") == "tool")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"sum={tool_val}", tool_calls=None))]
            )

    class ClientProvider:
        def __init__(self, model_id, config=None):
            self.model_id = model_id

        def get_client(self):
            return SimpleNamespace(chat=SimpleNamespace(completions=ToolAwareCompletions()))

    register_llm_provider("toolprov", ClientProvider)
    agent = Agent(
        name="tool-agent",
        instructions="Use tools.",
        model="toolprov/m1",
        tools=[add],
        output="silent",
    )

    assert agent.chat("add 2 and 3") == "sum=5"
    assert any(t["function"]["name"] == "add" for t in calls[0].get("tools") or [])

    calls.clear()
    assert asyncio.run(agent.achat("add 2 and 3 async")) == "sum=5"
    assert any(t["function"]["name"] == "add" for t in calls[0].get("tools") or [])


def test_registered_provider_used_in_fallback_and_switch_model(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    invoked = []

    class CustomBackend:
        def __init__(self, model_id, config=None):
            self.model_id = model_id

        def get_response(self, prompt="", **kwargs):
            invoked.append(self.model_id)
            return f"custom:{self.model_id}:{prompt}"

        async def get_response_async(self, prompt="", **kwargs):
            invoked.append(self.model_id)
            return f"custom-async:{self.model_id}:{prompt}"

    register_llm_provider("customreg", CustomBackend)
    agent = Agent(name="switcher", instructions="Be brief.", model="customreg/primary", output="silent")
    assert agent.chat("one") == "custom:primary:one"

    # _fallback_llm_for must resolve registered providers instead of falling back to LLM(...)
    fb = agent._fallback_llm_for("customreg/backup")
    assert fb.get_response(prompt="two") == "custom:backup:two"

    # switch_model must resolve registered providers too
    agent.switch_model("customreg/switched")
    assert agent.chat("three") == "custom:switched:three"
    assert invoked == ["primary", "backup", "switched"]


def test_switch_model_credential_isolation_and_param_persistence(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = []

    class CaptureProvider:
        def __init__(self, model_id, config=None):
            self.model_id = model_id
            seen.append((model_id, dict(config or {})))

        def get_response(self, prompt="", **kwargs):
            return f"ok:{self.model_id}"

        async def get_response_async(self, prompt="", **kwargs):
            return f"ok:{self.model_id}"

    register_llm_provider("prov_a", CaptureProvider)
    register_llm_provider("prov_b", CaptureProvider)

    # 1. OpenAI-primary -> registered provider: must NOT leak OpenAI credentials
    oa_agent = Agent(
        name="oa-switcher",
        instructions="Be brief.",
        model="gpt-4o",
        api_key="sk-openai-secret",
        base_url="http://openai-proxy.local/v1",
        output="silent",
    )
    oa_agent.switch_model("prov_a/m1")
    assert oa_agent.chat("hi") == "ok:m1"
    assert seen[-1] == ("m1", {})
    assert oa_agent._llm_init_params["model"] == "prov_a/m1"
    assert "api_key" not in oa_agent._llm_init_params
    assert "base_url" not in oa_agent._llm_init_params

    # 2. Same-provider switch preserves credentials + non-credential options,
    #    updates _llm_init_params so fallback & clone follow the switched model,
    #    and cross-provider switch strips credentials while keeping options.
    seen.clear()
    agent = Agent(
        name="custom-switcher",
        instructions="Be brief.",
        llm={
            "model": "prov_a/v1",
            "api_key": "sk-a-secret",
            "base_url": "https://prov-a.local/v1",
            "temperature": 0.25,
        },
        output="silent",
    )
    assert agent.chat("first") == "ok:v1"
    assert seen[-1] == (
        "v1",
        {"api_key": "sk-a-secret", "base_url": "https://prov-a.local/v1", "temperature": 0.25},
    )

    agent.switch_model("prov_a/v2")
    assert seen[-1] == (
        "v2",
        {"api_key": "sk-a-secret", "base_url": "https://prov-a.local/v1", "temperature": 0.25},
    )
    assert agent._llm_init_params["model"] == "prov_a/v2"
    assert agent.clone_for_channel().llm == "prov_a/v2"

    # Subsequent fallback on same prefix inherits credentials
    fb_same = agent._fallback_llm_for("prov_a/v3")
    assert fb_same.get_response(prompt="fb") == "ok:v3"
    assert seen[-1] == (
        "v3",
        {"api_key": "sk-a-secret", "base_url": "https://prov-a.local/v1", "temperature": 0.25},
    )

    # Cross-provider switch strips credentials but keeps non-credential params
    agent.switch_model("prov_b/b1")
    assert seen[-1] == ("b1", {"temperature": 0.25})
    assert agent._llm_init_params["model"] == "prov_b/b1"
    assert "api_key" not in agent._llm_init_params
    assert "base_url" not in agent._llm_init_params


def test_build_fallback_dispatcher_resolves_registered_provider_without_leaking_openai_creds(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    seen = {}

    class BackupBackend:
        def __init__(self, model_id, config=None):
            self.model_id = model_id
            seen["init"] = (model_id, config)

        def get_response(self, prompt="", **kwargs):
            return f"backup-sync:{self.model_id}:{prompt}"

        async def get_response_async(self, prompt="", **kwargs):
            return f"backup-async:{self.model_id}:{prompt}"

    register_llm_provider("customreg", BackupBackend)
    agent = Agent(
        name="oa-primary",
        instructions="Be brief.",
        model="gpt-4o",
        api_key="sk-openai-only",
        fallback_models=["customreg/backup"],
        output="silent",
    )
    assert agent._using_custom_llm is False

    dispatcher = agent._build_fallback_dispatcher("customreg/backup")
    assert dispatcher is not None
    assert seen["init"] == ("backup", None)
    resp = asyncio.run(dispatcher.achat_completion([{"role": "user", "content": "hello"}]))
    assert resp["choices"][0]["message"]["content"] == "backup-async:backup:hello"


def test_format_openai_tools_supports_to_openai_tool_and_nested_sequences():
    from praisonaiagents.llm.provider_registry import _format_openai_tools

    class SingleToolObj:
        def to_openai_tool(self):
            return {
                "type": "function",
                "function": {"name": "single_tool", "parameters": {"type": "object", "properties": {}}},
            }

    class MultiToolsetObj:
        def to_openai_tool(self):
            return [
                {
                    "type": "function",
                    "function": {"name": "mcp_a", "parameters": {"type": "object", "properties": {}}},
                },
                {
                    "type": "function",
                    "function": {"name": "mcp_b", "parameters": {"type": "object", "properties": {}}},
                },
            ]

    def plain_fn(x: int) -> int:
        """Return x."""
        return x

    formatted = _format_openai_tools([
        SingleToolObj(),
        MultiToolsetObj(),
        (
            [{"name": "bare_dict_tool", "parameters": {"type": "object", "properties": {}}}],
            plain_fn,
        ),
    ])
    names = [t["function"]["name"] for t in formatted]
    assert names == ["single_tool", "mcp_a", "mcp_b", "bare_dict_tool", "plain_fn"]


@pytest.mark.parametrize("is_async", [False, True])
def test_openai_client_tool_loop_invalid_json_exception_and_final_iter(is_async):
    import json
    from praisonaiagents.llm.provider_registry import adapt_registered_provider

    # 1. Invalid JSON args must NOT invoke execute_tool_fn; model receives error and recovers
    invoked = []
    calls = []

    class InvalidJsonCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="",
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_bad",
                                        function=SimpleNamespace(name="calc", arguments="{bad json"),
                                    )
                                ],
                            )
                        )
                    ]
                )
            tool_msg = next(m for m in kwargs["messages"] if m.get("role") == "tool")
            payload = json.loads(tool_msg["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"recovered:{payload['error']}", tool_calls=None))]
            )

    adapter = adapt_registered_provider(
        SimpleNamespace(chat=SimpleNamespace(completions=InvalidJsonCompletions())),
        "p/m1",
    )

    def exec_fn(name, args):
        invoked.append((name, args))
        return "should-not-run"

    if is_async:
        out = asyncio.run(adapter.get_response_async("go", execute_tool_fn=exec_fn))
    else:
        out = adapter.get_response("go", execute_tool_fn=exec_fn)

    assert invoked == []
    assert "Invalid JSON arguments for tool 'calc'" in out

    # 2. Tool exception must be caught and fed back to the model as JSON error
    calls.clear()

    class FailingToolCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="",
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_boom",
                                        function=SimpleNamespace(name="explode", arguments='{"x": 1}'),
                                    )
                                ],
                            )
                        )
                    ]
                )
            tool_msg = next(m for m in kwargs["messages"] if m.get("role") == "tool")
            payload = json.loads(tool_msg["content"])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"handled:{payload['error']}", tool_calls=None))]
            )

    adapter2 = adapt_registered_provider(
        SimpleNamespace(chat=SimpleNamespace(completions=FailingToolCompletions())),
        "p/m2",
    )

    def boom_fn(name, args):
        raise RuntimeError("tool exploded")

    if is_async:
        out2 = asyncio.run(adapter2.get_response_async("go", execute_tool_fn=boom_fn))
    else:
        out2 = adapter2.get_response("go", execute_tool_fn=boom_fn)

    assert out2 == "handled:tool exploded"

    # 3. Exhausting max_iter makes one final completion without tools / tool_choice
    calls.clear()

    class FinalIterCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="",
                                tool_calls=[
                                    SimpleNamespace(
                                        id="call_step",
                                        function=SimpleNamespace(name="step", arguments='{"n": 7}'),
                                    )
                                ],
                            )
                        )
                    ]
                )
            tool_msg = next(m for m in kwargs["messages"] if m.get("role") == "tool")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content=f"final:{tool_msg['content']}", tool_calls=None))]
            )

    adapter3 = adapt_registered_provider(
        SimpleNamespace(chat=SimpleNamespace(completions=FinalIterCompletions())),
        "p/m3",
    )
    tool_schema = [{"type": "function", "function": {"name": "step", "parameters": {"type": "object", "properties": {}}}}]
    if is_async:
        out3 = asyncio.run(
            adapter3.get_response_async(
                "go",
                tools=tool_schema,
                tool_choice="auto",
                parallel_tool_calls=True,
                max_iter=1,
                execute_tool_fn=lambda name, args: args["n"] * 2,
            )
        )
    else:
        out3 = adapter3.get_response(
            "go",
            tools=tool_schema,
            tool_choice="auto",
            parallel_tool_calls=True,
            max_iter=1,
            execute_tool_fn=lambda name, args: args["n"] * 2,
        )

    assert out3 == "final:14"
    assert len(calls) == 2
    assert "tools" in calls[0] and calls[0]["tool_choice"] == "auto" and calls[0]["parallel_tool_calls"] is True
    assert "tools" not in calls[1] and "tool_choice" not in calls[1] and "parallel_tool_calls" not in calls[1]


def test_switch_model_twice_within_same_custom_provider_does_not_reinject_openai_creds(monkeypatch):
    from praisonaiagents.agent.agent import Agent
    from praisonaiagents.llm.provider_registry import register_llm_provider, unregister_llm_provider

    seen_kwargs = []

    class RecordingProvider:
        def __init__(self, model: str, config=None):
            seen_kwargs.append((model, dict(config or {})))
            self.model = model

        def get_response(self, prompt="", **kwargs):
            return f"ok:{self.model}"

    register_llm_provider("crediso", RecordingProvider)
    try:
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
        agent = Agent(
            name="cred-iso",
            instructions="test",
            llm="gpt-4o",
            base_url="http://openai-proxy.local/v1",
        )
        agent.switch_model("crediso/m1")
        agent.switch_model("crediso/m2")
        fb = agent._fallback_llm_for("crediso/m3")
        assert fb is not None
        assert len(seen_kwargs) == 3
        for model, kw in seen_kwargs:
            assert "api_key" not in kw, f"OpenAI api_key leaked into {model}: {kw}"
            assert "base_url" not in kw, f"OpenAI base_url leaked into {model}: {kw}"
    finally:
        unregister_llm_provider("crediso")


def test_prepare_generate_call_and_multimodal_format_input():
    from praisonaiagents.llm.provider_registry import (
        _format_generate_input,
        adapt_registered_provider,
    )

    # 1. Required non-'prompt' positional arg alongside messages=None
    class TextAndMessagesProvider:
        def generate(self, text, messages=None):
            return f"text={text}|msgs={len(messages)}"

    a1 = adapt_registered_provider(TextAndMessagesProvider(), "p/m1")
    assert a1.get_response("hello", system_prompt="sys") == "text=hello|msgs=2"

    # 2. Keyword-only prompt with system_prompt
    class KwOnlyPromptProvider:
        def generate(self, *, prompt, system_prompt=None):
            return f"kw:{system_prompt}:{prompt}"

    a2 = adapt_registered_provider(KwOnlyPromptProvider(), "p/m2")
    assert a2.get_response("hello", system_prompt="be concise") == "kw:be concise:hello"
    assert asyncio.run(a2.get_response_async("world", system_prompt="be brief")) == "kw:be brief:world"

    # 3. Keyword-only prompt without system_prompt / chat_history
    class KwOnlyPlainProvider:
        def generate(self, *, prompt):
            return f"plain:{prompt}"

    a3 = adapt_registered_provider(KwOnlyPlainProvider(), "p/m3")
    res3 = a3.get_response("hello", system_prompt="sys")
    assert "System: sys" in res3 and "User: hello" in res3

    # 4. Multimodal list prompt preserves system_prompt & chat_history without mutating input
    original_blocks = [
        {"type": "text", "text": "describe"},
        {"type": "image_url", "image_url": {"url": "https://example.test/a.png"}},
    ]
    formatted = _format_generate_input(
        original_blocks,
        system_prompt="Be brief.",
        chat_history=[{"role": "user", "content": "prev"}],
    )
    assert len(original_blocks) == 2  # input not mutated
    assert len(formatted) == 3
    assert formatted[0]["type"] == "text"
    assert "System: Be brief." in formatted[0]["text"]
    assert "User: prev" in formatted[0]["text"]
    assert formatted[1:] == original_blocks


