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

