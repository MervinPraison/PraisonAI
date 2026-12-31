"""planning=True on start() must use the agent's own client and endpoint.

A base install has the OpenAI SDK and not LiteLLM. Planning used to build a
bare LLM(model), which raises ImportError in that install and, once LiteLLM is
present, drops the agent's base_url and api_key.
"""

import builtins
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, PropertyMock

import pytest

from praisonaiagents import Agent, PlanningConfig
from praisonaiagents.llm.model_providers import own_provider_model_name
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture
def litellm_installed(monkeypatch):
    """These cases pin the litellm route; with litellm absent a bare model with
    base_url= takes the built-in client instead (test_base_url_without_litellm)."""
    import importlib.util
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **k: object() if name == "litellm" else real(name, *a, **k))


def _completion(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content, tool_calls=None, refusal=None),
            finish_reason="stop",
        )],
        usage=None,
    )


def _isolate(monkeypatch, tmp_path):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)


def _block_litellm(monkeypatch):
    real_import = builtins.__import__

    def guarded(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "litellm" or name.startswith("litellm."):
            raise ImportError("LiteLLM is required but not installed")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded)


def test_start_planning_without_litellm_uses_the_agent_client(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)
    _block_litellm(monkeypatch)
    monkeypatch.setattr(OpenAIClient, "_use_responses_api", lambda self, model: False)
    create = AsyncMock()
    provider = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(OpenAIClient, "async_client", PropertyMock(return_value=provider))
    create.side_effect = [
        _completion('{"name": "Build", "steps": [{"description": "Check the source"}]}'),
        _completion("checked source"),
    ]

    agent = Agent(
        model="gpt-4o-mini",
        instructions="Verify",
        planning=True,
        output="silent",
        rules=False,
    )

    assert agent.start("build a thing", stream=False) == "checked source"

    assert create.await_count == 2
    planning = create.await_args_list[0].kwargs
    assert planning["model"] == "gpt-4o-mini"
    assert "build a thing" in planning["messages"][-1]["content"]
    assert not planning.get("tools")
    assert create.await_args_list[1].kwargs["messages"][-1]["content"] == "Check the source"


def test_start_planning_keeps_configured_endpoint(monkeypatch, tmp_path, litellm_installed):
    _isolate(monkeypatch, tmp_path)
    plan = json.dumps({
        "name": "Build",
        "steps": [{"description": "Check the source"}],
    })
    inits = []
    prompts = []

    class FakeLLM:
        def __init__(self, **kwargs):
            inits.append(dict(kwargs))
            self.model = kwargs.get("model")

        def get_response(self, prompt=None, **kwargs):
            text = prompt if isinstance(prompt, str) else ""
            prompts.append(text)
            if "build a thing" in text:
                return plan
            return "checked source"

    monkeypatch.setattr("praisonaiagents.llm.LLM", FakeLLM)
    monkeypatch.setattr("praisonaiagents.llm.llm.LLM", FakeLLM)
    agent = Agent(
        model="gpt-4o-mini",
        instructions="Verify",
        base_url="http://127.0.0.1:9/v1",
        api_key="sk-private",
        planning=True,
        output="silent",
        rules=False,
    )
    monkeypatch.setattr(agent, "chat", lambda prompt, **kwargs: "checked source")

    assert agent.start("build a thing", stream=False) == "checked source"

    assert prompts and "build a thing" in prompts[0]
    assert inits
    assert all(item.get("base_url") == "http://127.0.0.1:9/v1" for item in inits)
    assert all(item.get("api_key") == "sk-private" for item in inits)


def test_tool_planning_agent_receives_owner_endpoint(monkeypatch, tmp_path):
    _isolate(monkeypatch, tmp_path)

    def search(query: str) -> str:
        """Search."""
        return query

    from praisonaiagents.planning import PlanningAgent

    planner = PlanningAgent(llm="gpt-4o-mini", tools=[search])
    planner._model_options = {
        "base_url": "http://127.0.0.1:9/v1",
        "api_key": "sk-private",
    }
    researcher = planner._get_agent()

    assert researcher.base_url == "http://127.0.0.1:9/v1"
    assert researcher.api_key == "sk-private"
    assert researcher.llm == "gpt-4o-mini"


@pytest.mark.parametrize("use_tools", [False, True], ids=["bare", "research"])
@pytest.mark.parametrize(
    "owner_model, planning_model, request_model",
    [
        ("anthropic/claude-sonnet-4-6", None, "anthropic/claude-sonnet-4-6"),
        ("qwen2.5:7b", "qwen2.5:3b", "openai/qwen2.5:3b"),
    ],
    ids=["provider", "server-local"],
)
def test_start_planning_keeps_endpoint_and_uses_its_own_output(
    monkeypatch, tmp_path, use_tools, owner_model, planning_model, request_model
):
    _isolate(monkeypatch, tmp_path)
    litellm = pytest.importorskip("litellm")
    endpoint = "http://127.0.0.1:9/v1"
    answer_format = {
        "type": "json_schema",
        "json_schema": {
            "name": "final_answer",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
                "additionalProperties": False,
            },
        },
    }
    plan = '{"name": "Build", "steps": [{"description": "Check the source"}]}'
    answer = '{"answer": "checked source"}'
    calls = []

    def complete(**params):
        calls.append(params)
        # A provider honoring this schema cannot return a plan.
        content = answer if params.get("response_format") == answer_format else plan
        message = {"role": "assistant", "content": content}
        if params.get("stream"):
            return iter([litellm.ModelResponseStream(model=params["model"], choices=[{
                "finish_reason": "stop",
                "delta": message,
            }])])
        return litellm.ModelResponse(model=params["model"], choices=[{
            "finish_reason": "stop",
            "message": message,
        }])

    async def acomplete(**params):
        return complete(**params)

    def search(query: str) -> str:
        """Search for the source."""
        return query

    monkeypatch.setattr(litellm, "completion", complete)
    monkeypatch.setattr(litellm, "acompletion", acomplete)
    unexpected_native_client = PropertyMock(side_effect=AssertionError("Expected the configured LiteLLM route"))
    monkeypatch.setattr(OpenAIClient, "sync_client", unexpected_native_client)
    monkeypatch.setattr(OpenAIClient, "async_client", unexpected_native_client)
    agent = Agent(
        model={"model": owner_model, "response_format": answer_format},
        base_url=endpoint,
        api_key="sk-test",
        instructions="Verify",
        planning=PlanningConfig(llm=planning_model, tools=[search] if use_tools else None),
        output="silent",
        rules=False,
    )

    assert agent.start("build a thing", stream=False) == answer
    planning, execution = calls
    assert planning.get("response_format") is None
    assert planning["base_url"] == endpoint
    assert planning["api_key"] == "sk-test"
    assert planning["model"] == request_model
    assert execution["response_format"] == answer_format
    assert execution["messages"][-1]["content"] == "Check the source"


@pytest.mark.parametrize("use_tools", [False, True], ids=["bare", "research"])
@pytest.mark.parametrize(
    "owner_model, planning_model, inherits_connection",
    [
        ("gpt-4o-mini", None, True),
        ("gpt-4o-mini", "openai/gpt-4o", True),
        ("gpt-4o-mini", "anthropic/claude-sonnet-4-6", False),
        ("gpt-4o-mini", "claude-sonnet-4-6", False),
        ("qwen2.5:7b", "claude-sonnet-4-6", False),
        ("gpt-4o-mini", "qwen2.5:3b", False),
        ("azure/my-deployment", None, True),
        ("azure/my-deployment", "gpt-4o-mini", False),
    ],
)
def test_start_planning_resolves_model_connection(
    monkeypatch, tmp_path, owner_model, use_tools, planning_model, inherits_connection
):
    _isolate(monkeypatch, tmp_path)
    plan = '{"name": "Build", "steps": [{"description": "Check the source"}]}'
    planning_params = []

    class PlanningLLM:
        def __init__(self, **kwargs):
            self.params = kwargs

        def get_response(self, prompt, **kwargs):
            assert "build a thing" in prompt
            planning_params.append(self.params)
            return plan

    def search(query: str) -> str:
        """Search for the source."""
        return query

    monkeypatch.setattr("praisonaiagents.llm.LLM", PlanningLLM)
    monkeypatch.setattr("praisonaiagents.llm.llm.LLM", PlanningLLM)

    def chat(researcher, prompt, **kwargs):
        assert "build a thing" in prompt
        planning_params.append(researcher._llm_init_params or {"model": researcher.llm})
        return plan

    monkeypatch.setattr(Agent, "chat", chat)
    model = {
        "model": owner_model,
        "base_url": "http://127.0.0.1:9/v1",
        "api_key": "sk-planning-test",
    }
    if owner_model.startswith("azure/"):
        model["api_version"] = "2024-10-21"
    agent = Agent(
        model=model,
        instructions="Verify",
        planning=PlanningConfig(llm=planning_model, tools=[search] if use_tools else None),
        output="silent",
        rules=False,
    )
    monkeypatch.setattr(agent, "chat", lambda prompt, **kwargs: "checked source")

    assert agent.start("build a thing", stream=False) == "checked source"
    (params,) = planning_params
    expected = planning_model or owner_model
    if use_tools:  # an Agent plans here, and it adds the provider to a bare Claude name
        expected = own_provider_model_name(expected)
    assert params["model"] == expected
    if inherits_connection:
        assert params["base_url"] == "http://127.0.0.1:9/v1"
        assert params["api_key"] == "sk-planning-test"
        assert params.get("api_version") == model.get("api_version")
    else:
        assert not any(params.get(key) for key in ("base_url", "api_key", "auth", "api_version"))
