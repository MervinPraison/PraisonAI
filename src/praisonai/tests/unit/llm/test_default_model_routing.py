"""A provider-prefixed default model must reach LLM (litellm), not OpenAIClient.

`Agent._PROVIDER_DEFAULT_MODELS` maps a credential env var to a provider-prefixed
default model, e.g. ``OLLAMA_HOST -> "ollama/llama3.2"``. The branch chain in
``Agent.__init__`` that routes ``provider/model`` strings to ``LLM`` tests the
*original* ``llm=`` argument, which is ``None`` when the model came from the
environment. Such an agent therefore fell through to ``OpenAIClient`` and failed
with "OPENAI_API_KEY environment variable is required" -- while holding a model
name OpenAI has never heard of.

These tests assert on constructed state only. They make no network call and need
no server, so they are safe in the default suite.
"""

import pytest

from praisonaiagents import Agent


# Every credential env var the Agent scans, so a stray one in the developer's
# environment cannot change which default is resolved.
_CREDENTIAL_VARS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GROQ_API_KEY",
    "COHERE_API_KEY",
    "OLLAMA_HOST",
    "OPENAI_MODEL_NAME",
    "PRAISONAI_MODEL",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
)


@pytest.fixture
def clean_env(tmp_path, monkeypatch):
    """Isolate model resolution from both environment and cached project defaults."""
    from praisonaiagents.config import loader

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(loader, "_discover_config_files", lambda: [])
    monkeypatch.setattr(loader, "_config_cache", None)
    monkeypatch.setattr(loader, "_config_loaded", False)
    monkeypatch.setattr(loader, "_defaults_has_values", None)
    for var in _CREDENTIAL_VARS:
        monkeypatch.delenv(var, raising=False)
    # The default model is memoised on the class; without this the first test to
    # run would pin the answer for every later one.
    monkeypatch.setattr(Agent, "_default_model_checked", False, raising=False)
    monkeypatch.setattr(Agent, "_default_model", None, raising=False)
    yield
    monkeypatch.setattr(Agent, "_default_model_checked", False, raising=False)
    monkeypatch.setattr(Agent, "_default_model", None, raising=False)


@pytest.mark.parametrize(
    "env_var, env_value, expected_model",
    [
        ("OLLAMA_HOST", "http://localhost:11434", "ollama/llama3.2"),
        ("ANTHROPIC_API_KEY", "sk-ant-test", "anthropic/claude-sonnet-5-5"),
        ("GEMINI_API_KEY", "test", "gemini/gemini-3.8-flash"),
        ("GOOGLE_API_KEY", "test", "google/gemini-3.8-flash"),
        ("GROQ_API_KEY", "test", "groq/llama-3.3-70b-versatile"),
        ("COHERE_API_KEY", "test", "cohere/command-r"),
    ],
)
def test_provider_prefixed_default_routes_to_llm(
    clean_env, monkeypatch, env_var, env_value, expected_model
):
    """A credential env var alone must produce an agent wired to litellm.

    Before the fix every one of these resolved the right model name and then
    routed it to OpenAIClient, which has no provider adapters and demands an
    OpenAI key.
    """
    monkeypatch.setenv(env_var, env_value)

    agent = Agent(instructions="test")

    assert agent.llm == expected_model
    assert agent._using_custom_llm is True, (
        f"{env_var} resolved {agent.llm!r} but left _using_custom_llm False, "
        "so the agent routes to OpenAIClient instead of litellm"
    )
    assert agent._llm_init_params is not None
    assert agent._llm_init_params["model"] == expected_model


def test_openai_default_still_uses_openai_client(clean_env, monkeypatch):
    """The OpenAI default has no provider prefix and must not change route.

    This is the backward-compatibility anchor: existing OpenAI users keep the
    plain openai-SDK path.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    agent = Agent(instructions="test")

    assert agent.llm == "gpt-6-luna"
    assert agent._using_custom_llm is False
    assert getattr(agent, "_llm_init_params", None) is None


def test_explicit_bare_model_still_uses_openai_client(clean_env, monkeypatch):
    """An explicit bare model name keeps its current route."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    agent = Agent(instructions="test", llm="gpt-4o")

    assert agent.llm == "gpt-4o"
    assert agent._using_custom_llm is False


def test_openai_model_name_with_prefix_routes_to_llm(clean_env, monkeypatch):
    """OPENAI_MODEL_NAME carrying a provider prefix behaves like llm=.

    `Agent(llm="ollama/x")` already routes to litellm; the env-var form must not
    disagree with it.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL_NAME", "ollama/llama3.2")

    agent = Agent(instructions="test")

    assert agent.llm == "ollama/llama3.2"
    assert agent._using_custom_llm is True
    assert agent._llm_init_params["model"] == "ollama/llama3.2"


def test_praisonai_model_overrides_openai_provider_default(clean_env, monkeypatch):
    """PRAISONAI_MODEL is honored when OPENAI_MODEL_NAME is unset (TS parity)."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_MODEL", "gpt-4o-mini")

    agent = Agent(instructions="test")

    assert agent.llm == "gpt-4o-mini"
    assert agent._using_custom_llm is False


def test_openai_model_name_wins_over_praisonai_model(clean_env, monkeypatch):
    """OPENAI_MODEL_NAME keeps precedence over PRAISONAI_MODEL."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_MODEL_NAME", "gpt-4o")
    monkeypatch.setenv("PRAISONAI_MODEL", "gpt-4o-mini")

    agent = Agent(instructions="test")

    assert agent.llm == "gpt-4o"


def test_praisonai_model_with_prefix_routes_to_llm(clean_env, monkeypatch):
    """PRAISONAI_MODEL with a provider prefix routes like OPENAI_MODEL_NAME."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_MODEL", "ollama/llama3.2")

    agent = Agent(instructions="test")

    assert agent.llm == "ollama/llama3.2"
    assert agent._using_custom_llm is True
    assert agent._llm_init_params["model"] == "ollama/llama3.2"


def test_env_default_matches_explicit_llm_routing(clean_env, monkeypatch):
    """The same model must route identically whether given by env or by llm=."""
    monkeypatch.setenv("OLLAMA_HOST", "http://localhost:11434")
    from_env = Agent(instructions="test")

    for var in _CREDENTIAL_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Agent, "_default_model_checked", False, raising=False)
    explicit = Agent(instructions="test", llm="ollama/llama3.2")

    assert from_env.llm == explicit.llm
    assert from_env._using_custom_llm == explicit._using_custom_llm
    assert from_env._llm_init_params["model"] == explicit._llm_init_params["model"]


def test_non_string_llm_argument_does_not_raise(clean_env, monkeypatch):
    """A dict without a "model" key falls into the same branch; guard the type.

    The prefix check must not assume `model_name` is a string, or this raises.
    """
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    agent = Agent(instructions="test", llm={"temperature": 0.5})

    assert agent._using_custom_llm is False


@pytest.mark.parametrize("container", ["team", "flow"])
def test_bare_container_model_replaces_custom_env_route(clean_env, monkeypatch, container):
    from types import SimpleNamespace

    from praisonaiagents import AgentTeam, Task
    from praisonaiagents.llm.openai_client import OpenAIClient
    from praisonaiagents.workflows import AgentFlow

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("PRAISONAI_MODEL", "ollama/llama3.2")
    models = []
    completion = SimpleNamespace(
        id="chatcmpl-test", usage=None,
        choices=[SimpleNamespace(
            index=0, finish_reason="stop",
            message=SimpleNamespace(role="assistant", content="ok", tool_calls=None),
        )],
    )

    async def respond(_client, messages, *, model, **kwargs):
        models.append(model)
        return completion

    ensure_llm = Agent._ensure_llm_instance

    def require_native(agent):
        if agent._using_custom_llm:
            pytest.fail("A bare container model unexpectedly used the custom LLM route")
        return ensure_llm(agent)

    monkeypatch.setattr(OpenAIClient, "acreate_completion", respond)
    monkeypatch.setattr(Agent, "_ensure_llm_instance", require_native)
    member = Agent(name="member", instructions="Reply ok.", output="silent")
    assert member.llm == "ollama/llama3.2"
    assert member._using_custom_llm

    if container == "team":
        task = Task(description="Reply ok.", expected_output="ok", agent=member)
        AgentTeam(agents=[member], tasks=[task], model="gpt-4o-mini", output="silent").start()
        assert task.result.raw == "ok"
    else:
        flow = AgentFlow(steps=[member], model="gpt-4o-mini")
        result = flow.run("Reply ok.", stream=False)
        assert result["output"] == "ok"

    assert models == ["gpt-4o-mini"]
    assert member._llm_init_params is None


def test_default_adoption_preserves_native_endpoint_without_litellm(clean_env, monkeypatch):
    import importlib.util

    from praisonaiagents import AgentTeam

    monkeypatch.setenv("PRAISONAI_MODEL", "ollama/llama3.2")
    find_spec = importlib.util.find_spec
    def without_litellm(name, *args, **kwargs):
        return None if name == "litellm" else find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", without_litellm)
    member = Agent(instructions="Reply ok.", base_url="http://127.0.0.1:8123/v1", api_key="test-key")
    assert member._using_custom_llm
    AgentTeam(agents=[member], model="gpt-4o-mini")

    assert not member._using_custom_llm
    assert member._openai_client.base_url == "http://127.0.0.1:8123/v1"
    assert member._openai_client.api_key == "test-key"



def test_api_bare_model_override_keeps_subscription_route(clean_env, monkeypatch):
    from praisonai.api.agent_invoke import _apply_agent_config
    from praisonaiagents import auth
    from praisonaiagents.auth.subscription.protocols import SubscriptionCredentials

    credentials = SubscriptionCredentials(
        api_key="test-token", base_url="https://api.anthropic.com", headers={},
        auth_scheme="bearer", source="unit-test",
    )
    monkeypatch.setattr(auth, "resolve_subscription_credentials", lambda provider: credentials)
    member = Agent(auth="claude-code", instructions="Reply ok.")
    assert member._using_custom_llm
    assert member.base_url is None

    _apply_agent_config(member, {"llm": "claude-sonnet-5-5"})

    assert member.llm == "claude-sonnet-5-5"
    assert member._using_custom_llm
    assert member.llm_instance._auth_provider_id == "claude-code"


@pytest.mark.parametrize("value", [{"model": "gpt-4o-mini"}, [], 2, False, None, " "])
def test_api_model_override_accepts_only_a_model_name(clean_env, value):
    from praisonai.api.agent_invoke import AgentConfigError, _apply_agent_config

    member = Agent(model="gpt-4o", instructions="Reply ok.")
    with pytest.raises(AgentConfigError, match="model name string"):
        _apply_agent_config(member, {"llm": value})
    assert member.llm == "gpt-4o"


@pytest.mark.parametrize("container", ["team", "flow"])
@pytest.mark.parametrize("explicit_reflection", [False, True])
def test_reflection_follows_only_an_implicit_model(clean_env, monkeypatch, container, explicit_reflection):
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from praisonaiagents import AgentTeam
    from praisonaiagents.config import ReflectionConfig
    from praisonaiagents.llm.openai_client import OpenAIClient
    from praisonaiagents.main import ReflectionOutput
    from praisonaiagents.workflows import AgentFlow

    initial_model = "ollama/llama3.2"
    adopted_model = "gpt-4o-mini"
    monkeypatch.setenv("PRAISONAI_MODEL", initial_model)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    member = Agent(
        instructions="Reply ok.", output="silent", rules=False,
        reflection=ReflectionConfig(min_iterations=1, max_iterations=1,
                                    llm=initial_model if explicit_reflection else None),
    )
    member._chat_completion = MagicMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))],
    ))
    client = OpenAIClient(api_key="test-key")
    client._sync_client = MagicMock()
    reflector = client._sync_client.beta.chat.completions.parse
    reflector.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(
            parsed=ReflectionOutput(reflection="fine", satisfactory="yes"),
        ))],
    )
    member._Agent__openai_client = client
    assert member.reflect_llm == initial_model

    if container == "team":
        AgentTeam(agents=[member], model=adopted_model, output="silent")
        assert member.chat("Reply ok.", stream=False) == "ok"
    else:
        assert AgentFlow(steps=[member], model=adopted_model).run("Reply ok.", stream=False)["output"] == "ok"

    reflector.assert_called_once()
    assert reflector.call_args.kwargs["model"] == (initial_model if explicit_reflection else adopted_model)
