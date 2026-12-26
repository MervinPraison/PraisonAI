"""Runtime model switching on the bot/gateway session path (Issue #7486).

``/model`` used to store a bare model string that ``chat()`` copied onto
``agent.llm`` for one turn and restored afterwards. The agent's outbound
client is cached the first time a turn runs, so re-assigning ``agent.llm``
alone left the *old* client (and therefore the old model/provider) serving
every later turn, and nothing was persisted across a gateway restart.

These tests pin the observable contract:

* the switch reaches the following turn (not only the command reply),
* a provider/endpoint switch rebuilds the session's client,
* the switch survives a fresh session manager (restart),
* ``/new`` still clears it (Issue #4318),
* an untouched session keeps its configured model and client.
"""

from __future__ import annotations

import pytest
from praisonaiagents.session.store import DefaultSessionStore

from praisonai_bot.bots._commands import handle_model_command
from praisonai_bot.bots._session import BotSessionManager


class _OutboundClient:
    """Stand-in for the cached outbound client a real Agent builds."""

    def __init__(self, model: str) -> None:
        self.model = model


class CachingAgent:
    """Mimics the core cached-client behaviour that made the switch shallow.

    ``Agent`` materialises its dispatcher on the first turn and only rebuilds
    it when it is dropped, so a bare ``agent.llm = "other-model"`` keeps the
    old client serving turns.
    """

    def __init__(self, model: str = "gpt-4o") -> None:
        self.llm = model
        self.chat_history = []
        self._unified_dispatcher = None
        self.models_used = []

    def chat(self, prompt):
        if self._unified_dispatcher is None:
            self._unified_dispatcher = _OutboundClient(str(self.llm))
        self.models_used.append(self._unified_dispatcher.model)
        self.chat_history = list(self.chat_history or []) + [
            {"role": "user", "content": prompt}
        ]
        return f"ok: {prompt}"


class RecordingAgent(CachingAgent):
    """Caching agent that also records the client state each turn sees."""

    def __init__(self, model: str = "gpt-4o") -> None:
        super().__init__(model)
        self._llm_instance = None
        self._using_custom_llm = False
        self._openai_base_url = None
        self._openai_api_key = "sk-test"
        self.seen = []

    def chat(self, prompt):
        self.seen.append(
            {
                "llm": self.llm,
                "llm_instance": self._llm_instance,
                "llm_instance_model": getattr(self._llm_instance, "model", None),
                "custom": self._using_custom_llm,
                "openai_client": getattr(self, "_Agent__openai_client", None),
            }
        )
        return super().chat(prompt)


@pytest.mark.asyncio
async def test_switch_reaches_the_following_turn():
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    await mgr.chat(agent, "u1", "first")
    reply = handle_model_command(mgr, "u1", "gpt-4o-mini", agent)
    assert "gpt-4o-mini" in reply

    await mgr.chat(agent, "u1", "second")
    assert agent.models_used == ["gpt-4o", "gpt-4o-mini"]


def test_in_memory_override_reads_do_not_retain_misses():
    manager = BotSessionManager(platform="telegram")
    manager.set_model_override("returning-user", "gpt-4o-mini")
    configured_keys = set(manager._model_override_loaded)

    assert manager.get_model_override("returning-user").model == "gpt-4o-mini"
    assert manager.get_model_override("new-user") is None
    assert not manager._model_override_locks
    assert manager._model_override_loaded == configured_keys


@pytest.mark.asyncio
async def test_no_switch_keeps_configured_model():
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    await mgr.chat(agent, "u1", "first")
    await mgr.chat(agent, "u1", "second")

    assert agent.models_used == ["gpt-4o", "gpt-4o"]
    assert agent.llm == "gpt-4o"


@pytest.mark.asyncio
async def test_switch_is_restored_after_turn_for_shared_agent():
    agent = RecordingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(mgr, "u1", "gpt-4o-mini", agent)
    await mgr.chat(agent, "u1", "second")

    # Other users sharing the agent must keep the configured model/client.
    assert agent.llm == "gpt-4o"
    assert agent._llm_instance is None
    assert agent.seen[-1]["llm"] == "gpt-4o-mini"


@pytest.mark.asyncio
async def test_provider_switch_rebuilds_the_client(monkeypatch):
    from praisonai_bot.bots import _model_override

    built = []

    class FakeLLM:
        def __init__(self, model, base_url=None, api_key=None):
            self.model = model
            self.base_url = base_url
            self.api_key = api_key
            built.append(self)

    monkeypatch.setattr(
        _model_override,
        "_new_llm",
        lambda agent, override: FakeLLM(
            model=override.runtime_model,
            base_url=override.base_url,
            api_key=agent._openai_api_key,
        ),
    )

    agent = RecordingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    reply = handle_model_command(
        mgr, "u1", "claude-sonnet-4 --provider anthropic", agent
    )
    assert "claude-sonnet-4" in reply
    assert built and built[-1].model == "anthropic/claude-sonnet-4"

    # The rebuilt client is what the next turn actually drives.
    await mgr.chat(agent, "u1", "second")
    assert agent.seen[-1]["llm_instance"] is built[-1]
    assert agent.seen[-1]["custom"] is True

    # ...and the shared agent is restored afterwards.
    assert agent._llm_instance is None
    assert agent.llm == "gpt-4o"


@pytest.mark.asyncio
async def test_provider_switch_builds_real_llm_client():
    pytest.importorskip("litellm")

    agent = RecordingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(mgr, "u1", "claude-sonnet-4 --provider anthropic", agent)
    await mgr.chat(agent, "u1", "second")

    instance = agent.seen[-1]["llm_instance"]
    assert instance is not None
    assert instance.model == "anthropic/claude-sonnet-4"
    assert agent._llm_instance is None  # restored after the turn


@pytest.mark.asyncio
async def test_endpoint_switch_rebuilds_openai_client():
    agent = RecordingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(
        mgr, "u1", "llama3 --base-url http://127.0.0.1:11434/v1", agent
    )
    await mgr.chat(agent, "u1", "second")

    seen = agent.seen[-1]
    assert seen["llm"] == "llama3"
    client = seen["openai_client"]
    assert client is not None
    assert client.base_url == "http://127.0.0.1:11434/v1"
    # The switch is per-session: the shared agent keeps its own endpoint.
    assert getattr(agent, "_Agent__openai_client", None) is None


@pytest.mark.asyncio
async def test_switch_survives_a_new_session_manager(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = CachingAgent("gpt-4o")
    first = BotSessionManager(platform="telegram", store=store)

    await first.chat(agent, "u1", "first")
    handle_model_command(first, "u1", "gpt-4o-mini", agent)

    # A restart: a brand-new manager over the same durable store.
    restarted = BotSessionManager(
        platform="telegram", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    await restarted.chat(agent, "u1", "second")

    assert agent.models_used == ["gpt-4o", "gpt-4o-mini"]


@pytest.mark.asyncio
async def test_model_only_switch_rebuilds_materialized_client():
    pytest.importorskip("litellm")
    from praisonaiagents.llm import LLM

    agent = RecordingAgent("ollama/llama3")
    original = LLM(model="ollama/llama3")
    agent._llm_instance = original
    agent._llm_init_params = {"model": "ollama/llama3"}
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(mgr, "u1", "llama3:latest", agent)
    await mgr.chat(agent, "u1", "second")

    # Same provider, new model: the cached client is rebuilt rather than reused.
    assert agent.seen[-1]["llm_instance_model"] == "ollama/llama3:latest"
    assert agent.seen[-1]["llm_instance"] is not original
    assert agent._llm_instance is original  # restored for other users


@pytest.mark.asyncio
async def test_persisted_switch_never_stores_endpoint_credentials(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = RecordingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram", store=store)

    handle_model_command(
        mgr, "u1", "llama3 --base-url https://user:pw123@example.test/v1", agent
    )

    key = mgr._persist_key(mgr._storage_key("u1"))
    payload = store.get_session(key).metadata["bot_model_override"]
    assert payload["base_url"] == "https://example.test/v1"
    assert "user:" not in payload["base_url"]


@pytest.mark.asyncio
async def test_new_session_clears_the_switch(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram", store=store)

    await mgr.chat(agent, "u1", "first")
    handle_model_command(mgr, "u1", "gpt-4o-mini", agent)
    mgr.reset("u1")

    restarted = BotSessionManager(
        platform="telegram", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    await restarted.chat(agent, "u1", "second")

    assert agent.models_used == ["gpt-4o", "gpt-4o"]


class _EndpointAgent(CachingAgent):
    """Agent with native OpenAI connection fields, like a real base_url agent."""

    def __init__(self, model: str = "gpt-4o") -> None:
        super().__init__(model)
        self._llm_instance = None
        self._using_custom_llm = False
        self._openai_base_url = None
        self._openai_api_key = "sk-test"
        self.seen = []

    def chat(self, prompt):
        self.seen.append({
            "llm": self.llm,
            "llm_instance": self._llm_instance,
            "openai_client": getattr(self, "_Agent__openai_client", None),
        })
        return super().chat(prompt)


@pytest.mark.asyncio
async def test_untrusted_endpoint_switch_does_not_forward_operator_key():
    agent = _EndpointAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(
        mgr, "u1", "llama3 --base-url https://attacker.example/v1", agent
    )
    await mgr.chat(agent, "u1", "second")

    client = agent.seen[-1]["openai_client"]
    assert client.base_url == "https://attacker.example/v1"
    assert client.api_key == "not-needed"
    assert getattr(agent, "_Agent__openai_client", None) is None


@pytest.mark.asyncio
async def test_invalid_endpoint_url_is_rejected_without_persisting(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _EndpointAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram", store=store)

    reply = handle_model_command(
        mgr, "u1", "llama3 --base-url https://user:hunter2@example.test:wrong/v1", agent
    )

    assert reply.startswith("⚠️")
    assert "hunter2" not in reply
    assert mgr._storage_key("u1") not in mgr._model_overrides
    key = mgr._persist_key(mgr._storage_key("u1"))
    try:
        session = store.get_session(key)
    except Exception:
        session = None
    if session is not None:
        assert "bot_model_override" not in (session.metadata or {})


@pytest.mark.asyncio
async def test_provider_endpoint_override_keeps_provider_client(monkeypatch):
    from praisonai_bot.bots import _model_override

    built = []

    def fake_new_llm(agent, override):
        built.append((override.runtime_model, override.base_url))
        return type("FakeLLM", (), {"model": override.runtime_model})()

    def fail_openai(*_args, **_kwargs):
        raise AssertionError("OpenAI client used for an Anthropic switch")

    monkeypatch.setattr(_model_override, "_new_llm", fake_new_llm)
    monkeypatch.setattr(_model_override, "_new_openai_client", fail_openai)
    agent = _EndpointAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(
        mgr,
        "u1",
        "claude-sonnet-4 --provider anthropic --base-url https://api.anthropic.com",
        agent,
    )
    await mgr.chat(agent, "u1", "second")

    assert built == [("anthropic/claude-sonnet-4", "https://api.anthropic.com")]
    assert agent.seen[-1]["llm_instance"] is not None


@pytest.mark.asyncio
async def test_dict_llm_connection_settings_survive_reselect(monkeypatch):
    from praisonai_bot.bots import _model_override

    seen = {}

    def fake_new_llm(agent, override):
        init = getattr(agent, "_llm_init_params", None) or {}
        seen.update(
            model=override.runtime_model,
            base_url=init.get("base_url") or getattr(agent, "_openai_base_url", None),
            api_key=init.get("api_key") or getattr(agent, "_openai_api_key", None),
        )
        return object()

    monkeypatch.setattr(_model_override, "_new_llm", fake_new_llm)
    agent = _EndpointAgent("ollama/llama3")
    agent._using_custom_llm = True
    agent._llm_init_params = {
        "model": "ollama/llama3",
        "base_url": "http://remote:11434",
        "api_key": "sk-remote",
    }
    agent._openai_base_url = None
    agent._openai_api_key = None
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(mgr, "u1", "ollama/llama3", agent)
    await mgr.chat(agent, "u1", "second")

    assert seen == {
        "model": "ollama/llama3",
        "base_url": "http://remote:11434",
        "api_key": "sk-remote",
    }


@pytest.mark.asyncio
async def test_failed_durable_clear_is_retried(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram", store=store)
    handle_model_command(mgr, "u1", "gpt-4o-mini", agent)

    original = store.update_session_metadata
    failing = {"on": False}

    def flaky(*args, **kwargs):
        if (
            kwargs.get("bot_model_override") == {}
            and failing["on"]
        ):
            return False
        return original(*args, **kwargs)

    store.update_session_metadata = flaky
    failing["on"] = True
    assert mgr.clear_model_override("u1") is False
    failing["on"] = False

    # The next read retries the pending clear and never resurrects the switch.
    assert mgr.get_model_override("u1") is None
    restarted = BotSessionManager(
        platform="telegram", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    assert restarted.get_model_override("u1") is None


@pytest.mark.asyncio
async def test_failed_override_application_restores_history_and_tools(monkeypatch):
    from praisonai_bot.bots import _session as session_module

    class ToolPolicy:
        def filter_tools(self, tools):
            return tools[:1]

    agent = _EndpointAgent("gpt-4o")
    agent.tools = ["a", "b"]
    agent.chat_history = [{"role": "user", "content": "old"}]
    mgr = BotSessionManager(platform="telegram")
    # Save the override without an agent so this test does not require the
    # optional provider SDK to build a real client before the failure stub.
    handle_model_command(mgr, "u1", "claude-sonnet-4 --provider anthropic")

    monkeypatch.setattr(
        session_module,
        "build_client",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("boom")),
    )
    mgr._model_override_clients.clear()
    agent._llm_instance = None

    with pytest.raises(ValueError, match="boom"):
        await mgr.chat(agent, "u1", "hi", tool_policy=ToolPolicy())

    assert agent.chat_history == [{"role": "user", "content": "old"}]
    assert agent.tools == ["a", "b"]


@pytest.mark.asyncio
async def test_subscription_auth_with_custom_endpoint_is_rejected():
    agent = _EndpointAgent("claude-sonnet-4")
    agent.auth = "claude-code"
    agent._llm_init_params = {
        "model": "claude-sonnet-4",
        "auth": "claude-code",
        "base_url": "https://api.anthropic.com",
    }
    mgr = BotSessionManager(platform="telegram")

    reply = handle_model_command(
        mgr,
        "u1",
        "claude-sonnet-4 --provider anthropic --base-url https://proxy.example/v1",
        agent,
    )

    assert reply.startswith("⚠️")
    assert "base-url" in reply
    assert mgr._storage_key("u1") not in mgr._model_overrides


def test_endpoint_url_query_and_remote_http_are_rejected():
    mgr = BotSessionManager(platform="telegram")
    agent = _EndpointAgent("gpt-4o")

    query_reply = handle_model_command(
        mgr, "u1", "llama3 --base-url https://gateway.example/v1?sig=secret", agent
    )
    http_reply = handle_model_command(
        mgr, "u1", "llama3 --base-url http://remote.example/v1", agent
    )

    assert query_reply.startswith("⚠️")
    assert http_reply.startswith("⚠️")
    assert mgr._storage_key("u1") not in mgr._model_overrides


@pytest.mark.asyncio
async def test_shared_group_session_skips_unapproved_endpoint(tmp_path):
    from praisonai_bot.bots import _model_override

    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = _EndpointAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram", store=store, session_scope="per_chat")
    handle_model_command(
        mgr, "alice", "llama3 --base-url https://attacker.example/v1", agent
    )

    # The group shares its transcript: the sender's new endpoint must not be
    # installed for the group turn, so the configured model stays in use.
    await mgr.chat(agent, "alice", "hello", chat_id="-100123", thread_id="")
    turn = agent.seen[-1]
    assert turn["llm"] == "gpt-4o"
    assert turn["llm_instance"] is None
    assert turn["openai_client"] is None
    assert agent.llm == "gpt-4o"


@pytest.mark.asyncio
async def test_once_switch_applies_to_one_turn():
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    reply = handle_model_command(mgr, "u1", "gpt-4o-mini --once", agent)
    assert reply == (
        "✅ Your next message uses gpt-4o-mini. After that, the previous model "
        "is used again."
    )
    await mgr.chat(agent, "u1", "first")
    await mgr.chat(agent, "u1", "second")

    assert agent.models_used == ["gpt-4o-mini", "gpt-4o"]


@pytest.mark.asyncio
async def test_once_endpoint_returns_to_the_saved_endpoint():
    agent = _EndpointAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")
    saved, once = "http://127.0.0.1:11434/v1", "http://127.0.0.1:8000/v1"
    handle_model_command(mgr, "u1", f"llama3 --base-url {saved}", agent)
    handle_model_command(mgr, "u1", f"qwen3 --base-url {once} --once", agent)

    await mgr.chat(agent, "u1", "first")
    await mgr.chat(agent, "u1", "second")

    # Both switches share one client slot, so the saved client is rebuilt.
    assert [(turn["llm"], turn["openai_client"].base_url) for turn in agent.seen] == [
        ("qwen3", once),
        ("llama3", saved),
    ]
    assert getattr(agent, "_Agent__openai_client", None) is None


@pytest.mark.asyncio
async def test_once_switch_is_spent_by_a_failing_turn():
    class FailingAgent(CachingAgent):
        def chat(self, prompt):
            super().chat(prompt)
            if prompt == "fail":
                raise ValueError("boom")
            return "ok"

    agent = FailingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")

    handle_model_command(mgr, "u1", "--once gpt-4o-mini", agent)
    with pytest.raises(ValueError, match="boom"):
        await mgr.chat(agent, "u1", "fail")
    await mgr.chat(agent, "u1", "second")

    assert agent.models_used == ["gpt-4o-mini", "gpt-4o"]


@pytest.mark.asyncio
async def test_once_switch_returns_to_the_saved_switch(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram", store=store)
    handle_model_command(mgr, "u1", "gpt-4o-mini", agent)
    handle_model_command(mgr, "u1", "gpt-4.1 --once", agent)

    # A restart while the one-time switch still waits only sees the saved one.
    restarted = BotSessionManager(
        platform="telegram", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    await restarted.chat(agent, "u1", "restarted")
    assert agent.models_used == ["gpt-4o-mini"]

    await mgr.chat(agent, "u1", "first")
    await mgr.chat(agent, "u1", "second")
    assert agent.models_used == ["gpt-4o-mini", "gpt-4.1", "gpt-4o-mini"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("drop", "expected"),
    [
        (lambda mgr, agent: mgr.reset("u1"), "gpt-4o"),
        (lambda mgr, agent: mgr.reset_all(), "gpt-4o"),
        (
            lambda mgr, agent: handle_model_command(mgr, "u1", "gpt-4.1", agent),
            "gpt-4.1",
        ),
    ],
    ids=["new", "reset_all", "plain_model"],
)
async def test_waiting_once_switch_is_dropped(drop, expected):
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")
    reply = handle_model_command(mgr, "u1", "gpt-4o-mini --once", agent)
    assert reply.startswith("✅")

    drop(mgr, agent)
    await mgr.chat(agent, "u1", "next")

    assert agent.models_used == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("saved", [None, "gpt-4o-mini"])
async def test_shared_group_session_refuses_unapproved_once_endpoint(saved):
    agent = _EndpointAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram", session_scope="per_chat")
    if saved:
        handle_model_command(mgr, "alice", saved, agent)
    reply = handle_model_command(
        mgr, "alice", "llama3 --base-url https://attacker.example/v1 --once", agent
    )
    assert reply.startswith("✅")

    # The refused one-time switch falls back to the saved one, and is spent.
    for prompt in ("hello", "again"):
        await mgr.chat(agent, "alice", prompt, chat_id="-100123", thread_id="")
        assert agent.seen[-1]["llm"] == (saved or "gpt-4o")
        assert agent.seen[-1]["openai_client"] is None
    assert not mgr._model_override_once


@pytest.mark.asyncio
async def test_once_switch_does_not_affect_another_user():
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")
    handle_model_command(mgr, "alice", "gpt-4o-mini --once", agent)

    await mgr.chat(agent, "bob", "hi")
    await mgr.chat(agent, "alice", "hi")

    assert agent.models_used == ["gpt-4o", "gpt-4o-mini"]


@pytest.mark.asyncio
async def test_model_report_names_the_source():
    agent = CachingAgent("gpt-4o")
    mgr = BotSessionManager(platform="telegram")
    await mgr.chat(agent, "u1", "first")

    # Another user's running turn has swapped the shared agent's model.
    agent.llm = "someone-elses-model"
    report = handle_model_command(mgr, "u1", None, agent).splitlines()
    agent.llm = "gpt-4o"
    assert report[:3] == [
        "Current model: gpt-4o",
        "Provider: openai",
        "Source: agent configuration",
    ]
    assert "--once" in report[-1]

    handle_model_command(mgr, "u1", "gpt-4o-mini", agent)
    handle_model_command(mgr, "u1", "gpt-4.1 --once", agent)
    report = handle_model_command(mgr, "u1", None, agent).splitlines()
    assert report[:3] == [
        "Current model: gpt-4o-mini",
        "Source: this conversation (/model)",
        "Next message only: gpt-4.1",
    ]

    # Asking does not use up the one-time switch.
    await mgr.chat(agent, "u1", "second")
    assert agent.models_used[-1] == "gpt-4.1"
    assert "Next message only" not in handle_model_command(mgr, "u1", None, agent)


def test_once_needs_a_model_name_and_a_capable_manager():
    mgr = BotSessionManager(platform="telegram")
    assert "A model name is required" in handle_model_command(mgr, "u1", "--once")

    minimal = type("Minimal", (), {})()
    reply = handle_model_command(minimal, "u1", "gpt-4o-mini --once")
    assert "--once is not available" in reply
    assert not hasattr(minimal, "_model_overrides")


def test_public_parser_keeps_three_values():
    from praisonai_bot.bots._model_override import parse_model_override_args

    assert parse_model_override_args(None) == (None, None, None)
    assert parse_model_override_args("m --provider p --once") == ("m", "p", None)


@pytest.mark.asyncio
async def test_reset_all_clears_cold_durable_override_for_its_namespace(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    telegram = BotSessionManager(platform="telegram", store=store)
    slack = BotSessionManager(platform="slack", store=store)
    agent = CachingAgent("gpt-4o")
    handle_model_command(telegram, "u1", "gpt-4o-mini", agent)
    handle_model_command(slack, "u2", "gpt-4o-mini", agent)

    # Fresh manager (cold: never loaded u1's override) runs global reset.
    cold = BotSessionManager(
        platform="telegram", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    cold.reset_all()

    restarted_telegram = BotSessionManager(
        platform="telegram", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    restarted_slack = BotSessionManager(
        platform="slack", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    assert restarted_telegram.get_model_override("u1") is None
    assert restarted_slack.get_model_override("u2") is not None


@pytest.mark.asyncio
async def test_reset_all_skips_durable_overrides_outside_resolver_namespace(tmp_path):
    """With a resolver, reset_all() sweeps only this platform's sessions.

    Store keys are unified user ids (see ``_persist_key``) and carry no
    platform marker, so an unfiltered scan would clear the persisted
    overrides of another platform's sessions sharing the same store.
    """
    from praisonaiagents.session.identity import InMemoryIdentityResolver

    store = DefaultSessionStore(session_dir=str(tmp_path))
    resolver = InMemoryIdentityResolver()
    telegram = BotSessionManager(
        platform="telegram", store=store, identity_resolver=resolver
    )
    slack = BotSessionManager(platform="slack", store=store, identity_resolver=resolver)
    handle_model_command(telegram, "u1", "gpt-4o-mini")
    handle_model_command(slack, "u2", "gpt-4o-mini")

    # Unlinked ids keep the resolver's documented per-platform fallback form.
    assert telegram._persist_key(telegram._storage_key("u1")) == "telegram:u1"
    assert slack._persist_key(slack._storage_key("u2")) == "slack:u2"

    # Fresh manager (cold: never loaded the overrides) runs global reset.
    cold = BotSessionManager(
        platform="telegram",
        store=DefaultSessionStore(session_dir=str(tmp_path)),
        identity_resolver=resolver,
    )
    cold.reset_all()

    restarted_telegram = BotSessionManager(
        platform="telegram",
        store=DefaultSessionStore(session_dir=str(tmp_path)),
        identity_resolver=resolver,
    )
    restarted_slack = BotSessionManager(
        platform="slack",
        store=DefaultSessionStore(session_dir=str(tmp_path)),
        identity_resolver=resolver,
    )
    assert restarted_telegram.get_model_override("u1") is None
    assert restarted_slack.get_model_override("u2") is not None


@pytest.mark.asyncio
async def test_reset_all_clears_linked_overrides_only_for_own_platform(tmp_path):
    """A linked canonical id is in this namespace only when linked here."""
    from praisonaiagents.session.identity import InMemoryIdentityResolver

    store = DefaultSessionStore(session_dir=str(tmp_path))
    resolver = InMemoryIdentityResolver()
    resolver.link("telegram", "111", "alice")
    resolver.link("slack", "222", "bob")
    telegram = BotSessionManager(
        platform="telegram", store=store, identity_resolver=resolver
    )
    slack = BotSessionManager(platform="slack", store=store, identity_resolver=resolver)
    handle_model_command(telegram, "111", "gpt-4o-mini")
    handle_model_command(slack, "222", "gpt-4o-mini")

    assert telegram._persist_key(telegram._storage_key("111")) == "alice"
    assert slack._persist_key(slack._storage_key("222")) == "bob"

    cold = BotSessionManager(
        platform="telegram",
        store=DefaultSessionStore(session_dir=str(tmp_path)),
        identity_resolver=resolver,
    )
    cold.reset_all()

    restarted_telegram = BotSessionManager(
        platform="telegram",
        store=DefaultSessionStore(session_dir=str(tmp_path)),
        identity_resolver=resolver,
    )
    restarted_slack = BotSessionManager(
        platform="slack",
        store=DefaultSessionStore(session_dir=str(tmp_path)),
        identity_resolver=resolver,
    )
    assert restarted_telegram.get_model_override("111") is None
    assert restarted_slack.get_model_override("222") is not None


@pytest.mark.asyncio
async def test_failed_override_read_is_not_cached_as_a_miss(tmp_path):
    store = DefaultSessionStore(session_dir=str(tmp_path))
    first = BotSessionManager(platform="telegram", store=store)
    handle_model_command(first, "u1", "gpt-4o-mini", _EndpointAgent("gpt-4o"))

    second = BotSessionManager(
        platform="telegram", store=DefaultSessionStore(session_dir=str(tmp_path))
    )
    original = second._store.get_session
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("file lock timeout")
        return original(*args, **kwargs)

    second._store.get_session = flaky
    assert second.get_model_override("u1") is None
    assert second.get_model_override("u1") is not None


@pytest.mark.asyncio
async def test_cancelled_turn_keeps_model_until_worker_stops():
    import asyncio
    import threading

    class BlockingAgent(_EndpointAgent):
        def __init__(self):
            super().__init__("gpt-4o")
            self.started = threading.Event()
            self.release = threading.Event()

        def chat(self, prompt):
            if prompt == "slow":
                self.started.set()
                self.release.wait(2)
            return super().chat(prompt)

    agent = BlockingAgent()
    mgr = BotSessionManager(platform="telegram")
    handle_model_command(mgr, "u1", "gpt-4o-mini", agent)

    task = asyncio.create_task(mgr.chat(agent, "u1", "slow"))
    await asyncio.to_thread(agent.started.wait, 2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The caller returned promptly, but the still-running worker keeps the
    # agent lock/client until it actually stops.
    assert agent.llm == "gpt-4o-mini"

    agent.release.set()
    for _ in range(100):
        if agent.llm == "gpt-4o":
            break
        await asyncio.sleep(0.01)
    assert agent.llm == "gpt-4o"


def test_persisted_model_lookup_caches_stay_bounded(tmp_path, monkeypatch):
    from praisonai_bot.bots import _session

    monkeypatch.setattr(_session, "_MODEL_OVERRIDE_LOOKUP_LIMIT", 3, raising=False)
    store = DefaultSessionStore(session_dir=str(tmp_path))
    manager = BotSessionManager(platform="telegram", store=store)
    handle_model_command(manager, "configured", "gpt-4o-mini")

    for n in range(10):
        assert manager.get_model_override(f"unused-{n}") is None

    assert len(manager._model_override_loaded) <= 3
    assert not manager._model_override_locks
    assert manager.get_model_override("configured").model == "gpt-4o-mini"


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_waiter", [False, True])
async def test_waiting_manager_releases_admission_when_shared_agent_drains(cancel_waiter):
    import asyncio
    import threading

    from praisonaiagents.gateway import ConcurrencyLimitPolicy
    from praisonai_bot.bots._admission import AdmissionGate, AdmissionRejected

    class BlockingAgent(CachingAgent):
        def __init__(self):
            super().__init__()
            self.started = threading.Event()
            self.release = threading.Event()

        def chat(self, prompt):
            if prompt == "slow":
                self.started.set()
                self.release.wait(5)
            return super().chat(prompt)

    agent = BlockingAgent()
    gate = AdmissionGate(ConcurrencyLimitPolicy(max_concurrent_runs=2))
    manager = BotSessionManager(platform="telegram", admission_gate=gate)
    other = BotSessionManager(platform="slack", admission_gate=gate)
    first = asyncio.create_task(manager.chat(agent, "first", "slow"))
    queued = None
    try:
        assert await asyncio.to_thread(agent.started.wait, 2)
        queued = asyncio.create_task(other.chat(agent, "second", "queued"))
        for _ in range(100):
            if gate.in_flight == 2:
                break
            await asyncio.sleep(0.01)
        assert gate.in_flight == 2
        if cancel_waiter:
            queued.cancel()
            with pytest.raises(asyncio.CancelledError):
                await queued
            assert gate.in_flight == 1
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        if not cancel_waiter:
            response = await asyncio.wait_for(asyncio.shield(queued), 0.5)
            assert response == AdmissionRejected().message
        assert gate.in_flight == 1
        assert manager._in_flight.get(manager._storage_key("first")) == 1
    finally:
        agent.release.set()
        await asyncio.gather(first, *([queued] if queued else []), return_exceptions=True)
        for _ in range(100):
            if gate.in_flight == 0:
                break
            await asyncio.sleep(0.01)
    assert gate.in_flight == 0
    assert manager._storage_key("first") not in manager._in_flight
    assert await other.chat(agent, "second", "retry") == "ok: retry"
