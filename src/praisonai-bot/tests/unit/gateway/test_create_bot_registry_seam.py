"""
Issue #3578: the gateway launch path (``WebSocketGateway._create_bot``) must
route through the shared platform registry seam so *any* channel the registry
can resolve — built-in, ``register_platform()``, or a ``praisonai.channels``
entry point — is instantiated and started, instead of hardcoding the seven
built-ins and silently returning ``None`` for everything else.
"""

import pytest

from praisonaiagents import Agent
from praisonaiagents.bots import BotConfig
from praisonai_bot.gateway.server import WebSocketGateway
from praisonai_bot.bots._registry import register_platform


def _gateway_with_agent() -> WebSocketGateway:
    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="t", instructions="t")
    return gateway


class _FakeChannelBot:
    """Minimal adapter exercising the generic construction kwargs."""

    def __init__(self, token="", agent=None, config=None, **kwargs):
        self.token = token
        self.agent = agent
        self.config = config
        self.kwargs = kwargs


def test_registered_plugin_channel_is_launched_generically():
    """A ``register_platform``-registered channel is constructed by _create_bot."""
    register_platform("irc_test_3578", _FakeChannelBot)

    gateway = _gateway_with_agent()
    agent = gateway._agents["default"]
    ch_cfg = {"platform": "irc_test_3578", "server": "irc.libera.chat", "nick": "praison"}

    bot = gateway._create_bot(
        "irc_test_3578", "tok", agent, BotConfig(), ch_cfg
    )

    assert isinstance(bot, _FakeChannelBot)
    assert bot.token == "tok"
    # ch_cfg keys (minus platform/token) flow through as adapter kwargs.
    assert bot.kwargs["server"] == "irc.libera.chat"
    assert bot.kwargs["nick"] == "praison"


class _HintDescriptor:
    config_fields = []
    system_prompt_hint = "DEFAULT-HINT-7014"


def test_channel_config_overrides_prompt_hint_and_is_not_an_adapter_kwarg():
    """Issue #7014: a per-channel ``system_prompt_hint`` replaces the default."""
    register_platform("hint_test_7014", _FakeChannelBot, descriptor=_HintDescriptor())
    gateway = _gateway_with_agent()
    ch_cfg = {"platform": "hint_test_7014", "system_prompt_hint": "Reply in Spanish."}

    bot = gateway._create_bot(
        "hint_test_7014", "tok", gateway._agents["default"], BotConfig(), ch_cfg
    )

    assert "Reply in Spanish." in bot.agent.backstory
    assert "DEFAULT-HINT-7014" not in bot.agent.backstory
    assert "system_prompt_hint" not in bot.kwargs


def test_empty_channel_prompt_hint_opts_out():
    """Issue #7014: ``system_prompt_hint: ""`` suppresses the channel default."""
    register_platform("hint_off_7014", _FakeChannelBot, descriptor=_HintDescriptor())
    gateway = _gateway_with_agent()
    ch_cfg = {"platform": "hint_off_7014", "system_prompt_hint": ""}

    bot = gateway._create_bot(
        "hint_off_7014", "tok", gateway._agents["default"], BotConfig(), ch_cfg
    )

    assert "DEFAULT-HINT-7014" not in (bot.agent.backstory or "")


@pytest.mark.parametrize("hint", ["", "Use plain text.", None, 123])
def test_gateway_loader_validates_channel_prompt_hint(tmp_path, hint):
    import yaml

    payload = {
        "agents": {"default": {"instructions": "Help the user."}},
        "channels": {"telegram": {"token": "test-token", "system_prompt_hint": hint}},
    }
    config_path = tmp_path / "gateway.yaml"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")

    for source in (config_path, payload):
        if isinstance(hint, int):
            with pytest.raises(ValueError, match="system_prompt_hint"):
                WebSocketGateway.load_gateway_config(source)
        else:
            loaded = WebSocketGateway.load_gateway_config(source)
            assert loaded["channels"]["telegram"]["system_prompt_hint"] == hint


def test_builtin_channel_default_hint_reaches_agent_prompt():
    """Issue #7014: a built-in channel injects its default hint, once."""
    from praisonai_bot.bots._registry import _BUILTIN_PROMPT_HINTS

    agent = Agent(name="t", instructions="t")
    WebSocketGateway._inject_channel_prompt_hint(agent, "whatsapp")
    WebSocketGateway._inject_channel_prompt_hint(agent, "whatsapp")

    hint = _BUILTIN_PROMPT_HINTS["whatsapp"]
    assert agent.backstory.count(hint) == 1
    assert hint in agent.system_prompt


def test_unresolved_platform_records_degraded_and_returns_none():
    """An unresolvable platform is a visible degraded outcome, not a silent skip."""
    gateway = _gateway_with_agent()
    agent = gateway._agents["default"]

    marked = {}

    def _capture(kind, owner_id, reason, **kw):
        marked["value"] = (kind, owner_id, reason)

    gateway._mark_degraded_owner = _capture  # type: ignore[assignment]

    bot = gateway._create_bot(
        "definitely_not_a_platform_3578", "", agent, BotConfig(), {}
    )

    assert bot is None
    assert marked["value"][0] == "channel"
    assert marked["value"][1] == "definitely_not_a_platform_3578"
    assert marked["value"][2] == "unresolved_platform"


def test_construction_failure_records_degraded_and_returns_none():
    """A registered-but-unconstructable channel degrades instead of crashing start."""

    class _Boom:
        def __init__(self, *a, **k):
            raise RuntimeError("cannot build")

    register_platform("boom_test_3578", _Boom)

    gateway = _gateway_with_agent()
    agent = gateway._agents["default"]

    marked = {}
    gateway._mark_degraded_owner = (  # type: ignore[assignment]
        lambda kind, owner_id, reason, **kw: marked.setdefault(
            "value", (kind, owner_id, reason)
        )
    )

    bot = gateway._create_bot("boom_test_3578", "tok", agent, BotConfig(), {})

    assert bot is None
    assert marked["value"] == (
        "channel",
        "boom_test_3578",
        "adapter_construction_failed",
    )
