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


class _StreamingChannelBot(_FakeChannelBot):
    streaming_config = None

    def configure_streaming(self, config):
        self.streaming_config = config


@pytest.fixture(autouse=True)
def isolate_gateway_state(monkeypatch, tmp_path):
    from pathlib import Path

    from praisonai_bot.bots import _registry
    from praisonai_bot.gateway import pairing

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setattr(_registry.BotPlatformRegistry, "_discover_channel_entry_points", lambda self: None)
    monkeypatch.setattr(_registry.BotPlatformRegistry, "_discover_channel_files", lambda self: None)
    registry = _registry.BotPlatformRegistry()
    monkeypatch.setattr(_registry, "_default_registry", registry)
    monkeypatch.setattr(_registry, "_bot_registry", registry)


@pytest.mark.parametrize("entry", ["gateway", "bot"])
@pytest.mark.parametrize(
    "tier, options, expected",
    [
        ("edit", None, "draft"),
        ("work", None, "progress"),
        ("noedit", None, "off"),
        ("batch", None, "off"),
        ("edit", {"mode": "off"}, "off"),
        ("edit", {"min_interval": 2.5}, "draft"),
        (None, None, None),
        ("invalid", None, "off"),
    ],
)
def test_display_tier_configures_channel_streaming(entry, tier, options, expected):
    from praisonai_bot.bots.bot import Bot

    display_channel = "display_test"

    class Descriptor:
        config_fields = []
        system_prompt_hint = ""

    descriptor = Descriptor()
    if tier is not None:
        descriptor.display_tier = tier
    register_platform(display_channel, _StreamingChannelBot, descriptor=descriptor)
    channel_options = {"streaming": options} if options is not None else {}

    if entry == "gateway":
        gateway = _gateway_with_agent()
        config = {
            "auto_enable_from_env": False,
            "agents": {"default": {"instructions": "Help the user."}},
            "channels": {display_channel: {"token": "test-token", **channel_options}},
        }
        channel = gateway.load_gateway_config(config)["channels"][display_channel]
        adapter = gateway._create_bot(
            display_channel, "test-token", gateway._agents["default"], BotConfig(), channel,
        )
    else:
        adapter = Bot(
            display_channel, token="test-token", config=BotConfig(), **channel_options,
        )._build_adapter()

    assert isinstance(adapter, _StreamingChannelBot)
    if expected is None:
        assert adapter.streaming_config is None
    else:
        assert adapter.streaming_config is not None
        assert adapter.streaming_config.mode.value == expected
        if options and "min_interval" in options:
            assert adapter.streaming_config.min_interval == options["min_interval"]


@pytest.mark.parametrize(
    "display, streaming, expected",
    [
        ({"streaming": "off"}, None, "off"),
        ({"streaming": "progress", "platforms": {"DISPLAY_TEST": {"streaming": "off"}}}, None, "off"),
        ({"streaming": "off"}, {"mode": "draft"}, "draft"),
    ],
)
def test_gateway_applies_display_overrides_to_a_registered_channel(display, streaming, expected):
    class Descriptor:
        config_fields = []
        system_prompt_hint = ""
        display_tier = "edit"

    register_platform("display_test", _StreamingChannelBot, descriptor=Descriptor())
    gateway = _gateway_with_agent()
    channel = {"platform": "display_test", "token": "test-token"}
    if streaming is not None:
        channel["streaming"] = streaming
    loaded = gateway.load_gateway_config(
        {
            "auto_enable_from_env": False,
            "agents": {"default": {"instructions": "Help the user."}},
            "channels": {"support": channel},
            "display": display,
        }
    )
    adapter = gateway._create_bot(
        "display_test", "test-token", gateway._agents["default"], BotConfig(),
        loaded["channels"]["support"],
    )
    assert adapter.streaming_config.mode.value == expected


@pytest.mark.parametrize("display", [
    {"streaming": "off"},
    {"streaming": "progress", "platforms": {"DISPLAY_TEST": {"streaming": "off"}}},
    {"display": {"streaming": "off"}},
    {"streaming": "off", "tool_progress": "inline", "platforms": {
        "display_test": {"streaming": None},
    }},
    {"streaming": "off", "tool_progress": "inline", "platforms": {
        "display_test": {"streaming": "invalid"},
    }},
    {"platforms": {
        "DISPLAY_TEST": {"streaming": "progress"},
        "display_test": {"streaming": "off"},
    }},
])
def test_work_tier_keeps_explicit_streaming_off(display):
    from types import SimpleNamespace
    from praisonai_bot.bots._streaming import channel_streaming_defaults

    register_platform(
        "display_test", _StreamingChannelBot,
        descriptor=SimpleNamespace(config_fields=[], system_prompt_hint="", display_tier="work"),
    )

    config = channel_streaming_defaults("display_test", None, display=display)
    assert config["mode"] == "off"


@pytest.mark.parametrize("tier", ["noedit", "batch"])
def test_inline_tool_progress_does_not_enable_streaming_for_low_tiers(tier):
    from types import SimpleNamespace
    from praisonai_bot.bots._streaming import channel_streaming_defaults

    register_platform(
        "display_test", _StreamingChannelBot,
        descriptor=SimpleNamespace(config_fields=[], system_prompt_hint="", display_tier=tier),
    )

    config = channel_streaming_defaults("display_test", None, display={"tool_progress": "inline"})
    assert config["mode"] == "off"


def test_gateway_display_resolution_defers_missing_adapter_dependency(monkeypatch):
    from types import SimpleNamespace
    from praisonai_bot.bots import _registry

    register_platform(
        "display_test", _StreamingChannelBot,
        descriptor=SimpleNamespace(config_fields=[], system_prompt_hint="", display_tier="edit"),
    )

    def unavailable_adapter(platform):
        raise ImportError(f"Optional adapter dependency unavailable for {platform}")

    monkeypatch.setattr(_registry, "resolve_adapter", unavailable_adapter)
    loaded = WebSocketGateway.load_gateway_config(
        {
            "auto_enable_from_env": False,
            "agents": {"default": {"instructions": "Help the user."}},
            "channels": {"support": {"platform": "display_test", "token": "test-token"}},
            "display": {"streaming": "draft"},
        }
    )

    assert loaded["channels"]["support"]["platform"] == "display_test"
    assert "streaming" not in loaded["channels"]["support"]


def test_channel_streaming_visibility_overrides_display_default():
    from types import SimpleNamespace
    from praisonai_bot.bots._streaming import channel_streaming_defaults

    register_platform(
        "display_test", _StreamingChannelBot,
        descriptor=SimpleNamespace(config_fields=[], system_prompt_hint="", display_tier="work"),
    )

    config = channel_streaming_defaults(
        "display_test", {"mode": "progress", "show_tool_progress": False},
        display={"tool_progress": "inline"},
    )
    assert config["show_tool_progress"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("progress_style", ["line", "feed"])
@pytest.mark.parametrize("tool_progress", ["off", "inline"])
@pytest.mark.parametrize("explicit_mode", [False, True])
async def test_gateway_progress_honors_tool_visibility(progress_style, tool_progress, explicit_mode):
    from types import SimpleNamespace

    from praisonaiagents.streaming.events import StreamEvent, StreamEventType
    from praisonai_bot.bots._streaming import DraftStreamer

    messages = []

    class EditingAdapter(_StreamingChannelBot):
        capabilities = {"live_edit": True}

        async def send_message(self, channel_id, content):
            messages.append(content)
            return {"message_id": "draft"}

        async def edit_message(self, channel_id, message_id, content):
            messages.append(content)

    register_platform(
        "display_test", EditingAdapter,
        descriptor=SimpleNamespace(config_fields=[], system_prompt_hint="", display_tier="edit"),
    )
    streaming = {"progress_style": progress_style, "min_interval": 0.1}
    if explicit_mode:
        streaming["mode"] = "progress"
    gateway = _gateway_with_agent()
    loaded = gateway.load_gateway_config({
        "auto_enable_from_env": False,
        "agents": {"default": {"instructions": "Help the user."}},
        "channels": {"display_test": {"token": "test-token", "streaming": streaming}},
        "display": {
            "streaming": "progress",
            "tool_progress": "inline",
            "platforms": {"display_test": {"tool_progress": tool_progress}},
        },
    })
    adapter = gateway._create_bot(
        "display_test", "test-token", gateway._agents["default"], BotConfig(),
        loaded["channels"]["display_test"],
    )
    streamer = DraftStreamer(adapter, "test-chat", adapter.streaming_config)
    await streamer.start()
    tool_call = {"id": "order", "name": "lookup_order"}
    await streamer.on_event(StreamEvent(type=StreamEventType.TOOL_CALL_START, tool_call=tool_call))
    if streamer._update_task is not None:
        await streamer._update_task
    await streamer.finalize("Order found.")

    assert "Thinking" in messages[0]
    assert messages[-1] == "Order found."
    assert any("lookup_order" in message for message in messages) == (tool_progress == "inline")


def test_display_tier_is_optional_with_an_older_core(monkeypatch):
    from praisonaiagents.bots import config
    from praisonai_bot.bots.bot import Bot

    def old_resolver(platform, display):
        return config.DisplayPolicy()

    monkeypatch.setattr(config, "resolve_display_policy", old_resolver)

    class Descriptor:
        config_fields = []
        system_prompt_hint = ""
        display_tier = "edit"

    register_platform("display_test", _StreamingChannelBot, descriptor=Descriptor())
    adapter = Bot("display_test", token="test-token", config=BotConfig())._build_adapter()
    assert adapter.streaming_config is None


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
