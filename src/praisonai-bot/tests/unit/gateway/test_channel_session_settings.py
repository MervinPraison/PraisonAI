"""A channel's ``session:`` block reaches its session manager, at start and on reload."""

import asyncio
from unittest.mock import AsyncMock, patch

import pytest

SESSION = """\
    session:
      session_scope: per_chat
      attribution: "<{sender}> "
      timestamps: ${STAMPS}
      max_history: 7
      reset: {mode: idle, idle_minutes: 5}
      compaction: {enabled: true, keep_recent: 3}
"""


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch, tmp_path, model_catalogue_cache):
    from praisonai_bot.gateway import pairing

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")
    monkeypatch.setenv("SLACK_APP_TOKEN", "xapp-t")
    monkeypatch.setenv("STAMPS", "true")


def _sessions(platform, *files):
    """The session manager of the channel after a start with the first file and a reload of each next one."""
    from praisonaiagents import Agent
    from praisonai_bot.gateway.server import WebSocketGateway

    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="a", instructions="x")
    found = []

    async def run():
        with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
            for settings in files:
                with open("gateway.yaml", "w", encoding="utf-8") as file:
                    file.write(
                        "agents:\n  default:\n    instructions: x\nchannels:\n"
                        f"  {platform}:\n    token: t\n    routes: {{default: default}}\n{settings}"
                    )
                if found:
                    await gateway.reload_config("gateway.yaml")
                else:
                    gateway._loaded_config = gateway.load_gateway_config("gateway.yaml")
                    await gateway.start_channels(gateway._loaded_config["channels"])
                found.append(gateway._channel_bots[platform]._session)
        for task in gateway._channel_tasks.values():
            task.cancel()

    asyncio.run(run())
    return found


def _settings(session):
    reset = session._reset_policy
    return (session._session_scope, session._attribution, session._timestamps, session._max_history,
            reset.mode, reset.idle_minutes, session._compaction_enabled)


WRITTEN = ("per_chat", "<{sender}> ", True, 7, "idle", 5, True)
DEFAULTS = ("per_user", "[{sender}] ", False, 100, "none", 60, False)


@pytest.mark.parametrize("platform", ["telegram", "slack", "discord"])
def test_the_session_block_applies_at_start_and_on_reload(platform):
    first, without, again = _sessions(platform, SESSION, "", SESSION)
    assert _settings(first) == _settings(again) == WRITTEN
    assert _settings(without) == DEFAULTS


def test_access_settings_stay_next_to_the_session_block():
    from praisonai_bot.bots._session import _GATEWAY_CHANNEL_SESSION_METADATA_KEY
    from praisonai_bot.gateway.server import _apply_session_settings

    kwargs = {"metadata": {"blocklist": ["9"], "session": "vendor-specific"}}
    _apply_session_settings(kwargs, {"session": {"timestamps": True}})
    assert kwargs == {"metadata": {
        "blocklist": ["9"],
        "session": "vendor-specific",
        _GATEWAY_CHANNEL_SESSION_METADATA_KEY: {"timestamps": True},
    }}


@pytest.mark.parametrize("block, expected", [
    ("    max_history: 5\n", ("per_user", 100)),
    ("    max_history: 5\n" + SESSION, ("per_chat", 5)),
    ("    max_history: 5\n    session: {}\n", ("per_user", 5)),
    ("    session:\n", ("per_user", 100)),
])
def test_max_history_next_to_the_block_wins_and_needs_the_block(block, expected):
    (session,) = _sessions("telegram", block)
    assert (session._session_scope, session._max_history) == expected


def test_empty_session_block_applies_history_override_on_reload():
    first, empty_block, null_block = _sessions(
        "telegram",
        "",
        "    max_history: 5\n    session: {}\n",
        "    max_history: 5\n    session:\n",
    )
    assert [session._max_history for session in (first, empty_block, null_block)] == [100, 5, 100]


@pytest.mark.parametrize("extension_metadata", ["opaque", {"max_history": 5, "session_scope": "per_chat"}])
def test_a_standalone_bots_session_metadata_does_not_change_its_session(extension_metadata):
    from praisonai_bot.bots._session import build_session_manager
    from praisonaiagents.bots import BotConfig

    session = build_session_manager(BotConfig(metadata={"session": extension_metadata}), "telegram")
    assert _settings(session) == DEFAULTS
