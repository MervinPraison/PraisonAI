"""Each ``bot <platform>`` command hands every capability option on."""

from __future__ import annotations

import inspect
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from praisonai_bot.cli.commands import bot
from praisonai_bot.cli.features.bots_cli import BotCapabilities, BotHandler

CAPABILITIES = inspect.signature(bot._build_capabilities).parameters


@pytest.mark.parametrize("command, handler, count", [
    ("run", "start_generic", 20),
    ("telegram", "start_telegram", 31),
    ("discord", "start_discord", 29),
    ("slack", "start_slack", 26),
    ("whatsapp", "start_whatsapp", 26),
    ("linear", "start_linear", 19),
    ("email", "start_email", 6),
    ("agentmail", "start_agentmail", 6),
])
def test_every_capability_option_is_handed_on(command, handler, count):
    args = [command] + (["--platform", "local"] if command == "run" else [])
    expected = {}
    for name, param in inspect.signature(getattr(bot, f"bot_{command}")).parameters.items():
        if name not in CAPABILITIES:
            continue
        flag, default = param.default.param_decls[0], CAPABILITIES[name].default
        if isinstance(default, bool):
            args.append(flag)
            value = True
        elif isinstance(default, int):
            args += [flag, "123"]
            value = 123
        elif "List" in str(param.annotation):
            args += [flag, name, flag, "other"]
            value = [name, "other"]
        elif name == "voice_mode":  # takes only its own values
            args += [flag, "match_inbound"]
            value = "match_inbound"
        else:
            args += [flag, name]
            value = name
        expected["web_search_provider" if name == "web_provider" else name] = value

    with patch.object(BotHandler, handler) as start:
        result = CliRunner().invoke(bot.app, args)

    assert result.exit_code == 0, result.output
    assert len(expected) == count
    assert start.call_args.kwargs["capabilities"] == BotCapabilities(**expected)
