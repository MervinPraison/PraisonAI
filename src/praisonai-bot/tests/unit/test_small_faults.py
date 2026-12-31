"""Small faults of the bot commands, the config editor and the async bridge."""

import argparse
import asyncio
import copy
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from typer.testing import CliRunner

FAILED = {"ok": False, "error": "systemd not found"}


@pytest.mark.parametrize("group, args, target, failure", [
    ("gateway", ["install", "--config", "x.yaml"], "praisonai_bot.daemon.install_daemon", FAILED),
    ("gateway", ["uninstall"], "praisonai_bot.daemon.uninstall_daemon", FAILED),
    ("gateway", ["logs"], "praisonai_bot.daemon._detect_platform", "none"),
    ("bot", ["install-daemon", "--config", "x.yaml"], "praisonai_bot.daemon.install_daemon", FAILED),
])
def test_a_failed_daemon_command_prints_one_error(group, args, target, failure):
    import importlib

    module = importlib.import_module(f"praisonai_bot.cli.commands.{group}")
    with patch(target, return_value=failure):
        result = CliRunner().invoke(module.app, args)
    assert result.exit_code == 1
    assert result.output.count("❌") == 1, result.output


@pytest.mark.parametrize("value, seconds", [("5min", 300.0), ("", 300.0), ("12", 12.0)])
def test_a_wrong_timeout_does_not_stop_the_import(value, seconds):
    code = "import praisonai_bot._async_bridge as b; print(b._DEFAULT_TIMEOUT)"
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=50,
        env={**os.environ, "PRAISONAI_RUN_SYNC_TIMEOUT": value},
    )
    assert done.returncode == 0, done.stderr
    assert float(done.stdout.split()[-1]) == seconds
    assert ("PRAISONAI_RUN_SYNC_TIMEOUT" in done.stderr) == (value != "12")


LISTS = {
    "indented": "    allowed_users:\n      - '1'\n      - '2'\n",
    "under the key": "    allowed_users:\n    - '1'\n    - '2'\n",
    "under the key, with comments": "    allowed_users:  # who may write\n    # the owner\n    - '1'\n    - '2'  # ada\n",
    "flow": "    allowed_users: ['1', '2']\n",
}


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("value", ["5", ["5"], []])
@pytest.mark.parametrize("style", LISTS)
def test_a_list_in_a_layered_config_can_be_replaced(tmp_path, style, value, last):
    from praisonai_bot.bots._config_compose import load_composed_yaml
    from praisonai_bot.gateway._layered_edit import layered_edit

    (tmp_path / "base.yaml").write_text("agents:\n  a: {instructions: hi}\n")
    root = tmp_path / "bot.yaml"
    after_it = "" if last else "    group_policy: respond_all  # keep me\n"
    root.write_text("$include: base.yaml\nchannels:\n  tg:\n    platform: telegram\n" + LISTS[style] + after_it)
    before = load_composed_yaml(str(root))
    after = copy.deepcopy(before)
    after["channels"]["tg"]["allowed_users"] = value
    root.write_bytes(layered_edit(str(root), before, after))
    assert load_composed_yaml(str(root)) == after
    text = root.read_text()
    assert text.startswith("$include: base.yaml\n") and text.endswith(after_it)
    assert ("# who may write" in text) == ("# who may write" in LISTS[style])


def test_both_command_parsers_know_whatsapp_and_the_agent_option():
    from praisonai_bot.cli.features import bots_cli

    args = ["whatsapp", "--token", "t", "--phone-id", "42", "--agent", "a.yaml"]
    with patch.object(bots_cli.BotHandler, "start_whatsapp") as start:
        assert bots_cli.handle_bot_command(args) == 0
        parser = argparse.ArgumentParser()
        bots_cli.add_bot_parser(parser.add_subparsers())
        parsed = parser.parse_args(["bot", *args])
        assert parsed.func(parsed) == 0
    first, second = (call.kwargs for call in start.call_args_list)
    assert first["phone_number_id"] == second["phone_number_id"] == "42"
    assert first["agent_file"] == second["agent_file"] == "a.yaml"
    assert first["token"] == second["token"] == "t"


def test_long_text_is_still_streamed_with_edits():
    from praisonai_bot.bots._delivery import UnifiedDelivery

    bot = MagicMock(
        send_message=AsyncMock(return_value=SimpleNamespace(message_id="1")), edit_message=AsyncMock(),
    )
    delivery = UnifiedDelivery(bot)
    delivery._capabilities = SimpleNamespace(
        max_message_length=400, length_unit="chars", supports_edit=True, supports_typing=False,
        needs_rate_limit=False, edit_interval_ms=1,
    )
    asyncio.run(delivery.send_message("c", "word " * 60, stream=True))
    assert bot.edit_message.await_args.args[2].strip() == ("word " * 60).strip()
