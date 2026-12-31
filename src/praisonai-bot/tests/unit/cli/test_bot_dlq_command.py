"""``praisonai bot dlq`` reads the files that the bots write."""

import pytest
from typer.testing import CliRunner

from praisonai_bot.bots import BotSessionManager
from praisonai_bot.bots._session import build_session_manager
from praisonai_bot.cli.commands.bot import dlq_app


@pytest.fixture
def bots(tmp_path, monkeypatch):
    """Two bots, each with one failed message in the store that it made itself."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_DLQ_PATH", raising=False)
    stores = {}
    for platform in ("telegram", "discord"):
        stores[platform] = build_session_manager(None, platform)._dlq
        stores[platform].enqueue(
            platform=platform, user_id="u1", prompt=f"from {platform}", error="boom")
    return stores


def run(*args, code=0):
    result = CliRunner().invoke(dlq_app, list(args))
    assert result.exit_code == code, result.output
    return result.output


def test_list_shows_the_messages_of_every_bot(bots):
    out = run("list")
    assert "from telegram" in out and "from discord" in out
    assert str(bots["telegram"].path) in out


def test_list_of_one_platform(bots):
    out = run("list", "--platform", "discord")
    assert "from discord" in out and "from telegram" not in out


def test_list_says_where_it_looked_and_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_DLQ_PATH", raising=False)
    assert "inbound_dlq.sqlite" in run("list")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("use_env", [True, False])
def test_a_given_path_is_the_only_file(bots, monkeypatch, use_env):
    path = str(bots["discord"].path)
    if use_env:
        monkeypatch.setenv("PRAISONAI_DLQ_PATH", path)
    out = run("list", *([] if use_env else ["--path", path]))
    assert "from discord" in out and "from telegram" not in out


def test_the_old_default_file_is_still_read(bots, tmp_path):
    from praisonai_bot.bots import InboundDLQ

    InboundDLQ(path=tmp_path / "dlq.sqlite").enqueue(
        platform="slack", user_id="u1", prompt="from before", error="boom")
    assert "from before" in run("list")


@pytest.mark.parametrize("use_env", [True, False])
@pytest.mark.parametrize("command", [["list"], ["purge", "--yes"]])
def test_a_platform_cannot_filter_a_named_file(bots, monkeypatch, use_env, command):
    path = str(bots["discord"].path)
    if use_env:
        monkeypatch.setenv("PRAISONAI_DLQ_PATH", path)
    run(*command, "--platform", "telegram", *([] if use_env else ["--path", path]), code=2)
    assert bots["discord"].size() == 1


def test_purge_without_a_question_needs_a_choice_among_files(bots):
    out = run("purge", "--yes", code=2)
    assert "--platform" in out
    assert (bots["telegram"].size(), bots["discord"].size()) == (1, 1)


def test_replay_names_the_old_file_that_it_leaves(tmp_path, monkeypatch):
    from praisonai_bot.bots import InboundDLQ

    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.delenv("PRAISONAI_DLQ_PATH", raising=False)
    InboundDLQ(path=tmp_path / "dlq.sqlite").enqueue(
        platform="slack", user_id="u1", prompt="from before", error="boom")
    config = tmp_path / "bot.yaml"
    config.write_text("platform: slack\nagent: {name: a, instructions: hi}\n")
    out = run("replay", "--config", str(config))
    assert "dlq.sqlite" in out and "--path" in out


def test_purge_empties_the_chosen_platform_then_the_rest(bots):
    assert "Purged 1" in run("purge", "--yes", "--platform", "telegram")
    assert (bots["telegram"].size(), bots["discord"].size()) == (0, 1)
    assert "Purged 1" in run("purge", "--yes")
    assert bots["discord"].size() == 0
    assert "already empty" in run("purge", "--yes")


def test_replay_takes_the_platform_of_the_config(bots, tmp_path, monkeypatch):
    config = tmp_path / "bot.yaml"
    config.write_text("platform: telegram\nagent: {name: a, instructions: hi}\n")
    seen = []

    async def chat(self, agent, user_id, prompt, **kwargs):
        seen.append((self._platform, prompt))
        return "ok"

    monkeypatch.setattr(BotSessionManager, "chat", chat)
    run("replay", "--config", str(config))
    assert seen == [("telegram", "from telegram")]
    assert (bots["telegram"].size(), bots["discord"].size()) == (0, 1)


def test_replay_without_a_platform_asks_for_one(bots, tmp_path):
    config = tmp_path / "bot.yaml"
    config.write_text("agent: {name: a, instructions: hi}\n")
    out = run("replay", "--config", str(config), code=2)
    assert "--platform" in out and str(bots["discord"].path) in out
    assert (bots["telegram"].size(), bots["discord"].size()) == (1, 1)


def test_replay_of_the_only_file_with_entries_takes_its_platform(bots, tmp_path, monkeypatch):
    bots["discord"].purge()
    config = tmp_path / "bot.yaml"
    config.write_text("agent: {name: a, instructions: hi}\n")
    seen = []

    async def chat(self, agent, user_id, prompt, **kwargs):
        seen.append(self._platform)
        return "ok"

    monkeypatch.setattr(BotSessionManager, "chat", chat)
    run("replay", "--config", str(config))
    assert seen == ["telegram"]
