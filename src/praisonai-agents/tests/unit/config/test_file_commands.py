"""A command in a bot or gateway file follows ``gateway.trusted_commands``."""

import json

import pytest

from praisonaiagents.config.trust import check_file_commands

WHERE = "schedules.daily.pre_run"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.chdir(tmp_path)
    return home


def _trust(folder, commands):
    folder.mkdir(exist_ok=True)
    (folder / "config.yaml").write_text(json.dumps({"gateway": {"trusted_commands": commands}}))


@pytest.mark.parametrize("commands", [[], [(WHERE, None)], [(WHERE, "")], [(WHERE, "  ")]])
def test_no_command_needs_no_entry(home, commands):
    check_file_commands(commands)


def test_the_error_names_the_place_and_the_setting_but_not_the_command(home):
    with pytest.raises(ValueError) as stopped:
        check_file_commands([(WHERE, "/opt/check --key abc"), ("gateway.hooks_outbound.0.command", "/opt/hook")])
    message = str(stopped.value)
    assert WHERE in message and "gateway.hooks_outbound.0.command" in message
    assert "gateway.trusted_commands in ~/.praisonai/config.yaml" in message and "abc" not in message


@pytest.mark.parametrize("entries, command, listed", [
    (["/opt/check"], "/opt/check", True),
    ("/opt/check", "/opt/check\n", True),
    (["${TOOLS}/check"], "${TOOLS}/check", True),
    (["/opt/other", "/opt/check --all"], "/opt/check --all", True),
    (["/opt/check"], "/opt/check --all", False),
    (["/opt/check"], "/opt/check; /opt/other", False),
    (["/opt/check --all"], "/opt/check", False),
    (["/opt/check"], "/opt/CHECK", False),
    (["/opt/*"], "/opt/check", False),
    ([{"command": "/opt/check"}], "/opt/check", False),
    ([""], "/opt/check", False),
    ([], "/opt/check", False),
])
def test_only_the_same_text_counts(home, entries, command, listed):
    _trust(home, entries)
    if listed:
        return check_file_commands([(WHERE, command)])
    with pytest.raises(ValueError, match=WHERE):
        check_file_commands([(WHERE, command)])


def test_an_entry_in_the_project_folder_does_not_count(home, tmp_path):
    _trust(tmp_path / ".praisonai", ["/opt/check"])
    with pytest.raises(ValueError, match="trusted_commands"):
        check_file_commands([(WHERE, "/opt/check")])


def test_every_command_needs_its_own_entry(home):
    _trust(home, ["/opt/check"])
    with pytest.raises(ValueError) as stopped:
        check_file_commands([(WHERE, "/opt/check"), ("channels.telegram.token", "/opt/secret")])
    assert "channels.telegram.token" in str(stopped.value) and WHERE not in str(stopped.value)


def test_two_places_with_the_same_name_both_count(home):
    with pytest.raises(ValueError, match=WHERE):
        check_file_commands([(WHERE, "/opt/check"), (WHERE, "")])


def test_an_entry_without_quotes_gets_a_warning(home, caplog):
    (home / "config.yaml").write_text("gateway:\n  trusted_commands:\n    - curl -H 'A: b' x\n")
    with pytest.raises(ValueError, match="as quoted text"):
        check_file_commands([(WHERE, "curl -H 'A: b' x")])
    assert "is not text" in caplog.text
    (home / "config.yaml").write_text("gateway:\n  trusted_commands:\n    - \"curl -H 'A: b' x\"\n")
    check_file_commands([(WHERE, "curl -H 'A: b' x")])
