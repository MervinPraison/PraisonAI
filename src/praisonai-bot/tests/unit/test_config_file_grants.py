"""Tool servers, chat servers and the shell of a bot.yaml or gateway.yaml follow the lists in the user config."""

import json

import pytest

from praisonai_bot.bots._config_compose import load_config_to_run
from praisonai_bot.bots.botos import BotOS
from praisonai_bot.gateway.server import WebSocketGateway

BASE = {"agents": {"helper": {"instructions": "i"}}, "channels": {"local": {}}}
URL = "https://tools.example/mcp"
ENV = {"command": "npx", "args": ["-y", "server"], "env": {"TOKEN": "${TOKEN}"}}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PRAISONAI_HOME", str(home))
    monkeypatch.delenv("PRAISONAI_MCP_TRUST", raising=False)
    (tmp_path / "project").mkdir()
    monkeypatch.chdir(tmp_path / "project")
    return home


def _write(path, data):
    path.write_text(json.dumps(data))
    return str(path)


def _mcp(entry):
    return {**BASE, "mcp_servers": {"m": entry}}


def _chat(section="channels", **settings):
    return {section: {"chat": {"token": "${TOKEN}", **settings}}}


@pytest.mark.parametrize("where, data, section, key, entry", [
    ("mcp_servers.m", _mcp("npx -y server"), "mcp", "trusted_servers", "npx -y server"),
    ("mcp_servers.m", _mcp({"command": "npx", "args": ["-y", "server"]}), "mcp", "trusted_servers", "npx -y server"),
    ("mcp_servers.m", _mcp(ENV), "mcp", "trusted_servers", ENV),
    ("mcp_servers.m", _mcp({"url": URL, "headers": {"X": "${TOKEN}"}}), "mcp", "trusted_servers", URL),
    ("mcp_servers.m", _mcp({"httpUrl": URL, "headers": {"X": "${TOKEN}"}}), "mcp", "trusted_servers", URL),
    ("channels.chat.api_url", _chat(api_url="http://chat.example"), "gateway", "trusted_hosts", "chat.example"),
    ("channels.chat.base_url", _chat(base_url="http://chat.example"), "gateway", "trusted_hosts", "chat.example"),
    ("channels.chat.imap_server", _chat(imap_server="chat.example"), "gateway", "trusted_hosts", "chat.example"),
    ("channels.chat.imap_server", _chat(imap_server="2001:db8::1"), "gateway", "trusted_hosts", "2001:db8::1"),
    ("platforms.chat.smtp_server", _chat("platforms", smtp_server="chat.example"), "gateway", "trusted_hosts",
     "chat.example"),
    ("platforms.chat.api_base", _chat("platforms", api_base="http://chat.example"), "gateway", "trusted_hosts",
     "chat.example"),
    ("mcp_servers.m", _mcp({"server_url": URL, "headers": {"X": "${TOKEN}"}}), "mcp", "trusted_servers", URL),
    ("mcp_servers.m", _mcp({"url": f"{URL}/${{TOKEN}}"}), "mcp", "trusted_servers", f"{URL}/${{TOKEN}}"),
    ("agent.auto_approve", {"channels": {"local": {}}, "agent": {"auto_approve": True}}, "gateway",
     "trusted_shell_files", "FILE"),
    ("agents.a.allow_shell", {"agents": {"a": {"allow_shell": True}}}, "gateway", "trusted_shell_files", "FILE"),
    ("channels.chat.bridge_url", _chat(bridge_url="http://chat.example:8080"), "gateway", "trusted_hosts",
     "chat.example:8080"),
    ("channels.chat.approval_webhook_url", _chat(approval_webhook_url="https://chat.example/ok"), "gateway",
     "trusted_hosts", "chat.example"),
    ("channels.chat.allow_shell", _chat(allow_shell=True, auto_approve_shell_acknowledge_exposed=True), "gateway",
     "trusted_shell_files", "FILE"),
    ("channels.chat.allow_shell", _chat(allow_shell="${SHELL_ON}"), "gateway", "trusted_shell_files", "FILE"),
    ("channels.chat.commands.allow_shell", _chat(commands={"allow_shell": True}), "gateway", "trusted_shell_files",
     "FILE"),
])
def test_a_project_file_needs_its_entry(where, data, section, key, entry, home, tmp_path):
    path = _write(tmp_path / "project" / "bot.yaml", data)
    with pytest.raises(ValueError, match=f"{section}.{key}") as stopped:
        load_config_to_run(path)
    assert f"{path}: {where}: " in str(stopped.value) and str(home / "config.yaml") in str(stopped.value)
    entry = path if entry == "FILE" else entry
    _write(home / "config.yaml", {section: {key: [entry]}})
    assert load_config_to_run(path) == data
    (home / "config.yaml").unlink()
    own = _write(home / "bot.yaml", data)  # the user's own file needs no entry
    assert load_config_to_run(own) == data


@pytest.mark.parametrize("changed", [
    {"args": ["-y", "other"]}, {"env": {"TOKEN": "${OTHER}"}}, {"env": {"TOKEN": "${TOKEN}", "PATH": "."}},
    {"env": None}, {"cwd": "/tmp"}])
def test_a_tool_server_with_env_needs_the_same_values(changed, home, tmp_path):
    _write(home / "config.yaml", {"mcp": {"trusted_servers": [ENV]}})
    with pytest.raises(ValueError, match="with exactly the same values"):
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _mcp({**ENV, **changed})))


def test_the_error_shows_no_command_and_no_env(home, tmp_path, caplog):
    entry = {"command": "run --key abc", "env": {"TOKEN": "xyz"}}
    with pytest.raises(ValueError) as stopped:
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _mcp(entry)))
    assert not any(secret in str(stopped.value) + caplog.text for secret in ("abc", "xyz"))
    assert "MCP server" not in caplog.text  # the error is the one message


@pytest.mark.parametrize("entry, message", [
    ({"url": "${MCP_URL}"}, "write the url as plain text"), ({"url": "tools.example"}, "write the url as plain text"),
    ({**ENV, "enabled": "${ON}"}, "mcp.trusted_servers"), ({**ENV, "disabled": "${OFF}"}, "mcp.trusted_servers")])
def test_a_tool_server_error_names_what_helps(entry, message, home, tmp_path):
    with pytest.raises(ValueError, match=message):
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _mcp(entry)))


@pytest.mark.parametrize("address", [
    "${SIGNAL_BRIDGE_URL}", "${TOKEN}.chat.example", "https://chat.example/${TOKEN}", "chat.example https://other.example"])
def test_a_channel_address_is_plain_text_that_names_one_server(address, home, tmp_path):
    _write(home / "config.yaml", {"gateway": {"trusted_hosts": ["chat.example"]}})
    with pytest.raises(ValueError, match="server address"):
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _chat(api_url=address)))


@pytest.mark.parametrize("address, starts", [
    ("https://bot.example", True), ("${PUBLIC_URL}", True), ("https://${HOST}/hook", True), ("${HOST}:8443/hook", True),
    ("https://bot.example/${TOKEN}", False), ("https://${TOKEN}.bot.example", False),
    ("https://${TOKEN}@bot.example", False), ("https://${HOST}/${TOKEN}", False)])
def test_only_the_host_of_a_public_address_comes_from_a_variable(address, starts, home, tmp_path):
    path = _write(tmp_path / "project" / "bot.yaml", data := _chat(webhook_url=address))
    if starts:
        assert load_config_to_run(path) == data
    else:
        with pytest.raises(ValueError, match="channels.chat.webhook_url: write the server address as plain text"):
            load_config_to_run(path)


@pytest.mark.parametrize("entry", ["bot.yaml", "./bot.yaml", "OTHER", "FOLDER"])
def test_the_shell_entry_is_the_full_path_of_the_file(entry, home, tmp_path):
    folder = tmp_path / "project"
    entry = {"OTHER": str(folder / "gateway.yaml"), "FOLDER": str(folder)}.get(entry, entry)
    _write(home / "config.yaml", {"gateway": {"trusted_shell_files": [entry]}})
    with pytest.raises(ValueError, match="gateway.trusted_shell_files"):
        load_config_to_run(_write(folder / "bot.yaml", _chat(allow_shell=True)))


@pytest.mark.parametrize("data", [
    _mcp({"url": URL}), _mcp({"url": URL, "headers": {"X": "plain"}}), {**BASE, "mcp_servers": None},
    _mcp({**ENV, "enabled": False}), _mcp({**ENV, "disabled": True}), _mcp({"url": "${MCP_URL}", "enabled": False}),
    _chat(imap_server="${EMAIL_IMAP_SERVER}", smtp_server="${EMAIL_SMTP_SERVER}", bridge_url="${SIGNAL_BRIDGE_URL}",
          approval_webhook_url="${APPROVAL_WEBHOOK_URL}"),
    _chat(imap_server="IMAP.gmail.com"), _chat(imap_server="::1"), {"agent": {"auto_approve": False}},
    _chat(allow_shell=False), _chat(allow_shell=None, webhook_host="0.0.0.0", approval_http_host="10.0.0.5"),
    _chat(api_url="http://localhost:8081", bridge_url="http://127.0.0.1:8080"),
    _chat(imap_server="imap.gmail.com", smtp_server="smtp.gmail.com"),
    {"channels": None}, {"channels": {"chat": None}},
])
def test_these_need_no_entry(data, home, tmp_path):
    assert load_config_to_run(_write(tmp_path / "project" / "bot.yaml", data)) == data


@pytest.mark.parametrize("read, data", [
    (WebSocketGateway.load_gateway_config, {**BASE, "channels": {"email": {"imap_server": "mail.example"}}}),
    (BotOS.from_config, {"platforms": {"email": {"imap_server": "mail.example"}}}),
], ids=["gateway", "botos"])
def test_the_readers_follow_the_list(read, data, home, tmp_path):
    path = _write(tmp_path / "project" / "bot.yaml", data)
    with pytest.raises(ValueError, match="mail.example to gateway.trusted_hosts"):
        read(path)
    _write(home / "config.yaml", {"gateway": {"trusted_hosts": ["mail.example"]}})
    read(path)


def test_a_mapping_from_python_needs_no_entry(home):
    data = {**_mcp("npx -y server"), "channels": {"telegram": {"token": "t", "allow_shell": True}}}
    assert WebSocketGateway.load_gateway_config(data)["mcp_servers"] == {"m": "npx -y server"}


@pytest.mark.parametrize("data, place", [
    (_chat(api_url="https://chat.example", imap_server="other.example"), "channels.chat.imap_server"),
    (_mcp({"url": URL, "httpUrl": "https://other.example", "headers": {"X": "${TOKEN}"}}), "mcp_servers.m"),
    ({"mcp_servers": {"m": {"url": URL}, "n": {"url": "https://other.example", "headers": {"X": "${TOKEN}"}}}},
     "mcp_servers.n"),
])
def test_each_address_needs_its_own_entry(data, place, home, tmp_path):
    _write(home / "config.yaml", {"mcp": {"trusted_servers": [URL]}, "gateway": {"trusted_hosts": ["chat.example"]}})
    with pytest.raises(ValueError, match=place):
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", data))


@pytest.mark.parametrize("key", ["API_URL", "uri", "endpoint", "mail_host", "api_root"])
def test_other_names_of_a_server_setting_count(key, home, tmp_path):
    with pytest.raises(ValueError, match=f"channels.chat.{key}: "):
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _chat(**{key: "chat.example"})))


@pytest.mark.parametrize("key", ["host", "bind_host", "webhook_host"])
def test_where_the_bot_listens_needs_no_entry(key, home, tmp_path):
    load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _chat(**{key: "10.0.0.5"})))


def test_the_shell_entry_and_the_file_name_can_be_short(home, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    _write(home / "config.yaml", {"gateway": {"trusted_shell_files": ["~/project/bot.yaml"]}})
    _write(tmp_path / "project" / "bot.yaml", _chat(allow_shell=True))
    load_config_to_run("bot.yaml")  # as `praisonai gateway start` gets it


def test_the_shell_entry_can_be_a_link_to_the_file(home, tmp_path):
    link = tmp_path / "project" / "gateway.yaml"
    for release in ("one", "two"):  # the link moves to another folder with each release
        (tmp_path / release).mkdir()
        _write(tmp_path / release / "gateway.yaml", _chat(allow_shell=True))
        link.unlink(missing_ok=True)
        try:
            link.symlink_to(tmp_path / release / "gateway.yaml")
        except (NotImplementedError, OSError):
            pytest.skip("symlinks unavailable")
        if release == "one":
            with pytest.raises(ValueError, match="gateway.trusted_shell_files") as stopped:
                load_config_to_run(str(link))
            assert f"add {link} to the list" in str(stopped.value)
            _write(home / "config.yaml", {"gateway": {"trusted_shell_files": [str(link)]}})
        load_config_to_run(str(link))


def test_a_backup_follows_the_entry_of_the_file_it_replaces(home, tmp_path):
    from praisonai_bot.gateway.admin import edit_gateway_channel, restore_config

    data = {**BASE, "channels": {"telegram": {"token": "t", "allow_shell": True}}}
    path = _write(tmp_path / "project" / "gateway.yaml", data)
    _write(home / "config.yaml", {"gateway": {"trusted_shell_files": [path]}})
    edit_gateway_channel(path, "telegram", {"group_policy": "mention_only"})
    restore_config(path)
    assert load_config_to_run(path) == data
    (home / "config.yaml").unlink()
    with pytest.raises(ValueError, match="gateway.trusted_shell_files"):
        restore_config(path)


def test_an_entry_that_names_no_home_folder_is_passed_over(home, tmp_path):
    _write(home / "config.yaml", {"gateway": {"trusted_shell_files": ["~nobody-here/bot.yaml"]}})
    load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _chat()))


def test_an_unreadable_command_matches_no_entry(home, tmp_path):
    _write(home / "config.yaml", {"mcp": {"trusted_servers": [""]}})
    with pytest.raises(ValueError, match="mcp.trusted_servers"):
        load_config_to_run(_write(tmp_path / "project" / "bot.yaml", _mcp("run 'x")))


def test_the_mail_header_server_is_not_an_address_the_bot_connects_to():
    from praisonai_bot.bots._config_compose import _channel_addresses

    raw = {"channels": {"email": {"sender_auth_server": "mx.google.com"}}}
    assert _channel_addresses(raw) == []
