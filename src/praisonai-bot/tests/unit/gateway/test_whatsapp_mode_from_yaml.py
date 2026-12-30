"""A WhatsApp channel in gateway.yaml starts, in Cloud mode unless the file says Web."""

import asyncio
import socket
import urllib.request
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from praisonaiagents import Agent

from praisonai_bot.gateway.preflight import probe_channels_from_config
from praisonai_bot.gateway.server import WebSocketGateway


@pytest.fixture
def write(tmp_path, monkeypatch):
    from praisonai_bot.gateway import pairing

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.setenv("PRAISONAI_ENV_FILE", str(tmp_path / "fixture.env"))
    monkeypatch.setenv("GATEWAY_AUTH_TOKEN", "fixture")
    monkeypatch.setattr(pairing, "_DEFAULT_STORE_DIR", str(tmp_path / "pairing"))
    for name in ("WHATSAPP_ACCESS_TOKEN", "WHATSAPP_APP_SECRET", "TELEGRAM_BOT_TOKEN"):
        monkeypatch.delenv(name, raising=False)

    def _write(**channels):
        path = tmp_path / "gateway.yaml"
        path.write_text(yaml.safe_dump({"agents": {"a": {"instructions": "x"}}, "channels": channels}))
        return str(path)

    return _write


def _gateway():
    gateway = WebSocketGateway(host="127.0.0.1", port=8899)
    gateway._agents["default"] = Agent(name="a", instructions="x")
    return gateway


@pytest.mark.parametrize("channel, mode", [
    ({"token": "t"}, "cloud"),
    ({"token": "t", "mode": "cloud"}, "cloud"),
    ({"token": "t", "mode": "webhook"}, "cloud"),
    ({"mode": "web"}, "web"),
    ({"mode": " Web "}, "web"),
    ({"whatsapp_mode": "web"}, "web"),
    ({"mode": "webhook", "whatsapp_mode": "web"}, "web"),
])
@pytest.mark.parametrize("name, platform", [("whatsapp", {}), ("team", {"platform": "WhatsApp"})])
def test_the_whatsapp_channel_starts_in_its_mode(write, name, platform, channel, mode):
    gateway = _gateway()
    channels = gateway.load_gateway_config(write(**{name: {**platform, **channel}}))["channels"]

    async def run():
        with patch.object(gateway, "_run_bot_safe", new=AsyncMock()):
            await gateway.start_channels(channels)

    asyncio.run(run())
    assert channels[name]["mode"] == mode
    assert gateway._channel_bots[name]._mode == mode


@pytest.mark.parametrize("platform", ["WhatsApp", "${WHATSAPP_TEST_PLATFORM}"])
@pytest.mark.parametrize("mode_key", ["mode", "whatsapp_mode"])
def test_environment_can_select_web_without_a_token(write, monkeypatch, mode_key, platform):
    monkeypatch.setenv("WHATSAPP_TEST_MODE", " Web ")
    monkeypatch.setenv("WHATSAPP_TEST_PLATFORM", "WhatsApp")
    config = WebSocketGateway.load_gateway_config(
        write(team={"platform": platform, mode_key: "${WHATSAPP_TEST_MODE}"})
    )
    assert config["channels"]["team"]["mode"] == "web"


def test_environment_does_not_make_cloud_tokenless(write, monkeypatch):
    monkeypatch.setenv("WHATSAPP_TEST_MODE", "cloud")
    with pytest.raises(ValueError, match="missing 'token'"):
        WebSocketGateway.load_gateway_config(
            write(whatsapp={"mode": "${WHATSAPP_TEST_MODE}"})
        )


def test_the_webhook_of_a_started_channel_answers(write, monkeypatch):
    monkeypatch.setenv("PRAISONAI_WEBHOOK_HOST", "127.0.0.1")
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    gateway = _gateway()
    channels = gateway.load_gateway_config(
        write(whatsapp={"token": "t", "verify_token": "v", "webhook_port": port}))["channels"]
    url = f"http://127.0.0.1:{port}/webhook?hub.mode=subscribe&hub.verify_token=v&hub.challenge=42"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    async def run():
        await gateway.start_channels(channels)
        try:
            for _ in range(100):
                try:
                    return await asyncio.to_thread(lambda: opener.open(url, timeout=5).read())
                except OSError:
                    await asyncio.sleep(0.05)
        finally:
            for task in gateway._channel_tasks.values():
                task.cancel()
            await asyncio.gather(*gateway._channel_tasks.values(), return_exceptions=True)

    assert asyncio.run(run()) == b"42"


@pytest.mark.parametrize("name, channel", [
    ("telegram", {"mode": "cloud"}), ("tg", {"platform": "telegram", "mode": "web"}),
    ("whatsapp", {"mode": "wbe"}), ("whatsapp", {"whatsapp_mode": "wbe"}),
])
def test_a_mode_the_platform_does_not_have_is_refused(write, name, channel):
    with pytest.raises(ValueError, match="Invalid (whatsapp_)?mode"):
        WebSocketGateway.load_gateway_config(write(**{name: {"token": "1:t", **channel}}))


@pytest.mark.parametrize("mode", ["poll", "ws", "webhook", "hybrid"])
def test_other_channels_keep_their_modes(write, mode):
    load = WebSocketGateway.load_gateway_config
    assert load(write(telegram={"token": "1:t", "mode": mode}))["channels"]["telegram"]["mode"] == mode
    plain = load(write(telegram={"token": "1:t"}))["channels"]["telegram"]
    assert plain["mode"] == "poll" and "whatsapp_mode" not in plain


def test_the_probe_reads_the_mode_as_the_gateway_does(write):
    result = asyncio.run(probe_channels_from_config(write(whatsapp={"whatsapp_mode": "web"})))["whatsapp"]
    assert result.ok and result.details == {"mode": "web"}


def test_preflight_resolves_the_platform_and_mode_from_the_environment(write, monkeypatch):
    monkeypatch.setenv("WHATSAPP_TEST_PLATFORM", "WhatsApp")
    monkeypatch.setenv("WHATSAPP_TEST_MODE", "web")
    path = write(team={
        "platform": "${WHATSAPP_TEST_PLATFORM}",
        "mode": "${WHATSAPP_TEST_MODE}",
    })
    result = asyncio.run(probe_channels_from_config(path))["team"]
    assert result.ok and result.details == {"mode": "web"}


@pytest.mark.parametrize("padded", [False, True])
def test_whatsapp_preflight_uses_gateway_environment_substitution(write, monkeypatch, padded):
    monkeypatch.setenv("WA_PLATFORM", "whatsapp")
    monkeypatch.setenv("WA_PLATFORM_SUFFIX", "app")
    monkeypatch.setenv("WA_MODE", "web")
    platform = "whats${WA_PLATFORM_SUFFIX}" if padded else "${WA_PLATFORM}"
    mode = " ${WA_MODE} " if padded else "${WA_MODE}"
    path = write(team={"platform": platform, "mode": mode})
    config = WebSocketGateway.load_gateway_config(path)
    assert config["channels"]["team"]["mode"] == "web"

    result = asyncio.run(probe_channels_from_config(path))["team"]
    assert result.ok and result.details == {"mode": "web"}


def _cloud_probe_session(status):
    response = MagicMock(status=status)
    response.json = AsyncMock(return_value={"verified_name": "fixture"})
    response.text = AsyncMock(return_value="request rejected")
    session = MagicMock(closed=False)
    session.__aenter__.return_value = session
    session.get.return_value.__aenter__.return_value = response
    return session


@pytest.mark.parametrize("status", [200, 403])
def test_cloud_preflight_owns_a_temporary_session(write, monkeypatch, status):
    monkeypatch.setenv("WHATSAPP_PHONE_NUMBER_ID", "fixture")
    session = _cloud_probe_session(status)
    with patch("aiohttp.ClientSession", return_value=session) as create_session:
        result = asyncio.run(probe_channels_from_config(
            write(team={"platform": "whatsapp", "token": "fixture", "mode": "cloud"})
        ))["team"]

    assert result.ok is (status == 200)
    if status != 200:
        assert result.error == "HTTP 403: request rejected"
    create_session.assert_called_once()
    session.get.assert_called_once()
    session.__aexit__.assert_awaited_once()


def test_cloud_probe_keeps_the_running_adapter_session():
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="fixture", phone_number_id="fixture")
    session = _cloud_probe_session(200)
    bot._http_session = session
    with patch("aiohttp.ClientSession") as create_session:
        result = asyncio.run(bot.probe())

    assert result.ok and bot._http_session is session
    create_session.assert_not_called()
    session.get.assert_called_once()
    session.__aexit__.assert_not_awaited()


def test_a_token_that_may_only_send_does_not_stop_the_start():
    from praisonai_bot.bots.whatsapp import WhatsAppBot

    bot = WhatsAppBot(token="fixture", phone_number_id="fixture")
    bot._http_session = _cloud_probe_session(403)
    response = bot._http_session.get.return_value.__aenter__.return_value
    response.text.return_value = '{"error": {"message": "(#200) Requires a permission", "code": 200}}'
    result = asyncio.run(bot.probe())
    assert result.ok and "whatsapp_business_management" in result.details["warnings"][0]
