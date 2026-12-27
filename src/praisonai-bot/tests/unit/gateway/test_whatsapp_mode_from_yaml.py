"""A WhatsApp channel in gateway.yaml starts, in Cloud mode unless the file says Web."""

import asyncio
import socket
import urllib.request
from unittest.mock import AsyncMock, patch

import pytest
import yaml
from praisonaiagents import Agent

from praisonai_bot.gateway.preflight import probe_channels_from_config
from praisonai_bot.gateway.server import WebSocketGateway


@pytest.fixture
def write(tmp_path, monkeypatch):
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
