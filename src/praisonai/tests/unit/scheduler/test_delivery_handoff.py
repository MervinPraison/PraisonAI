"""``praisonai schedule start`` lets the gateway send what it has no credentials for."""

import pytest

pytest.importorskip("praisonai_bot.scheduler._handoff")

from praisonai.scheduler._delivery import SchedulerDelivery
from praisonai_bot.scheduler import _handoff


class _Router:
    def __init__(self):
        self.sent = []

    async def deliver(self, route, text, **kwargs):
        self.sent.append((route, text))
        return True


def _delivery(monkeypatch, answer, deliver="whatsapp:15550100", origin=None):
    asked = []

    async def hand_over(target, text, job=None):
        asked.append((target.channel, target.channel_id, text))
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(_handoff, "hand_over", hand_over)
    delivery = SchedulerDelivery(deliver, origin=origin)
    delivery._router = _Router()
    return delivery, asked


@pytest.fixture(autouse=True)
def no_credentials(monkeypatch):
    for name in ("WHATSAPP_ACCESS_TOKEN", "WHATSAPP_PHONE_NUMBER_ID", "TELEGRAM_BOT_TOKEN"):
        monkeypatch.delenv(name, raising=False)


def test_gateway_sends_when_credentials_are_missing(monkeypatch):
    delivery, asked = _delivery(monkeypatch, True)
    assert delivery.deliver("report") is True
    assert asked == [("whatsapp", "15550100", "report")]
    assert delivery._router.sent == []


@pytest.mark.parametrize("deliver", ["email:a@example.com", "irc:#room"])
def test_gateway_sends_for_a_platform_without_a_direct_sender(monkeypatch, deliver):
    delivery, asked = _delivery(monkeypatch, True, deliver=deliver)
    assert delivery.deliver("report") is True
    assert len(asked) == 1 and delivery._router.sent == []


def test_error_before_the_hand_over_does_not_drop_the_result(monkeypatch):
    monkeypatch.setattr(_handoff, "_route", lambda delivery: {}["is_running"])
    delivery = SchedulerDelivery("whatsapp:15550100")
    delivery._router = _Router()
    assert delivery.deliver("report") is True
    assert delivery._router.sent == [("whatsapp:15550100", "report")]


def test_unconfirmed_result_is_not_sent_again(monkeypatch, caplog):
    delivery, _ = _delivery(monkeypatch, RuntimeError("has not sent it yet"))
    assert delivery.deliver("report") is False
    assert delivery._router.sent == []
    assert "has not sent it yet" in caplog.text


def test_falls_back_to_the_direct_path_without_a_gateway(monkeypatch):
    delivery, _ = _delivery(monkeypatch, False)
    assert delivery.deliver("report") is True
    assert delivery._router.sent == [("whatsapp:15550100", "report")]


def test_process_with_credentials_never_asks_the_gateway(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    delivery, asked = _delivery(monkeypatch, True, deliver="telegram:7")
    assert delivery.deliver("report") is True
    assert asked == []
    assert delivery._router.sent == [("telegram:7", "report")]


@pytest.mark.parametrize("deliver", ["origin", "telegram/work:7"])
def test_named_account_goes_through_the_gateway(monkeypatch, deliver):
    from praisonaiagents.scheduler import DeliveryTarget

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "test")
    origin = DeliveryTarget(channel="telegram", channel_id="7", account="work")
    delivery, asked = _delivery(monkeypatch, True, deliver=deliver, origin=origin)
    assert delivery.deliver("report") is True
    assert [(channel.split("/")[0], chat, text) for channel, chat, text in asked] == [("telegram", "7", "report")]
    assert delivery._router.sent == []
