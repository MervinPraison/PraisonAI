"""A webhook answer may change arguments of the call, or leave one out."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalConfig, ApprovalRequest
from praisonai_bot.bots import WebhookApproval

pytest.importorskip("aiohttp")
ARGUMENTS = {"amount": 500, "to": "bob", "test_only": True}


@pytest.fixture(autouse=True)
def _no_allowlist(monkeypatch):
    monkeypatch.delenv("WEBHOOK_APPROVERS", raising=False)


class _Webhook(WebhookApproval):
    """Answers without a network, at once or when it is asked for the status."""

    def __init__(self, answer, polled=False, **options):
        super().__init__(webhook_url="https://example.com/approve", poll_interval=0.01, timeout=1, **options)
        self.answer, self.polled = answer, polled

    async def _http_request(self, method, url, payload=None, session=None):
        return {} if method == "POST" and self.polled else self.answer


def _ask(answer, polled=False, **options):
    request = ApprovalRequest(tool_name="pay", arguments=dict(ARGUMENTS), risk_level="high")
    return asyncio.run(_Webhook(answer, polled, **options).request_approval(request))


@pytest.mark.parametrize("entry", ["execute_tool", "execute_tool_async"])
@pytest.mark.parametrize("answer, polled", [
    ({"approved": True}, False), ({"approved": True}, True), ({"status": "approved"}, True)])
@pytest.mark.parametrize("edits, expected", [
    ({"modified_args": {"amount": 5}}, (5, "bob", True)),
    ({"removed_args": ["test_only"]}, (500, "bob", False)),
    ({"modified_args": {"amount": 5}, "removed_args": ["test_only"]}, (5, "bob", False)),
    ({"modified_args": None, "removed_args": None}, (500, "bob", True)),
    ({"modified_args": {}, "removed_args": []}, (500, "bob", True)),
], ids=["change", "removal", "both", "null", "empty"])
def test_the_tool_runs_with_the_answer(entry, answer, polled, edits, expected):
    paid = []

    def pay(amount: int, to: str, test_only: bool = False) -> str:
        """Pay."""
        paid.append((amount, to, test_only))
        return "paid"

    agent = Agent(name="a", instructions="hi", llm="gpt-4o-mini", tools=[pay],
                  approval=ApprovalConfig(backend=_Webhook({**answer, **edits}, polled), all_tools=True))
    result = getattr(agent, entry)("pay", dict(ARGUMENTS))
    if asyncio.iscoroutine(result):
        asyncio.run(result)
    assert paid == [expected]


@pytest.mark.parametrize("polled", [False, True])
@pytest.mark.parametrize("edits, reason", [
    ({"modified_args": ["amount", 5]}, "modified_args must be an object"),
    ({"modified_args": "amount=5"}, "modified_args must be an object"),
    ({"modified_args": False}, "modified_args must be an object"),
    ({"removed_args": "test_only"}, "removed_args must be a list"),
    ({"removed_args": [1]}, "removed_args must be a list"),
    ({"modified_args": {"amount": 5}, "removed_args": ["amount"]}, "both modified and removed"),
])
def test_an_unreadable_edit_refuses_the_call(edits, reason, polled):
    decision = _ask({"approved": True, "reason": "ok", **edits}, polled)
    assert decision.approved is False
    assert reason in decision.reason


@pytest.mark.parametrize("polled", [False, True])
def test_an_edit_with_a_refusal_has_no_effect(polled):
    decision = _ask({"approved": False, "reason": "no", "modified_args": {"amount": 5}}, polled)
    assert (decision.approved, decision.reason, decision.modified_args) == (False, "no", {})


def test_an_edit_of_an_unknown_approver_is_dropped():
    answer = {"approved": True, "approver": "eve", "modified_args": {"amount": 5}}
    decision = _ask(answer, allowed_approvers=["bob"])
    assert decision.approved is False and decision.modified_args == {}
