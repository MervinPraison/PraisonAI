"""The background approval flow must run a tool with the arguments the approver edited.

`check_pending_approvals()` ran the tool with the arguments stored at submission and
ignored `ApprovalDecision.modified_args`, while the chat loop applies them.
"""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision

CALLS = []


def send_money(to: str, amount: int) -> str:
    """Send money to a recipient."""
    CALLS.append((to, amount))
    return f"sent {amount} to {to}"


class _Backend:
    def __init__(self, decision):
        self._decision = decision

    async def request_approval(self, request):
        return self._decision


async def _run(decision, arguments):
    CALLS.clear()
    agent = Agent(name="approver-test", instructions="test", tools=[send_money])
    agent._approval_backend = _Backend(decision)
    tid = await agent.submit_for_approval("send_money", arguments)
    await asyncio.sleep(0)  # let the approval task finish
    results = await agent.check_pending_approvals()
    return results[tid]


@pytest.mark.asyncio
async def test_modified_args_replace_the_submitted_arguments():
    decision = ApprovalDecision(approved=True, modified_args={"to": "alice", "amount": 5})
    result = await _run(decision, {"to": "mallory", "amount": 5000})
    assert result["status"] == "approved_and_executed"
    assert CALLS == [("alice", 5)]


@pytest.mark.asyncio
async def test_empty_modified_args_keep_the_submitted_arguments():
    result = await _run(ApprovalDecision(approved=True), {"to": "alice", "amount": 5})
    assert result["status"] == "approved_and_executed"
    assert CALLS == [("alice", 5)]
