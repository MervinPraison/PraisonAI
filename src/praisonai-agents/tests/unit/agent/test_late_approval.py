"""A tool that is approved after its time limit has ended does not run."""
import threading
import time

import pytest
from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision, require_approval
from praisonaiagents.config.feature_configs import ToolConfig


@pytest.fixture(autouse=True)
def _own_home(monkeypatch, tmp_path):
    """No settings of the developer. Not imported: that module needs litellm."""
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


class Approver:
    """Says yes, once ``answer`` is set."""

    def __init__(self):
        self.answer, self.done = threading.Event(), threading.Event()
        self.asked = 0

    def request_approval_sync(self, request):
        self.asked += 1
        self.answer.wait(20)
        self.done.set()
        return ApprovalDecision(approved=True)

    async def request_approval(self, request):
        return self.request_approval_sync(request)


def make(approver, timeout):
    runs = []

    @require_approval(risk_level="high")
    def pay_late_test(amount: int) -> str:
        """Pay an amount."""
        runs.append(amount)
        return "paid"

    agent = Agent(name="a", instructions="x", llm="gpt-4o-mini", output="silent",
                  tools=[pay_late_test], approval=approver, tool_config=ToolConfig(timeout=timeout))
    return agent, runs


def test_a_late_yes_does_not_start_the_tool():
    approver = Approver()
    agent, runs = make(approver, timeout=0.3)
    result = agent.execute_tool("pay_late_test", {"amount": 5})
    assert result["timeout"] is True
    approver.answer.set()
    assert approver.done.wait(5)
    time.sleep(0.5)
    assert runs == []


def test_a_yes_in_time_starts_it_once():
    approver = Approver()
    approver.answer.set()
    agent, runs = make(approver, timeout=10)
    assert agent.execute_tool("pay_late_test", {"amount": 5}) == "paid"
    assert runs == [5]


def test_a_new_call_after_a_late_yes_is_asked_again_and_runs():
    approver = Approver()
    agent, runs = make(approver, timeout=0.3)
    agent.execute_tool("pay_late_test", {"amount": 5})
    approver.answer.set()
    assert approver.done.wait(5)
    time.sleep(0.5)
    assert agent.execute_tool("pay_late_test", {"amount": 5}) == "paid"
    assert runs == [5]
    assert approver.asked == 2  # the late yes was not kept for the second payment
