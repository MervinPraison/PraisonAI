"""An approver may answer with only the arguments that changed, on every path."""
import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision, get_approval_registry, require_approval
from praisonaiagents.tools.tool_proxy import _invoke_with_approval

ASKED = {"url": "a", "limit": 5000}


@pytest.fixture(autouse=True)
def _asks(monkeypatch):
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)


@pytest.fixture(params=[{"limit": 5}, {"url": "b", "limit": 5}], ids=["partial", "full"])
def approver(request):
    class Backend:
        edits = request.param

        async def request_approval(self, asked):
            return ApprovalDecision(approved=True, modified_args=dict(self.edits))

    registry = get_approval_registry()
    before = registry._configured_backend()
    registry.set_backend(Backend())
    yield Backend()
    registry.set_backend(before) if before else registry.remove_backend()


def _tool(calls):
    def fetch_partly(url: str, limit: int) -> str:
        """Fetch a page."""
        calls.append({"url": url, "limit": limit})
        return "done"
    return fetch_partly


@pytest.mark.parametrize("path", ["execute_tool", "execute_tool_async", "background", "decorator", "code_mode"])
def test_arguments_the_approver_left_out_are_kept(approver, path):
    calls = []
    tool = _tool(calls)
    registry = get_approval_registry()
    agent = Agent(name="reader", instructions="x", tools=[tool])
    agent._approval_backend = approver
    registry.add_requirement("fetch_partly", "high")

    async def background():
        await agent.submit_for_approval("fetch_partly", dict(ASKED))
        await asyncio.sleep(0)
        await agent.check_pending_approvals()

    try:
        if path == "execute_tool":
            agent.execute_tool("fetch_partly", dict(ASKED))
        elif path == "execute_tool_async":
            asyncio.run(agent.execute_tool_async("fetch_partly", dict(ASKED)))
        elif path == "background":
            asyncio.run(background())
        elif path == "code_mode":
            _invoke_with_approval("fetch_partly", tool, (), dict(ASKED))
        else:
            require_approval("high")(tool)(**ASKED)
        final = {**ASKED, **approver.edits}
        assert calls == [final]
        scope = agent._approval_scope_id
        if path == "execute_tool":  # the approval is stored for the call that ran
            assert registry.is_already_approved("fetch_partly", final, scope_id=scope)
            assert not registry.is_already_approved("fetch_partly", ASKED, scope_id=scope)
    finally:
        registry.remove_requirement("fetch_partly")
        registry.clear_approved()


@pytest.mark.parametrize("path", ["execute_tool", "execute_tool_async", "background"])
@pytest.mark.parametrize("other_name", ["limit=", "Limit"])
def test_the_approvers_value_is_the_one_that_runs(approver, monkeypatch, path, other_name):
    """The approver's names are read as the model's are; the value the model gave does not come back."""
    calls, edits = [], dict(approver.edits)
    monkeypatch.setattr(type(approver), "edits", {(other_name if k == "limit" else k): v for k, v in edits.items()})
    agent = Agent(name="reader", instructions="x", tools=[_tool(calls)])
    agent._approval_backend = approver
    registry = get_approval_registry()
    registry.add_requirement("fetch_partly", "high")

    async def background():
        await agent.submit_for_approval("fetch_partly", dict(ASKED))
        await asyncio.sleep(0)
        await agent.check_pending_approvals()

    try:
        if path == "execute_tool":
            agent.execute_tool("fetch_partly", dict(ASKED))
        elif path == "execute_tool_async":
            asyncio.run(agent.execute_tool_async("fetch_partly", dict(ASKED)))
        else:
            asyncio.run(background())
        assert calls == [{**ASKED, **edits}]
    finally:
        registry.remove_requirement("fetch_partly")
        registry.clear_approved()
