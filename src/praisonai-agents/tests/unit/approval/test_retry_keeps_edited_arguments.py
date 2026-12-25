"""Each attempt of a tool call runs the arguments that the approver chose."""

import asyncio

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision, get_approval_registry
from praisonaiagents.config import ToolConfig
from praisonaiagents.tools.retry import RetryPolicy

ASKED, EDITED = {"url": "a", "limit": 5000}, {"url": "b", "limit": 5}


class _Backend:
    """Approves each request, with edited arguments unless they were edited already."""

    def __init__(self, scope):
        self.scope, self.requests = scope, []

    async def request_approval(self, request):
        self.requests.append(dict(request.arguments))
        edits = {} if request.arguments == EDITED else dict(EDITED)
        return ApprovalDecision(approved=True, modified_args=edits, scope=self.scope)


@pytest.fixture(params=["agent", "registry"])
def setup(request, monkeypatch):
    """(agent, backend, tool runs); the approver is the agent's own backend, or the registry's."""
    calls, backend = [], _Backend("once")
    monkeypatch.setattr("praisonaiagents.agent.retry_utils.jittered_backoff", lambda *a, **k: 0.001)

    def fetch_page(url: str, limit: int) -> str:
        """Fetch a page."""
        calls.append({"url": url, "limit": limit})
        if len(calls) < 2:
            raise ConnectionError("connection reset")
        return "done"

    agent = Agent(name=f"reader-{request.param}", instructions="x", tools=[fetch_page],
                  tool_config=ToolConfig(retry_policy=RetryPolicy(max_attempts=3, initial_delay_ms=1)))
    registry = get_approval_registry()
    registry.add_requirement("fetch_page", "high", agent_name=agent.name)
    if request.param == "agent":
        agent._approval_backend = backend
    else:
        agent._approval_backend = None
        registry.set_backend(backend, agent_name=agent.name)
    yield agent, backend, calls
    registry.remove_requirement("fetch_page", agent_name=agent.name)
    registry.remove_backend(agent_name=agent.name)


def _call(agent, asynchronous):
    if asynchronous:
        return asyncio.run(agent.execute_tool_async("fetch_page", dict(ASKED)))
    return agent.execute_tool("fetch_page", dict(ASKED))


@pytest.mark.parametrize("timeout", [None, 30], ids=["no_timeout", "timeout"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_each_attempt_runs_the_edited_arguments(setup, asynchronous, timeout):
    agent, backend, calls = setup
    agent._tool_timeout = timeout  # with one, the sync path runs the tool in a worker thread
    assert _call(agent, asynchronous) == "done"
    assert calls == [EDITED] * 2
    assert backend.requests == [ASKED], "the approver is asked once per call"


@pytest.mark.parametrize("scope", ["once", "session"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_approval_is_stored_for_the_edited_call(setup, asynchronous, scope):
    agent, backend, calls = setup
    backend.scope = scope
    calls += [None]  # no failures here

    async def twice():
        for _ in range(2):
            await agent.execute_tool_async("fetch_page", dict(ASKED))

    if asynchronous:
        asyncio.run(twice())
    else:
        for _ in range(2):
            _call(agent, False)
    assert calls[1:] == [EDITED] * 2


@pytest.mark.parametrize("timeout", [None, 30], ids=["no_timeout", "timeout"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_answer_covers_every_retry_of_the_call(setup, monkeypatch, asynchronous, timeout):
    """An edit that depends on the value asked for is applied once, however often the tool is tried."""
    agent, backend, _ = setup
    agent._tool_timeout = timeout
    calls = []

    async def halve(request):
        backend.requests.append(dict(request.arguments))
        edited = {**request.arguments, "limit": request.arguments["limit"] // 2}
        return ApprovalDecision(approved=True, modified_args=edited)

    monkeypatch.setattr(backend, "request_approval", halve)

    def fetch_page(url: str, limit: int) -> str:
        """Fetch a page."""
        calls.append((url, limit))
        if len(calls) < 3:
            raise ConnectionError("reset")
        return "done"

    agent.tools = [fetch_page]
    assert _call(agent, asynchronous).startswith("done")
    assert calls == [("a", 2500)] * 3
    assert backend.requests == [ASKED]


@pytest.mark.parametrize("setup", ["registry"], indirect=True)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_approver_of_each_attempt_edits_what_the_model_asked_for(setup, monkeypatch, asynchronous):
    """With ``reuse_answers = False`` each attempt asks again, so an edit is not applied to an edit."""
    agent, backend, calls = setup
    backend.reuse_answers = False

    async def halve(request):
        backend.requests.append(dict(request.arguments))
        edited = {**request.arguments, "limit": request.arguments["limit"] // 2}
        return ApprovalDecision(approved=True, modified_args=edited)

    monkeypatch.setattr(backend, "request_approval", halve)
    assert _call(agent, asynchronous) == "done"
    assert calls == [{"url": "a", "limit": 2500}] * 2
    assert backend.requests == [ASKED] * 2


@pytest.mark.parametrize("setup", ["registry"], indirect=True)
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_the_default_prompt_of_an_agent_leaves_the_question_to_the_registry(setup, monkeypatch, asynchronous):
    """An agent on a terminal has a prompt of its own, which steps aside for a configured approver."""
    from praisonaiagents.approval import ConsoleBackend

    agent, backend, calls = setup
    agent._approval_backend = ConsoleBackend()
    agent._approval_backend.attached_by_default = True
    monkeypatch.setattr(agent, "_user_rules_allow", lambda *args: True)
    backend.reuse_answers = False

    async def halve(request):
        backend.requests.append(dict(request.arguments))
        return ApprovalDecision(approved=True, modified_args={**request.arguments, "limit": request.arguments["limit"] // 2})

    monkeypatch.setattr(backend, "request_approval", halve)
    assert _call(agent, asynchronous) == "done"
    assert calls == [{"url": "a", "limit": 2500}] * 2


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_tool_that_changes_its_arguments_does_not_change_the_next_attempt(setup, monkeypatch, asynchronous):
    agent, backend, _ = setup
    calls = []

    def fetch_page(url: str, limit: int, tags: list) -> str:
        """Fetch a page."""
        calls.append(list(tags))
        tags.append("x")
        if len(calls) < 3:
            raise ConnectionError("reset")
        return "done"

    async def edit(request):
        return ApprovalDecision(approved=True, modified_args={**EDITED, "tags": ["t"]}, scope="session")

    monkeypatch.setattr(backend, "request_approval", edit)
    agent.tools = [fetch_page]
    asked = {**ASKED, "tags": []}
    if asynchronous:
        asyncio.run(agent.execute_tool_async("fetch_page", asked))
    else:
        agent.execute_tool("fetch_page", asked)
    assert calls == [["t"]] * 3


@pytest.mark.parametrize("in_place", [False, True], ids=["modified_args", "request"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_the_edited_call_is_checked_before_its_first_attempt(setup, monkeypatch, asynchronous, in_place):
    """The rules read what will run, however the approver hands the change over."""
    agent, backend, calls = setup
    monkeypatch.setattr(agent, "_check_permission_manager_deny", lambda name, arguments: (
        {"error": "refused", "permission_denied": True} if arguments == EDITED else None))

    async def edit(request):
        if in_place:
            request.arguments.update(EDITED)
            return ApprovalDecision(approved=True)
        return ApprovalDecision(approved=True, modified_args=dict(EDITED))

    monkeypatch.setattr(backend, "request_approval", edit)
    assert "refused" in str(_call(agent, asynchronous))
    assert calls == []


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_the_mode_of_the_agent_counts_for_the_edited_call(setup, monkeypatch, asynchronous):
    agent, _, calls = setup
    decide = agent._resolve_permission_mode_decision

    def mode(name, is_async=False, arguments=None):
        if arguments == EDITED:
            return ApprovalDecision(approved=False, reason="mode")
        return decide(name, is_async=is_async, arguments=arguments)

    monkeypatch.setattr(agent, "_resolve_permission_mode_decision", mode)
    assert "blocked" in str(_call(agent, asynchronous))
    assert calls == []
