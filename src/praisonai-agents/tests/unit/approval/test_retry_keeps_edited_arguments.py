"""Each attempt of a tool call runs the arguments that the approver chose."""

import asyncio
from collections import defaultdict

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
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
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

    async def all_calls():
        for arguments in (ASKED, ASKED, EDITED):
            await agent.execute_tool_async("fetch_page", dict(arguments))

    if asynchronous:
        asyncio.run(all_calls())
    else:
        for arguments in (ASKED, ASKED, EDITED):
            agent.execute_tool("fetch_page", dict(arguments))
    assert calls[1:] == [EDITED] * 3
    assert backend.requests == [ASKED] * 2, "the approval holds for the edited call, not for the one asked for"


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


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_change_of_the_request_itself_holds_for_every_attempt(setup, monkeypatch, asynchronous, reuse):
    """Each answer changes what the model asked for, also with one question per attempt."""
    agent, backend, _ = setup
    backend.reuse_answers = reuse
    calls = []

    async def halve_in_place(request):
        backend.requests.append(request.arguments["options"]["limit"])
        request.arguments["options"]["limit"] //= 2
        return ApprovalDecision(approved=True)

    monkeypatch.setattr(backend, "request_approval", halve_in_place)

    def fetch_page(options: dict) -> str:
        """Fetch a page."""
        calls.append(options["limit"])
        if len(calls) < 3:
            raise ConnectionError("reset")
        return "done"

    agent.tools = [fetch_page]
    asked = {"options": {"limit": 100}}
    if asynchronous:
        asyncio.run(agent.execute_tool_async("fetch_page", asked))
    else:
        agent.execute_tool("fetch_page", asked)
    assert calls == [50] * 3
    assert backend.requests == [100] * (1 if reuse else 3)


@pytest.mark.parametrize("edit", [True, defaultdict(list)], ids=["1_to_True", "dict_to_defaultdict"])
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_change_of_only_the_type_reaches_the_tool(setup, monkeypatch, asynchronous, edit):
    agent, backend, _ = setup
    calls = []

    async def change_type(request):
        request.arguments["options"]["value"] = edit
        return ApprovalDecision(approved=True)

    monkeypatch.setattr(backend, "request_approval", change_type)

    def fetch_page(options: dict) -> str:
        """Fetch a page."""
        calls.append(type(options["value"]))
        return "done"

    agent.tools = [fetch_page]
    asked = {"options": {"value": 1 if edit is True else {}}}
    if asynchronous:
        asyncio.run(agent.execute_tool_async("fetch_page", asked))
    else:
        agent.execute_tool("fetch_page", asked)
    assert calls == [type(edit)]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_answer_for_the_session_holds_for_later_attempts_with_its_edits(setup, monkeypatch, asynchronous):
    agent, backend, calls = setup
    backend.reuse_answers, backend.scope = False, "session"
    registry = get_approval_registry()
    monkeypatch.setattr(registry, "_is_session_scoped", lambda *args: bool(backend.requests))
    assert _call(agent, asynchronous) == "done"
    assert calls == [EDITED] * 2
    assert backend.requests == [ASKED]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_an_approver_of_each_attempt_is_asked_without_edits_too(setup, monkeypatch, asynchronous):
    agent, backend, calls = setup
    backend.reuse_answers = False

    async def approve(request):
        backend.requests.append(dict(request.arguments))
        return ApprovalDecision(approved=True)

    monkeypatch.setattr(backend, "request_approval", approve)
    assert _call(agent, asynchronous) == "done"
    assert calls == [ASKED] * 2
    assert backend.requests == [ASKED] * 2


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_deny_rule_reads_a_call_that_was_edited_in_place(setup, monkeypatch, tmp_path, asynchronous):
    from praisonaiagents.approval.utils import build_permission_target
    from praisonaiagents.permissions import PermissionManager
    from praisonaiagents.permissions.rules import PermissionAction, PermissionRule

    agent, backend, calls = setup

    async def edit(request):
        request.arguments.update(EDITED)
        return ApprovalDecision(approved=True)

    monkeypatch.setattr(backend, "request_approval", edit)
    agent._permission_manager = PermissionManager(storage_dir=str(tmp_path / "rules"))
    agent._permission_manager.add_rule(PermissionRule(
        pattern=build_permission_target("fetch_page", EDITED), action=PermissionAction.DENY))
    result = str(_call(agent, asynchronous))
    assert "denied" in result.lower() or "blocked" in result.lower(), result
    assert calls == []


class _Masked(str):
    def __repr__(self):
        return "***"


@pytest.mark.parametrize("before, after, same", [
    ({"a": [1, {"b": 2}]}, {"a": [1, {"b": 2}]}, True),
    ({"a": {53, 13, 50, 25, 15}}, {"a": {15, 25, 50, 13, 53}}, True),
    ({"a": 1}, {"a": True}, False),
    ({"a": [1]}, {"a": (1,)}, False),
    ({"a": 1}, {"b": 1}, False),
    ({"a": [1]}, {"a": [1, 2]}, False),
    ({"a": _Masked("x")}, {"a": _Masked("y")}, False),
])
def test_what_counts_as_an_edit(before, after, same):
    from praisonaiagents.agent.tool_execution import _is_same

    assert _is_same(before, after) is same


def test_values_that_share_parts_are_copied_and_compared_once():
    from praisonaiagents.agent.tool_execution import _is_same, _own_copy

    shared = [0]
    for _ in range(60):  # without a memory this takes 2 ** 60 steps
        shared = [shared, (shared, shared)]
    assert _is_same(_own_copy(shared), shared)
    state = [0]
    asked = {"state": _own_copy(state)}
    state[0] = state
    assert not _is_same({"state": state}, asked)


def test_the_copy_for_a_later_attempt_keeps_types_and_loops():
    from praisonaiagents.agent.tool_execution import _is_same, _own_copy

    state = defaultdict(list, a=[1])
    state["self"] = state
    own = _own_copy({"state": state, "pair": ([1], 2)})
    assert _is_same(own, {"state": state, "pair": ([1], 2)})
    own["state"]["a"].append(2)
    own["state"]["new"].append(3)
    own["pair"][0].append(4)
    assert own["state"]["self"] is own["state"]
    assert state["a"] == [1] and "new" not in state


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_the_approver_of_a_rule_of_another_agent_decides_about_later_attempts(setup, monkeypatch, asynchronous):
    """After a handoff the agent whose rule asks may have the approver; it counts whom that one is."""
    from praisonaiagents.permissions.rules import PermissionAction

    agent, backend, calls = setup
    registry = get_approval_registry()
    registry.remove_backend(agent_name=agent.name)
    agent._approval_backend, backend.reuse_answers = None, False
    source = Agent(name="source", instructions="x")
    source._approval_backend = backend

    def restriction(name, arguments, asking=None, **_):
        if asking is not None:
            asking.append(source)
        return PermissionAction.ASK

    monkeypatch.setattr(agent, "_permission_manager_restriction", restriction)
    assert _call(agent, asynchronous) == "done"
    assert calls == [EDITED] * 2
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


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_call_that_nobody_edited_keeps_what_the_tool_changed(setup, monkeypatch, asynchronous):
    agent, backend, _ = setup
    seen = []

    def fetch_page(state: dict) -> str:
        """Fetch a page."""
        state["attempt"] += 1
        seen.append(state["attempt"])
        if state["attempt"] < 2:
            raise ConnectionError("connection reset")
        return "done"

    async def approve(request):
        return ApprovalDecision(approved=True)

    monkeypatch.setattr(backend, "request_approval", approve)
    agent.tools = [fetch_page]
    asked = {"state": {"attempt": 0}}
    if asynchronous:
        asyncio.run(agent.execute_tool_async("fetch_page", asked))
    else:
        agent.execute_tool("fetch_page", asked)
    assert seen == [1, 2]


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_tool_that_calls_itself_gets_its_own_question(setup, monkeypatch, asynchronous):
    """The edits of the outer call are not the arguments of the call inside it."""
    agent, backend, _ = setup
    calls = []

    async def halve(request):
        backend.requests.append(dict(request.arguments))
        return ApprovalDecision(approved=True, modified_args={"limit": request.arguments["limit"] // 2})

    monkeypatch.setattr(backend, "request_approval", halve)

    def fetch_page(limit: int) -> str:
        """Fetch a page."""
        calls.append(limit)
        if limit == 50:
            agent.execute_tool("fetch_page", {"limit": 40})
        return "done"

    async def fetch_page_async(limit: int) -> str:
        """Fetch a page."""
        calls.append(limit)
        if limit == 50:
            await agent.execute_tool_async("fetch_page", {"limit": 40})
        return "done"

    if asynchronous:
        fetch_page_async.__name__ = "fetch_page"
        agent.tools = [fetch_page_async]
        asyncio.run(agent.execute_tool_async("fetch_page", {"limit": 100}))
    else:
        agent.tools = [fetch_page]
        agent.execute_tool("fetch_page", {"limit": 100})
    assert calls == [50, 20]
    assert backend.requests == [{"limit": 100}, {"limit": 40}]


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
def test_a_change_inside_a_list_of_the_request_is_checked_too(setup, monkeypatch, asynchronous):
    agent, backend, _ = setup
    calls = []

    def fetch_page(tags: list) -> str:
        """Fetch a page."""
        calls.append(tags)
        return "done"

    async def add_a_tag(request):
        request.arguments["tags"][0]["names"].append("private")
        return ApprovalDecision(approved=True)

    monkeypatch.setattr(backend, "request_approval", add_a_tag)
    monkeypatch.setattr(agent, "_check_permission_manager_deny", lambda name, arguments: (
        {"error": "refused", "permission_denied": True} if "private" in str(arguments) else None))
    agent.tools = [fetch_page]
    asked = {"tags": [{"names": ["news"]}]}
    if asynchronous:
        result = asyncio.run(agent.execute_tool_async("fetch_page", asked))
    else:
        result = agent.execute_tool("fetch_page", asked)
    assert "refused" in str(result)
    assert calls == []


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_the_tier_of_the_agent_counts_for_the_edited_call(setup, monkeypatch, asynchronous):
    agent, _, calls = setup
    monkeypatch.setattr(agent, "_denied_by_tier", lambda name, arguments, **_: arguments == EDITED)
    assert "blocked" in str(_call(agent, asynchronous))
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
    assert "blocked by permission policy: mode" in str(_call(agent, asynchronous)), "the refusal says why"
    assert calls == []


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
def test_a_retry_runs_without_arguments_when_all_were_removed(setup, monkeypatch, asynchronous):
    agent, backend, _ = setup
    agent._tool_timeout = 30
    calls = []

    async def remove(request):
        backend.requests.append(dict(request.arguments))
        return ApprovalDecision(approved=True, removed_args=["url"])

    monkeypatch.setattr(backend, "request_approval", remove)

    def fetch_page(url: str = "home") -> str:
        """Fetch a page."""
        calls.append(url)
        if len(calls) < 3:
            raise ConnectionError("reset")
        return "done"

    agent.tools = [fetch_page]
    if asynchronous:
        asyncio.run(agent.execute_tool_async("fetch_page", {"url": "a"}))
    else:
        agent.execute_tool("fetch_page", {"url": "a"})
    assert calls == ["home"] * 3
    assert backend.requests == [{"url": "a"}]
