"""An approver removes an argument by naming it in ``removed_args``, on every path."""
import asyncio
import logging

import pytest

from praisonaiagents import Agent
from praisonaiagents.approval import ApprovalDecision, _call_with_edits, get_approval_registry, require_approval
from praisonaiagents.approval.utils import approved_arguments
from praisonaiagents.tools.tool_proxy import _invoke_with_approval
from praisonaiagents.trace.context_events import _approval_end

TOOL = "purge_for_removal_test"
PATHS = ["execute_tool", "execute_tool_async", "background", "decorator", "positional", "code_mode"]


@pytest.fixture(autouse=True)
def _asks(monkeypatch):
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)


@pytest.fixture
def run(caplog):
    """run(path, asked, **decision): what the tool received, and the warnings about left-out arguments."""
    registry = get_approval_registry()
    before = registry._configured_backend()
    received = []

    def purge_for_removal_test(path: str, recursive: bool = False, *, force: bool = False, **options) -> str:
        """Purge a path."""
        received.append({"path": path, "recursive": recursive, "force": force, **options})
        return "purged"

    def call(path, asked, **decision):
        class Backend:
            async def request_approval(self, request):
                return ApprovalDecision(approved=True, **decision)

        registry.set_backend(Backend())
        agent = Agent(name="cleaner", instructions="x", tools=[purge_for_removal_test])
        agent._approval_backend = Backend()
        if path != "background":
            registry.add_requirement(TOOL, "high")

        async def background():
            await agent.submit_for_approval(TOOL, dict(asked))
            await asyncio.sleep(0)
            await agent.check_pending_approvals()

        with caplog.at_level(logging.WARNING):
            if path == "execute_tool":
                agent.execute_tool(TOOL, dict(asked))
            elif path == "execute_tool_async":
                asyncio.run(agent.execute_tool_async(TOOL, dict(asked)))
            elif path == "background":
                asyncio.run(background())
            elif path == "code_mode":
                _invoke_with_approval(TOOL, purge_for_removal_test, (), dict(asked))
            elif path == "decorator":
                require_approval("high")(purge_for_removal_test)(**asked)
            else:
                rest = dict(asked)
                require_approval("high")(purge_for_removal_test)(rest.pop("path"), rest.pop("recursive"), **rest)
        assert len(received) == 1
        return received[0], [r.getMessage() for r in caplog.records if "left out" in r.getMessage()]

    yield call
    registry.set_backend(before) if before else registry.remove_backend()
    registry.remove_requirement(TOOL)
    registry.clear_approved()


ASKED = {"path": "/a", "recursive": True, "force": True, "depth": 3, "mode": "fast"}


@pytest.mark.parametrize("path", PATHS)
def test_a_removed_argument_does_not_reach_the_tool(run, path):
    received, warnings = run(path, ASKED, removed_args=["recursive", "force", "depth"])
    assert received == {"path": "/a", "recursive": False, "force": False, "mode": "fast"}
    assert warnings == []


@pytest.mark.parametrize("path", PATHS)
def test_an_argument_that_is_only_left_out_stays_and_is_named_once(run, path):
    received, warnings = run(path, ASKED, modified_args={"path": "/b", "mode": "slow"}, removed_args=["force"])
    assert received == {"path": "/b", "recursive": True, "force": False, "depth": 3, "mode": "slow"}
    assert len(warnings) == 1
    assert "['recursive', 'depth']" in warnings[0] and "removed_args" in warnings[0] and TOOL in warnings[0]


@pytest.mark.parametrize("path", PATHS)
def test_no_warning_when_every_argument_is_named(run, path):
    received, warnings = run(path, ASKED, modified_args={**ASKED, "path": "/b"})
    assert received == {**ASKED, "path": "/b"}
    assert warnings == []


@pytest.mark.parametrize("path", PATHS)
def test_an_approver_may_spell_a_name_as_a_model_may(run, path):
    """A tool call ignores capitals and a trailing ``=``; a removal must not be skipped for them."""
    received, warnings = run(path, ASKED, modified_args={"Path": "/b", "mode=": "slow"},
                             removed_args=["Recursive", "force=", "Depth"])
    assert received == {"path": "/b", "recursive": False, "force": False, "mode": "slow"}
    assert warnings == []


@pytest.mark.parametrize("path", PATHS)
def test_a_change_under_other_capitals_replaces_the_value_asked_for(run, path):
    edits = {"Path": "/b", "recursive": False, "force": True, "Depth": 9, "mode": "slow"}
    received, warnings = run(path, ASKED, modified_args=edits)
    assert received == {"path": "/b", "recursive": False, "force": True, "Depth": 9, "mode": "slow"}
    assert warnings == []


@pytest.mark.parametrize("path", ["decorator", "code_mode"])
def test_the_options_of_a_tool_can_be_named_together(run, path):
    """The name of the tool's **options means all of them."""
    received, warnings = run(path, {"path": "/a", "depth": 3}, modified_args={"path": "/b"}, removed_args=["options"])
    assert received == {"path": "/b", "recursive": False, "force": False}
    assert warnings == []


def test_a_removal_covers_each_spelling_of_the_name():
    decision = ApprovalDecision(approved=True, removed_args=["force"])
    assert approved_arguments(decision, {"path": "/a", "force=": True, "Force": True}) == {"path": "/a"}


def test_a_change_keeps_another_argument_whose_name_differs_in_capitals():
    decision = ApprovalDecision(approved=True, modified_args={"x": 3})
    assert approved_arguments(decision, {"X": 1, "x": 2}) == {"X": 1, "x": 3}


@pytest.mark.parametrize("name", ["filepath", "Filepath", "filepath="])
def test_a_session_approval_is_stored_for_the_changed_value_only(name):
    registry, scope = get_approval_registry(), "session-of-a-changed-value"

    class Backend:
        async def request_approval(self, request):
            return ApprovalDecision(approved=True, modified_args={name: "/b"}, scope="session")

    try:
        registry.approve_sync("writer", "write_file", {"filepath": "/a", "content": "x"}, scope_id=scope, backend=Backend())
        assert not registry._is_session_scoped("writer", "write_file", {"filepath": "/a", "content": "x"}, scope)
        assert registry._is_session_scoped("writer", "write_file", {name: "/b", "content": "x"}, scope)
    finally:
        registry.release_scope(scope)


@pytest.mark.parametrize("name", ["force", "Force", "force="])
def test_decision_accepts_one_name_and_refuses_a_contradiction(name):
    assert ApprovalDecision(approved=True).removed_args == []
    assert ApprovalDecision(approved=True, removed_args="force").removed_args == ["force"]
    with pytest.raises(ValueError, match="force"):
        ApprovalDecision(approved=True, modified_args={name: False}, removed_args=["force"])


def test_the_trace_marks_a_removal_as_an_edit():
    class Emitter:
        def approval_decided(self, *args, **fields):
            self.modified = fields["modified"]

    emitter = Emitter()
    _approval_end((emitter, None, None), ApprovalDecision(approved=True, removed_args=["force"]))
    assert emitter.modified is True


@pytest.mark.parametrize("name", ["content", "absent"])
def test_an_approval_that_removes_an_argument_counts_for_one_call(name):
    registry, scope = get_approval_registry(), "session-of-a-removal"

    class Backend:
        async def request_approval(self, request):
            return ApprovalDecision(approved=True, removed_args=[name], scope="session")

    asked = {"filepath": "/a", "content": "x"}
    try:
        registry.approve_sync("writer", "write_file", asked, scope_id=scope, backend=Backend())
        assert not registry._is_session_scoped("writer", "write_file", asked, scope)
        assert not registry._is_session_scoped("writer", "write_file", {"filepath": "/a"}, scope)
    finally:
        registry.release_scope(scope)


@pytest.mark.parametrize("scope", ["once", "session"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("decision", [
    {"removed_args": ["depth"]}, {"removed_args": ["options"]}, {"removed_args": ["recursive"]},
    {"modified_args": {"path": "/b"}, "removed_args": ["depth"]}, {"modified_args": {"depth": 1}},
], ids=["option", "options", "parameter", "both", "changed_option"])
def test_the_call_that_was_changed_is_asked_about_again(is_async, scope, decision):
    """A stored approval covers the call that ran, not the one that the approver changed."""
    registry, before = get_approval_registry(), get_approval_registry()._configured_backend()
    asked, ran = [], []

    class Backend:
        async def request_approval(self, request):
            asked.append(dict(request.arguments))
            return ApprovalDecision(approved=True, scope=scope, **decision)

    def tidy_for_scope_test(path, recursive=False, **options):
        ran.append((path, recursive, options))

    async def tidy_for_scope_test_async(path, recursive=False, **options):
        ran.append((path, recursive, options))

    tool = require_approval("high")(tidy_for_scope_test_async if is_async else tidy_for_scope_test)

    async def twice():
        for _ in range(2):
            await tool("/a", recursive=True, depth=3)

    registry.set_backend(Backend())
    try:
        if is_async:
            asyncio.run(twice())
        else:
            for _ in range(2):
                tool("/a", recursive=True, depth=3)
        assert len(asked) == 2
        assert ran[0] == ran[1] != ("/a", True, {"depth": 3})
    finally:
        registry.set_backend(before) if before else registry.remove_backend()
        registry.remove_requirement(tool.__name__)
        registry._session_scoped_targets.clear()
        registry.clear_approved()


def _echo(path, limit=0, *rest, **options):
    return path, limit, rest, options


@pytest.mark.parametrize("args,kwargs,decision,result", [
    (("/a", 2, 3), {}, {"removed_args": ["limit"]}, ("/a", 0, (3,), {})),
    (("/a", 2, 3), {}, {"removed_args": ["rest"]}, ("/a", 2, (), {})),
    (("/a",), {"Path": 2}, {"modified_args": {"path": "/b"}}, ("/b", 0, (), {"Path": 2})),
    (("/a",), {"Path": 2}, {"modified_args": {"Path": 9}}, ("/a", 0, (), {"Path": 9})),
], ids=["later_positions_stay", "variadic", "parameter_beside_option", "option_beside_parameter"])
def test_the_other_arguments_keep_their_place(args, kwargs, decision, result):
    args, kwargs = _call_with_edits(_echo, args, kwargs, ApprovalDecision(approved=True, **decision), "echo")
    assert _echo(*args, **kwargs) == result


@pytest.mark.parametrize("name", ["X", "X="])
def test_names_that_differ_only_in_capitals_are_changed_one_by_one(name):
    def tool(X=1, x=2):
        return X, x

    args, kwargs = _call_with_edits(tool, (10, 20), {}, ApprovalDecision(approved=True, modified_args={name: 99}), "tool")
    assert tool(*args, **kwargs) == (99, 20)


@pytest.mark.parametrize("args", [("/a",), ("/a", 1, 2)])
def test_a_tool_does_not_run_without_a_required_argument(args):
    args, kwargs = _call_with_edits(_echo, args, {}, ApprovalDecision(approved=True, removed_args=["path"]), "echo")
    with pytest.raises(TypeError, match="path"):
        _echo(*args, **kwargs)


def test_names_to_remove_may_come_in_any_collection():
    for names in ("force", ("force",), {"force"}, (name for name in ["force"])):
        decision = ApprovalDecision(approved=True, removed_args=names)
        assert approved_arguments(decision, {"path": "/a", "force": True}) == {"path": "/a"}
    decision = ApprovalDecision(approved=True)
    decision.removed_args = "force"
    assert approved_arguments(decision, {"path": "/a", "force": True}) == {"path": "/a"}


def test_the_log_names_what_an_answer_missed_but_no_value(caplog):
    decision = ApprovalDecision(approved=True, modified_args={"path": "/b"}, removed_args=["forced"])
    with caplog.at_level(logging.WARNING):
        approved_arguments(decision, {"path": "/a", "body": "plainvalue"}, "tidy")
    assert "body" in caplog.text and "forced" in caplog.text
    assert "plainvalue" not in caplog.text and "/b" not in caplog.text
