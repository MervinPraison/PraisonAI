"""An approver's or a policy's change reaches the right parameter, however the call was written."""
import asyncio
import functools

import pytest

from praisonaiagents.approval import ApprovalDecision, _call_with_edits, get_approval_registry, require_approval
from praisonaiagents.tools.tool_proxy import _invoke_with_approval


def _echo(a, b=0, *rest, **options):
    return a, b, rest, options


def _rest_only(a=0, *rest):
    return a, rest


def _positional_only(a, /, b=0):
    return a, b


@functools.wraps(_positional_only)
def _names_only(**kwargs):
    return kwargs


def _options(**kwargs):
    return kwargs


class _Page:
    def fetch(self, limit, url="a"):
        return limit, url


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("func,args,kwargs,edits,result", [
    (_echo, (1, 2), {}, {"b": 5}, (1, 5, (), {})),
    (_echo, (1,), {}, {"a": 4, "b": 5}, (4, 5, (), {})),
    (_echo, (1, 2, 3), {"x": 1}, {"a": 4, "x": 9, "y": 8}, (4, 2, (3,), {"x": 9, "y": 8})),
    (_echo, (1, 0), {"x": 1}, {"options": {"x": 9}}, (1, 0, (), {"x": 9})),
    (_echo, (1, 2, 3), {}, {}, (1, 2, (3,), {})),
    (_positional_only, (1,), {"b": 2}, {"a": 4}, (4, 2)),
    (_Page.fetch, (_Page(), 5000), {}, {"limit": 5}, (5, "a")),
    (_names_only, (), {"b": 1}, {"b": 5}, {"b": 5}),
    (_echo, (1,), {}, {"rest": [9]}, (1, 0, (9,), {})),
], ids=["positional", "default", "variadic", "options", "unchanged", "positional_only", "method", "names_only", "new_variadic"])
def test_an_approver_may_change_a_positional_argument(monkeypatch, func, args, kwargs, edits, result, is_async):
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)

    async def as_coroutine(*a, **k):
        return func(*a, **k)

    class Backend:
        asked = 0

        async def request_approval(self, request):
            Backend.asked += 1
            return ApprovalDecision(approved=True, modified_args=dict(edits))

    registry = get_approval_registry()
    before = registry._configured_backend()
    registry.set_backend(Backend())
    name = func.__name__
    tool = require_approval("high")(functools.wraps(func)(as_coroutine) if is_async else func)

    def call(*a, **k):
        return asyncio.run(tool(*a, **k)) if is_async else tool(*a, **k)

    try:
        assert call(*args, **kwargs) == result
        assert Backend.asked == 1
        if func is _echo and not is_async:  # the approval is stored for the call that ran
            assert call(*result[:2], *result[2], **result[3]) == result
            assert Backend.asked == 1
    finally:
        registry.set_backend(before) if before else registry.remove_backend()
        registry.remove_requirement(name)
        registry.clear_approved()


@pytest.mark.parametrize("args,kwargs", [((1, 2, 3), {"x": 1, "y": 2}), ((), {"a": 1, "b": 2, "x": 1, "y": 2})],
                         ids=["positional", "named"])
@pytest.mark.parametrize("editor", ["approver", "policy"])
def test_code_mode_keeps_the_other_arguments_as_they_were_given(monkeypatch, editor, args, kwargs):
    """Extra positional arguments stay positional, and options stay options."""
    async def answer(name, arguments):
        return ApprovalDecision(approved=True, modified_args={"b": 5} if editor == "approver" else {})

    def policy(name, arguments):
        return None, {**arguments, "b": 5} if editor == "policy" else arguments

    monkeypatch.setattr("praisonaiagents.approval.request_approval", answer)
    monkeypatch.setattr("praisonaiagents.approval.is_approval_required", lambda name: True)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    assert _invoke_with_approval("_echo", _echo, args, kwargs, policy) == (1, 5, args[2:], {"x": 1, "y": 2})


def _code(monkeypatch, tool, args, kwargs, edits, policy):
    async def answer(name, arguments):
        return ApprovalDecision(approved=True, modified_args=edits)

    monkeypatch.setattr("praisonaiagents.approval.request_approval", answer)
    monkeypatch.setattr("praisonaiagents.approval.is_approval_required", lambda name: True)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    return _invoke_with_approval(tool.__name__, tool, args, kwargs, policy)


def test_code_mode_policy_reads_the_approvers_arguments(monkeypatch):
    def policy(name, arguments):
        return ("no" if arguments["b"] == 5 else None), arguments

    with pytest.raises(PermissionError):
        _code(monkeypatch, _echo, (1, 2), {}, {"b": 5}, policy)


def test_code_mode_policy_may_change_the_approvers_arguments(monkeypatch):
    def policy(name, arguments):
        return None, {**arguments, "b": min(arguments["b"], 3)}

    assert _code(monkeypatch, _echo, (1, 2, 9), {"x": 1}, {"b": 5}, policy) == (1, 3, (9,), {"x": 1})


@pytest.mark.parametrize("edits,policy_y,result", [
    ({}, 9, {"kwargs": {"x": 1}, "y": 9}), ({"kwargs": 7}, 1, {"kwargs": 7, "y": 1})], ids=["policy", "approver"])
def test_code_mode_reads_an_option_by_its_own_name(monkeypatch, edits, policy_y, result):
    def policy(name, arguments):
        return None, {**arguments, "y": policy_y}

    assert _code(monkeypatch, _options, (), {"kwargs": {"x": 1}, "y": 1}, edits, policy) == result


@pytest.mark.parametrize("edit", [7, {"z": 1}])
def test_code_mode_adds_an_option_with_the_name_of_the_options(monkeypatch, edit):
    result = _code(monkeypatch, _options, (), {"x": 1}, {"kwargs": edit}, None)
    assert result == {"x": 1, "kwargs": edit}


@pytest.mark.parametrize("edits,policy_a,result", [
    ({}, 1, (1, 0, (), {"rest": [9]})), ({"rest": [8]}, 0, (0, 0, (), {"rest": [8]}))], ids=["policy", "approver"])
def test_code_mode_keeps_an_option_with_the_name_of_the_extra_arguments(monkeypatch, edits, policy_a, result):
    def policy(name, arguments):
        return None, {**arguments, "a": policy_a}

    assert _code(monkeypatch, _echo, (0,), {"rest": [9]}, edits, policy) == result


def test_code_mode_changes_the_value_that_the_approver_was_shown(monkeypatch):
    """The extra arguments are shown, not the option of the same name."""
    assert _code(monkeypatch, _echo, (1, 2, 3), {"rest": [9]}, {"rest": [8]}, None) == (1, 2, (8,), {"rest": [9]})


@pytest.mark.parametrize("editor", ["approver", "policy"])
def test_code_mode_adds_extra_arguments_to_a_tool_without_options(monkeypatch, editor):
    def policy(name, arguments):
        return None, {**arguments, "rest": [8]} if editor == "policy" else arguments

    edits = {"rest": [8]} if editor == "approver" else {}
    assert _code(monkeypatch, _rest_only, (1,), {}, edits, policy) == (1, (8,))


@pytest.mark.parametrize("edits", [{}, {"b": 5}], ids=["before", "after"])
def test_code_mode_follows_a_policy_that_changes_only_a_type(monkeypatch, edits):
    def policy(name, arguments):
        return None, {**arguments, "a": bool(arguments["a"])}

    assert _code(monkeypatch, _echo, (1,), {}, edits, policy)[0] is True


@pytest.mark.parametrize("args,kwargs,call", [((), {"a": 1}, ((), {"a": 2})), ((7,), {"a": 1}, ((7,), {"a": 2}))])
def test_a_tool_without_a_signature_gets_the_change_by_name(args, kwargs, call):
    decision = ApprovalDecision(approved=True, modified_args={"a": 2})
    assert _call_with_edits(dict, args, kwargs, decision, "dict") == call
