"""Approval gates must require an explicit approval, not truthiness.

``bool("false")`` is True, so a reviewer denial encoded as a string used to
authorise the gated tool. These tests lock the fail-closed coercion.
"""

import asyncio
from types import SimpleNamespace

import pytest

from praisonaiagents.approval import ApprovalDecision, ApprovalRequest
from praisonaiagents.approval.backends import CallbackBackend
from praisonaiagents.approval.registry import ApprovalRegistry
from praisonaiagents.approval.utils import explicit_approval, explicit_flag


def test_explicit_approval_rejects_denial_strings():
    assert explicit_approval(True) is True
    assert explicit_approval("true") is True
    assert explicit_approval("YES") is True
    assert explicit_approval(False) is False
    assert explicit_approval("false") is False
    assert explicit_approval("no") is False
    assert explicit_approval("0") is False
    assert explicit_approval("") is False
    assert explicit_approval(None) is False
    assert explicit_approval("maybe") is False
    assert explicit_approval(object()) is False


def test_explicit_flag_keeps_default_for_unknown_values():
    assert explicit_flag("false", True) is False
    assert explicit_flag("true", False) is True
    assert explicit_flag(None, True) is True
    assert explicit_flag("maybe", True) is True


def test_approval_decision_coerces_string_denial():
    decision = ApprovalDecision(approved="false", reason="reviewer denied")
    assert decision.approved is False


def test_callback_backend_denies_string_false():
    backend = CallbackBackend(lambda *args: "false")
    request = ApprovalRequest(tool_name="deploy", arguments={}, risk_level="high")
    decision = backend.request_approval_sync(request)
    assert decision.approved is False


def test_callback_backend_awaits_async_denial():
    async def deny(*args):
        return False

    backend = CallbackBackend(deny)
    request = ApprovalRequest(tool_name="deploy", arguments={}, risk_level="high")
    decision = backend.request_approval_sync(request)
    assert decision.approved is False


@pytest.mark.parametrize("is_async", [False, True])
def test_registry_needs_explicit_approval_from_custom_decision_object(is_async, monkeypatch):
    """A backend may return its own decision object, which is never coerced."""
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    asked = []

    class Backend:
        async def request_approval(self, request):
            asked.append(request.tool_name)
            return SimpleNamespace(approved="false", scope="session", reason="")

    registry = ApprovalRegistry()
    registry.set_backend(Backend())
    if is_async:
        asyncio.run(registry.approve_async("ops", "deploy", {}, force=True))
    else:
        registry.approve_sync("ops", "deploy", {}, force=True)
    assert asked == ["deploy"]
    assert not registry.is_already_approved("deploy", {}, "ops")
    assert not registry._is_session_scoped("ops", "deploy", {})
