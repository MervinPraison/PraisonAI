"""A backend with ``reuse_answers = False`` is asked about every call of a decorated tool."""

import asyncio
import contextvars

import pytest

from praisonaiagents.approval import get_approval_registry, require_approval
from praisonaiagents.approval.protocols import ApprovalDecision


class _Backend:
    def __init__(self, reuse):
        self.reuse_answers = reuse
        self.asked = 0

    async def request_approval(self, request):
        self.asked += 1
        return ApprovalDecision(approved=True)


@require_approval("high")
def _sync_tool(name):
    return name


@require_approval("high")
async def _async_tool(name):
    return name


@pytest.mark.parametrize("reuse, asked", [(False, 2), (True, 1)])
@pytest.mark.parametrize("call", [_sync_tool, lambda n: asyncio.run(_twice(n))], ids=["sync", "async"])
def test_two_identical_calls(monkeypatch, call, reuse, asked):
    backend, registry = _Backend(reuse), get_approval_registry()
    monkeypatch.setattr(registry, "_global_backend", backend)
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)

    def run():
        if call is _sync_tool:
            assert [call("a"), call("a")] == ["a", "a"]
        else:
            assert call("a") == ["a", "a"]

    contextvars.copy_context().run(run)
    assert backend.asked == asked


async def _twice(name):
    return [await _async_tool(name), await _async_tool(name)]
