"""Canonical agent dispatch logic for schedulers."""

from __future__ import annotations

import asyncio
import inspect
from typing import Any, Dict, Sequence


def _finished(agent: Any, result: Any, turns: Sequence[Dict[str, Any]]) -> Any:
    """Return ``result``, or raise if it reports a run that has neither success nor an answer.

    ``InterruptedError`` is never retried: such a run may have used its tools or spent its limit.
    ``turns`` is the record of this run; ``_last_error`` may be that of an overlapping one.
    """
    if result is None:  # what an agent returns when its model request failed
        from praisonaiagents.agent.chat_mixin import turn_error

        failed = turn_error(turns, agent) if turns else getattr(agent, "_last_error", None)
        if isinstance(failed, Exception):
            raise failed
    reason = getattr(result, "completion_reason", None)
    if reason is None or getattr(result, "success", None) is not False:
        return result  # an answer; a structured one can have a field "success" of its own
    output = getattr(result, "output", None)
    if output and reason in ("budget_exhausted", "budget_paused"):
        return result  # what the agent had written when its budget ran out
    error = getattr(result, "error", None)
    if reason == "error":
        raise RuntimeError(error or "Autonomous run failed")
    raise InterruptedError(f"Agent run ended early: {error or reason}")


async def adispatch_agent(agent: Any, task: str) -> Any:
    """Dispatch a task to an agent.

    Dispatch priority:

    1. Use ``agent.astart(task)`` if it exists and is an async callable.
    2. Otherwise use ``agent.start(task)`` in a worker thread.
    3. Raise ``AttributeError`` if neither entry point exists.

    This implementation intentionally avoids relying on ``hasattr()`` because
    ``unittest.mock.Mock`` dynamically reports arbitrary attributes as existing,
    which can incorrectly make a synchronous mock appear to implement
    ``astart()``.

    A genuine async entry point is detected purely via
    ``inspect.iscoroutinefunction`` which is true for real ``async def``
    methods and for ``unittest.mock.AsyncMock``. ``astart`` is never called
    speculatively to probe its return value, which would otherwise run the
    agent's side effects twice, mask real errors, and re-materialise a dynamic
    ``astart`` child on an unspecced ``Mock``.

    A turn that a limit or a cancel cut raises ``InterruptedError`` on every
    model route; LiteLLM alone would return a notice.
    """
    from praisonaiagents.agent.chat_mixin import achat_or_raise_if_cut, chat_or_raise_if_cut, record_turns

    # ---------------------------------------------------------------
    # Prefer a genuine async entry point.
    #
    # Only ``inspect.iscoroutinefunction`` is used here: it is True for real
    # ``async def astart`` methods and for ``AsyncMock``, while a synchronous
    # ``Mock`` (or a dynamically materialised child mock) is correctly rejected
    # and routed to the synchronous fallback below.
    # ---------------------------------------------------------------
    astart = getattr(agent, "astart", None)

    if inspect.iscoroutinefunction(astart):
        with record_turns() as turns:
            result = await achat_or_raise_if_cut(agent, task, _method="astart")
        return _finished(agent, result, turns)

    # ---------------------------------------------------------------
    # Fall back to synchronous execution.
    # ---------------------------------------------------------------
    start = getattr(agent, "start", None)

    if callable(start):
        with record_turns() as turns:
            result = await asyncio.to_thread(chat_or_raise_if_cut, agent, task, _method="start")
        return _finished(agent, result, turns)

    raise AttributeError(
        f"{type(agent).__name__} must expose either an async 'astart(task)' "
        "or a sync 'start(task)' method."
    )