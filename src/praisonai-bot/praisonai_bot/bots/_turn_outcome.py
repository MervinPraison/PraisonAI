"""What became of an agent turn: an answer, or the error of a model call that failed."""

from __future__ import annotations

import asyncio
import concurrent.futures
from contextlib import contextmanager, suppress
from typing import Any, Iterator, Optional


class TurnTimeout(asyncio.TimeoutError):
    """The turn itself timed out. Python before 3.12 copies a plain TimeoutError between threads."""


@contextmanager
def recorded_turn() -> Iterator[Optional[list]]:
    """Yield the core's record of the turns in this block, or None with an older core.

    An error that leaves the block remembers whether a tool ran (see ``may_repeat``).
    """
    try:
        from praisonaiagents.agent.chat_mixin import raise_if_cut, record_turns, turn_error  # noqa: F401
    except ImportError:
        yield None
        return
    with record_turns() as turns:
        try:
            yield turns
        except Exception as exc:
            used_tools = any(t["tools"] for t in turns)
            if type(exc) in (asyncio.TimeoutError, concurrent.futures.TimeoutError):
                timeout = TurnTimeout(*exc.args)
                timeout._turn_used_tools = used_tools
                raise timeout from exc
            with suppress(AttributeError):  # an error that is frozen
                exc._turn_used_tools = used_tools
            raise


@contextmanager
def in_session(session_id: Optional[str]) -> Iterator[None]:
    """Name the session of the turn in this block, for a tool's ``state.session_id``."""
    from praisonaiagents.session.context import clear_session_context, set_session_context

    token = set_session_context(session_id=session_id or "")
    try:
        yield
    finally:
        clear_session_context(token)


def answer_or_raise(turns: Optional[list], agent: Any, result: Any) -> Any:
    """Return ``result``, or raise if the turn was cut or its model call failed.

    A core agent returns ``None`` for a failed call, a room of agents ``""``, and an
    autonomous run a result with the reason "error".
    ``_last_error`` may be that of another run: it is asked only without a record.
    """
    if turns is not None:
        from praisonaiagents.agent.chat_mixin import raise_if_cut, turn_error

        result = raise_if_cut(turns, agent, result)
        # Of the agent itself, or of the one that a wrapper asked.
        error = turn_error(turns, agent if any(t["agent"] is agent for t in turns) else None)
    else:
        error = getattr(agent, "_last_error", None)
    failed = result is None or (turns is not None and (
        result == "" or getattr(result, "completion_reason", None) == "error"))
    if failed and isinstance(error, Exception):
        raise error
    return result


def may_repeat(exc: BaseException) -> bool:
    """Whether the message may be sent again: no tool of the failed turn is known to have run."""
    return not (isinstance(exc, InterruptedError) or getattr(exc, "_turn_used_tools", False))
