"""What became of an agent turn: an answer, or the error of a model call that failed."""

from __future__ import annotations

from contextlib import contextmanager, suppress
from typing import Any, Iterator, Optional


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
            with suppress(AttributeError):  # an error that is frozen
                exc._turn_used_tools = any(t["tools"] for t in turns)
            raise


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
