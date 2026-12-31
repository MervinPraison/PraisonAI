"""Conditional transcript persistence for synchronous agent turns."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any, Callable

from .turn_lock import _bind_turn_id, serial_turn

if TYPE_CHECKING:
    from .agent import Agent


@serial_turn
def chat_with_transcript_filter(
    agent: Agent, message: str, *, should_commit: Callable[[Any], bool], **kwargs: Any,
) -> Any:
    """Run a chat and commit transcript and after-agent memory only if accepted.

    Tools still run and usage is recorded while producing the reply. The filter
    controls whether the resulting turn becomes part of the shared conversation.
    A failed chat's recorded error is raised to the caller before any commit, and
    so is a turn that a limit or a cancel cut.
    """
    from .chat_mixin import _chat_or_raise_if_cut

    agent._init_db_session()
    agent._init_session_store()
    fork = agent._fork_history()
    if agent._is_ephemeral():  # the fork is another object: tell it that nothing is stored
        fork._is_ephemeral = agent._is_ephemeral
    add_result = agent._deferred_result_sink()
    owned = []
    writes = []
    deferred = []
    committed = None
    end_turn = fork._end_turn_tracking
    run_after_agent = fork._after_agent_side_effects
    after_agent = []

    def stage_after_agent(*args, **kwargs):
        after_agent.append(partial(run_after_agent, *args, **kwargs))

    def emit_nudge(prompt):
        return agent._maybe_emit_nudge(
            prompt, tool_calls_count=getattr(fork, "_recent_tool_calls_count", 0),
        )

    def collect_turn(token):
        owned.extend(end_turn(token) or ())

    def defer(write, *args, **kwargs):
        if not fork._is_ephemeral():
            writes.append(partial(write, *args, **kwargs))

    def defer_messages(messages):
        # A filtered prompt becomes visible only when this fork commits.
        if messages and "_staged_at" in messages[0]:
            messages = [{**messages[0], "_staged_at": None}, *messages[1:]]
        defer(agent._persist_messages, messages)

    def append_deferred(*result):
        with agent._auto_save_lock:
            if committed is None:
                deferred.append(result)
            elif committed:
                add_result(*result)

    def checkpoint(result, messages=None, compacted=None, captured=None, compactor=None):
        # Passing a message snapshot keeps the default store's anchoring check
        # in effect. Custom stores can commit through their existing API.
        defer(
            agent._persist_compaction_checkpoint,
            result, list(messages or ()), list(compacted or ()), captured, compactor,
        )

    def finalize(content):
        if content:
            defer(agent._persist_message, "assistant", content)

    def noop(*args, **kwargs):
        return None

    fork._end_turn_tracking = collect_turn
    fork._after_agent_side_effects = stage_after_agent
    fork._maybe_emit_nudge = emit_nudge
    fork._wire_deferred_history_callback = noop
    fork._append_deferred_tool_message = append_deferred
    fork._record_llm_usage = agent._record_llm_usage
    fork._budget_cost = agent._budget_cost
    fork._cli_backend_session_state = agent._cli_backend_session_state
    fork._persist_message = partial(defer, agent._persist_message)
    fork._persist_messages = defer_messages
    fork._persist_compaction_checkpoint = checkpoint
    fork._persist_assistant_delta = noop
    fork._discard_partial_assistant_turn = noop
    fork._finalize_assistant_turn = finalize
    fork._auto_save_session = noop
    fork._persist_memory_turn = partial(defer, agent._persist_memory_turn)

    try:
        # Delegated chat can append history before the SDK opens its own
        # tracking scope. Collect both scopes on the staging fork.
        token = fork._begin_turn_tracking()
        try:
            with _bind_turn_id(fork):  # the effects below still belong to the fork's turn
                reply = _chat_or_raise_if_cut(fork, message, **kwargs)
                if reply is None:
                    if fork._last_error is not None:
                        raise fork._last_error
                    return None
                if not should_commit(reply):
                    return reply
                for effect in after_agent:
                    effect()
        finally:
            fork._end_turn_tracking(token)

        owned_ids = {id(item) for item in owned}
        messages = [item for item in fork.chat_history if id(item) in owned_ids]
        with agent._auto_save_lock:
            for write in writes:
                write()
            with agent._history_lock:
                agent.chat_history.extend(messages)
                for result in deferred:
                    add_result(*result)
            committed = True
        agent._auto_save_session()
        return reply
    finally:
        with agent._auto_save_lock:
            if committed is None:
                committed = False
            deferred.clear()
