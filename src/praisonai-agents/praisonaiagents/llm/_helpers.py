"""Small helpers shared by ``llm.py``, ``openai_client.py`` and ``agent/tool_execution.py``.

Each had its own copy (G-30); this keeps one. Stdlib only, so importing it is free.
"""

from asyncio import CancelledError
from contextvars import ContextVar
import json
import logging
import threading
from typing import Any, Callable, Dict, List, Optional

from ._fast_views import FastView

logger = logging.getLogger(__name__)


class _RequestLimitCancelled(CancelledError):
    """Cancellation while waiting for a model request permit."""


_captured_tool_turns = ContextVar("praisonai_captured_tool_turns", default=None)


class _CapturedToolTurns(list):
    """``(response, tool turns)`` pairs of one completion."""

    def __init__(self, replayed=None):
        super().__init__()
        self.replayed = replayed or ()  # this turn's earlier tool turns, sent again by a guardrail retry
        self.steering = {}  # an agent's drain -> the notes its tool loop took from the queue


class _capture_tool_turns:
    """Collect tool turns for one completion without modifying the response."""

    __slots__ = ("_enabled", "_replayed", "_token")

    def __init__(self, enabled=True, replayed=None):
        self._enabled = enabled
        self._replayed = replayed
        self._token = None

    def __enter__(self):
        captured = _CapturedToolTurns(self._replayed)
        self._token = _captured_tool_turns.set(captured if self._enabled else None)
        return captured

    def __exit__(self, exc_type, exc_val, exc_tb):
        _captured_tool_turns.reset(self._token)
        return False


def _tool_turns_for_response(captured, response):
    # A nested model call or a replaced response must not supply this transcript.
    return next((turns for result, turns in reversed(captured) if result is response), [])


def _answer_open_calls(error, messages, skipped=()):
    """Give every call of the last tool round a result after ``error`` ended the turn.

    Providers refuse a call without a result. Returns the position of the round in
    ``messages``, or None when each of its calls has a result already.
    """
    start = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("tool_calls")), None)
    if start is None:
        return None
    answered = {m.get("tool_call_id") for m in messages[start + 1:] if m.get("role") == "tool"}
    ids = [call.get("id") if isinstance(call, dict) else getattr(call, "id", None)
           for call in messages[start]["tool_calls"]]
    missing = [call_id for call_id in ids if call_id and call_id not in answered and call_id not in skipped]
    if not missing:
        return None
    text = json.dumps({"error": f"The turn was stopped, so the result of this call is unknown. {error}"})
    messages.extend({"role": "tool", "tool_call_id": call_id, "content": text} for call_id in missing)
    return start


def _rebind_tool_turns(original, replacement):
    """Associate a converted answer with the provider response's tool turns."""
    captured = _captured_tool_turns.get()
    if captured is not None and original is not replacement:
        turns = _tool_turns_for_response(captured, original)
        if turns:
            captured.append((replacement, turns))


def _put_deferred_result(messages, message, note):
    """Replace the ``note`` that answered a deferred call by its result; False when ``messages`` holds no such note.

    Some servers use a call id again, so a reply with this id counts only when it is the note.
    A model API takes one reply per call, directly after the call. The message is changed in
    place, so a turn that takes its messages back takes the result with it.
    """
    from ..tools.result_encoding import serialize_tool_result
    content = message["content"]
    encoded_result = serialize_tool_result(content)
    # Match unresolved placeholder notes (raw or JSON-encoded) and an at-once
    # result's JSON-encoded form before normalization, but never an already-
    # replaced raw result — otherwise a reused tool_call_id resolving to the
    # same text re-matches the later call and leaves an earlier note unreplaced.
    known = [note, serialize_tool_result(note)]
    if encoded_result != content:
        known.append(encoded_result)
    for reply in reversed(list(messages)):
        if reply.get("role") == "tool" and reply.get("tool_call_id") == message["tool_call_id"]:
            if reply.get("content") in known:
                reply["content"] = content
                return True
    return False


class _DeferredResults:
    """Add deferred tool results to a history, but never before the tool round they belong to.

    A tool may resolve a handle while the calls of its round are not stored yet, and a
    background job from another thread. Such results wait until ``release``.
    """

    def __init__(self, append):
        self._append, self._held, self._lock = append, None, threading.Lock()
        self._calls = None

    def __call__(self, message, note):
        with self._lock:
            if self._held is None or (self._calls is not None and message["tool_call_id"] not in self._calls):
                self._append(message, note)
            else:
                self._held.append((message, note))

    def hold(self, calls=None):
        """Hold results until ``release``: those of the call ids in ``calls``, or all of them."""
        with self._lock:
            self._held, self._calls = [], calls

    def release(self, store=None):
        """Stop holding; ``store``, or else ``append`` one by one, gets what waited."""
        with self._lock:
            held, self._held = self._held or (), None
            if store is not None:
                store(held)
            else:
                for message, note in held:
                    self._append(message, note)


class _StreamToolCalls:
    """Assemble parallel calls from OpenAI-compatible streaming deltas."""

    def __init__(self):
        self._calls = {}
        self._slots_by_id = {}
        self._slots_by_index = {}
        self._last_slot = None

    def add(self, delta):
        index = getattr(delta, "index", None)
        call_id = getattr(delta, "id", None)
        if call_id in self._slots_by_id:
            slot = self._slots_by_id[call_id]
        elif index is None:
            slot = max(self._calls, default=-1) + 1 if call_id else self._last_slot
            if slot is None:
                slot = 0
        else:
            slot = self._slots_by_index.get(index, index)
            existing = self._calls.get(slot)
            if call_id and existing and existing["id"]:
                # The provider reused an index, or a synthetic slot already
                # occupies it. Keep the previous call and track the new one.
                slot = max(self._calls) + 1

        if index is not None:
            self._slots_by_index[index] = slot
        self._last_slot = slot
        call = self._calls.setdefault(slot, {
            "id": None, "type": "function", "function": {"name": "", "arguments": ""},
        })
        if call_id:
            self._slots_by_id[call_id] = slot
            call["id"] = call_id
        function = getattr(delta, "function", None)
        if getattr(function, "name", None):
            call["function"]["name"] = function.name
        if getattr(function, "arguments", None):
            call["function"]["arguments"] += function.arguments

    def complete(self):
        return [
            call for _, call in sorted(self._calls.items())
            if call["id"] and call["function"]["name"]
        ]


def inject_steering(msgs: List[Dict[str, Any]], steering_drain: Optional[Callable[[], Any]]) -> List[Dict[str, Any]]:
    """Append queued steering notes as user messages and return them; a failing drain is ignored."""
    if steering_drain is None:
        return []
    start = len(msgs)
    try:
        for note in (steering_drain() or []):
            if note:
                msgs.append({"role": "user", "content": f"[steering] {note}"})
    except Exception as err:  # noqa: BLE001 - steering must never break a turn
        logger.debug("Steering drain failed (ignored): %s", err)
    return msgs[start:]


def release_tool_choice(params: Dict[str, Any], default: Any = None) -> None:
    """After a tool round, let the model answer: a forcing ``tool_choice`` ("required"
    or a named function) is for the first request only, or the turn never ends. A limit to
    some tools (``allowed_tools``) stays for the whole turn, then with the mode "auto".
    ``default`` is the model's own setting, which applies where ``params`` has none."""
    choice = params.get("tool_choice", default)
    if isinstance(choice, dict):
        nested = choice.get("allowed_tools")
        if (nested or choice).get("mode"):
            params["tool_choice"] = ({**choice, "allowed_tools": {**nested, "mode": "auto"}} if nested
                                     else {**choice, "mode": "auto"})
            return
        choice = choice.get("type")
    if choice not in (None, "auto", "none"):
        params["tool_choice"] = "auto"


def responses_tool_choice(choice: Any) -> Any:
    """``choice`` for the Responses API, which has the fields of a function or a limit one level up."""
    if not isinstance(choice, dict):
        return choice
    if isinstance(choice.get("allowed_tools"), dict):
        choice = {"type": "allowed_tools", **choice["allowed_tools"]}
    if choice.get("type") == "allowed_tools":
        return {**choice, "tools": [responses_tool_choice(tool) for tool in choice.get("tools") or []]}
    named = choice.get("function")
    return {"type": "function", "name": named.get("name")} if isinstance(named, dict) else choice


def chat_tool_choice(choice: Any) -> Any:
    """``choice`` for Chat Completions: the reverse of :func:`responses_tool_choice`."""
    if not isinstance(choice, dict):
        return choice
    if choice.get("type") == "allowed_tools":
        limit = choice.get("allowed_tools") or {k: v for k, v in choice.items() if k != "type"}
        return {"type": "allowed_tools", "allowed_tools": {
            **limit, "tools": [chat_tool_choice(tool) for tool in limit.get("tools") or []]}}
    if choice.get("type") == "function" and "function" not in choice:
        return {"type": "function", "function": {"name": choice.get("name")}}
    return choice


def split_at_tool_limit(calls: List[Any], limit: Optional[int], used: int) -> tuple:
    """Split one reply's calls into (to run, over ``limit``), after ``used`` calls this turn."""
    if limit is None:
        return calls, []
    room = max(int(limit) - used, 0)
    if len(calls) > room:
        logger.warning("Tool call limit reached (%s); skipping %d tool call(s).", limit, len(calls) - room)
    return calls[:room], calls[room:]


def tool_limit_message(name: str, tool_call_id: Optional[str], limit: int) -> Dict[str, Any]:
    """The tool reply for a call over the limit, so no tool_call_id is left unanswered."""
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": json.dumps({"error": f"Tool call limit reached ({limit} calls); '{name}' was not run."}),
    }


def notify_tool_call(tool_name, tool_input, tool_result, elapsed_time=None, success=True, agent_name=None):
    """Fire the ``tool_call`` display callback once a tool has returned.

    An ``{"error": ...}`` result is a failure too: a durable run returns a raising tool that way.
    An empty ``error`` is not: ``download_file`` and other tools return one on success.
    """
    if tool_result is None:
        result_str = "empty"  # no output at all would read as "still running"
    else:
        try:
            result_str = json.dumps(tool_result)
        except (TypeError, ValueError):
            result_str = str(tool_result)
    if isinstance(tool_result, dict) and tool_result.get("error"):
        success = False
    from ..main import execute_sync_callback  # logs and ignores a failing callback
    execute_sync_callback(
        'tool_call',
        message=f"Calling function: {tool_name}",
        tool_name=tool_name,
        tool_input=tool_input,
        tool_output=result_str[:200],
        elapsed_time=elapsed_time,
        success=success,
        agent_name=agent_name,
    )


def usage_value(usage: Any, *names: str) -> int:
    """First non-None token count under any of *names*, from a dict or an object."""
    if isinstance(usage, FastView):
        usage = usage._raw
    if isinstance(usage, dict):
        for name in names:
            value = usage.get(name)
            if value is not None:
                return int(value or 0)
        return 0
    for name in names:
        value = getattr(usage, name, None)
        if value is not None:
            return int(value or 0)
    return 0


def usage_detail(usage: Any, detail_names: tuple, name: str) -> int:
    """*name* inside the first present ``*_tokens_details`` block, from a dict or an object."""
    if isinstance(usage, FastView):
        usage = usage._raw
    is_dict = isinstance(usage, dict)
    for detail_name in detail_names:
        details = usage.get(detail_name) if is_dict else getattr(usage, detail_name, None)
        if details:
            if isinstance(details, FastView):
                details = details._raw
            value = details.get(name) if isinstance(details, dict) else getattr(details, name, None)
            if value is not None:
                return int(value or 0)
    return 0


def tool_parse_error_message(function_name: str, tool_call_id: str) -> Dict[str, str]:
    """Build a tool-role message telling the model its arguments were lost.

    Surfacing this instead of dispatching with {} converts a silent
    wrong-action-reported-as-success into a visible, retryable error.
    """
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": (
            f"Error: arguments for tool '{function_name}' could not be parsed "
            f"(the argument string was invalid or truncated). "
            f"The tool was NOT executed. Please re-emit the tool call with "
            f"complete, valid JSON arguments."
        ),
    }
