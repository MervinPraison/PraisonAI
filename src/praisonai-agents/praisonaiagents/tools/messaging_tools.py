"""
Send Message tool for PraisonAI Agents (Issue #2183).

A lightweight, agent-callable built-in that lets a running agent proactively
reach the user mid-task — e.g. "I've finished the report, sending it to you on
Telegram" — or discover where the user can be reached.

The tool resolves the active gateway messenger from the per-turn session
context (``register_outbound_messenger``), so it has no heavy third-party
dependencies. When no gateway is running (CLI / one-shot runs), it fails
cleanly with an explanatory message instead of raising.

Usage:
    from praisonaiagents import Agent
    from praisonaiagents.tools import send_message

    agent = Agent(
        name="assistant",
        instructions="You can proactively message the user on their channels.",
        tools=[send_message],
    )
    # During a task the model can do:
    #   send_message(action="list")
    #   send_message("slack:#ops", "Deploy finished ✅ MEDIA:/tmp/report.pdf")
"""

from __future__ import annotations

import asyncio
import json
import math
import re
from typing import List, Optional

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

_NO_GATEWAY_MSG = (
    "No active gateway: send_message is only available inside a running "
    "bot/gateway (e.g. Telegram, Slack, Discord). It is unavailable for "
    "CLI/one-shot runs."
)

_NO_GATEWAY_ASK_MSG = (
    "No active gateway: ask_conversation is only available inside a running "
    "bot/gateway (e.g. Telegram, Slack, Discord). It is unavailable for "
    "CLI/one-shot runs."
)

_MEDIA_RE = re.compile(r"MEDIA:(\S+)")

# Closed, core-owned message-action vocabulary with a per-action authorisation
# contract (Issue #5054). Every verb the ``send_message`` tool accepts MUST
# appear here declaring its *authority* — how much conversation it may touch:
#
# * ``read-only``          — inspects reachable targets, sends nothing.
# * ``current-conversation`` — writes to the conversation the turn is on
#                            (or an operator-permitted target).
# * ``own-prior-message``  — mutates a specific earlier message the agent sent
#                            (edit/delete); the most sensitive class, since a
#                            steered agent could otherwise rewrite history.
#
# The map is the single source of truth: a verb missing from it is rejected
# fail-closed (see ``_authority_for``), so a new action can never silently
# inherit ``send``'s guard. Adding a verb *requires* declaring its authority.
MESSAGE_ACTION_AUTHORITY = {
    "list": "read-only",
    "send": "current-conversation",
    "react": "current-conversation",
    "unreact": "current-conversation",
    "thread": "current-conversation",
    "edit": "own-prior-message",
    "delete": "own-prior-message",
}


def _authority_for(action: str) -> Optional[str]:
    """Return the declared authority for ``action``, or ``None`` if unknown.

    ``None`` means the verb is not in the closed vocabulary and must be rejected
    fail-closed rather than dispatched.
    """
    return MESSAGE_ACTION_AUTHORITY.get(action)

# Default and hard upper bound for ``ask_conversation``'s bounded wait. The
# target is model-controlled, so a steered/prompt-injected agent could pass a
# negative, non-finite (NaN/inf), or absurdly large timeout. Any such value is
# clamped so the tool's "never a silent hang" guarantee always holds.
_DEFAULT_ASK_TIMEOUT_S = 120.0
_MAX_ASK_TIMEOUT_S = 3600.0


def _normalize_ask_timeout(timeout_s: object) -> float:
    """Coerce ``timeout_s`` to a finite, positive, bounded number of seconds.

    Falls back to :data:`_DEFAULT_ASK_TIMEOUT_S` for non-numeric, non-finite
    (NaN/inf), or non-positive input, and clamps to :data:`_MAX_ASK_TIMEOUT_S`
    so a pathological value can never make an agent turn wait indefinitely.
    """
    try:
        timeout = float(timeout_s)
    except (TypeError, ValueError):
        return _DEFAULT_ASK_TIMEOUT_S
    if not math.isfinite(timeout) or timeout <= 0:
        return _DEFAULT_ASK_TIMEOUT_S
    return min(timeout, _MAX_ASK_TIMEOUT_S)


def _run_async(coro):
    """Run an async coroutine from sync code from any threading posture.

    Three cases, each correct for a real gateway/bot:

    1. No running loop in *this* thread, but a gateway loop is running in
       another thread (the common case: agent tools execute in an executor
       worker thread while the bot's event loop runs elsewhere). The
       messenger's async resources are bound to that loop, so we schedule the
       coroutine on it via ``run_coroutine_threadsafe`` and block on the
       result. This avoids the "Task got Future attached to a different loop"
       error a fresh loop would cause.

    2. No running loop anywhere we can see (CLI / one-shot). Drive the
       coroutine directly with ``asyncio.run``.

    3. Called *on* a running loop's own thread. We cannot block that thread on
       the loop (it would deadlock), so we run the coroutine on a fresh loop in
       a worker thread. This path is unusual for real bots (whose tools run in
       executor threads) and is primarily exercised by tests.
    """
    import concurrent.futures

    # Is there a loop running in THIS thread?
    try:
        asyncio.get_running_loop()
        on_loop_thread = True
    except RuntimeError:
        on_loop_thread = False

    if not on_loop_thread:
        # Prefer an existing gateway loop running in another thread so the
        # coroutine executes where its async resources are bound.
        loop = _get_gateway_loop()
        if loop is not None and loop.is_running():
            future = asyncio.run_coroutine_threadsafe(coro, loop)
            return future.result()
        # Nothing running anywhere — safe to drive directly.
        return asyncio.run(coro)

    # We are ON a running loop's thread; blocking it would deadlock. Run on a
    # fresh loop in a worker thread instead.
    def _runner():
        new_loop = asyncio.new_event_loop()
        try:
            asyncio.set_event_loop(new_loop)
            return new_loop.run_until_complete(coro)
        finally:
            new_loop.close()
            asyncio.set_event_loop(None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_runner).result()


def _get_gateway_loop():
    """Return the running gateway event loop if one was registered, else None.

    The gateway/bot may register its loop in the session context so sync tools
    invoked from executor threads can reach loop-bound async resources. Falls
    back to ``None`` when unavailable.
    """
    try:
        from ..session.context import get_gateway_loop
    except Exception:
        return None
    try:
        return get_gateway_loop()
    except Exception:
        return None


def _parse_media(message: str) -> tuple[str, Optional[List[str]]]:
    """Split ``MEDIA:<path>`` directives from the message text.

    Supports one or more ``MEDIA:<path>`` tokens anywhere in the message.
    Paths may contain spaces because only the ``MEDIA:`` directive itself is
    removed (not split on whitespace). Returns the cleaned text and a list of
    media paths (or ``None`` when there are none).
    """
    if "MEDIA:" not in message:
        return message, None

    media: List[str] = []
    lines: List[str] = []
    after_removed = False  # the previous line was a directive-only line
    for line in message.split("\n"):
        if "MEDIA:" not in line:
            # A blank line right after a removed directive line that already
            # sits below a blank line would leave a double gap: skip it.
            if after_removed and not line.strip() and (not lines or not lines[-1].strip()):
                continue
            after_removed = False
            lines.append(line)
            continue
        for m in _MEDIA_RE.finditer(line):
            path = m.group(1).strip()
            if path:
                media.append(path)
        # Only tidy the whitespace the removed directive leaves behind; other
        # lines keep their line breaks and indentation.
        cleaned = " ".join(_MEDIA_RE.sub("", line).split())
        if cleaned:
            lines.append(cleaned + ("\r" if line.endswith("\r") else ""))
            after_removed = False
        else:
            after_removed = True

    # Drop blank lines at the ends; text lines are left as they are.
    end = len(lines)
    while end and not lines[end - 1].strip():
        end -= 1
    start = 0
    while start < end and not lines[start].strip():
        start += 1
    lines = lines[start:end]
    # With CRLF input the split leaves the "\r" of the dropped line ending on
    # the last kept line; remove it so the text doesn't end in a bare "\r".
    if lines and lines[-1].endswith("\r"):
        lines[-1] = lines[-1][:-1]
    text = "\n".join(lines)
    return text, (media or None)


def _check_send_policy(target: str) -> Optional[str]:
    """Evaluate the active send-policy for ``target`` (Issue #2226).

    Returns a model-readable denial string when the send is *not* permitted, or
    ``None`` when allowed (no policy registered, or policy allows). The policy
    is consulted from the task-local context and is enriched with the current
    session's agent/session/origin so back-ends can scope decisions.
    """
    try:
        from ..session.context import get_send_policy, get_session_context
        from ..gateway.protocols import SendDecision
    except Exception:
        # The session-context module is unavailable, so the send-policy feature
        # cannot have been configured. Preserve today's allow-all behaviour.
        return None

    policy = get_send_policy()
    if policy is None:
        return None

    agent_id = session_id = ""
    origin = None
    try:
        ctx = get_session_context()
        agent_id = getattr(ctx, "user_id", "") or ""
        session_id = getattr(ctx, "chat_id", "") or ""
        ctx_origin = getattr(ctx, "origin", None)
        if ctx_origin is not None and ctx_origin.platform:
            origin = ctx_origin.platform
    except Exception:
        # Context enrichment is best-effort; the policy still evaluates the
        # target with empty scope identifiers.
        logger.debug("send_policy context enrichment failed", exc_info=True)

    try:
        decision = policy.evaluate(
            target,
            agent_id=agent_id,
            session_id=session_id,
            origin=origin,
        )
    except Exception as e:
        logger.error("send_policy evaluation failed: %s", e, exc_info=True)
        return f"Failed to send to {target}: send_policy evaluation error"

    # Fail closed: a policy that returns anything other than a SendDecision is
    # treated as a denial (consistent with how evaluation exceptions are
    # handled), so a non-conforming back-end can never implicitly allow a send.
    if not isinstance(decision, SendDecision):
        logger.error(
            "send_policy.evaluate() returned unexpected type %r; blocking send",
            type(decision),
        )
        return f"Failed to send to {target}: send_policy evaluation error"
    if not decision.allow:
        reason = decision.reason or "target not permitted by send_policy"
        return f"Failed to send to {target}: {reason}"
    return None


def send_message(
    target: str = "origin",
    message: str = "",
    action: str = "send",
    message_id: str = "",
) -> str:
    """Manage the conversation through the active gateway (Issue #5054).

    One coherent, authorised action surface: reach the user mid-task, react,
    open a thread, or edit/retract a message this agent sent — dispatched to
    whichever channel the current turn is on. Requires a running bot/gateway;
    it is unavailable for plain CLI/one-shot runs. Every action is drawn from a
    closed vocabulary (:data:`MESSAGE_ACTION_AUTHORITY`); an unknown verb is
    rejected fail-closed rather than dispatched.

    Args:
        target: Symbolic destination. One of:
            - "origin": the chat this conversation came from
            - "<platform>": that platform's home channel (e.g. "telegram")
            - "<platform>:<chat_id>[:<thread_id>]": an explicit chat
            - "<alias>": a friendly alias for a known target
        message: The text to send (for "send"), the emoji (for
            "react"/"unreact"), the thread title (for "thread"), or the new
            text (for "edit"). Append " MEDIA:<path>" to a send to attach a
            local file, e.g. "Report ready MEDIA:/tmp/report.pdf".
        action: The verb to perform:
            - "send"    — deliver a message (default)
            - "list"    — return the targets currently reachable
            - "react"   — add an emoji reaction (pass the emoji as ``message``)
            - "unreact" — remove an emoji reaction
            - "thread"  — open a thread/topic titled ``message`` under ``target``
            - "edit"    — replace ``message_id`` with ``message`` (your own message)
            - "delete"  — delete/unsend ``message_id`` (your own message)
            Capability-gated verbs (react/thread/edit/delete) return a typed
            ``unsupported`` outcome on a channel that cannot render them, rather
            than an error.
        message_id: The id of the message to react to / edit / delete. For
            "react"/"unreact" it may be omitted when ``target`` is "origin"
            (the message being handled is used).

    Returns:
        For action="send": a short human-readable summary of the delivery.
        For action="list": a JSON array of reachable targets.
        For action="react"/"unreact"/"thread"/"edit"/"delete": a JSON object
            with a typed ``status`` (``ok`` / ``unsupported`` / ``failed`` /
            ``no_route``).
    """
    try:
        from ..session.context import get_outbound_messenger

        messenger = get_outbound_messenger()
        if messenger is None:
            return _NO_GATEWAY_MSG

        # Fail-closed vocabulary gate (Issue #5054): reject any verb that has
        # not declared its authority, before any dispatch or policy work.
        authority = _authority_for(action)
        if authority is None:
            return (
                f"Unknown action '{action}'. Use 'send', 'list', 'react', "
                "'unreact', 'thread', 'edit', or 'delete'."
            )

        if action == "list":
            targets = messenger.list_targets()
            return json.dumps([t.as_dict() for t in targets])

        if action == "thread":
            denied = _check_send_policy(target)
            if denied is not None:
                return json.dumps({"status": "failed", "detail": denied})
            name = message.strip()
            if not name:
                return json.dumps(
                    {"status": "failed", "detail": "no thread title provided"}
                )
            create_thread = getattr(messenger, "create_thread", None)
            if create_thread is None:
                return json.dumps(
                    {
                        "status": "unsupported",
                        "detail": "the active gateway does not support threads",
                    }
                )
            result = _run_async(create_thread(target, name))
            return json.dumps(result.as_dict())

        if action in ("edit", "delete"):
            denied = _check_send_policy(target)
            if denied is not None:
                return json.dumps({"status": "failed", "detail": denied})
            mid = message_id.strip()
            if not mid:
                return json.dumps(
                    {"status": "failed", "detail": "no message_id provided"}
                )
            fn = getattr(messenger, action, None)
            if fn is None:
                return json.dumps(
                    {
                        "status": "unsupported",
                        "detail": (
                            f"the active gateway does not support {action}"
                        ),
                    }
                )
            if action == "edit":
                result = _run_async(fn(target, mid, message))
            else:
                result = _run_async(fn(target, mid))
            return json.dumps(result.as_dict())

        if action in ("react", "unreact"):
            # Reuse the same operator send-policy guard as ``send`` so a
            # steered/prompt-injected agent cannot react on a channel the
            # operator never intended. Absent a policy, allow-all is preserved.
            denied = _check_send_policy(target)
            if denied is not None:
                return json.dumps({"status": "failed", "detail": denied})

            emoji = message.strip()
            if not emoji:
                return json.dumps(
                    {"status": "failed", "detail": "no emoji provided"}
                )

            react = getattr(messenger, "react", None)
            if react is None:
                return json.dumps(
                    {
                        "status": "unsupported",
                        "detail": "the active gateway does not support reactions",
                    }
                )

            result = _run_async(
                react(
                    target,
                    emoji,
                    message_id=message_id.strip(),
                    remove=(action == "unreact"),
                )
            )
            return json.dumps(result.as_dict())

        # Outbound send-policy guard (Issue #2226): the target is
        # model-controlled, so a steered/prompt-injected agent could misdeliver
        # to any reachable channel. Enforce the operator's allow/deny policy
        # *before* dispatch so every messenger implementation is constrained.
        # Absent a policy, today's behaviour is preserved (allow-all).
        denied = _check_send_policy(target)
        if denied is not None:
            return denied

        text, media = _parse_media(message)
        result = _run_async(messenger.send(target, text, media=media))
        return result.summary or (
            f"Sent to {result.target or target}." if result.ok
            else f"Failed to send to {target}: {result.detail or 'unknown error'}"
        )
    except Exception as e:
        logger.error("send_message failed: %s", e, exc_info=True)
        return f"Error sending message: {e}"


def ask_conversation(
    target: str,
    text: str = "",
    timeout_s: float = 120.0,
) -> str:
    """Ask another conversation something and await its reply (Issue #3689).

    Unlike ``send_message`` (which is fire-and-deliver and only returns a
    delivery receipt), this sends a prompt to ``target`` and waits for that
    target's *next* reply, handing the answer back into your current turn so you
    can act on it — e.g. "Ask the ops channel whether we can deploy, and tell me
    what they say". Requires a running bot/gateway; it is unavailable for plain
    CLI/one-shot runs.

    The request always resolves to exactly one typed outcome — it never hangs
    silently:

    - ``{"status": "reply", "from": <target>, "text": <reply>}`` — got an answer
    - ``{"status": "timeout"}`` — delivered, but no reply within ``timeout_s``
    - ``{"status": "undelivered"}`` — the prompt could not be delivered
    - ``{"status": "no_route"}`` — the target could not be resolved

    Args:
        target: Symbolic destination. One of:
            - "origin": the chat this conversation came from
            - "<platform>": that platform's home channel (e.g. "telegram")
            - "<platform>:<chat_id>[:<thread_id>]": an explicit chat
            - "<alias>": a friendly alias for a known target
        text: The prompt to send to the target.
        timeout_s: Maximum seconds to wait for a reply before returning a
            ``timeout`` outcome. Defaults to 120. Non-numeric, non-finite, or
            non-positive values fall back to the default; values are clamped to
            a practical upper bound so a request can never wait indefinitely.

    Returns:
        A JSON string describing the typed outcome (see above).
    """
    try:
        from ..session.context import get_conversation_requester

        requester = get_conversation_requester()
        if requester is None:
            return _NO_GATEWAY_ASK_MSG

        # Reuse the same operator send-policy guard as ``send_message`` so a
        # steered/prompt-injected agent cannot route a question to a channel the
        # operator never intended. Absent a policy, allow-all is preserved.
        denied = _check_send_policy(target)
        if denied is not None:
            return json.dumps({"status": "undelivered", "detail": denied})

        timeout = _normalize_ask_timeout(timeout_s)

        reply = _run_async(requester.ask(target, text, timeout_s=timeout))
        return json.dumps(reply.as_dict())
    except Exception as e:
        logger.error("ask_conversation failed: %s", e, exc_info=True)
        return json.dumps({"status": "undelivered", "detail": str(e)})


__all__ = ["send_message", "ask_conversation", "MESSAGE_ACTION_AUTHORITY"]
