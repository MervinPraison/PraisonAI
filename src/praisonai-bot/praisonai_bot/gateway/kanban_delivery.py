"""Tell a chat how the kanban tasks created in it ended.

The gateway reads the board instead of using the ``kanban_task_*`` hooks: those
fire only in the process that moved the task, often a worker or the CLI.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict

logger = logging.getLogger(__name__)

_MAX_CHARS = 500
_MAX_TITLE_CHARS = 200

# ``kanban_complete`` and ``kanban_block`` save the run or the reason just after
# they move the task, so the board is read again after this time. A new run then
# waits for the next sweep, and a new comment is included.
_SETTLE_SECONDS = 3.0

# A send that hangs must not hold up the outcomes of other chats for longer.
_SEND_SECONDS = 60.0


async def deliver_outcomes(gateway: Any) -> None:
    """Dispatch ready cards (when opted in) and send new outcomes to their chat.

    Automatic dispatch runs only when the operator sets
    ``PRAISONAI_KANBAN_DISPATCH=1``; without that opt-in, cards on the board
    are never executed by the gateway. An outcome that was sent, or that the
    outbox has, is not sent again. The creator of a task who is on the
    ``blocklist`` now gets nothing. A task whose channel this gateway does not
    have is left alone. The caller must not run two sweeps at the same time.
    """
    from ..kanban.paths import get_kanban_db_path
    from ..kanban.sqlite_store import SQLiteKanbanStore

    if not get_kanban_db_path().exists():
        return
    await _dispatch_for_gateway(gateway)
    store = await asyncio.to_thread(SQLiteKanbanStore)
    seen = {outcome["key"] for outcome in await asyncio.to_thread(store.pending_outcomes)}
    if not seen:
        return
    await asyncio.sleep(_SETTLE_SECONDS)
    for outcome in await asyncio.to_thread(store.pending_outcomes):
        if outcome["key"] not in seen:
            continue
        try:
            if await _send(gateway, outcome):
                await asyncio.to_thread(
                    store.mark_outcome_sent, outcome["task_id"], outcome["key"]
                )
        except Exception:
            logger.exception("Could not send the outcome of kanban task %s", outcome["task_id"])


async def _dispatch_for_gateway(gateway: Any) -> None:
    """Run one kanban dispatch tick for ``gateway`` when explicitly opted in."""
    if getattr(gateway, "_draining", False):
        return
    from .kanban_dispatcher import KanbanDispatcher, _is_dispatcher_enabled

    dispatcher = getattr(gateway, "_kanban_dispatcher", None)
    if not _is_dispatcher_enabled():
        # If dispatch was disabled after spawning workers, reap finished ones
        # without claiming any new cards.
        if dispatcher is not None and dispatcher.running_tasks:
            try:
                store = dispatcher._get_kanban_store()
                if store is not None:
                    await dispatcher._run_blocking(dispatcher._cleanup_completed_tasks, store)
            except Exception:
                logger.exception("Could not clean up running kanban workers")
        return

    if dispatcher is None:
        dispatcher = KanbanDispatcher()
        try:
            setattr(gateway, "_kanban_dispatcher", dispatcher)
        except AttributeError:
            logger.debug("Gateway %r does not allow caching _kanban_dispatcher", type(gateway).__name__)
    try:
        await dispatcher.dispatch_once()
    except Exception:
        logger.exception("Kanban dispatch cycle failed")


async def _send(gateway: Any, outcome: Dict[str, Any]) -> bool:
    """Whether the outcome was sent, or is in the outbox, which retries by itself."""
    from praisonaiagents.scheduler import DeliveryTarget

    target = DeliveryTarget.from_dict(outcome["origin"])
    bot = gateway._resolve_channel_bot(gateway._delivery_channel(target))
    if bot is None:
        return False
    if _creator_is_blocked(gateway, bot, outcome["origin"]):
        logger.info("Kanban task %s is not reported: its creator is blocked", outcome["task_id"])
        return True
    key = outcome["key"]
    # The text can be a worker's output, so it is not something the agent said.
    send = gateway._deliver_scheduled_result(
        target, _outcome_text(outcome, bot), authored_by="external", run_key=key,
    )
    try:
        if await asyncio.wait_for(send, _SEND_SECONDS):
            return True
    except asyncio.TimeoutError:
        logger.warning("Sending the outcome of kanban task %s timed out", outcome["task_id"])
    outbox = gateway.scheduled_outbox
    return outbox is not None and outbox.status_for(f"sched:{key}") is not None


def _creator_is_blocked(gateway: Any, bot: Any, origin: Dict[str, Any]) -> bool:
    """Whether the user who created the task is on the channel's ``blocklist`` now."""
    name = next((n for n, b in gateway._channel_bots.items() if b is bot), None)
    channel = ((gateway._loaded_config or {}).get("channels") or {}).get(name)
    if not origin.get("user_id") or not isinstance(channel, dict):
        return False
    blocked, _ = gateway._channel_gate(name, channel)(origin["user_id"], origin["channel_id"])
    if blocked:
        return True
    from praisonaiagents.bots import BotConfig

    from ..bots._channel_access import channel_access_kwargs, is_sender_blocked

    # A bot that replaced another one, as after a reload, does not know the names
    # of the users yet, so an ``@name`` entry is compared with the stored name.
    return is_sender_blocked(
        BotConfig(**channel_access_kwargs(channel)), origin["user_id"],
        str(channel.get("platform") or name).lower(), origin.get("user_name"),
    )


def _outcome_text(outcome: Dict[str, Any], bot: Any) -> str:
    from praisonaiagents.session.context import neutralize_untrusted_text

    from ..bots._redact import redact_outbound_text
    from .kanban_dispatcher import clean_outcome_detail

    # Clean noise/envelopes/tracebacks first, then redact before cutting:
    # half a secret is no longer recognised as one.
    title = neutralize_untrusted_text(
        redact_outbound_text(outcome["title"], bot), max_chars=_MAX_TITLE_CHARS,
    )
    cleaned = clean_outcome_detail(outcome.get("detail") or "", outcome["status"])
    detail = redact_outbound_text(cleaned, bot).strip()
    text = f"{title} is {outcome['status']}"
    if detail:
        text += f"\n\n{detail}"
    return text if len(text) <= _MAX_CHARS else text[:_MAX_CHARS - 3] + "..."
