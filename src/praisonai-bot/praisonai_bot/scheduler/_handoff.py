"""Leave a scheduled result in the gateway's outbox when it cannot be sent now.

* This process has no way to send it: if the gateway is alive and reports the
  channel as running, the result goes into its own ``scheduled_outbox``, which
  already deduplicates and retries. Otherwise nothing is stored and the caller
  reports its usual delivery error.
* This process can send it, but the send failed for a temporary reason: the
  result waits in the same outbox. The next scheduled run that has the
  credentials sends it, or the gateway if that comes first.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)

# The gateway looks at its outbox on every scheduler tick (15 seconds).
_CONFIRM_SECONDS = 45.0
_POLL_SECONDS = 1.0

_KEPT_NOTE = "An earlier attempt to send this failed, so part of it may already have arrived."
# A claimed job waits for the kept results. Its lease and the outbox's claim on a row both
# end after 300 seconds, so one send is cut off here and the rest is left for the next run.
_KEPT_SEND_SECONDS = 120.0
_KEPT_START_SECONDS = 30.0


def outbox_path() -> Path:
    from .._paths import resolve_home_path

    return resolve_home_path("state", "gateway_outbox.sqlite", migrate_legacy=True)


def _open_outbox() -> Any:
    from ..bots import OutboundQueue
    from ..bots._resilience import BackoffPolicy

    # ``read_only`` leaves the gateway's in-flight sends alone: a normal open
    # treats them as left over from a crash. Adding and sending rows still works.
    # The backoff is the gateway's: a send that timed out may have arrived.
    return OutboundQueue(outbox_path(), read_only=True, backoff=BackoffPolicy(max_ms=15 * 60_000))


def _with_target(delivery: Any, head: str) -> Tuple[Any, str]:
    """``delivery`` with its chat id, and its outbox target, which is empty if no chat is known."""
    from ._standalone_sender import _with_home

    platform, _, account = head.lower().partition("/")
    # A platform's home chat may belong to another account. One named after the platform is its default.
    if not delivery.channel_id and account in ("", platform):
        delivery = _with_home(delivery, platform, f"{platform.upper()}_HOME_CHANNEL")
    if not delivery.channel_id:
        return delivery, ""
    return delivery, ":".join(str(part) for part in (head, delivery.channel_id, delivery.thread_id) if part)


def conversation(delivery: Any, authored_by: str = "agent") -> Optional[dict]:
    """What the gateway needs to let the user reply to a queued result, kept in its row."""
    if not getattr(delivery, "continuable", True):
        return None
    from ..gateway.server import WebSocketGateway

    return {
        "channel": WebSocketGateway._delivery_channel(delivery),
        "channel_id": delivery.channel_id, "authored_by": authored_by,
    }


def _payload(key: str, delivery: Any, text: str, authored_by: str) -> dict:
    return {
        "text": text, "idempotency_key": key, "category": "agent_finished",
        "identity": delivery.session_id, "source": "scheduled",
        "conversation": conversation(delivery, authored_by),
    }


def _route(delivery: Any) -> Tuple[Optional[str], Any]:
    """Return ``(route, target)`` if the live gateway can take it, else ``(None, reason)``.

    ``target`` is ``delivery`` with its chat id, which may come from the home chat.
    """
    from ..gateway.port_utils import resolve_state_dir, state_lock

    state_dir = resolve_state_dir()
    lock = state_lock(state_dir).get_lock_info() if state_dir.is_dir() else None
    if not lock or not lock["is_running"]:
        return None, "no gateway is running"

    from ..cli.commands.gateway import _fetch_gateway
    from ..gateway.server import WebSocketGateway, _ChannelBotOS

    host = "localhost" if lock["host"] in ("0.0.0.0", "::", "::1") else lock["host"]
    _, health = _fetch_gateway(host, lock["port"], "/health")
    if not isinstance(health, dict) or not health.get("accepts_scheduled_results"):
        return None, "the gateway did not confirm that it accepts results from other processes"

    head = WebSocketGateway._delivery_channel(delivery)
    # Look the channel up with the gateway's own rules, so both agree on the target.
    channels = {
        name: SimpleNamespace(platform=info.get("platform"), running=info.get("running"))
        for name, info in (health.get("channels") or {}).items()
    }
    bot = _ChannelBotOS(channels).get_bot(head) if head else None
    if bot is None or not bot.running:
        return None, f"the gateway does not report channel {head!r} as running"
    delivery, target = _with_target(delivery, head)
    return (target, delivery) if target else (None, f"no chat id for channel {head!r}")


def run_key(job: Any) -> Optional[str]:
    """Name of the claimed run: the claim sets ``last_run_at``, a repeat after a crash keeps it."""
    claimed_at = getattr(job, "last_run_at", None)
    return f"{job.id}:{claimed_at!r}" if claimed_at else None


def run_key_for(name: Optional[str], delivery: Any) -> Optional[str]:
    """``deliver: all`` sends one run to several chats, so each chat needs a key of its own."""
    if not name or str(getattr(delivery, "deliver", "") or "").strip().lower() != "all":
        return name
    return f"{name}:{delivery.channel}:{delivery.channel_id}"


def _outbox_key(job: Any, delivery: Any = None) -> str:
    """The gateway's own key for this run, so whoever repeats the run finds its row."""
    name = run_key_for(run_key(job), delivery)
    return f"sched:{name}" if name else f"handoff:{uuid.uuid4().hex}"


async def handed_over_before(job: Any, delivery: Any = None) -> bool:
    """Whether a crashed attempt of this one-shot, here or in the gateway, is in its outbox.

    Returns ``True`` once it was sent from there and raises while it was not, so
    the retry never sends a second copy.
    """
    if getattr(job, "_retiring", 0) != 2 or not outbox_path().exists():
        return False
    status = await asyncio.to_thread(lambda: _open_outbox().status_for(_outbox_key(job, delivery)))
    if status not in (None, "sent"):
        raise RuntimeError(f"an earlier attempt already left this result in the gateway's outbox (status: {status})")
    return status == "sent"


async def hand_over(
    delivery: Any, text: str, job: Any = None, authored_by: str = "agent",
) -> bool:
    """Let the gateway send ``text``. ``False`` means that it was not given to the gateway.

    Returns ``True`` once the gateway confirms the send. Raises when the gateway
    has the result but has not sent it yet; the caller must not send it again.
    """
    key = _outbox_key(job, delivery)
    try:
        route, target = await asyncio.to_thread(_route, delivery)
        if route is None:
            logger.warning("Scheduled result not given to the gateway: %s", target)
            return False
        outbox = await asyncio.to_thread(_open_outbox)
        await outbox.enqueue(key, route, _payload(key, target, text, authored_by))
    except Exception as e:  # no row was added, so the caller may still send it
        logger.warning("Scheduled result not given to the gateway: %s: %s", type(e).__name__, e)
        return False

    deadline = time.monotonic() + _CONFIRM_SECONDS
    while True:
        status = await asyncio.to_thread(outbox.status_for, key)
        if status == "sent":
            return True
        if status in ("failed", "permanent_failure") or time.monotonic() >= deadline:
            raise RuntimeError(
                f"the gateway has the result for {route} but has not sent it yet (status: {status}); "
                "see `praisonai gateway outbox list`"
            )
        await asyncio.sleep(_POLL_SECONDS)


async def keep_for_later(
    delivery: Any, text: str, job: Any, error: Optional[BaseException] = None,
    authored_by: str = "agent",
) -> bool:
    """Store a result whose direct send failed for a temporary reason.

    Returns ``False`` if it could not be stored. ``deliver_to`` marks the row for
    :func:`send_kept`; a gateway sends it like every other row. If ``error`` says
    when to try again, the row waits until then.
    """
    key = _outbox_key(job, delivery)
    try:
        from ..bots._resilience import server_retry_after
        from ..bots.delivery import _format_route_key

        head = _format_route_key(delivery.channel, delivery.account)
        delivery, target = _with_target(delivery, head)
        if not target:
            logger.warning("Scheduled result not kept for a later run: no chat id for channel %r", head)
            return False
        outbox = await asyncio.to_thread(_open_outbox)
        payload = {
            **_payload(key, delivery, f"{_KEPT_NOTE}\n\n{text}", authored_by),
            "deliver_to": delivery.to_dict(),
        }
        wait = server_retry_after(error) if error else None
        await asyncio.to_thread(
            outbox._sync_enqueue, key, target, payload, {},
            failed=f"{error} [retry_after: {wait:g}]" if wait else None,
        )
    except Exception as e:
        logger.warning("Scheduled result not kept for a later run: %s: %s", type(e).__name__, e)
        return False
    return True


def kept_target(payload: Any) -> Optional[dict]:
    """Where a row of :func:`keep_for_later` goes; ``None`` for every other row, also an unreadable one."""
    try:
        kept = (json.loads(payload) if isinstance(payload, str) else payload).get("deliver_to")
        readable = all(kept[name] and isinstance(kept[name], str) for name in ("channel", "channel_id"))
        readable = readable and isinstance(kept.get("account"), (str, type(None)))
    except (ValueError, TypeError, AttributeError, KeyError):  # the outbox gives up on such a row by itself
        return None
    return kept if readable else None


def kept_origin(router: Any, target: str, payload: Any) -> Any:
    """The chat of a kept row whose id contains ":", which the router would take for a thread."""
    from ..bots.delivery import SessionSource, _read_channel_id, _split_platform_account

    kept = kept_target(payload)
    if not kept or ":" not in kept["channel_id"]:
        return None
    head = target.split(":", 1)[0]
    chat = _read_channel_id(router._lookup_bot(*_split_platform_account(head)), kept["channel_id"])
    return SessionSource(platform=head, channel_id=chat, thread_id=kept.get("thread_id"))


async def send_kept() -> None:
    """Send the results of :func:`keep_for_later` that are due and that this process can send.

    The outbox claims each row atomically, so two processes do not send it at
    the same time. Only a gateway that starts during a send may repeat it, with
    a note. Errors are logged and never raised.
    """
    try:
        if not outbox_path().exists():
            return
        from praisonaiagents.scheduler.models import DeliveryTarget

        from ..bots._delivery import _annotate_recovered_payload
        from ..bots._resilience import _outbox_managed_send
        from ._standalone_sender import can_send_directly, resolve_standalone_sender

        started = time.monotonic()

        def accept(row: Any) -> bool:
            if time.monotonic() - started >= _KEPT_START_SECONDS:
                return False
            kept = kept_target(row.payload)
            return bool(kept) and can_send_directly(kept["channel"], account=kept.get("account"))

        async def send(_target: str, payload: dict) -> bool:
            # Not from the target string: a chat id can contain ":".
            delivery = DeliveryTarget.from_dict(payload["deliver_to"])
            sender = resolve_standalone_sender(delivery.channel, account=delivery.account)

            async def call() -> Any:
                # A plugin's sender may be a plain function, which would block the event loop.
                result = await asyncio.to_thread(sender, delivery, payload["text"])
                return await result if inspect.isawaitable(result) else result

            token = _outbox_managed_send.set(True)
            try:
                result = await asyncio.wait_for(call(), _KEPT_SEND_SECONDS)
            finally:
                _outbox_managed_send.reset(token)
            if result is False:
                return False
            logger.info("Sent a kept scheduled result to %s:%s", delivery.channel, delivery.channel_id)
            return True

        outbox = await asyncio.to_thread(_open_outbox)
        await outbox.drain(send, recovery_annotator=_annotate_recovered_payload, _accept=accept)
    except Exception as e:
        logger.warning("Could not send kept scheduled results: %s: %s", type(e).__name__, e)
