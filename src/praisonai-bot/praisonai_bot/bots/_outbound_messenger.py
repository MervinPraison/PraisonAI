"""
Concrete outbound messenger binding for the built-in ``send_message`` tool.

The core SDK ships an agent-callable ``send_message`` tool (Issue #2183) that
resolves an :class:`OutboundMessengerProtocol` from the per-turn session
context. Core deliberately owns only the *surface* — the tool, the protocol,
the context-var registration slot and the send-policy guard — leaving the
heavy, platform-specific delivery binding to the wrapper.

``BotOutboundMessenger`` is that missing binding: it adapts the running
gateway's :class:`~praisonai.bots.delivery.DeliveryRouter` (which already
resolves symbolic targets to a concrete bot adapter and dispatches through it)
to the protocol the core tool expects. It is registered into the per-turn
context by :class:`~praisonai.bots._session.BotSessionManager` for the duration
of each agent turn, so a model calling ``send_message`` mid-task actually
reaches the user on Telegram/Discord/Slack/WhatsApp — subject to the existing
send-policy guard enforced inside the core tool.

Wrapper-only by design: it depends on a live transport adapter and the
wrapper's delivery stack, neither of which belong in the core SDK.
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional

from praisonaiagents.gateway import (
    DeliveryResult,
    MessageActionResult,
    ReactionResult,
    TargetInfo,
    ThreadResult,
)

from .delivery import (
    DeliveryRouter,
    SessionSource,
    _format_route_key,
    _split_platform_account,
)
from ._outbound_media import (
    MediaDeliveryError,
    OutboundMediaPolicy,
    validate_media_delivery_path,
)

logger = logging.getLogger(__name__)


class BotOutboundMessenger:
    """Bind a :class:`DeliveryRouter` to the core ``OutboundMessengerProtocol``.

    Implements ``send``/``list_targets`` by resolving the symbolic target via
    the router's :class:`ChannelDirectory` and dispatching through the live bot
    adapter the router already manages. An ``origin`` :class:`SessionSource`
    (the chat the current turn came from) lets the ``"origin"`` token reply to
    the user on the channel they messaged from.

    Args:
        router: The gateway's delivery router (owns the channel directory and a
            handle to every connected bot adapter).
        origin: Optional source of the current turn, used to resolve the
            ``"origin"`` target. When absent, ``"origin"`` sends fail cleanly
            with a model-readable message instead of raising.
        media_policy: Optional :class:`OutboundMediaPolicy` governing which
            agent-supplied file paths may be uploaded (exfiltration guard).
            Defaults to a permissive-but-denylisted policy.
        liveness: Optional zero-arg predicate returning ``True`` while the
            originating turn is still live (same contract as
            ``ApprovalRequest.liveness``). When it reports stale, every
            outbound effect (send/react/create_thread/edit/delete) is dropped
            fail-closed, so a stopped or superseded turn — or a retained
            handle to its messenger — cannot reach a user channel. ``None``
            (default) keeps today's unbound behaviour.
        continue_turn: Optional callback behind :meth:`continue_turn`. It gets
            this messenger and the arguments of that method, schedules the turn
            and returns whether it did.
    """

    def __init__(
        self,
        router: DeliveryRouter,
        *,
        origin: Optional[SessionSource] = None,
        media_policy: Optional[OutboundMediaPolicy] = None,
        liveness: Optional[Callable[[], bool]] = None,
        continue_turn: Optional[Callable[..., bool]] = None,
    ) -> None:
        self._router = router
        self._origin = origin
        self._media_policy = media_policy or OutboundMediaPolicy()
        self._liveness = liveness
        self._continue_turn = continue_turn

    _STALE_DETAIL = "turn no longer live (stopped or superseded)"

    def _is_stale(self) -> bool:
        """Whether the originating turn was stopped/superseded (#6160).

        Mirrors ``ApprovalRegistry._reject_if_stale``: ``None`` liveness means
        always live, and a probe that raises is treated as live (fail-open on
        the *probe*, never on the effect) so a buggy predicate cannot wedge
        delivery.
        """
        live = self._liveness
        if live is None:
            return False
        try:
            stale = not live()
        except Exception:  # noqa: BLE001 - a liveness probe must never crash
            return False
        if stale:
            logger.warning(
                "BotOutboundMessenger: dropping outbound effect from a stale turn"
            )
        return stale

    async def send(
        self,
        target: str,
        text: str,
        *,
        media: Optional[List[str]] = None,
        idempotency_key: Optional[str] = None,
    ) -> DeliveryResult:
        """Deliver ``text`` to a symbolic ``target`` via the delivery router.

        When ``media`` paths are supplied each is validated through the
        outbound delivery-path guard (rejecting credential/system locations a
        prompt injection might name) and then uploaded through the live
        platform adapter. The result truthfully reports how many attachments
        were delivered, skipped by policy, or unsupported by the transport.
        """
        if self._is_stale():
            return DeliveryResult(
                ok=False,
                target=target,
                summary=f"Not sent to {target}: {self._STALE_DETAIL}.",
                detail=self._STALE_DETAIL,
            )
        try:
            platform, channel_id, _thread_id = self._router.resolve(target, self._origin)
        except ValueError as e:
            return DeliveryResult(
                ok=False,
                target=target,
                summary=f"Failed to send to {target}: {e}",
                detail=str(e),
            )

        resolved = f"{platform}:{channel_id}"

        # Destination authorization (#6084): the target is model-controlled, so
        # an explicit "<platform>:<chat_id>" must name a chat this gateway
        # already knows (the turn's origin, or a home/alias/observed channel)
        # before anything — text or media — is delivered. Symbolic tokens
        # ("origin", a platform home, an alias) resolve to known chats by
        # construction. Operators widen the set via the alias overlay.
        if not self._is_attested(platform, channel_id):
            logger.warning(
                "BotOutboundMessenger: refusing send to unattested destination %s",
                resolved,
            )
            return DeliveryResult(
                ok=False,
                target=resolved,
                summary=f"Refused: {resolved} is not a known destination for this gateway.",
                detail=(
                    "destination not attested (not the origin chat, a home "
                    "channel, an alias, or an observed channel)"
                ),
            )

        # Idempotency covers the *whole* text+media envelope (issue #2578). A
        # duplicate proactive send must skip both the text and any media upload,
        # otherwise a re-fired job with attachments would double-upload media
        # even though the text was suppressed. We therefore check the key here
        # (before any work) and only record it after the full send succeeds —
        # deferring the router's own recording by not passing the key down.
        if idempotency_key and self._router.is_duplicate_key(idempotency_key):
            logger.info(
                "BotOutboundMessenger: suppressing duplicate proactive send "
                "(idempotency_key=%s) to %s",
                idempotency_key,
                resolved,
            )
            return DeliveryResult(
                ok=True,
                target=resolved,
                summary=f"Sent to {resolved} (duplicate suppressed).",
                detail="idempotency_key already delivered",
            )

        try:
            delivered = await self._router.deliver(
                target, text, self._origin
            )
        except Exception as e:  # pragma: no cover — defensive
            logger.error("BotOutboundMessenger.send failed for %s: %s", target, e)
            # Release the durable reservation this envelope claimed up-front
            # (#4541) so a failed send stays retryable rather than being
            # deduplicated against its own crashed attempt.
            if idempotency_key:
                self._router.release_key(idempotency_key)
            return DeliveryResult(
                ok=False,
                target=resolved,
                summary=f"Failed to send to {target}: {e}",
                detail=str(e),
            )

        if not delivered:
            if idempotency_key:
                self._router.release_key(idempotency_key)
            return DeliveryResult(
                ok=False,
                target=resolved,
                summary=f"Failed to send to {target}: delivery was not accepted",
                detail="delivery_router returned False",
            )

        detail = None
        summary = f"Sent to {resolved}."
        if media:
            # The body text was already delivered above; passing it again as the
            # first attachment caption would duplicate it on platforms that show
            # captions (and can blow Telegram's caption length limit). Send the
            # attachments without re-captioning the full text.
            sent, skipped, notes = await self._deliver_media(
                target, media, caption=None
            )
            detail = "; ".join(notes) if notes else None
            if sent:
                summary = (
                    f"Sent to {resolved} ({sent} attachment(s) delivered"
                    + (f", {skipped} skipped" if skipped else "")
                    + ")."
                )
            else:
                summary = f"Sent to {resolved} (media not attached)."

        # Record the key only after the full text+media envelope has been sent,
        # so a failed send stays retryable and a re-fire is deduplicated across
        # both text and attachments.
        if idempotency_key:
            self._router.remember_key(idempotency_key)

        return DeliveryResult(
            ok=True,
            target=resolved,
            summary=summary,
            detail=detail,
        )

    @property
    def can_continue_turn(self) -> bool:
        """Whether :meth:`continue_turn` can work here: not in a turn without a chat."""
        return self._continue_turn is not None

    async def continue_turn(self, prompt: str, *, job_id: str, fallback: str) -> bool:
        """Start a new turn of this turn's agent in the origin chat (#8562).

        For a background job that finished after its turn. Returns as soon as the
        turn is scheduled; ``False`` means that none starts and the caller still
        has to report the result. ``fallback`` is sent if the turn fails.
        """
        if self._continue_turn is None or self._is_stale():
            return False
        return self._continue_turn(self, prompt, job_id=job_id, fallback=fallback)

    def _is_attested(self, platform: str, channel_id: str) -> bool:
        """Whether ``platform:channel_id`` is a chat this gateway knows."""
        target_plat, target_acct = _split_platform_account(platform)
        origin = self._origin
        if origin is not None and str(origin.channel_id) == str(channel_id):
            orig_plat, orig_parsed_acct = _split_platform_account(origin.platform or "")
            orig_acct = getattr(origin, "account", None) or orig_parsed_acct
            orig_bot = self._router.adapter_for(origin)
            target_bot = self._router._lookup_bot(target_plat, target_acct)
            if orig_bot is not None and target_bot is not None:
                if target_bot is orig_bot:
                    return True
            elif orig_bot is None and orig_plat == target_plat:
                orig_key = _format_route_key(orig_plat, orig_acct).lower()
                target_key = _format_route_key(target_plat, target_acct).lower()
                if orig_key == target_key:
                    return True
        try:
            return any(
                self._router.directory.has_channel(name, str(channel_id))
                for name in self._router._directory_names(target_plat, target_acct)
            )
        except Exception as e:  # pragma: no cover — defensive, fail closed
            logger.warning("BotOutboundMessenger: attestation check failed: %s", e)
            return False

    def _unattested(self, target: str) -> bool:
        """Whether an action on ``target`` must be refused as an unknown chat.

        On a router with ``attest_actions`` the native actions (react, thread,
        edit, delete) follow the destination rule of :meth:`send`. A target that
        does not resolve is left to the router.
        """
        if getattr(self._router, "attest_actions", False) is not True:
            return False
        try:
            platform, channel_id, _thread_id = self._router.resolve(target, self._origin)
        except ValueError:
            return False
        if self._is_attested(platform, channel_id):
            return False
        logger.warning(
            "BotOutboundMessenger: refusing an action on unattested destination %s:%s",
            platform, channel_id,
        )
        return True

    async def _deliver_media(
        self,
        target: str,
        media: List[str],
        *,
        caption: Optional[str],
    ):
        """Validate + upload each media path; return (sent, skipped, notes).

        The path guard runs before any upload so a model-named credential/
        system path is rejected rather than exfiltrated. Failures are
        collected as human-readable notes for the result detail instead of
        aborting the whole send.
        """
        if not self._media_policy.enabled:
            return 0, len(media), [
                f"Media delivery disabled by policy ({len(media)} skipped)."
            ]

        sent = 0
        skipped = 0
        notes: List[str] = []
        # Only the first attachment carries the caption to avoid repeating the
        # full text on every file.
        first = True
        for index, path in enumerate(media):
            # Re-check liveness before every upload (#6160): /stop only sets
            # the controller flag, it does not cancel this coroutine, so a turn
            # stopped mid-send must not keep uploading the remaining files.
            if self._is_stale():
                remaining = len(media) - index
                skipped += remaining
                notes.append(
                    f"Stopped: {remaining} attachment(s) not sent, "
                    f"{self._STALE_DETAIL}."
                )
                break
            try:
                safe = validate_media_delivery_path(
                    path, policy=self._media_policy
                )
            except MediaDeliveryError as e:
                skipped += 1
                notes.append(f"Skipped {path!r}: {e}")
                logger.warning("Outbound media rejected: %s", e)
                continue

            try:
                ok = await self._router.send_media(
                    target,
                    safe,
                    caption=caption if first else None,
                    origin=self._origin,
                )
            except Exception as e:  # pragma: no cover — defensive
                ok = False
                logger.error("Media upload failed for %s: %s", path, e)

            if ok:
                sent += 1
                first = False
            else:
                skipped += 1
                notes.append(
                    f"Transport could not attach {path!r}."
                )

        return sent, skipped, notes

    async def react(
        self,
        target: str,
        emoji: str,
        *,
        message_id: str = "",
        remove: bool = False,
    ) -> ReactionResult:
        """Add/remove a reaction on a message via the delivery router.

        Dispatches through the live adapter's native reaction primitive, gated
        on the channel's ``capabilities["reactions"]`` flag (Issue #3917). When
        ``message_id`` is empty and ``target`` is ``"origin"`` the inbound
        message being handled is used, so a model can acknowledge the current
        message with a single emoji instead of a full text reply. A channel that
        cannot react returns a typed ``unsupported`` outcome rather than raising.
        """
        if self._is_stale():
            return ReactionResult(
                status="failed", target=target, detail=self._STALE_DETAIL
            )
        if self._unattested(target):
            return ReactionResult(
                status="failed", target=target, detail="destination not attested"
            )
        resolved_message_id = message_id
        if not resolved_message_id and target == "origin" and self._origin is not None:
            resolved_message_id = self._origin.message_id or ""

        if not resolved_message_id:
            return ReactionResult(
                status="failed",
                target=target,
                detail="no message_id to react to",
            )

        status, resolved = await self._router.react(
            target,
            emoji,
            resolved_message_id,
            self._origin,
            remove=remove,
        )
        detail = None
        if status == "unsupported":
            detail = f"channel '{resolved}' has no reactions capability"
        elif status == "no_route":
            detail = f"could not resolve target '{target}'"
        return ReactionResult(status=status, target=resolved, detail=detail)

    async def create_thread(
        self,
        target: str,
        name: str,
    ) -> ThreadResult:
        """Open a new thread/topic named ``name`` under ``target`` (#3987).

        Dispatches through the live adapter's native ``create_thread`` primitive,
        gated on the channel's ``capabilities["threads"]`` flag. A channel that
        cannot thread returns a typed ``unsupported`` outcome rather than raising,
        so the caller can fall back to the parent channel::

            res = await messenger.create_thread("slack:C123", name="research")
            target = f"slack:C123:{res.thread_id}" if res.ok else "slack:C123"
            await messenger.send(target, subtask_output)
        """
        if self._is_stale():
            return ThreadResult(
                status="failed", target=target, detail=self._STALE_DETAIL
            )
        if self._unattested(target):
            return ThreadResult(
                status="failed", target=target, detail="destination not attested"
            )
        status, resolved, thread_id = await self._router.create_thread(
            target,
            name,
            self._origin,
        )
        detail = None
        if status == "unsupported":
            detail = f"channel '{resolved}' has no threads capability"
        elif status == "no_route":
            detail = f"could not resolve target '{target}'"
        elif status == "failed":
            detail = f"transport could not open a thread on '{resolved}'"
        return ThreadResult(
            status=status,
            target=resolved,
            thread_id=thread_id,
            detail=detail,
        )

    async def edit(
        self,
        target: str,
        message_id: str,
        text: str,
    ) -> MessageActionResult:
        """Edit a prior message via the delivery router (#5054).

        Dispatches through the live adapter's native ``edit_message`` primitive,
        gated on the channel's ``supports_edit`` capability. A channel that
        cannot edit returns a typed ``unsupported`` outcome rather than raising,
        so the agent can fall back to sending a follow-up.
        """
        if self._is_stale():
            return MessageActionResult(
                status="failed", target=target, detail=self._STALE_DETAIL
            )
        if self._unattested(target):
            return MessageActionResult(
                status="failed", target=target, detail="destination not attested"
            )
        status, resolved = await self._router.edit(
            target, message_id, text, self._origin
        )
        return MessageActionResult(
            status=status,
            target=resolved,
            detail=self._mutation_detail(status, resolved, "edit"),
        )

    async def delete(
        self,
        target: str,
        message_id: str,
    ) -> MessageActionResult:
        """Delete/unsend a prior message via the delivery router (#5054).

        Dispatches through the live adapter's native ``delete_message``
        primitive, gated on the channel's ``supports_delete`` capability. A
        channel that cannot delete returns a typed ``unsupported`` outcome
        rather than raising.
        """
        if self._is_stale():
            return MessageActionResult(
                status="failed", target=target, detail=self._STALE_DETAIL
            )
        if self._unattested(target):
            return MessageActionResult(
                status="failed", target=target, detail="destination not attested"
            )
        status, resolved = await self._router.delete(
            target, message_id, self._origin
        )
        return MessageActionResult(
            status=status,
            target=resolved,
            detail=self._mutation_detail(status, resolved, "delete"),
        )

    @staticmethod
    def _mutation_detail(status: str, resolved: str, verb: str) -> Optional[str]:
        """Compose a model-readable detail for an edit/delete outcome."""
        if status == "unsupported":
            return f"channel '{resolved}' cannot {verb} messages"
        if status == "no_route":
            return f"could not resolve target '{resolved}'"
        if status == "failed":
            return f"transport could not {verb} the message on '{resolved}'"
        return None

    def list_targets(self) -> List[TargetInfo]:
        """List targets currently reachable through the delivery router.

        Surfaces ``"origin"`` (when the current turn has a source) plus every
        home/alias/observed channel the router's directory knows about, mapped
        into the core :class:`TargetInfo` shape the ``send_message`` tool
        returns for ``action="list"``.
        """
        targets: List[TargetInfo] = []

        if self._origin is not None:
            targets.append(
                TargetInfo(
                    target="origin",
                    platform=self._origin.platform,
                    kind="origin",
                    label=f"origin ({self._origin.platform}:{self._origin.channel_id})",
                )
            )

        try:
            described = self._router.directory.describe_targets()
        except Exception as e:  # pragma: no cover — defensive
            logger.warning("BotOutboundMessenger.list_targets failed: %s", e)
            described = []

        for t in described:
            platform = t.get("platform", "")
            channel_id = t.get("channel_id", "")
            kind = t.get("kind", "alias")
            name = t.get("name", "")
            # Prefer the friendly alias name as the addressable token; fall back
            # to the platform home shorthand, else the explicit platform:channel.
            if kind == "alias" and name:
                token = name
            elif kind == "home" and platform:
                token = platform
            else:
                token = f"{platform}:{channel_id}" if platform and channel_id else name
            targets.append(
                TargetInfo(
                    target=token,
                    platform=platform,
                    kind=kind,
                    label=name or token,
                )
            )

        return targets


__all__ = ["BotOutboundMessenger"]
