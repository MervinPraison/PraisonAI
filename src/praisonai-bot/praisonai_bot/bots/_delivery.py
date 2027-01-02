"""
Unified and durable message delivery for PraisonAI bots.

Provides both unified delivery with platform capabilities (streaming, chunking,
rate limiting) and durable delivery with persistence and retry logic.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Optional, Union, Dict, Any, List, Awaitable, Callable, Protocol

if TYPE_CHECKING:
    from praisonaiagents.bots import BotProtocol, PlatformCapabilities

from ._chunk import chunk_message, enforce_hard_cap, _calculate_length
from ._rate_limit import RateLimiter
from ._resilience import (
    BackoffPolicy,
    DeliveryOutcome,
    PartialDeliveryError,
    classify_send_outcome,
    compute_backoff,
    is_recoverable_error,
    mark_partial_delivery,
    server_retry_after,
    sleep_with_abort,
)

logger = logging.getLogger(__name__)

# Constant for permanent error detection
PERMANENT_ERROR_PREFIX = "Permanent error:"
# Prefix for a send that may already have been delivered; callers must not
# blindly re-send it without reconciliation.
UNCERTAIN_ERROR_PREFIX = "Delivery uncertain:"

# Prefix prepended to a crash-recovered outbound message that is re-sent without
# positive reconciliation. Such a re-send may be a duplicate, so the copy the
# recipient receives is labelled honestly rather than delivered silently.
RECOVERED_PREFIX = (
    "\u267b\ufe0f Recovered reply \u2014 the gateway restarted during "
    "delivery, so this may be a duplicate.\n\n"
)


def _annotate_recovered_payload(entry: Any, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Prefix a recovered entry's textual content with ``RECOVERED_PREFIX``.

    Only a string ``content`` (or ``text``, in the gateway's own outbox) is
    labelled; non-text payloads are returned unchanged so a media/structured
    send is never corrupted. So is a text whose split into messages is already
    stored: it goes on after the last message that was confirmed. Returns a new
    dict so the persisted payload is untouched.
    """
    field = "content" if "content" in payload else "text"
    content = payload.get(field)
    if not isinstance(content, str) or content.startswith(RECOVERED_PREFIX) or "chunks" in payload:
        return payload
    annotated = dict(payload)
    annotated[field] = f"{RECOVERED_PREFIX}{content}"
    return annotated


class _TransientDeliveryError(Exception):
    """Recoverable delivery failure carrying the underlying error text.

    Raised by the durable drain sender so the outbox persists the real error
    (and any server Retry-After hint embedded in it) instead of a generic
    "Delivery returned false". Always classified recoverable so the entry is
    retried rather than marked a permanent failure.
    """


class _NoRetryDeliveryError(RuntimeError):
    """Terminal delivery failure that must not be retried by OutboundQueue.

    Used for both confirmed permanent errors and delivery-uncertain outcomes
    so ``OutboundQueue.drain()`` records the row as terminal without re-queuing
    or blindly re-sending it even when the error message contains substrings
    such as ``timeout`` or ``bad gateway``.
    """

    _no_retry = True


class MessageSender(Protocol):
    """Protocol for message sending implementations."""
    
    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        **kwargs
    ) -> Any:
        """Send a message to a channel."""
        ...


class UnifiedDelivery:
    """Unified message delivery that adapts to platform capabilities.
    
    This class demonstrates how platform capabilities enable uniform
    feature delivery across all bot adapters.
    """
    
    def __init__(self, bot: "BotProtocol"):
        """Initialize with a bot instance.
        
        Args:
            bot: Bot adapter implementing BotProtocol
        """
        self.bot = bot
        self._capabilities: Optional["PlatformCapabilities"] = None
        self._rate_limiter: Optional[RateLimiter] = None
        self._background_tasks: set[asyncio.Task] = set()
    
    @property
    def capabilities(self) -> "PlatformCapabilities":
        """Get platform capabilities (cached)."""
        if self._capabilities is None:
            # Use platform_capabilities property from the updated protocol
            self._capabilities = self.bot.platform_capabilities
        return self._capabilities
    
    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        stream: bool = False,
        typing: bool = True,
        **kwargs,
    ) -> List[Any]:
        """Send a message with platform-aware features.
        
        Args:
            channel_id: Target channel ID
            content: Message content
            stream: Whether to use streaming if supported
            typing: Whether to show typing indicator
            **kwargs: Additional platform-specific arguments
            
        Returns:
            List of sent messages (may be multiple due to chunking)
        """
        caps = self.capabilities
        text = content if isinstance(content, str) else str(content)
        
        # Show typing indicator if supported
        if typing and caps.supports_typing:
            task = asyncio.create_task(self._show_typing(channel_id))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        
        # Check if we should stream
        if stream and caps.supports_edit and _calculate_length(text, caps.length_unit) > caps.max_message_length // 2:
            # Use streaming for long messages on platforms that support edits
            return await self._send_streamed(channel_id, text, **kwargs)
        
        # Chunk the message based on platform limits
        chunks = chunk_message(
            text,
            max_length=caps.max_message_length,
            length_unit=caps.length_unit,
            preserve_fences=True,
        )
        # A code fence longer than the limit comes back whole; split it here.
        chunks = enforce_hard_cap(chunks, caps.max_message_length, caps.length_unit)
        
        # Send each chunk
        messages = []
        for idx, chunk in enumerate(chunks):
            # Apply rate limiting per chunk
            if caps.needs_rate_limit:
                await self._acquire_rate_limit(channel_id)
            
            try:
                msg = await self.bot.send_message(channel_id, chunk, **kwargs)
            except Exception as exc:
                is_partial = bool(getattr(exc, "_partial_delivery", False)) or isinstance(
                    exc, PartialDeliveryError
                )
                if len(chunks) > 1:
                    await self._park_unsent_chunks(
                        channel_id,
                        chunks[idx:],
                        exc,
                        thread_id=kwargs.get("thread_id", ""),
                        reply_to=kwargs.get("reply_to", "") if (idx == 0 and not is_partial) else "",
                        redelivery_only=(idx == 0 and not is_partial),
                        original_text=text if idx == 0 else None,
                        preserve_inner_progress=is_partial,
                    )
                if idx > 0:
                    marked = mark_partial_delivery(exc)
                    if marked is not exc:
                        raise marked from exc
                raise
            messages.append(msg)
        
        return messages
    
    async def _send_streamed(
        self,
        channel_id: str,
        text: str,
        **kwargs,
    ) -> List[Any]:
        """Send a message using streaming/progressive edits.
        
        Args:
            channel_id: Target channel ID
            text: Full message text
            **kwargs: Additional arguments
            
        Returns:
            List containing the final message
        """
        caps = self.capabilities
        
        # Send initial placeholder
        message = await self.bot.send_message(
            channel_id,
            "🤔 Thinking...",
            **kwargs,
        )
        messages = [message]  # Initialize messages list for returning
        
        # Progressively update with content using proper length calculation
        chunk_size = min(100, caps.max_message_length // 10)
        current_pos = 0
        
        # Stream partial content
        streaming_completed = False
        while current_pos < len(text):
            # Calculate next position based on platform's length unit
            next_pos = current_pos + chunk_size
            if next_pos > len(text):
                next_pos = len(text)
            
            partial = text[:next_pos]
            
            # Check if partial exceeds platform limit
            if _calculate_length(partial, caps.length_unit) > caps.max_message_length:
                # Back off to find safe length
                while next_pos > current_pos and _calculate_length(text[:next_pos], caps.length_unit) > caps.max_message_length:
                    next_pos -= 10
                if next_pos <= current_pos:
                    break  # Can't fit more content
                partial = text[:next_pos]
            
            # Respect edit interval
            await asyncio.sleep(caps.edit_interval_ms / 1000.0)
            
            # Apply rate limiting for edits
            if caps.needs_rate_limit:
                await self._acquire_rate_limit(channel_id)
            
            # Add ellipsis if not complete
            display_text = partial if next_pos >= len(text) else partial + "..."
            
            await self.bot.edit_message(
                channel_id,
                message.message_id,
                display_text,
            )
            
            if next_pos >= len(text):
                streaming_completed = True
                break  # Complete text has been sent
            
            current_pos = next_pos
        
        # If text is too long and couldn't fit in one message, chunk it
        if _calculate_length(text, caps.length_unit) > caps.max_message_length:
            # Final content needs chunking
            chunks = chunk_message(
                text,
                max_length=caps.max_message_length,
                length_unit=caps.length_unit,
                preserve_fences=True,
            )
            chunks = enforce_hard_cap(chunks, caps.max_message_length, caps.length_unit)
            
            # Edit first message with first chunk
            await asyncio.sleep(caps.edit_interval_ms / 1000.0)
            if caps.needs_rate_limit:
                await self._acquire_rate_limit(channel_id)
            
            await self.bot.edit_message(
                channel_id,
                message.message_id,
                chunks[0],
            )
            
            # Send remaining chunks as new messages (chunk 0 is already posted/edited,
            # so any failure here must mark partial delivery to prevent outer replay).
            for idx, chunk in enumerate(chunks[1:], 1):
                if caps.needs_rate_limit:
                    await self._acquire_rate_limit(channel_id)
                try:
                    msg = await self.bot.send_message(channel_id, chunk)
                except Exception as exc:
                    await self._park_unsent_chunks(
                        channel_id,
                        chunks[idx:],
                        exc,
                        thread_id=kwargs.get("thread_id", ""),
                    )
                    marked = mark_partial_delivery(exc)
                    if marked is not exc:
                        raise marked from exc
                    raise
                messages.append(msg)
        elif not streaming_completed:
            # Final edit with complete content (fits in limit and wasn't already sent)
            await asyncio.sleep(caps.edit_interval_ms / 1000.0)
            if caps.needs_rate_limit:
                await self._acquire_rate_limit(channel_id)
            
            await self.bot.edit_message(
                channel_id,
                message.message_id,
                text,
            )
        
        return messages
    
    async def _park_unsent_chunks(
        self,
        channel_id: str,
        unsent_from_failed: List[str],
        exc: BaseException,
        thread_id: str = "",
        *,
        reply_to: str = "",
        redelivery_only: bool = False,
        original_text: Optional[str] = None,
        preserve_inner_progress: bool = False,
    ) -> None:
        """Best-effort park unsent chunks after a mid-sequence failure.

        ``unsent_from_failed`` starts with the failed chunk ``chunks[idx]``
        followed by any trailing ``chunks[idx + 1:]``. During normal sends,
        ``bot.send_message`` already parks ``chunks[idx]`` in its own row, so
        only trailing chunks ``unsent_from_failed[1:]`` are parked. During an
        active ``OutboundDLQ.redeliver()``, there is a single claimed row that
        nested ``begin_outbound`` / ``enqueue_outbound`` updates in place:
        - When ``original_text`` is provided (chunk 0 failed without partial
          progress), the verbatim original text is restored rather than
          re-joining split chunks.
        - When ``preserve_inner_progress`` is True (an inner adapter already
          partially delivered ``chunks[idx]`` and advanced the claimed row to
          its unsent inner suffix), the inner remainder is combined with
          trailing ``unsent_from_failed[1:]`` instead of re-queuing the
          already-sent prefix.
        - Otherwise the full ``unsent_from_failed`` is preserved.
        """
        if not unsent_from_failed or (redelivery_only and len(unsent_from_failed) <= 1):
            return
        dlq = getattr(self.bot, "_outbound_dlq", None)
        if dlq is None:
            return
        enqueue = getattr(dlq, "enqueue_outbound", None)
        if not callable(enqueue):
            return
        if not hasattr(type(dlq), "enqueue_outbound"):
            import inspect

            if not inspect.iscoroutinefunction(enqueue):
                return
        try:
            platform = getattr(self.bot, "platform", "") or ""
            if not isinstance(platform, str) or not platform:
                caps_platform = getattr(self.capabilities, "platform", None)
                platform = getattr(caps_platform, "value", "") or (
                    caps_platform if isinstance(caps_platform, str) else ""
                )
            active_fn = getattr(dlq, "_active_redelivery_id", None)
            active_entry_id = (
                active_fn(platform, str(channel_id), str(thread_id or ""))
                if hasattr(type(dlq), "_active_redelivery_id") and callable(active_fn)
                else None
            )
            is_redelivering = active_entry_id is not None
            if redelivery_only and not is_redelivering:
                return
            if is_redelivering:
                if preserve_inner_progress:
                    trailing = unsent_from_failed[1:]
                    text_fn = getattr(dlq, "_active_redelivery_text", None)
                    inner_remainder = (
                        text_fn(active_entry_id)
                        if hasattr(type(dlq), "_active_redelivery_text") and callable(text_fn)
                        else None
                    )
                    if inner_remainder is not None and inner_remainder != original_text:
                        parts = [p for p in (inner_remainder, *trailing) if p]
                    else:
                        parts = list(trailing)
                    if not parts:
                        return
                    reply_text = "\n".join(parts)
                elif original_text is not None:
                    reply_text = original_text
                else:
                    reply_text = "\n".join(unsent_from_failed)
            else:
                trailing = unsent_from_failed[1:]
                if not trailing:
                    return
                reply_text = "\n".join(trailing)
            extra = {}
            if thread_id:
                extra["thread_id"] = str(thread_id)
            if reply_to:
                extra["reply_to"] = str(reply_to)
            await enqueue(
                platform=platform,
                channel_id=str(channel_id),
                reply_text=reply_text,
                error=f"{type(exc).__name__}: {exc}",
                **extra,
            )
        except Exception as dlq_exc:  # noqa: BLE001 — best-effort preservation
            logger.warning(
                "Failed to park unsent trailing chunks for %s: %s",
                channel_id,
                dlq_exc,
            )

    async def _show_typing(self, channel_id: str) -> None:
        """Show typing indicator for a few seconds.
        
        Args:
            channel_id: Target channel ID
        """
        try:
            for _ in range(3):  # Show for ~3 seconds
                await self.bot.send_typing(channel_id)
                await asyncio.sleep(1)
        except Exception as e:
            logger.debug("Could not show typing indicator: %s", e)
    
    async def _acquire_rate_limit(self, channel_id: Optional[str] = None) -> None:
        """Acquire rate limit token if platform needs it.
        
        Args:
            channel_id: Optional channel ID for per-channel limiting
        """
        if self._rate_limiter is None:
            # Use platform-specific rate limiter
            self._rate_limiter = RateLimiter.for_platform(self.bot.platform)
        
        if self._rate_limiter:
            await self._rate_limiter.acquire(channel_id)


def create_delivery(bot: "BotProtocol") -> UnifiedDelivery:
    """Create a unified delivery instance for a bot.
    
    Args:
        bot: Bot adapter
        
    Returns:
        UnifiedDelivery instance configured for the bot's platform
    """
    return UnifiedDelivery(bot)


async def deliver_with_retry(
    adapter: MessageSender,
    channel_id: str,
    content: Union[str, Dict[str, Any]],
    *,
    backoff: Optional[BackoffPolicy] = None,
    max_attempts: int = 3,
    abort_signal: Optional[asyncio.Event] = None,
    platform: str = "",
    rate_limiter: Optional[RateLimiter] = None,
    _claim_deadline: Optional[float] = None,
    **send_kwargs
) -> tuple[bool, Optional[str]]:
    """Attempt delivery with bounded exponential backoff retry.
    
    Args:
        adapter: The adapter to send through
        channel_id: Target channel ID
        content: Message content to send
        backoff: Backoff policy for retries
        max_attempts: Maximum delivery attempts
        abort_signal: Optional event to cancel retries
        platform: Platform name for error classification
        rate_limiter: Optional limiter to penalise after a server throttle
            signal so subsequent sends to the channel hold off.
        **send_kwargs: Additional kwargs for send_message
        
    Returns:
        Tuple of (success, error_message)
        - (True, None) on successful delivery
        - (False, error_msg) on permanent failure
        - (False, error_msg) on transient failure after max attempts
    """
    backoff = backoff or BackoffPolicy()
    last_error = None
    
    for attempt in range(1, max_attempts + 1):
        try:
            # Attempt delivery
            await adapter.send_message(channel_id, content, **send_kwargs)
            
            # Success!
            if attempt > 1:
                logger.info(
                    f"[{platform}] Delivery succeeded after {attempt} attempts "
                    f"to channel {channel_id}"
                )
            
            return True, None
            
        except Exception as e:
            last_error = str(e)
            
            # Three-way classification: only never-sent errors are safe to retry.
            outcome = classify_send_outcome(e, platform)
            if outcome is DeliveryOutcome.FAILED:
                logger.error(
                    f"[{platform}] Permanent delivery failure to {channel_id}: {e}"
                )
                return False, f"{PERMANENT_ERROR_PREFIX} {last_error}"
            if outcome is DeliveryOutcome.UNCERTAIN:
                logger.warning(
                    "[%s] Delivery outcome uncertain to %s (may already be "
                    "delivered): %s; not re-sending to avoid duplicate",
                    platform, channel_id, e,
                )
                return False, f"{UNCERTAIN_ERROR_PREFIX} {last_error}"
            
            # Extract the platform hint before the final-attempt exit. A durable
            # caller receives only the error text and uses it to schedule retry.
            mandated = server_retry_after(e)
            delay = mandated
            if delay is None and attempt < max_attempts:
                delay = compute_backoff(backoff, attempt)
            outside_claim = (
                _claim_deadline is not None and delay is not None
                and asyncio.get_running_loop().time() + delay >= _claim_deadline
            )
            if attempt >= max_attempts or outside_claim:
                reason = "Retry deferred to outbox" if outside_claim else "Max attempts exceeded"
                logger.warning(
                    "[%s] %s after %s attempts to %s: %s",
                    platform, reason, attempt, channel_id, e,
                )
                if mandated is not None and server_retry_after(Exception(last_error)) != mandated:
                    last_error = f"[retry_after: {mandated:f}] {last_error}"
                return False, f"{reason}: {last_error}"

            # Widen this channel's lane so the next send does not immediately
            # re-trip the platform limit. Only penalise on a server-mandated
            # wait — a generic backoff after an ordinary transient error must
            # not synthetically throttle later sends to this channel.
            if mandated is not None and rate_limiter is not None and delay > 0:
                try:
                    await rate_limiter.penalise(channel_id, delay)
                except Exception:
                    pass
            
            hint = " (server Retry-After)" if mandated is not None else ""
            logger.warning(
                f"[{platform}] Delivery attempt {attempt} failed to {channel_id}: "
                f"{e}; retrying in {delay:.1f}s{hint}"
            )
            
            # Sleep with abort capability
            if not await sleep_with_abort(delay, abort_signal):
                logger.info(f"[{platform}] Delivery retry aborted by signal")
                return False, "Aborted by signal"
    
    # Should never reach here, but for safety
    return False, last_error


async def deliver_chunked(
    adapter: MessageSender,
    channel_id: str,
    content: str,
    *,
    max_length: int = 4096,
    preserve_fences: bool = True,
    **send_kwargs
) -> int:
    """Deliver a long message in chunks.
    
    Args:
        adapter: The adapter to send through
        channel_id: Target channel ID  
        content: Message content to send
        max_length: Maximum length per chunk
        preserve_fences: Whether to preserve code fence boundaries
        **send_kwargs: Additional kwargs for send_message
        
    Returns:
        Number of chunks sent
    """
    if len(content) <= max_length:
        await adapter.send_message(channel_id, content, **send_kwargs)
        return 1
    
    chunks = chunk_message(content, max_length=max_length, preserve_fences=preserve_fences)
    chunks = enforce_hard_cap(chunks, max_length)
    
    for i, chunk in enumerate(chunks):
        # Only apply reply_to to first chunk
        chunk_kwargs = send_kwargs.copy()
        if i > 0 and 'reply_to' in chunk_kwargs:
            chunk_kwargs.pop('reply_to')
        
        try:
            await adapter.send_message(channel_id, chunk, **chunk_kwargs)
        except Exception as exc:
            if i > 0:
                marked = mark_partial_delivery(exc)
                if marked is not exc:
                    raise marked from exc
            raise
    
    return len(chunks)


class DurableDelivery:
    """Helper for durable message delivery with outbound queue integration.
    
    Example::
    
        from praisonai_bot.bots import OutboundQueue, DurableDelivery, TelegramAdapter
        
        outbox = OutboundQueue(path="~/.praisonai/state/outbox.sqlite")
        adapter = TelegramAdapter(token="...")
        delivery = DurableDelivery(outbox, adapter, platform="telegram")
        
        # Send with durability
        success = await delivery.send(
            channel_id="12345",
            content="Hello, world!",
            idempotency_key="msg-123"
        )
        
        # On startup, drain pending
        await delivery.drain_pending()
    """
    
    def __init__(
        self,
        outbox: Optional[Any] = None,  # OutboundQueue
        adapter: Optional[MessageSender] = None,
        *,
        platform: str = "",
        backoff: Optional[BackoffPolicy] = None,
        max_attempts: int = 3,
        mark_recovered: bool = False,
    ):
        self.outbox = outbox
        self.adapter = adapter
        self.platform = platform
        self.backoff = backoff or BackoffPolicy()
        self.max_attempts = max_attempts
        # When True, a crash-recovered entry re-sent without positive
        # reconciliation is labelled as a possible duplicate (honest
        # at-least-once) rather than re-delivered silently. Off by default to
        # preserve the historic behaviour.
        self.mark_recovered = mark_recovered
    
    async def send(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        *,
        idempotency_key: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        **send_kwargs
    ) -> bool:
        """Send a message with optional durability.
        
        SQLite-backed delivery retries within the initial claim window.
        Longer delays are recorded for drain_pending(), including any
        Retry-After value from the platform.
        
        Args:
            channel_id: Target channel ID
            content: Message content
            idempotency_key: Optional key for deduplication
            metadata: Optional metadata for tracking
            **send_kwargs: Additional kwargs for send_message
            
        Returns:
            True if sent or if the matching key was already delivered.
            False if this call cannot confirm delivery. A pending or failed
            row with that key remains the responsibility of drain_pending().
        """
        if not self.adapter:
            raise RuntimeError("No adapter configured")
        
        # If no outbox, just send directly with retry
        if not self.outbox:
            success, _ = await deliver_with_retry(
                self.adapter,
                channel_id,
                content,
                backoff=self.backoff,
                max_attempts=self.max_attempts,
                platform=self.platform,
                **send_kwargs
            )
            return success
        
        # With outbox: persist first, then deliver
        if not idempotency_key:
            import uuid
            idempotency_key = str(uuid.uuid4())
        
        # Prepare payload. Carry the idempotency key inside the payload so a
        # crash-recovered re-send can embed it in the platform message (letting
        # a reconciling adapter later confirm the send via was_delivered).
        payload = {
            "content": content,
            "kwargs": send_kwargs,
            "idempotency_key": idempotency_key,
        }
        
        # SQLite reserves the initial send in the enqueue transaction. The
        # drain worker sees that same claim and cannot send the row concurrently.
        from ._outbox import OutboundQueue, _SEND_CLAIM_SECONDS

        target = f"{self.platform}:{channel_id}" if self.platform else channel_id
        uses_sqlite_claim = type(self.outbox) is OutboundQueue
        clock = asyncio.get_running_loop().time
        deadline = clock() + _SEND_CLAIM_SECONDS - 5
        if uses_sqlite_claim:
            key, state = await self.outbox._enqueue_for_send(
                idempotency_key, target, payload, metadata,
            )
            if state != "claimed":
                return state == "sent"
        else:
            # Keep the existing duck-typed queue contract for custom backends.
            key = await self.outbox.enqueue(
                idempotency_key=idempotency_key,
                target=target,
                payload=payload,
                metadata=metadata,
            )

        # Forward the idempotency key on the FIRST send too (not just the
        # crash-recovered drain), so a crash between a successful send and
        # mark_sent() can be reconciled instead of blindly re-sent as a
        # duplicate. Only adapters that accept the param are stamped; others
        # stay backward-compatible.
        first_send_kwargs = dict(send_kwargs)
        if self._send_accepts_idempotency_key():
            first_send_kwargs.setdefault("idempotency_key", idempotency_key)

        attempt = deliver_with_retry(
            self.adapter,
            channel_id,
            content,
            backoff=self.backoff,
            max_attempts=self.max_attempts,
            platform=self.platform,
            _claim_deadline=deadline if uses_sqlite_claim else None,
            **first_send_kwargs,
        )
        if uses_sqlite_claim:
            try:
                success, error = await asyncio.wait_for(attempt, timeout=deadline - clock())
            except asyncio.TimeoutError:
                # The adapter may have delivered before its response timed out.
                # Let the usual recovered-row reconciliation decide before replay.
                await self.outbox.mark_failed(key, "Initial delivery timed out", keep_recovered=True)
                return False
        else:
            success, error = await attempt

        # Update status
        if success:
            await self.outbox.mark_sent(key)
        else:
            # Treat both confirmed permanent errors and delivery-uncertain
            # outcomes as terminal without blind retry so drain_pending() does
            # not re-send a message that may already have been delivered.
            permanent = bool(
                error
                and (
                    error.startswith(PERMANENT_ERROR_PREFIX)
                    or error.startswith(UNCERTAIN_ERROR_PREFIX)
                )
            )
            await self.outbox.mark_failed(key, error or "Unknown error", permanent=permanent)
        
        return success
    
    def _send_accepts_idempotency_key(self) -> bool:
        """Whether the adapter's ``send_message`` accepts an idempotency key.

        Only adapters that can embed the key in the platform message (so a
        later ``was_delivered`` can confirm the send) expose the parameter;
        adapters with a fixed signature must not be passed the extra kwarg.
        """
        send = getattr(self.adapter, "send_message", None)
        if send is None:
            return False
        import inspect

        try:
            params = inspect.signature(send).parameters
        except (TypeError, ValueError):  # pragma: no cover — builtins/edge cases
            return False
        # Require an explicit ``idempotency_key`` parameter. A ``**kwargs``
        # fallback would silently forward the key to any generic adapter that
        # relays kwargs to its platform SDK, which most SDKs reject. Adapters
        # opt in by declaring the parameter explicitly.
        return "idempotency_key" in params

    def _build_reconciler(self) -> Optional[Callable[[Any], Awaitable[bool]]]:
        """Build a reconciler for the outbox drain, if the adapter supports it.

        Returns an async callable that confirms whether a recovered (mid-send
        crash) entry was already delivered, enabling effectively-once delivery.
        Returns None when the adapter cannot reconcile, in which case drain
        falls back to at-least-once re-send.

        An adapter opts in by declaring
        ``PlatformCapabilities.reconciles_unknown_send`` and exposing an async
        ``was_delivered(target, idempotency_key) -> bool`` method (a legacy
        single-argument ``was_delivered(idempotency_key)`` is still accepted).
        """
        adapter = self.adapter
        if adapter is None:
            return None

        caps = getattr(adapter, "platform_capabilities", None)
        if caps is None or not getattr(caps, "reconciles_unknown_send", False):
            return None

        was_delivered = getattr(adapter, "was_delivered", None)
        if not callable(was_delivered):
            return None

        # An adapter needs the target channel to query the platform for the
        # delivery state, so pass it when ``was_delivered`` accepts it. Fall
        # back to the legacy single-argument form for older adapters. If the
        # adapter also accepts a ``thread_id`` it is passed so threaded sends
        # (invisible to a channel-history scan) can be reconciled too.
        import inspect
        import json

        try:
            params = inspect.signature(was_delivered).parameters
        except (TypeError, ValueError):  # pragma: no cover — builtins/edge cases
            params = {}
        wants_target = len(params) >= 2
        wants_thread = "thread_id" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

        def _thread_id_of(entry: Any) -> Optional[str]:
            payload = getattr(entry, "payload", None)
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except (ValueError, TypeError):
                    return None
            if not isinstance(payload, dict):
                return None
            kwargs = payload.get("kwargs") or {}
            return kwargs.get("thread_id") if isinstance(kwargs, dict) else None

        async def reconciler(entry: Any) -> bool:
            if not wants_target:
                return bool(await was_delivered(entry.idempotency_key))
            if wants_thread:
                return bool(
                    await was_delivered(
                        entry.target,
                        entry.idempotency_key,
                        thread_id=_thread_id_of(entry),
                    )
                )
            return bool(await was_delivered(entry.target, entry.idempotency_key))

        return reconciler

    async def drain_pending(self, limit: Optional[int] = None) -> tuple[int, int]:
        """Process pending messages from the outbox.
        
        Called on startup to retry messages that failed to send.
        
        Recovered entries (those that were in-flight when the process last
        crashed) are reconciled before re-dispatch when the adapter declares
        ``reconciles_unknown_send`` and exposes ``was_delivered`` — this avoids
        sending the same channel message twice (effectively-once). Otherwise
        delivery remains at-least-once.
        
        Args:
            limit: Optional max messages to process
            
        Returns:
            Tuple of (succeeded, failed) counts
        """
        if not self.outbox:
            return 0, 0
        
        if not self.adapter:
            raise RuntimeError("No adapter configured")
        
        async def sender(target: str, payload: Dict[str, Any]) -> bool:
            """Delivery function for outbox.drain()"""
            # Extract channel_id from target
            if ":" in target:
                _, channel_id = target.split(":", 1)
            else:
                channel_id = target
            
            # Extract content and kwargs
            content = payload.get("content", "")
            send_kwargs = dict(payload.get("kwargs", {}))

            # Forward the idempotency key to adapters whose send_message can
            # embed it in the platform message, so a later was_delivered() can
            # confirm this (re-)send landed (effectively-once). Adapters with a
            # fixed signature are left untouched to stay backward-compatible.
            idempotency_key = payload.get("idempotency_key")
            if idempotency_key and self._send_accepts_idempotency_key():
                send_kwargs.setdefault("idempotency_key", idempotency_key)

            # Attempt delivery with retry
            success, error = await deliver_with_retry(
                self.adapter,
                channel_id,
                content,
                backoff=self.backoff,
                max_attempts=1,  # Single attempt per drain cycle
                platform=self.platform,
                **send_kwargs
            )
            
            # Preserve permanent and delivery-uncertain outcomes as terminal so
            # the outbox does not re-queue or blindly re-send them on later
            # drain cycles.
            if not success and error and (
                error.startswith(PERMANENT_ERROR_PREFIX)
                or error.startswith(UNCERTAIN_ERROR_PREFIX)
            ):
                raise _NoRetryDeliveryError(error)
            
            # Surface a transient failure (with its underlying error text) so the
            # outbox records it and its retry gate can honour any server
            # Retry-After hint carried in that text. Returning False would store
            # a generic "Delivery returned false" and lose the hint.
            if not success and error:
                raise _TransientDeliveryError(error)
            
            return success
        
        annotator = _annotate_recovered_payload if self.mark_recovered else None
        return await self.outbox.drain(
            sender,
            limit=limit,
            reconciler=self._build_reconciler(),
            recovery_annotator=annotator,
        )


__all__ = [
    "UnifiedDelivery",
    "create_delivery",
    "MessageSender",
    "deliver_with_retry", 
    "deliver_chunked",
    "DurableDelivery",
    "PartialDeliveryError",
    "PERMANENT_ERROR_PREFIX",
    "UNCERTAIN_ERROR_PREFIX",
]