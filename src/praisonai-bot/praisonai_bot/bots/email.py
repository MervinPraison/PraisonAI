"""
Email Bot implementation for PraisonAI.

Provides an email bot runtime with IMAP polling and SMTP sending,
command handling, and agent integration.

Requires: pip install praisonai-bot
"""

from __future__ import annotations

import asyncio
import email
import email.utils
import hashlib
import imaplib
import logging
import os
import smtplib
import time
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from praisonaiagents import Agent

from praisonai_bot.bots._protocol_mixin import ChatAdapterMixin, ChatCommandMixin, MessageHookMixin
from praisonaiagents.bots import (
    BotConfig,
    BotMessage,
    BotUser,
    BotChannel,
    MessageType,
    ProbeResult,
    HealthResult,
)

from ._session import BotSessionManager
from ._unknown_user import is_sender_allowed
from ._email_utils import decode_header_value, is_auto_reply, is_blocked_sender
from ._sender_check import sender_problem
from ._outbound_resilience import OutboundResilienceMixin

logger = logging.getLogger(__name__)

_MIN_UIDS_BEFORE_PRUNE = 128


class EmailBot(OutboundResilienceMixin, ChatAdapterMixin, ChatCommandMixin, MessageHookMixin):
    """Email bot runtime for PraisonAI agents.
    
    Connects an agent to email via IMAP/SMTP, handling incoming emails
    as messages and sending replies.
    
    Example:
        from praisonai_bot.bots import EmailBot
        from praisonaiagents import Agent
        
        agent = Agent(name="email_assistant")
        bot = EmailBot(
            token="app_password",  # Gmail app password
            email_address="bot@example.com",
            imap_server="imap.gmail.com",
            smtp_server="smtp.gmail.com",
            agent=agent,
        )
        
        await bot.start()
    
    Environment variables (if not passed directly):
        EMAIL_APP_PASSWORD: App password for authentication
        EMAIL_ADDRESS: Email address for the bot
        EMAIL_IMAP_SERVER: IMAP server (default: imap.gmail.com)
        EMAIL_SMTP_SERVER: SMTP server (default: smtp.gmail.com)
        EMAIL_SENDER_AUTH_SERVER: Mail server whose sender check counts
    """
    
    _outbound_platform = "email"
    _checks_narration_on_send = False
    
    def __init__(
        self,
        token: str,
        agent: Optional["Agent"] = None,
        config: Optional[BotConfig] = None,
        email_address: Optional[str] = None,
        imap_server: Optional[str] = None,
        smtp_server: Optional[str] = None,
        imap_port: int = 993,
        smtp_port: int = 587,
        sender_auth_server: Optional[str] = None,
        **kwargs,
    ):
        """Initialize the Email bot.
        
        Args:
            token: App password for email authentication
            agent: Optional agent to handle messages
            config: Optional bot configuration
            email_address: Bot's email address (or EMAIL_ADDRESS env var)
            imap_server: IMAP server hostname (or EMAIL_IMAP_SERVER env var)
            smtp_server: SMTP server hostname (or EMAIL_SMTP_SERVER env var)
            imap_port: IMAP port (default: 993 for SSL)
            smtp_port: SMTP port (default: 587 for STARTTLS)
            sender_auth_server: Name that your receiving mail server writes in its
                ``Authentication-Results`` header, such as ``mx.google.com``. Mail
                whose sender it did not confirm is dropped (or
                EMAIL_SENDER_AUTH_SERVER env var)
            **kwargs: Additional arguments for forward compatibility
        """
        self._extra_kwargs = kwargs
        self._token = token
        self._agent = agent
        self.config = config or BotConfig(token=token)
        
        # Initialize allow_silence from config
        self._allow_silence = getattr(self.config, 'allow_silence', False)
        
        # Email-specific config
        self._email_address = email_address or os.environ.get("EMAIL_ADDRESS", "")
        self._imap_server = imap_server or os.environ.get("EMAIL_IMAP_SERVER", "imap.gmail.com")
        self._smtp_server = smtp_server or os.environ.get("EMAIL_SMTP_SERVER", "smtp.gmail.com")
        self._imap_port = imap_port
        self._smtp_port = smtp_port
        if sender_auth_server is None:
            sender_auth_server = os.environ.get("EMAIL_SENDER_AUTH_SERVER")
        if sender_auth_server is not None and not sender_auth_server.strip():
            raise ValueError(
                "sender_auth_server is set but empty. Name the server, such as "
                "mx.google.com, or remove the setting."
            )
        self._sender_auth_server = sender_auth_server
        
        self._is_running = False
        self._bot_user: Optional[BotUser] = None
        self._imap: Optional[imaplib.IMAP4_SSL] = None
        
        self._message_handlers: List[Callable] = []
        self._command_handlers: Dict[str, Callable] = {}
        self._started_at: Optional[float] = None
        self._processed_uid_validity: Optional[bytes] = None
        self._processed_uids: set[bytes] = set()
        
        # Use helper to build session manager
        from ._session import build_session_manager
        self._session: BotSessionManager = build_session_manager(
            self.config,
            platform="email"
        )
        
        self._stop_event: Optional[asyncio.Event] = None
        self._poll_task: Optional[asyncio.Task] = None
    
    @property
    def platform(self) -> str:
        return "email"
    
    @property
    def capabilities(self) -> Dict[str, Any]:
        """Email has no real-time capabilities."""
        return {
            "live_edit": False,  # Email is immutable
            "reactions": False,  # No reactions in email
            "typing": False,  # No typing indicators
            "text_limit": 0,  # No practical limit
            "edit_rate_limit": 0,
            "reaction_rate_limit": 0,
        }
    
    async def start(self) -> None:
        """Start the Email bot (begin IMAP polling)."""
        if self._is_running:
            logger.warning("EmailBot already running")
            return
        
        if not self._email_address:
            raise ValueError(
                "Email address required. Set EMAIL_ADDRESS env var or pass email_address parameter."
            )
        
        if not self._token:
            raise ValueError(
                "App password required. Set EMAIL_APP_PASSWORD env var or pass token parameter."
            )
        
        if self._sender_auth_server is None and (
            self.config.allowed_users or getattr(self.config, "owner_user_id", None)
        ):
            logger.warning(
                "The email channel answers listed senders, but reads the sender from the "
                "From line only. Set sender_auth_server to the name your mail server writes "
                "in the Authentication-Results header (Gmail: mx.google.com)."
            )

        # Test connection
        probe = await self.probe()
        if not probe.ok:
            raise ConnectionError(f"Failed to connect to email server: {probe.error}")
        
        self._bot_user = BotUser(
            user_id=self._email_address,
            username=self._email_address,
            display_name=self._email_address.split("@")[0],
            is_bot=True,
        )
        
        self._is_running = True
        self._started_at = time.time()
        self._stop_event = asyncio.Event()
        
        # Start polling loop
        self._poll_task = asyncio.create_task(self._poll_loop())
        logger.info(f"EmailBot started for {self._email_address}")
    
    async def stop(self) -> None:
        """Stop the Email bot."""
        if not self._is_running:
            return
        
        self._is_running = False
        if self._stop_event:
            self._stop_event.set()
        
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        
        if self._imap:
            try:
                self._imap.logout()
            except Exception:
                pass
            self._imap = None
        
        logger.info("EmailBot stopped")
    
    async def _poll_loop(self) -> None:
        """Main polling loop for checking new emails."""
        poll_interval = self.config.polling_interval or 30.0  # Default 30s for email
        
        while self._is_running:
            try:
                await self._check_new_emails()
            except Exception as e:
                logger.error(f"Error checking emails: {e}")
            
            # Wait for next poll or stop signal
            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=poll_interval,
                )
                break  # Stop event was set
            except asyncio.TimeoutError:
                continue  # Normal timeout, continue polling
    
    async def _check_new_emails(self) -> None:
        """Check for new unread emails and process them."""
        loop = asyncio.get_event_loop()
        
        try:
            # Connect to IMAP
            imap = await loop.run_in_executor(
                None,
                lambda: imaplib.IMAP4_SSL(self._imap_server, self._imap_port)
            )
            await loop.run_in_executor(
                None,
                lambda: imap.login(self._email_address, self._token)
            )
            status, message_count = await loop.run_in_executor(None, lambda: imap.select("INBOX"))
            if status != "OK":
                raise imaplib.IMAP4.error("Could not select INBOX")

            _, uid_validity = imap.response("UIDVALIDITY")
            generation = uid_validity[0]
            if generation is not None and generation != self._processed_uid_validity:
                self._processed_uids.clear()
                self._processed_uid_validity = generation

            # Only expunged UIDs are safe to forget. Keep deduplication for
            # retained mail that a user may mark unread after it was handled.
            inbox_size = int(message_count[0] or 0)
            if len(self._processed_uids) > max(_MIN_UIDS_BEFORE_PRUNE, 2 * inbox_size):
                status, active_uids = await loop.run_in_executor(
                    None, lambda: imap.uid("SEARCH", None, "ALL")
                )
                if status == "OK" and active_uids and active_uids[0] is not None:
                    self._processed_uids.intersection_update(active_uids[0].split())

            # Search for unread emails. Use UIDs: sequence numbers shift down when
            # an older email leaves the inbox, so a new email could get the number
            # of one that was already processed and be skipped.
            _, message_uids = await loop.run_in_executor(
                None,
                lambda: imap.uid("SEARCH", None, "UNSEEN")
            )
            
            for num in message_uids[0].split():
                if not self._is_running:
                    break
                
                uid = num.decode()
                if num in self._processed_uids:
                    continue
                
                try:
                    _, msg_data = await loop.run_in_executor(
                        None,
                        lambda n=num: imap.uid("FETCH", n, "(RFC822)")
                    )
                    
                    if msg_data[0] is None:
                        continue
                    
                    raw_email = msg_data[0][1]
                    email_message = email.message_from_bytes(raw_email)
                    
                    # Check for auto-reply headers
                    if self._is_auto_reply(email_message):
                        logger.debug(f"Skipping auto-reply email: {uid}")
                        self._processed_uids.add(num)
                        continue
                    
                    # Parse sender
                    from_header = email_message.get("From", "")
                    sender_name, sender_email = email.utils.parseaddr(from_header)
                    # A non-ASCII name or subject arrives as RFC 2047 encoded
                    # words (``=?utf-8?b?...?=``); hand the agent the text.
                    sender_name = decode_header_value(sender_name)
                    
                    # Check for blocked senders
                    if self._is_blocked_sender(sender_email):
                        logger.debug(f"Skipping blocked sender: {sender_email}")
                        self._processed_uids.add(num)
                        continue
                    
                    if self._sender_auth_server is not None:
                        problem = sender_problem(email_message, self._sender_auth_server)
                        if problem:
                            logger.warning("Dropped email %s from %s: %s", uid, sender_email, problem)
                            self._processed_uids.add(num)
                            continue

                    # Extract body
                    body = self._extract_body(email_message)
                    subject = decode_header_value(email_message.get("Subject", "(No Subject)"))
                    message_id = email_message.get("Message-ID", uid)
                    references = email_message.get("References", "")
                    in_reply_to = email_message.get("In-Reply-To", "")
                    
                    # Create BotMessage
                    bot_message = BotMessage(
                        message_id=message_id,
                        content=f"Subject: {subject}\n\n{body}",
                        message_type=MessageType.TEXT,
                        sender=BotUser(
                            user_id=sender_email,
                            username=sender_email,
                            display_name=sender_name or sender_email,
                        ),
                        channel=BotChannel(
                            channel_id=sender_email,
                            name=sender_email,
                            channel_type="dm",
                        ),
                        reply_to=in_reply_to or None,
                        thread_id=references or message_id,
                        metadata={
                            "subject": subject,
                            "message_id": message_id,
                            "references": references,
                            "in_reply_to": in_reply_to,
                        },
                    )
                    
                    self._processed_uids.add(num)
                    
                    # Process message
                    await self._handle_message(bot_message)
                    
                except Exception as e:
                    logger.error(f"Error processing email {uid}: {e}")
            
            await loop.run_in_executor(None, imap.logout)
            
        except Exception as e:
            logger.error(f"IMAP error: {e}")
    
    def _is_auto_reply(self, msg: email.message.Message) -> bool:
        """Check if email is an auto-reply."""
        headers = {k: v for k, v in msg.items()}
        return is_auto_reply(headers)
    
    def _is_blocked_sender(self, sender: str) -> bool:
        """Check if sender should be blocked."""
        return is_blocked_sender(sender)
    
    def _extract_body(self, msg: email.message.Message) -> str:
        """Extract plain text body from email."""
        if msg.is_multipart():
            for part in msg.walk():
                content_type = part.get_content_type()
                if content_type == "text/plain":
                    payload = part.get_payload(decode=True)
                    if payload:
                        charset = part.get_content_charset() or "utf-8"
                        return payload.decode(charset, errors="replace")
        else:
            payload = msg.get_payload(decode=True)
            if payload:
                charset = msg.get_content_charset() or "utf-8"
                return payload.decode(charset, errors="replace")
        return ""
    
    async def _handle_message(self, message: BotMessage) -> None:
        """Handle an incoming email message."""
        # Fire message hooks (inbound gate: may drop or redact)
        if (await self.afire_message_received(message)).get("drop"):
            logger.debug("Message dropped by MESSAGE_RECEIVED hook")
            return

        # The same sender allow-list as every other channel: allowed_users, an
        # existing pairing, or unknown_user_policy="allow". Email has no
        # pairing prompt, so an unknown sender is dropped (and logged).
        sender = message.sender.user_id if message.sender else ""
        if not is_sender_allowed(self, sender, sender):
            logger.warning("Dropped email from %s: sender not allowed", sender)
            return
        
        # Check command prefix in subject
        subject = message.metadata.get("subject", "")
        if subject.startswith(self.config.command_prefix):
            parts = subject[len(self.config.command_prefix):].split(maxsplit=1)
            command = parts[0].lower() if parts else ""
            if command and command in self._command_handlers:
                try:
                    if denial := self.command_denial(sender, command):
                        await self.send_message(
                            channel_id=sender,
                            content={"subject": f"Re: {subject}", "body": denial},
                            reply_to=message.message_id,
                            thread_id=message.thread_id,
                        )
                        return
                    await self._command_handlers[command](message)
                except Exception as e:
                    logger.error(f"Command handler error: {e}")
                return
        
        # Call registered message handlers
        for handler in self._message_handlers:
            try:
                result = handler(message)
                if asyncio.iscoroutine(result):
                    await result
            except Exception as e:
                logger.error(f"Message handler error: {e}")
        
        # Process with agent if available
        if self._agent:
            try:
                # Extract just the body for the agent
                body = message.content
                if body.startswith("Subject:"):
                    body = body.split("\n\n", 1)[-1]
                
                response = await self._session.chat(
                    self._agent,
                    message.sender.user_id,
                    body,
                    chat_id=message.sender.user_id,
                    chat_type="dm",
                    user_name=message.sender.display_name or "",
                    message_id=message.message_id,
                    account=getattr(self.config, "account", "default"),
                )
                
                if response and not self._is_narrated_silence(response):
                    # Reply to the email
                    await self.send_message(
                        channel_id=message.sender.user_id,
                        content={
                            "subject": f"Re: {subject}" if subject else "Re: Your message",
                            "body": response,
                        },
                        reply_to=message.message_id,
                        thread_id=message.thread_id,
                    )
            except Exception as e:
                logger.error(f"Agent processing error: {e}")
    
    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        reply_to: Optional[str] = None,
        thread_id: Optional[str] = None,
    ) -> BotMessage:
        """Send an email message with optional CC and BCC recipients.
        
        Args:
            channel_id: Recipient email address
            content: Message content. Can be:
                - str: Plain text message body
                - dict: {"subject": str, "body": str, "html": str, "cc": str/list, "bcc": str/list}
            reply_to: Message-ID to reply to (sets In-Reply-To header)
            thread_id: References chain (sets References header)
            
        Returns:
            The sent message
        """
        # Fire sending hook
        content_str = content.get("body", "") if isinstance(content, dict) else str(content)
        send_result = await self.afire_message_sending(channel_id, content_str)
        if send_result.get("cancel"):
            return BotMessage(
                message_id="",
                content="",
                message_type=MessageType.TEXT,
                sender=self._bot_user,
                channel=BotChannel(channel_id=channel_id, name=channel_id),
                reply_to=reply_to,
                thread_id=thread_id,
                metadata={"silent": True},
            )
        content_str = send_result.get("content", content_str)
        
        # Parse content
        if isinstance(content, dict):
            subject = content.get("subject", "Message from PraisonAI")
            body = content_str
            html = content.get("html")
            cc = content.get("cc")
            bcc = content.get("bcc")
        else:
            subject = "Message from PraisonAI"
            body = content_str
            html = None
            cc = None
            bcc = None
        
        # Build email
        if html:
            msg = MIMEMultipart("alternative")
            msg.attach(MIMEText(body, "plain"))
            msg.attach(MIMEText(html, "html"))
        else:
            msg = MIMEText(body, "plain")
        
        msg["From"] = self._email_address
        msg["To"] = channel_id
        msg["Subject"] = subject
        
        # Add CC and BCC headers if provided
        from praisonaiagents.tools.email_tools import _parse_email_list
        all_recipients = [channel_id]
        if cc:
            cc_list = _parse_email_list(cc)
            msg["CC"] = ", ".join(cc_list)
            all_recipients.extend(cc_list)
        if bcc:
            bcc_list = _parse_email_list(bcc)
            all_recipients.extend(bcc_list)
            # Note: BCC is not added to headers (by design)
        
        # Generate unique Message-ID
        domain = self._email_address.split("@")[-1]
        message_id = f"<{hashlib.sha256(f'{time.time()}{channel_id}'.encode()).hexdigest()}@{domain}>"
        msg["Message-ID"] = message_id
        
        # Threading headers
        if reply_to:
            msg["In-Reply-To"] = reply_to
        if thread_id:
            msg["References"] = thread_id
        
        # Add auto-reply header to prevent loops
        msg["X-Auto-Reply"] = "yes"
        msg["Auto-Submitted"] = "auto-replied"
        
        # Send via SMTP with durable delivery: retry transient SMTP failures
        # with backoff and park the reply in the outbound DLQ on permanent
        # failure instead of dropping it.
        loop = asyncio.get_event_loop()
        await self.deliver_outbound(
            lambda: loop.run_in_executor(None, self._send_smtp, msg, all_recipients),
            channel_id=channel_id,
            reply_text=body,
            thread_id=thread_id,
            reply_to=reply_to,
        )
        
        # Create BotMessage for return
        bot_message = BotMessage(
            message_id=message_id,
            content=body,
            message_type=MessageType.TEXT,
            sender=self._bot_user,
            channel=BotChannel(channel_id=channel_id, name=channel_id),
            reply_to=reply_to,
            thread_id=thread_id,
            metadata={"subject": subject},
        )
        
        # Fire sent hook
        await self.afire_message_sent(channel_id, body, message_id)
        
        return bot_message
    
    def _send_smtp(self, msg: MIMEText, to_addrs: List[str]) -> None:
        """Send email via SMTP (sync, runs in executor)."""
        with smtplib.SMTP(self._smtp_server, self._smtp_port) as server:
            server.starttls()
            server.login(self._email_address, self._token)
            server.send_message(msg, to_addrs=to_addrs)
    
    async def edit_message(
        self,
        channel_id: str,
        message_id: str,
        content: Union[str, Dict[str, Any]],
    ) -> BotMessage:
        """Edit a message (not supported for email - sends new message)."""
        logger.warning("Email does not support message editing. Sending new message.")
        return await self.send_message(channel_id, content)
    
    async def delete_message(self, channel_id: str, message_id: str) -> bool:
        """Delete a message (not supported for email)."""
        logger.warning("Email does not support message deletion.")
        return False
    
    def on_command(self, command: str) -> Callable:
        """Decorator to register a command handler.
        
        Commands are detected from email subject lines starting with
        the command prefix (default: "/").
        
        Example:
            @bot.on_command("status")
            async def handle_status(message):
                await bot.send_message(message.channel.channel_id, "Bot is running!")
        """
        def decorator(func: Callable) -> Callable:
            self._command_handlers[command.lower()] = func
            return func
        return decorator
    
    async def send_typing(self, channel_id: str) -> None:
        """Send typing indicator (no-op for email)."""
        pass
    
    async def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Add a reaction (no-op for email)."""
        return False
    
    async def remove_reaction(self, channel_id: str, message_id: str, emoji: str) -> bool:
        """Remove a reaction (no-op for email)."""
        return False
    
    async def get_user(self, user_id: str) -> Optional[BotUser]:
        """Get user information."""
        return BotUser(user_id=user_id, username=user_id)
    
    async def get_channel(self, channel_id: str) -> Optional[BotChannel]:
        """Get channel information."""
        return BotChannel(channel_id=channel_id, name=channel_id, channel_type="dm")
    
    async def probe(self) -> ProbeResult:
        """Test email server connectivity."""
        start_time = time.time()
        
        try:
            loop = asyncio.get_event_loop()
            
            # Test IMAP
            imap = await loop.run_in_executor(
                None,
                lambda: imaplib.IMAP4_SSL(self._imap_server, self._imap_port)
            )
            await loop.run_in_executor(
                None,
                lambda: imap.login(self._email_address, self._token)
            )
            await loop.run_in_executor(None, imap.logout)
            
            elapsed_ms = (time.time() - start_time) * 1000
            
            return ProbeResult(
                ok=True,
                platform="email",
                elapsed_ms=elapsed_ms,
                bot_username=self._email_address,
            )
        except Exception as e:
            return ProbeResult(
                ok=False,
                platform="email",
                error=str(e),
            )
    
    async def health(self) -> HealthResult:
        """Get health status of the email bot."""
        return await self._default_health()
