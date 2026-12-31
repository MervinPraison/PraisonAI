"""
Linear Bot implementation for PraisonAI.

Supports Linear agent integration via AgentSession webhooks.

Usage:
    bot = LinearBot(token="linear-oauth-token", agent=agent, 
                   signing_secret="webhook-secret")
    await bot.start()
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any, Callable, Dict, List, Optional, TYPE_CHECKING, Union

if TYPE_CHECKING:
    from praisonaiagents import Agent

from praisonai_bot.bots._protocol_mixin import ChatCommandMixin, MessageHookMixin
from praisonaiagents.bots import (
    BotConfig,
    BotMessage,
    BotUser,
    BotChannel,
    MessageType,
)

from ._rate_limit import RateLimiter
from ._ack import AckReactor
from ._outbound_resilience import OutboundResilienceMixin
from ._unknown_user import is_open_channel_sender_allowed
from ._webhook_lifecycle import (
    WEBHOOK_SHUTDOWN_TIMEOUT,
    drain_tasks,
    stop_aiohttp_server,
)

logger = logging.getLogger(__name__)

# Linear GraphQL endpoint
LINEAR_API_BASE = "https://api.linear.app/graphql"


class LinearBot(OutboundResilienceMixin, ChatCommandMixin, MessageHookMixin):
    """Linear bot runtime for PraisonAI agents.

    Connects an agent to Linear via AgentSession webhooks, handling
    mentions, assignments, and providing full bot functionality.

    Example:
        from praisonai_bot.bots import LinearBot
        from praisonaiagents import Agent

        agent = Agent(name="assistant")
        bot = LinearBot(
            token="YOUR_OAUTH_TOKEN",
            signing_secret="YOUR_WEBHOOK_SECRET",
            agent=agent,
        )

        await bot.start()
    """

    _outbound_platform = "linear"

    def __init__(
        self,
        token: str = "",
        agent: Optional["Agent"] = None,
        config: Optional[BotConfig] = None,
        signing_secret: str = "",
        webhook_port: int = 8080,
        webhook_path: str = "/webhook",
        **kwargs,
    ):
        # Store extra kwargs for forward compatibility
        self._extra_kwargs = kwargs
        
        # Determine token source for proper authorization format
        self._oauth_token = token or os.environ.get("LINEAR_OAUTH_TOKEN", "")
        self._api_key = os.environ.get("LINEAR_API_KEY", "") if not self._oauth_token else ""
        self._token = self._oauth_token or self._api_key
        self._is_oauth = bool(self._oauth_token)
        self._agent = agent
        self.config = config or BotConfig(token=self._token, mode="webhook")
        self._signing_secret = signing_secret or os.environ.get("LINEAR_WEBHOOK_SECRET", "")
        self._webhook_port = webhook_port
        self._webhook_path = webhook_path

        self._is_running = False
        self._started_at: Optional[float] = None
        self._bot_user: Optional[BotUser] = None
        
        # Use helper to build session manager
        from ._session import build_session_manager
        self._session_mgr = build_session_manager(
            self.config,
            platform="linear"
        )
        self._message_handlers: List[Callable] = []
        self._runner: Any = None
        self._site: Any = None
        self._http_session: Any = None
        self._background_tasks: set = set()
        self._rate_limiter = RateLimiter.for_platform("linear")
        self._ack: AckReactor = AckReactor(
            ack_emoji=self.config.ack_emoji,
            done_emoji=self.config.done_emoji,
            scope=getattr(self.config, "ack_scope", "group-mentions"),
        )

        # ChatCommandMixin setup
        self._command_handlers: Dict[str, Callable] = {}
        self._command_info: Dict[str, Dict[str, Any]] = {}

        # Register built-in commands
        self._register_builtins("_session_mgr")

    # ── Properties ──────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def platform(self) -> str:
        return "linear"

    @property
    def bot_user(self) -> Optional[BotUser]:
        return self._bot_user

    # ── Lifecycle ───────────────────────────────────────────────────

    async def start(self) -> None:
        """Start the Linear webhook server."""
        if self._is_running:
            return

        if not self._token:
            raise ValueError("LINEAR_OAUTH_TOKEN or LINEAR_API_KEY required")
            
        if not self._signing_secret:
            from praisonai_bot.bots.webhook_security import webhooks_require_verification

            if webhooks_require_verification():
                logger.warning(
                    "LINEAR_WEBHOOK_SECRET not set - inbound webhooks will be "
                    "rejected (fail-closed). Set the secret, or set "
                    "PRAISONAI_INSECURE_WEBHOOKS=true for local dev only."
                )
            else:
                logger.warning(
                    "LINEAR_WEBHOOK_SECRET not set and PRAISONAI_INSECURE_WEBHOOKS "
                    "is enabled - webhook signatures will NOT be verified."
                )

        logger.info(f"Starting Linear bot on port {self._webhook_port}")
        
        try:
            import aiohttp
            from aiohttp import web
        except ImportError:
            raise ImportError("aiohttp required: pip install aiohttp")

        # Create HTTP session for API calls
        self._http_session = aiohttp.ClientSession()

        # Create webhook server
        app = web.Application()
        app.router.add_post(self._webhook_path, self._handle_webhook)
        app.router.add_get(self._webhook_path, self._handle_webhook_verify)
        
        self._runner = web.AppRunner(
            app, shutdown_timeout=WEBHOOK_SHUTDOWN_TIMEOUT
        )
        await self._runner.setup()
        
        from praisonai_bot.bots.webhook_security import webhook_bind_host

        host = webhook_bind_host(
            self._signing_secret, server="Linear webhook", hint="Set LINEAR_WEBHOOK_SECRET"
        )
        self._site = web.TCPSite(self._runner, host, self._webhook_port)
        await self._site.start()

        self._is_running = True
        self._started_at = time.time()
        
        # Get bot user info
        await self._fetch_bot_user()
        
        logger.info(f"Linear bot started on http://{host}:{self._webhook_port}{self._webhook_path}")

    async def drain(self, timeout: float) -> int:
        """Stop accepting new Linear webhooks and let in-flight turns finish."""
        if self._site is not None:
            site, self._site = self._site, None
            await site.stop()
        return await drain_tasks(
            self._background_tasks, session_mgr=self._session_mgr, timeout=timeout
        )

    async def stop(self) -> None:
        """Stop the Linear webhook server."""
        if (
            not self._is_running
            and self._site is None
            and self._runner is None
            and not self._background_tasks
        ):
            return

        logger.info("Stopping Linear bot...")
        site, self._site = self._site, None
        runner, self._runner = self._runner, None
        await stop_aiohttp_server(site, runner, tasks=self._background_tasks)

        # Close HTTP session
        if self._http_session:
            await self._http_session.close()
            self._http_session = None

        self._is_running = False
        self._started_at = None
        logger.info("Linear bot stopped")

    # ── Webhook Handling ─────────────────────────────────────────────

    async def _handle_webhook_verify(self, request) -> Any:
        """Handle webhook verification (GET request)."""
        from aiohttp import web
        return web.Response(status=200, text="Linear webhook endpoint")

    async def _handle_webhook(self, request) -> Any:
        """Handle incoming Linear webhooks."""
        from aiohttp import web
        
        try:
            # Read raw body for signature verification
            raw_body = await request.read()
            
            from praisonai_bot.bots.webhook_security import webhooks_require_verification

            if self._signing_secret:
                signature = request.headers.get("Linear-Signature", "")
                if not self._verify_signature(raw_body, signature):
                    logger.warning("Invalid webhook signature")
                    return web.Response(status=401, text="Invalid signature")
            elif webhooks_require_verification():
                logger.warning("Webhook rejected: signing secret not configured")
                return web.Response(status=401, text="Webhook verification not configured")
            
            # Parse JSON body
            try:
                body = json.loads(raw_body.decode('utf-8'))
            except (json.JSONDecodeError, UnicodeDecodeError) as e:
                logger.error(f"Invalid JSON payload: {e}")
                return web.Response(status=400, text="Invalid JSON")
                
            # Check timestamp for replay protection (Linear recommendation: 60s window)
            webhook_timestamp = body.get("webhookTimestamp", 0)
            if webhook_timestamp:
                time_diff = abs(time.time() * 1000 - webhook_timestamp)
                if time_diff > 60_000:  # 60 seconds in milliseconds
                    logger.warning(f"Webhook timestamp too old: {time_diff}ms")
                    return web.Response(status=401, text="Timestamp too old")
            
            # Get event type (Linear sends Linear-Event header; fall back to body["type"])
            event_type = request.headers.get("Linear-Event", "") or str(body.get("type") or "")
            
            # Process webhook in background to avoid blocking
            task = asyncio.create_task(self._process_webhook(event_type, body))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
            
            return web.Response(status=200, text="OK")
            
        except Exception as e:
            logger.error(f"Webhook handling error: {e}")
            return web.Response(status=500, text="Internal error")

    def _verify_signature(self, body: bytes, signature: str) -> bool:
        """Verify Linear webhook signature using shared HMAC-SHA256 helper."""
        from praisonai_bot.bots.webhook_security import verify_hmac

        return verify_hmac(self._signing_secret, body, signature)

    async def _process_webhook(self, event_type: str, body: Dict[str, Any]) -> None:
        """Process webhook events."""
        try:
            resolved_type = event_type or str(body.get("type") or "")
            logger.debug(f"Processing {resolved_type} event")
            
            if resolved_type in ("AgentSessionEvent", "AgentSession"):
                await self._handle_agent_session(body)
            elif resolved_type == "Comment":
                await self._handle_comment(body)
            elif resolved_type == "Issue":
                await self._handle_issue(body)
            else:
                logger.debug(f"Ignoring {resolved_type} event")
                
        except Exception as e:
            logger.error(f"Error processing {event_type} webhook: {e}")

    @staticmethod
    def _extract_session_sender(
        action: str,
        body: Dict[str, Any],
        session_data: Dict[str, Any],
        activity_data: Dict[str, Any],
    ) -> tuple[str, str]:
        """Return ``(user_id, display_name)`` for the triggering user.

        For ``prompted`` follow-ups, prefer the ``agentActivity`` user/creator
        so a follow-up from an unauthorized user on an existing session cannot
        inherit the original session creator's admission.
        """
        def _from_dict(obj: Any, id_keys: tuple[str, ...], user_keys: tuple[str, ...]) -> tuple[str, str]:
            if not isinstance(obj, dict):
                return "", ""
            for key in user_keys:
                actor = obj.get(key)
                if isinstance(actor, dict):
                    uid = str(actor.get("id") or "")
                    name = str(actor.get("name") or "")
                    if uid or name:
                        return uid, name
            for key in id_keys:
                uid = str(obj.get(key) or "")
                if uid:
                    return uid, ""
            return "", ""

        actor_obj = body.get("actor")
        actor_pair = (
            (str(actor_obj.get("id") or ""), str(actor_obj.get("name") or ""))
            if isinstance(actor_obj, dict)
            else ("", "")
        )
        session_pair = _from_dict(
            session_data, ("creatorId", "userId"), ("creator", "user")
        )
        activity_pair = _from_dict(
            activity_data, ("userId", "creatorId"), ("user", "creator")
        )

        candidates = (
            (activity_pair, actor_pair, session_pair)
            if action == "prompted"
            else (session_pair, actor_pair, activity_pair)
        )
        for uid, name in candidates:
            if uid:
                return uid, name
        return "", ""

    async def _handle_agent_session(self, body: Dict[str, Any]) -> None:
        """Handle Linear AgentSessionEvent (and legacy AgentSession) webhooks."""
        action = body.get("action")
        if action not in ("created", "create", "prompted"):
            return

        session_data = body.get("agentSession")
        if not isinstance(session_data, dict):
            session_data = body.get("data")
        if not isinstance(session_data, dict):
            logger.warning("Missing session or issue data")
            return

        session_id = session_data.get("id")
        issue_data = session_data.get("issue")
        if not isinstance(issue_data, dict):
            issue_data = {}
        if not issue_data and session_data.get("issueId"):
            issue_data = {"id": session_data["issueId"]}

        if not session_id or not issue_data:
            logger.warning("Missing session or issue data")
            return

        activity_data = (
            body.get("agentActivity")
            if isinstance(body.get("agentActivity"), dict)
            else {}
        )

        # Unset when an automation or another agent opened the session.
        user_id, sender_name = self._extract_session_sender(
            action, body, session_data, activity_data
        )
        if not self._is_admitted(user_id, issue_data):
            logger.warning(
                "Linear: no answer to user %s: the access settings of this channel do not admit them.",
                user_id or "(unknown)")
            return

        issue_id = issue_data.get("id", "")
        if action == "prompted":
            content = activity_data.get("content")
            if isinstance(content, dict):
                message_text = str(content.get("body") or content.get("text") or "").strip()
            elif isinstance(content, str):
                message_text = content.strip()
            else:
                message_text = str(
                    activity_data.get("body") or body.get("promptContext") or ""
                ).strip()
            if not message_text:
                logger.warning("Missing prompt text in Linear prompted event")
                return
            message_id = str(activity_data.get("id") or session_id)
        else:
            issue_title = issue_data.get("title", "")
            issue_description = issue_data.get("description", "")

            message_text = f"Issue: {issue_title}"
            if issue_description:
                message_text += f"\n\n{issue_description}"
            comment = session_data.get("comment")
            comment_body = comment.get("body", "") if isinstance(comment, dict) else ""
            if comment_body:
                message_text += f"\n\n{comment_body}"
            message_id = str(session_id)

        bot_message = BotMessage(
            message_id=message_id,
            content=message_text,
            message_type=MessageType.TEXT,
            channel=BotChannel(channel_id=issue_id, name=f"Issue {issue_data.get('identifier', '')}"),
            sender=BotUser(user_id=user_id or "linear-system", display_name=sender_name or "Linear"),
            timestamp=time.time(),
            metadata={"issue": issue_data, "session_id": session_id, "action": action}
        )

        # Process with agent
        await self._handle_agent_message(bot_message)

    def _is_admitted(self, user_id: str, issue: Dict[str, Any]) -> bool:
        """Whether the access settings admit the user. ``allowed_channels`` lists issues or teams."""
        team, name = issue.get("team") or {}, str(issue.get("identifier") or "")
        places = [issue.get("id"), name, issue.get("teamId"), team.get("id"),
                  team.get("key") or name.rpartition("-")[0]]  # "ENG-7" is an issue of the team "ENG"
        return any(is_open_channel_sender_allowed(self, user_id, place) for place in list(filter(None, places)) or [""])

    async def _handle_comment(self, body: Dict[str, Any]) -> None:
        """Handle Comment events."""
        # For future implementation - comment threads
        logger.debug("Comment event received")

    async def _handle_issue(self, body: Dict[str, Any]) -> None:
        """Handle Issue events."""
        # For future implementation - issue updates
        logger.debug("Issue event received")

    async def _handle_agent_message(self, message: BotMessage) -> None:
        """Process message with the agent."""
        # Passive inbound liveness: Linear routes webhook events straight to the
        # session manager rather than through fire_message_received, so refresh
        # the inbound timestamp here to keep the health monitor's stale-socket
        # signal accurate for this adapter.
        self._note_inbound()
        if not self._agent:
            logger.warning("No agent configured")
            return

        try:
            user_id = message.sender.user_id if message.sender else "unknown"
            session_id = message.metadata.get("session_id") if message.metadata else None

            # Use BotSessionManager.chat() which handles history isolation and run_in_executor
            response = await self._session_mgr.chat(self._agent, user_id, message.content)

            # Send response back to Linear
            if response and message.metadata:
                issue_id = message.metadata.get("issue", {}).get("id", "")
                send_result = await self.afire_message_sending(issue_id, str(response))
                if send_result["cancel"]:
                    return
                await self._send_comment(
                    issue_id=issue_id,
                    comment=send_result["content"],
                    session_id=session_id,
                )
                await self.afire_message_sent(issue_id, send_result["content"])

        except Exception as e:
            logger.error(f"Error processing agent message: {e}")

    # ── Linear API Methods ──────────────────────────────────────────

    async def _fetch_bot_user(self) -> None:
        """Fetch bot user information from Linear API."""
        try:
            query = """query {
              viewer { id name email }
            }"""
            
            data = await self._gql_query(query)
            viewer = data.get("viewer", {})
            
            if viewer:
                self._bot_user = BotUser(
                    user_id=viewer.get("id", ""),
                    display_name=viewer.get("name", "Linear Bot"),
                    metadata=viewer
                )
                logger.info(f"Connected as: {self._bot_user.display_name}")
            
        except Exception as e:
            logger.warning(f"Could not fetch bot user: {e}")

    async def _send_comment(self, issue_id: str, comment: str, session_id: Optional[str] = None) -> None:
        """Send a comment to a Linear issue. A failure is only logged."""
        try:
            await self._post_comment(issue_id, comment)

            # Optionally update agent session status
            if session_id:
                await self._update_agent_session(session_id, "response", comment)
        except Exception as e:
            logger.error(f"Error sending comment: {e}")

    async def _post_comment(self, issue_id: str, comment: str) -> None:
        """Post a comment to a Linear issue; raises when Linear did not take it."""
        mutation = """mutation($input: CommentCreateInput!) {
          commentCreate(input: $input) {
            success
            comment { id url }
          }
        }"""
        data = await self._gql_query(
            mutation, {"input": {"issueId": issue_id, "body": comment}}
        )
        if not ((data or {}).get("commentCreate") or {}).get("success"):
            raise RuntimeError("Linear did not accept the comment")
        logger.info(f"Comment posted to issue {issue_id}")

    async def _update_agent_session(self, session_id: str, activity_type: str, content: str) -> None:
        """Update agent session with activity."""
        try:
            mutation = """mutation($input: AgentActivityCreateInput!) {
              agentActivityCreate(input: $input) {
                success
              }
            }"""
            
            variables = {
                "input": {
                    "agentSessionId": session_id,
                    "type": activity_type,
                    "content": content
                }
            }
            
            await self._gql_query(mutation, variables)
            
        except Exception as e:
            logger.debug(f"Could not update agent session: {e}")

    async def _gql_query(self, query: str, variables: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Execute GraphQL query against Linear API."""
        if not self._http_session:
            raise RuntimeError("HTTP session not initialized")
            
        # OAuth tokens require Bearer prefix, API keys are sent raw
        auth_header = f"Bearer {self._token}" if self._is_oauth else self._token
        headers = {
            "Authorization": auth_header,
            "Content-Type": "application/json"
        }
        
        payload = {
            "query": query,
            "variables": variables or {}
        }
        
        import aiohttp
        async with self._http_session.post(
            LINEAR_API_BASE,
            headers=headers,
            data=json.dumps(payload),
            timeout=aiohttp.ClientTimeout(total=30),
        ) as response:
            data = await response.json()
            
            if "errors" in data:
                raise RuntimeError(f"Linear API error: {data['errors']}")
                
            return data.get("data", {})

    # ── Agent Integration ───────────────────────────────────────────

    def set_agent(self, agent: "Agent") -> None:
        """Set the agent that handles messages."""
        self._agent = agent

    def get_agent(self) -> Optional["Agent"]:
        """Get the current agent."""
        return self._agent

    # ── Message Sending ─────────────────────────────────────────────

    async def send_message(
        self,
        channel_id: str,
        content: Union[str, Dict[str, Any]],
        reply_to: Optional[str] = None,
        thread_id: Optional[str] = None,
        **kwargs
    ) -> BotMessage:
        """Send a message (comment) to a Linear issue."""
        text = content if isinstance(content, str) else str(content)
        try:
            # Durable delivery: retry transient failures with backoff and park
            # the reply in the outbound DLQ on permanent failure instead of
            # dropping it.
            await self.deliver_outbound(
                lambda: self._post_comment(channel_id, text),
                channel_id=channel_id,
                reply_text=text,
                thread_id=thread_id,
                reply_to=reply_to,
            )
            return BotMessage(
                message_id=f"linear-{channel_id}-{int(time.time())}",
                content=text,
                message_type=MessageType.TEXT,
                channel=BotChannel(channel_id=channel_id, name="Linear Issue"),
                sender=self._bot_user or BotUser(user_id="linear-bot", display_name="Linear Bot"),
                timestamp=time.time(),
                reply_to=reply_to,
                thread_id=thread_id,
                metadata={"linear_channel": channel_id}
            )
        except Exception as e:
            logger.error(f"Failed to send message: {e}")
            # Return a failed message rather than None to maintain protocol
            return BotMessage(
                message_id=f"linear-failed-{int(time.time())}",
                content=text,
                message_type=MessageType.TEXT,
                channel=BotChannel(channel_id=channel_id, name="Linear Issue"),
                sender=self._bot_user or BotUser(user_id="linear-bot", display_name="Linear Bot"),
                timestamp=time.time(),
                reply_to=reply_to,
                thread_id=thread_id,
                metadata={"error": str(e), "linear_channel": channel_id}
            )