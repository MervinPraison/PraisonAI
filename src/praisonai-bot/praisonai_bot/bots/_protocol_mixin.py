"""
Mixins for bot protocol implementations.

ChatAdapterMixin — run state, agent and handler registration of a chat adapter.
ChatCommandMixin — ``register_command`` / ``list_commands`` (DRY).
MessageHookMixin — fire MESSAGE_RECEIVED / MESSAGE_SENDING / MESSAGE_SENT hooks (DRY).
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import time
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set

from praisonaiagents.bots import ChatCommandInfo

if TYPE_CHECKING:
    from praisonaiagents import Agent
    from praisonaiagents.bots import BotMessage, BotUser

logger = logging.getLogger(__name__)
_MAX_SENT_MESSAGES = 1_024

# One thread for each event loop: message hooks run one at a time, as they did on the loop.
_HOOK_THREADS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
# Set while a message hook runs. A message that the hook sends must not wait for the hook to end.
_IN_MESSAGE_HOOK: contextvars.ContextVar[bool] = contextvars.ContextVar("in_message_hook", default=False)


class ChatAdapterMixin:
    """Run state, agent and handler registration shared by the chat adapters.

    Expects the host class to set ``_is_running``, ``_bot_user``, ``_agent``,
    ``_message_handlers`` and ``_command_handlers``.
    """

    @property
    def is_running(self) -> bool:
        return self._is_running

    @property
    def bot_user(self) -> Optional[BotUser]:
        return self._bot_user

    def set_agent(self, agent: Agent) -> None:
        """Set the agent that handles messages."""
        self._agent = agent

    def get_agent(self) -> Optional[Agent]:
        """Get the current agent."""
        return self._agent

    def on_message(self, handler: Callable[[BotMessage], Any]) -> Callable:
        """Register a message handler."""
        self._message_handlers.append(handler)
        return handler

    def on_command(self, command: str) -> Callable:
        """Decorator to register a command handler."""
        def decorator(func: Callable) -> Callable:
            self._command_handlers[command] = func
            return func
        return decorator


class ChatCommandMixin:
    """Mixin that satisfies the ChatCommandProtocol interface.

    Expects the host class to have ``_command_handlers: Dict[str, Callable]``.

    Channel-specific command filtering:
        Pass ``channels=["telegram", "discord"]`` to ``register_command``
        to restrict a command to specific platforms.  If *channels* is
        empty/None the command is available everywhere.
    """

    _command_info: Dict[str, ChatCommandInfo]
    _command_channels: Dict[str, Set[str]]

    def register_command(
        self,
        name: str,
        handler: Callable,
        description: str = "",
        usage: Optional[str] = None,
        channels: Optional[List[str]] = None,
    ) -> None:
        """Register a chat command handler (ChatCommandProtocol).

        Args:
            name: Command name (without /).
            handler: Callable to invoke.
            description: Human-readable description.
            usage: Usage string shown in help.
            channels: Optional list of platform names this command is
                restricted to (e.g. ``["telegram", "slack"]``).
                ``None`` or ``[]`` means available on all platforms.
        """
        self._command_handlers[name] = handler  # type: ignore[attr-defined]
        if not hasattr(self, '_command_info'):
            self._command_info = {}
        if not hasattr(self, '_command_channels'):
            self._command_channels = {}
        self._command_info[name] = ChatCommandInfo(
            name=name, description=description, usage=usage
        )
        if channels:
            self._command_channels[name] = {c.lower() for c in channels}

    def _register_builtins(
        self,
        session_attr: str,
        user_id: Optional[str] = None,
        with_stop: bool = True,
        with_route: bool = False,
    ) -> None:
        """Register the built-in /status, /new, /help and /stop commands.

        *session_attr* names the attribute that holds the session manager;
        *user_id* replaces the sender on a single-user channel. *with_route*
        lets /new reset the session of the chat, as a shared per_chat group has.
        """
        from ._commands import format_help, format_status, handle_stop_command

        def _user(msg):
            return user_id or (msg.sender.user_id if msg.sender else "unknown")

        async def _status(msg):
            return format_status(self._agent, self.platform, self._started_at, self._is_running)

        async def _new(msg):
            route = {}
            if with_route:  # the route chat() gets
                route = {
                    "account": getattr(self.config, "account", "default"),
                    "chat_id": msg.channel.channel_id if msg.channel else "",
                    "chat_type": msg.channel.channel_type if msg.channel else "",
                }
            getattr(self, session_attr).reset(_user(msg), **route)
            return "Session reset. Send a message to start a new conversation."

        async def _help(msg):
            extra = {
                name: info.description
                for name, info in self._command_info.items()
                if name not in builtins
            }
            return format_help(self._agent, self.platform, extra or None)

        async def _stop(msg):
            return handle_stop_command(getattr(self, session_attr), _user(msg))

        builtins = {
            "status": (_status, "Show bot status and info"),
            "new": (_new, "Reset conversation session"),
            "help": (_help, "Show this help message"),
        }
        if with_stop:
            builtins["stop"] = (_stop, "Cancel the current agent run")
        for name, (handler, description) in builtins.items():
            self.register_command(name, handler, description=description)

    def list_commands(self, platform: Optional[str] = None) -> list:
        """List all registered chat commands (ChatCommandProtocol).

        Args:
            platform: If provided, only return commands available on
                this platform.  Builtins are always returned.
        """
        builtin_names = {"status", "new", "help", "stop"}
        builtins = [
            ChatCommandInfo(name="status", description="Show bot status and info"),
            ChatCommandInfo(name="new", description="Reset conversation session"),
            ChatCommandInfo(name="help", description="Show this help message"),
            ChatCommandInfo(name="stop", description="Cancel current agent task"),
        ]
        custom_all = getattr(self, '_command_info', {})
        channels_map = getattr(self, '_command_channels', {})
        if platform:
            plat = platform.lower()
            custom = [
                info for name, info in custom_all.items()
                if name not in builtin_names and (name not in channels_map or plat in channels_map[name])
            ]
        else:
            custom = [
                info for name, info in custom_all.items()
                if name not in builtin_names
            ]
        file_custom = self._file_command_infos(
            builtin_names | {info.name for info in custom}
        )
        return builtins + custom + file_custom

    def _file_command_infos(self, taken_names: Optional[Set[str]] = None) -> list:
        """Return ``ChatCommandInfo`` for exposed file-based custom commands.

        Bridges ``.praisonai/commands/*.md`` (and plugin-bundle commands) into
        the merged command list (Issue #3729) via the adapter's
        ``_custom_command_resolver`` when present. Builtins and adapter-registered
        commands keep precedence: a file command whose name is already ``taken``
        is skipped (builtin/registered wins, matching the code registry policy).
        Best-effort — never raises.
        """
        resolver = getattr(self, '_custom_command_resolver', None)
        if resolver is None:
            return []
        taken = taken_names or set()
        infos: list = []
        try:
            for name, description in resolver.descriptions().items():
                if name in taken:
                    logger.debug(
                        "Custom command /%s shadowed by a builtin/registered "
                        "command; keeping precedence.", name
                    )
                    continue
                infos.append(ChatCommandInfo(name=name, description=description))
        except Exception:  # noqa: BLE001 — help/menu must never raise
            return []
        return infos

    def render_custom_command(
        self, name: str, arguments: str = "", working_dir: Optional[str] = None
    ) -> Optional[str]:
        """Resolve a file-based custom command into a chat-turn body.

        Called by an adapter's catch-all ``/name`` handler on a miss against
        builtins/registered handlers (Issue #3729): renders
        ``.praisonai/commands/{name}.md`` (``$ARGUMENTS``/``@file``, shell off
        unless opted in) so it can be submitted as the user turn via the normal
        session ``chat`` path. Returns ``None`` when no resolver is configured
        or the command is unknown/not exposed, so the caller falls through to
        normal chat. Best-effort — never raises.
        """
        resolver = getattr(self, '_custom_command_resolver', None)
        if resolver is None:
            return None
        try:
            return resolver.render(name, arguments=arguments, working_dir=working_dir)
        except Exception:  # noqa: BLE001 — dispatch must never raise
            return None

    def command_denial(self, user_id: str, command: str) -> Optional[str]:
        """The reply when *user_id* may not run *command*, else ``None``.

        Applies ``admin_users`` and ``user_allowed_commands`` from the channel
        config; with neither set every command stays available.
        """
        from ._commands import build_command_access_policy

        policy = getattr(self, '_command_policy', None) or build_command_access_policy(
            getattr(self, 'config', None), getattr(self, 'platform', '')
        )
        if policy.can_run(user_id, command):
            return None
        return f"⛔ You are not permitted to run /{command}"

    def is_command_allowed(self, name: str, platform: Optional[str] = None) -> bool:
        """Check if a command is allowed on the given platform."""
        channels_map = getattr(self, '_command_channels', {})
        if name not in channels_map:
            return True  # No restriction
        if not platform:
            return True
        return platform.lower() in channels_map[name]

    def build_command_menu_entries(
        self, user_id: Optional[str] = None
    ) -> List[tuple]:
        """Build ``(name, description)`` pairs for the native command menu.

        Sources the shared :class:`CommandRegistry` (the single source of
        truth for built-in commands) and merges in any adapter-registered
        custom commands, filtered by the platform command-channel map and the
        per-command :class:`CommandAccessPolicy` when both are available.

        Args:
            user_id: The user the menu is being built for. When provided and a
                ``_command_policy`` exists, entries are filtered to the
                commands that user may run. When ``None`` the full (unfiltered)
                menu is returned.

        Returns:
            A sorted list of ``(name, description)`` tuples, or ``[]`` if the
            registry is unavailable.
        """
        registry = getattr(self, '_command_registry', None)
        if registry is None:
            try:
                from ._commands import get_command_registry

                registry = get_command_registry()
            except Exception:  # noqa: BLE001 — menu building must never raise
                return []

        platform = getattr(self, 'platform', None)

        extra: Dict[str, str] = {}
        info_map = getattr(self, '_command_info', {}) or {}
        for name in getattr(self, '_command_handlers', {}) or {}:
            if not self.is_command_allowed(name, platform):
                continue
            info = info_map.get(name)
            extra[name] = getattr(info, 'description', '') or "Custom command"

        # File-based / entry-point custom commands (Issue #3729): include them in
        # the native command menu so typed-``/`` autocomplete lists them too.
        # Builtins and adapter-registered handlers keep precedence: only add a
        # file command whose name is not already a builtin (in the registry) or
        # an adapter-registered handler (already in ``extra``). Best-effort — a
        # resolver error never breaks native-menu building.
        resolver = getattr(self, '_custom_command_resolver', None)
        if resolver is not None:
            try:
                builtin_names = registry.get_command_names()
            except Exception:  # noqa: BLE001
                builtin_names = set()
            try:
                for name, description in resolver.descriptions().items():
                    if name in extra or name in builtin_names:
                        continue
                    extra[name] = description or "Custom command"
            except Exception:  # noqa: BLE001 — menu building must never raise
                pass

        policy = getattr(self, '_command_policy', None)
        try:
            return registry.menu_entries(
                platform=platform or "unknown",
                policy=policy,
                user_id=user_id,
                extra_commands=extra,
            )
        except Exception:  # noqa: BLE001 — menu building must never raise
            return []

    async def publish_command_menu(self, entries: List[tuple]) -> None:
        """Project command entries into the platform's native command menu.

        Adapters override this to register commands so typed-``/`` autocomplete
        works out of the box (Telegram ``set_my_commands``; Discord application
        commands; Slack subcommand map). The base implementation is a no-op so
        platforms that do not support native menus—or have not implemented the
        capability yet—degrade gracefully.

        Args:
            entries: ``(name, description)`` pairs from
                :meth:`build_command_menu_entries`.
        """
        return None


class MessageHookMixin:
    """Mixin that fires MESSAGE_RECEIVED / MESSAGE_SENDING / MESSAGE_SENT hooks.

    All bot adapters inherit this so hook wiring is DRY.
    Expects the host class to have:
      - ``platform`` (str property)
      - ``_agent`` (optional Agent with hook_runner)

    Zero overhead when no hooks are registered — all attribute access
    is guarded by ``getattr`` checks.
    """

    # Most callers pass generated replies. Adapters that also use this hook
    # for ordinary sends check model narration at their model call site.
    _checks_narration_on_send = True

    # Platform-native mention markup (e.g. ``"<@{}>"``); ``None`` means the
    # platform cannot ping by user id and ``mention_user`` falls back to text.
    _mention_template: Optional[str] = None

    def mention_user(self, unified_user_id: str) -> str:
        """Render a native mention for a canonical identity (Issue #6119).

        Maps ``unified_user_id`` to this platform's user id via the bot's
        identity resolver (``links_for``), or accepts the unlinked
        ``"{platform}:{user_id}"`` form directly. Returns the plain id as
        text when the human is not linked here or the platform cannot ping.
        """
        template = self._mention_template
        if not template or not unified_user_id:
            return unified_user_id
        platform = getattr(self, "platform", "")
        native = None
        prefix = f"{platform}:"
        if unified_user_id.startswith(prefix):
            native = unified_user_id[len(prefix):]
        else:
            # Bot/BotOS/gateway stamp the resolver on the adapter's session
            # manager; direct injection on the adapter still wins.
            session = getattr(self, "_session", None) or getattr(
                self, "_session_mgr", None
            )
            resolver = getattr(self, "_identity_resolver", None) or getattr(
                session, "_identity_resolver", None
            )
            if resolver is not None:
                try:
                    links = resolver.links_for(unified_user_id)
                except Exception as e:  # pragma: no cover — defensive
                    logger.warning("mention_user: identity lookup failed: %s", e)
                    links = []
                native = next(
                    (l.platform_user_id for l in links if l.platform == platform),
                    None,
                )
        return template.format(native) if native else unified_user_id

    def _get_hook_runner(self) -> Any:
        """Resolve the HookRunner from the agent, if available."""
        agent = getattr(self, '_agent', None)
        if agent is None:
            return None
        return getattr(agent, '_hook_runner', None)

    def bot_loop_allows(
        self,
        sender: Any,
        *,
        self_bot_id: str = "",
        conversation_id: str = "",
    ) -> bool:
        """Decide whether to dispatch a *bot-authored* inbound turn (#5062).

        Adapters that admit bot senders call this at their existing bot-author
        decision point, passing the inbound message's ``sender`` (a ``BotUser``)
        and our own bot identity. The verdict folds two gates:

        * ``allow_bots`` opt-in — ``False`` (the default) drops every
          bot-authored message exactly as today (fail-closed).
        * the core ``BotLoopGuard`` sliding-window pair budget — once an
          A<->B pair exceeds its budget the reply is suppressed for a cooldown,
          breaking a runaway bot-to-bot reply loop.

        Returns ``True`` to dispatch, ``False`` to drop. A human sender (or a
        missing ``sender``) always returns ``True`` — the guard is a zero-cost
        no-op on the common path.
        """
        # Human sender (or no sender): never gated by the bot-loop guard, and
        # a human turn resets the conversation's bot chain. Only touch an
        # existing guard so the common path stays zero-cost. ``note_human`` may
        # be missing on an older core that this wrapper still supports.
        if sender is None or not getattr(sender, "is_bot", False):
            guard = getattr(self, "_bot_loop_guard", None)
            if guard is not None and conversation_id:
                note_human = getattr(guard, "note_human", None)
                if note_human is not None:
                    note_human(conversation_id)
            return True

        # Bot-authored: honour the opt-in first. Default-off keeps today's
        # "drop bot messages" behaviour byte-for-byte.
        allow_bots = getattr(self.config, "allow_bots", False) if hasattr(self, "config") else False
        if not allow_bots:
            return False

        guard = self._get_bot_loop_guard()
        if guard is None:  # pragma: no cover — defensive: core always present
            return True
        sender_bot_id = str(getattr(sender, "user_id", "") or "")
        try:
            args = dict(
                self_bot_id=str(self_bot_id or getattr(self, "_self_bot_id", "") or ""),
                sender_bot_id=sender_bot_id,
            )
            try:
                if conversation_id:
                    return guard.observe(conversation_id=conversation_id, **args)
                return guard.observe(**args)
            except TypeError:
                # Older core without the chain budget: keep the pair budget.
                return guard.observe(**args)
        except Exception as e:  # pragma: no cover — never crash the inbound path
            logger.debug("BotLoopGuard.observe failed (allowing): %s", e)
            return True

    def _get_bot_loop_guard(self) -> Any:
        """Lazily build this adapter's ``BotLoopGuard`` from config (cached)."""
        guard = getattr(self, "_bot_loop_guard", None)
        if guard is not None:
            return guard
        try:
            from praisonaiagents.bots import BotLoopGuard, BotLoopPolicy
        except ImportError:  # pragma: no cover — core always present in wrapper
            return None
        policy_data = (
            getattr(self.config, "bot_loop_protection", None)
            if hasattr(self, "config")
            else None
        )
        if policy_data is not None and not isinstance(policy_data, dict):
            policy_data = None  # tolerate a misdeclared scalar
        try:
            guard = BotLoopGuard(BotLoopPolicy.from_dict(policy_data))
        except Exception as e:  # pragma: no cover — never crash the inbound path
            logger.debug("BotLoopGuard build failed, using defaults: %s", e)
            guard = BotLoopGuard(BotLoopPolicy.from_dict(None))
        self._bot_loop_guard = guard
        return guard

    async def _fire_off_loop(self, event: str, *args: Any, **kwargs: Any) -> Any:
        """Call ``fire_<event>()`` without holding up the event loop."""
        fire = getattr(self, f"fire_{event}")
        registry = getattr(self._get_hook_runner(), "registry", None)
        loop = asyncio.get_running_loop()
        thread = _HOOK_THREADS.get(loop)
        if (
            registry is None or not registry.has_hooks(event)
            or (thread is None and _IN_MESSAGE_HOOK.get())  # already on a thread for hooks
            # An adapter's own version may use the loop, and is called as before.
            or getattr(fire, "__func__", None) is not getattr(MessageHookMixin, f"fire_{event}")
        ):
            return fire(*args, **kwargs)
        if thread is None:
            thread = _HOOK_THREADS[loop] = ThreadPoolExecutor(1, thread_name_prefix="message-hooks")
        elif _IN_MESSAGE_HOOK.get():
            thread = ThreadPoolExecutor(1)  # a hook sends this message, and may wait for it
        context = contextvars.copy_context()
        context.run(_IN_MESSAGE_HOOK.set, True)
        session = getattr(self, "_session", None) or getattr(self, "_session_mgr", None)
        track_work = getattr(session, "sending", nullcontext)
        if event == "message_received":
            track_work = getattr(session, "receiving_hook", track_work)
        with track_work():  # a shutdown waits for it
            # In a loop of its own: there, a time limit also ends the wait for a hook that blocks.
            return await loop.run_in_executor(
                thread, lambda: context.run(asyncio.run, self._fire_off_loop(event, *args, **kwargs)))

    async def afire_message_received(self, message: Any) -> Dict[str, Any]:
        """:meth:`fire_message_received` for async code: slow hooks do not hold up the event loop."""
        from ._debounce import should_debounce_inbound
        from ._session import clear_routed_turn

        # Here too: the hooks run in a copy of the context.
        clear_routed_turn()
        self._use_profile_of(message)
        album_id = getattr(message, "_inbound_media_group_id", None)
        if album_id is None:
            debouncer = getattr(self, "_debouncer", None)
            window = getattr(debouncer, "_debounce_s", 0)
            max_wait = getattr(debouncer, "_max_wait_s", 0) or window
        else:
            album = getattr(self, "_album", None)
            window = getattr(album, "_window_s", 0)
            max_wait = window * getattr(album, "_max_items", 1)
        # Album siblings and text bursts have independent deadlines.
        key = (getattr(message.sender, "user_id", ""), getattr(message.channel, "channel_id", ""),
               getattr(message, "thread_id", None), album_id)
        bursts = self.__dict__.setdefault("_inbound_hooks", {})
        if not window or (album_id is None and not should_debounce_inbound(message.content or "")):
            bursts.pop(key, None)  # a command does not wait for later messages, and ends the burst
            return await self._fire_off_loop("message_received", message)
        now = asyncio.get_running_loop().time()
        burst = bursts.get(key)
        if burst is None or now >= burst.deadline:
            burst = bursts[key] = SimpleNamespace(
                hooks=0, joined=False, done=asyncio.Event(),
                deadline=now + max_wait, max_deadline=now + max_wait,
            )
        if album_id is not None:
            # Follow the collector's silence window, with a finite total span
            # even if more parts keep arriving while the hooks are pending.
            burst.deadline = min(now + window, burst.max_deadline)
        burst.hooks += 1
        try:
            result = await self._fire_off_loop("message_received", message)
        finally:
            burst.hooks -= 1
            if not burst.hooks:
                burst.done.set()
                if bursts.get(key) is burst:
                    del bursts[key]
        if burst.hooks:
            burst.joined = True
            await burst.done.wait()
        elif burst.joined:
            await asyncio.sleep(0)  # the earlier messages go first
        return result

    async def afire_message_sending(
        self, channel_id: str, content: str, reply_to: Optional[str] = None
    ) -> Dict[str, Any]:
        """:meth:`fire_message_sending` for async code: slow hooks do not hold up the event loop."""
        return await self._fire_off_loop("message_sending", channel_id, content, reply_to=reply_to)

    async def afire_message_sent(self, channel_id: str, content: str, message_id: str = "") -> None:
        """:meth:`fire_message_sent` for async code: slow hooks do not hold up the event loop."""
        await self._fire_off_loop("message_sent", channel_id, content, message_id)

    @staticmethod
    def _run_hooks_blocking(runner: Any, event: Any, event_input: Any) -> List[Any]:
        """Execute hooks and return their results, safe from any context.

        ``HookRunner.execute_sync`` raises inside a running event loop, so
        gating adapters that fire hooks from ``async`` handlers (Slack,
        Discord, WhatsApp webhooks, …) would otherwise have the decision fall
        through the caller's ``except`` and **fail open** — silently skipping
        deny/redact hooks. Here, when a loop is already running we run the
        async ``execute`` coroutine to completion on a short-lived worker
        thread (its own loop) so the blocking/redaction decision is always
        available synchronously. Outside a loop we use the fast ``execute_sync``.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is None or not loop.is_running():
            return runner.execute_sync(event, event_input)

        # A loop is already running on this thread; run the coroutine to
        # completion on a separate thread so we can block for the decision
        # without touching the caller's running loop.
        import concurrent.futures

        def _run() -> List[Any]:
            return asyncio.run(runner.execute(event, event_input))

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(contextvars.copy_context().run, _run).result()

    @staticmethod
    def _extract_modified_content(hook_results: List[Any]) -> Optional[str]:
        """Return rewritten ``content`` from hook results, if any.

        Function hooks return a :class:`~praisonaiagents.hooks.types.HookResult`
        whose canonical rewrite field is ``modified_input`` (see
        ``HookRunner._execute_sequential``); command hooks parsed from JSON use
        the same field. ``modified_data`` is accepted as a fallback for any
        output object that exposes it. The last matching hook wins.
        """
        new_content: Optional[str] = None
        for hr in hook_results or []:
            output = getattr(hr, 'output', None)
            if output is None:
                continue
            for attr in ('modified_input', 'modified_data'):
                modified = getattr(output, attr, None)
                if isinstance(modified, dict) and 'content' in modified:
                    new_content = modified['content']
        return new_content

    def _note_inbound(self) -> None:
        """Record a passive inbound transport event.

        Called on every inbound update/frame/poll batch so channel health can
        be driven by whether messages are actually still flowing in, not only
        by whether an outbound probe succeeds. Refreshing this timestamp keeps
        a reachable-but-deaf channel from being reported HEALTHY forever.
        """
        self._last_inbound_activity = time.time()

    def _note_run_progress(self) -> None:
        """Record in-run progress (tool/stream/token/heartbeat) for liveness.

        Inbound activity (``_note_inbound``) only fires when a *new* message
        arrives, so it never advances during a single long agent turn. Channel
        health would therefore mistake an actively-streaming 30-minute run for a
        hung one once its wall-clock crosses ``stuck_after`` and restart it
        mid-run. Refreshing this timestamp on real run progress lets the health
        evaluator keep such a run BUSY (never restarted) while still flagging a
        genuinely-wedged run that emits nothing for ``stuck_after`` as STUCK.
        """
        self._last_run_progress = time.time()

    def _resolve_run_progress(self) -> Optional[float]:
        """Best-effort latest in-run progress timestamp for this adapter.

        Prefers an adapter-local ``_last_run_progress`` (set by
        ``_note_run_progress``) and falls back to the session's own
        ``last_run_progress`` so adapters that drive runs purely through
        ``BotSessionManager`` still report in-run liveness without extra wiring.
        Returns ``None`` when no progress has been recorded.
        """
        candidates = [getattr(self, '_last_run_progress', None)]
        session = getattr(self, '_session', None)
        if session is None:
            session = getattr(self, '_session_mgr', None)
        if session is not None:
            getter = getattr(session, 'last_run_progress', None)
            if callable(getter):
                try:
                    candidates.append(getter())
                except Exception:  # noqa: BLE001 — health must never raise
                    pass
        ts = [c for c in candidates if c is not None]
        return max(ts) if ts else None

    def _active_run_count(self) -> int:
        """Best-effort count of in-flight agent turns for this adapter.

        Resolves the session from ``_session`` or ``_session_mgr`` so adapters
        that name the attribute differently (e.g. WhatsApp/Linear use
        ``_session_mgr``) all report active runs DRY-ly.
        """
        session = getattr(self, '_session', None)
        if session is None:
            session = getattr(self, '_session_mgr', None)
        if session is None:
            return 0
        getter = getattr(session, 'get_active_runs', None)
        if callable(getter):
            try:
                return len(getter())
            except Exception:  # noqa: BLE001 — health must never raise
                return 0
        active = getattr(session, '_active_runs', None)
        if isinstance(active, dict):
            return len(active)
        return 0

    async def _default_health(self) -> Any:
        """Build a :class:`HealthResult` shared by all bot adapters (DRY).

        Combines ``self.probe()`` liveness with ``self._is_running``,
        ``self._started_at`` and ``self._session``. The only per-adapter
        difference is ``self.platform``, which each adapter already exposes.
        Adapters delegate via ``health()`` but may override for bespoke needs.
        """
        from praisonaiagents.bots import HealthResult

        probe_result = await self.probe()  # type: ignore[attr-defined]
        started_at = getattr(self, '_started_at', None)
        uptime = (time.time() - started_at) if started_at else None
        session = getattr(self, '_session', None)
        if session is not None and hasattr(session, '_histories'):
            session_count = len(session._histories)
        elif session is not None and hasattr(session, 'active_count'):
            session_count = session.active_count()
        else:
            session_count = 0
        is_running = getattr(self, '_is_running', False)
        # Seed inbound liveness from start time so a reachable-but-deaf channel
        # that never received an inbound message is still subject to the
        # stale-socket check (rather than reported HEALTHY forever). Subsequent
        # inbound traffic refreshes this via ``_note_inbound``.
        last_inbound = getattr(self, '_last_inbound_activity', None)
        if last_inbound is None:
            last_inbound = started_at
        return HealthResult(
            ok=is_running and probe_result.ok,
            platform=self.platform,  # type: ignore[attr-defined]
            is_running=is_running,
            uptime_seconds=uptime,
            probe=probe_result,
            sessions=session_count,
            error=probe_result.error if not probe_result.ok else None,
            last_activity=last_inbound,
            last_run_progress=self._resolve_run_progress(),
            active_runs=self._active_run_count(),
        )

    async def route_turn(self, message: Any) -> None:
        """Resolve the gateway route for *message* and nothing else.

        For turns that start before the ``on_message`` handlers run (such as
        ``/retry``). A no-op for a bot that no gateway routes.
        """
        for handler in getattr(self, "_message_handlers", ()):
            if getattr(handler, "resolves_route", False):
                await handler(message)

    def _use_profile_of(self, message: Any) -> None:
        """Act on the history that a gateway route gives to the chat of ``message``.

        It is chosen as soon as the message arrives, because a command such as
        /new must act on that history too.
        """
        profile_of = getattr(self, "_profile_of", None)
        session = getattr(self, "_session", None) or getattr(self, "_session_mgr", None)
        if profile_of is not None and session is not None:
            session.use_profile(profile_of(message))

    def fire_message_received(self, message: Any) -> Dict[str, Any]:
        """Fire MESSAGE_RECEIVED hook when an incoming message arrives.

        Hooks/plugins can gate or rewrite an inbound message before it is
        dispatched to the agent, symmetric with :meth:`fire_message_sending`
        on the outbound side. A hook may:

        * ``deny``/``block`` the event to **drop** the message (the adapter
          should skip agent dispatch entirely), or
        * return ``modified_data["content"]`` to **rewrite** the inbound
          content (e.g. PII redaction) before it reaches the agent.

        When a hook rewrites the content, the ``message.content`` attribute is
        updated in place (when writable) so adapters that ignore the return
        value still see the redacted content.

        Args:
            message: A BotMessage instance.

        Returns:
            dict with keys ``content`` (possibly modified) and ``drop`` (bool).
            Adapters should skip dispatch when ``drop`` is ``True`` and use
            ``content`` for the (possibly redacted) inbound text.
        """
        # Passive inbound liveness: refresh on every inbound message so the
        # health monitor can detect a deaf-but-reachable channel even when the
        # outbound probe keeps passing.
        self._note_inbound()
        from ._session import clear_routed_turn

        clear_routed_turn()  # adapters may read many messages in one task
        content = getattr(message, 'content', '')
        if not isinstance(content, str):
            content = str(content)
        # Resolved reply/quote context (Issue #5223) must pass through the same
        # inbound gate as ordinary content: a redaction/deny hook has to be able
        # to inspect (and veto) quoted text too, otherwise quoted secrets or
        # blocked text bypass the hook and reach the agent. Expose the fully
        # rendered turn (content + quoted block) to the hook as ``content``.
        quoted = getattr(message, 'quoted', None)
        has_quote = bool(quoted is not None and getattr(quoted, 'text', '').strip())
        hook_content = (
            message.prompt_text
            if has_quote and hasattr(message, 'prompt_text')
            else content
        )
        result: Dict[str, Any] = {"content": content, "drop": False}
        # Chat adapters pass inbound messages through here, so the channel
        # blocklist is applied once, before hooks, pairing and commands.
        from ._channel_access import is_sender_blocked

        author = getattr(message, 'sender', None)
        if is_sender_blocked(
            getattr(self, 'config', None), getattr(author, 'user_id', ''),
            getattr(self, 'platform', ''), getattr(author, 'username', None),
        ):
            logger.debug("Message dropped: sender is on the channel blocklist")
            result["drop"] = True
            return result
        self._use_profile_of(message)
        if username := getattr(author, 'username', None):
            # Sender -> username, so a config reload can judge runs by ``@name`` entries.
            self.__dict__.setdefault('_usernames', {})[str(author.user_id)] = username
        runner = self._get_hook_runner()
        if runner is None:
            return result
        try:
            from praisonaiagents.hooks.types import HookEvent
            from praisonaiagents.hooks.events import MessageReceivedInput

            platform = getattr(self, 'platform', 'unknown')
            sender = getattr(message, 'sender', None)
            channel = getattr(message, 'channel', None)

            event_input = MessageReceivedInput(
                session_id="",
                cwd=os.getcwd(),
                event_name=HookEvent.MESSAGE_RECEIVED,
                timestamp=str(time.time()),
                agent_name=getattr(getattr(self, '_agent', None), 'agent_name', 'bot'),
                platform=platform,
                content=hook_content,
                sender_id=getattr(sender, 'user_id', '') if sender else '',
                channel_id=getattr(channel, 'channel_id', '') if channel else '',
                channel_type=getattr(channel, 'channel_type', '') if channel else '',
                message_id=getattr(message, 'message_id', ''),
            )
            hook_results = self._run_hooks_blocking(
                runner, HookEvent.MESSAGE_RECEIVED, event_input
            )
            if runner.is_blocked(hook_results):
                result["drop"] = True
                return result
            # Apply modified (e.g. redacted) content when a hook rewrote it.
            new_content = self._extract_modified_content(hook_results)
            if new_content is not None:
                result["content"] = new_content
                try:
                    message.content = new_content
                except Exception:
                    pass
                # The hook was shown the rendered turn (content + quoted block)
                # and rewrote it, so the returned text is now authoritative for
                # the whole turn. Drop the separately-resolved quoted ref to
                # avoid re-appending unredacted quoted text after the hook ran.
                if has_quote:
                    try:
                        message.quoted = None
                    except Exception:
                        pass
        except Exception as e:
            logger.debug(f"MESSAGE_RECEIVED hook error (non-fatal): {e}")
        return result

    def _record_sent(self, chat_id: Any, message_id: Any, text: str) -> None:
        """Remember a message, for platforms whose replies carry only its id (Issue #7164)."""
        if not message_id or not text:
            return
        messages = self.__dict__.setdefault("_sent_messages", {})
        key = (str(chat_id), str(message_id))
        messages.pop(key, None)
        messages[key] = text
        if len(messages) > _MAX_SENT_MESSAGES:
            del messages[next(iter(messages))]

    @staticmethod
    def _with_quote(message: Any, text: str) -> str:
        """``text`` with the message it replies to, if any, quoted above it."""
        quoted = getattr(message, "quoted", None)
        if quoted is None or not quoted.text.strip():
            return text
        from praisonaiagents.bots import BotMessage

        return BotMessage(content=text or "", quoted=quoted).prompt_text

    def _is_narrated_silence(self, content: str) -> bool:
        if not getattr(self, "_allow_silence", False):
            return False
        try:
            from praisonaiagents.bots.silence import is_hallucinated_silence
        except ImportError:
            return False  # Compatible with older standalone Core releases.
        return is_hallucinated_silence(content)

    def fire_message_sending(
        self, channel_id: str, content: str, reply_to: Optional[str] = None
    ) -> Dict[str, Any]:
        """Fire MESSAGE_SENDING hook before sending a message.

        Hooks can modify content or cancel the send.

        Returns:
            dict with keys ``content`` (possibly modified) and ``cancel`` (bool).
        """
        # Check for intentional silence first (if enabled)
        if getattr(self, '_allow_silence', False):
            custom_token = getattr(self.config, 'silence_token', None) if hasattr(self, 'config') else None
            try:
                from praisonaiagents.bots.silence import is_intentional_silence_response

                if custom_token:
                    explicit_silence = content and content.strip() == custom_token
                else:
                    explicit_silence = is_intentional_silence_response(content)
                if explicit_silence:
                    return {"content": "", "cancel": True, "silent": True}

                if self._checks_narration_on_send and self._is_narrated_silence(content):
                    return {"content": "", "cancel": True, "silent": True}
            except ImportError:
                # Fallback if core module not available
                if custom_token and content and content.strip() == custom_token:
                    return {"content": "", "cancel": True, "silent": True}
                if content and content.strip() == "NO_REPLY":
                    return {"content": "", "cancel": True, "silent": True}

        # Empty-final resolution (Issue #3621): the visible-outcome guarantee.
        # A blank/whitespace final, or the machine ``[tool_calls: …]`` placeholder,
        # is NOT deliberate silence — dropping it (Slack), parking an empty send
        # in the DLQ (Telegram) or shipping the raw placeholder to the user are
        # all the worst bug class in this subsystem: an inbound action that ends
        # with no visible outcome. Substitute one recorded, typed fallback here,
        # at the single delivery decision point, so every adapter that funnels
        # through ``fire_message_sending`` delivers a real answer instead. An
        # exact silence token is already handled above, so only genuine "empty,
        # not silence" reaches here.
        try:
            from praisonaiagents.bots.silence import classify_final
            if classify_final(content) == "empty":
                content = self._resolve_empty_final()
        except ImportError:
            # Core unavailable: still never ship a blank/placeholder body.
            if not content or not content.strip() or content.strip().startswith("[tool_calls:"):
                content = self._resolve_empty_final()

        result: Dict[str, Any] = {"content": content, "cancel": False}
        runner = self._get_hook_runner()
        if runner is None:
            # No hooks, but the outbound secret scrub must still run so a reply
            # is never delivered with a leaked secret just because no hook is
            # registered (Issue #5055).
            result["content"] = self._redact_outbound(result["content"])
            return result
        try:
            from praisonaiagents.hooks.types import HookEvent
            from praisonaiagents.hooks.events import MessageSendingInput

            platform = getattr(self, 'platform', 'unknown')
            event_input = MessageSendingInput(
                session_id="",
                cwd=os.getcwd(),
                event_name=HookEvent.MESSAGE_SENDING,
                timestamp=str(time.time()),
                agent_name=getattr(getattr(self, '_agent', None), 'agent_name', 'bot'),
                platform=platform,
                content=content,
                channel_id=channel_id,
                reply_to=reply_to,
            )
            hook_results = self._run_hooks_blocking(
                runner, HookEvent.MESSAGE_SENDING, event_input
            )
            if runner.is_blocked(hook_results):
                result["cancel"] = True
                return result
            # Apply modified content when a hook rewrote it.
            new_content = self._extract_modified_content(hook_results)
            if new_content is not None:
                result["content"] = new_content
        except Exception as e:
            logger.debug(f"MESSAGE_SENDING hook error (non-fatal): {e}")

        # Outbound secret redaction (Issue #5055): scrub registered secrets and
        # credential-shaped tokens from the reply before dispatch, at the single
        # delivery decision point every adapter funnels through. Safe-by-default
        # (on unless explicitly disabled) and additive — absent a leak, ordinary
        # text is unchanged. An optional PII policy layers on via the injected
        # redactor. Runs LAST so a hook cannot re-introduce a secret afterwards.
        result["content"] = self._redact_outbound(result.get("content", ""))
        return result

    def _redact_outbound(self, content: str) -> str:
        """Scrub secrets/credentials from outbound text before it leaves.

        Uses an injected :class:`OutboundRedactor` when present (e.g. one that
        also applies a PII policy), otherwise the core safe-by-default
        :func:`redact_outbound` primitive. Opt-out via ``_redact_secrets_outbound
        = False``. Never raises — a scrubber error returns the text unchanged
        rather than blocking delivery.
        """
        if not content or not isinstance(content, str):
            return content
        if not getattr(self, "_redact_secrets_outbound", True):
            return content
        redactor = getattr(self, "_outbound_redactor", None)
        try:
            if redactor is not None:
                return redactor.redact(content)
            from praisonaiagents.secrets import redact_outbound
            return redact_outbound(content)
        except Exception as e:  # pragma: no cover — never block delivery
            logger.debug(f"Outbound redaction skipped (non-fatal): {e}")
            return content

    _DEFAULT_EMPTY_FINAL = "Task completed — no message to show."

    def _resolve_empty_final(self) -> str:
        """Return the recorded fallback text for an empty, non-silence final.

        Issue #3621: when the agent produces no user-visible text (blank,
        whitespace, or a raw ``[tool_calls: …]`` placeholder) the gateway must
        still deliver a visible outcome rather than drop the turn. The fallback
        is a short, plain sentence; an operator can override it with an optional
        ``empty_final_message`` key under the existing ``BotConfig.metadata``
        block (no new typed knob is added — ``metadata`` is the declared seam
        for platform-specific extras). A direct ``config.empty_final_message``
        attribute is still honoured for programmatic callers. Emitting it is
        logged so the recorded non-outcome is operator-visible.
        """
        config = getattr(self, "config", None)
        fallback = getattr(config, "empty_final_message", None)
        if not fallback:
            metadata = getattr(config, "metadata", None)
            if isinstance(metadata, dict):
                fallback = metadata.get("empty_final_message")
        text = str(fallback).strip() if fallback and str(fallback).strip() else self._DEFAULT_EMPTY_FINAL
        logger.info(
            "Empty-final resolution: substituted fallback for a blank/placeholder "
            "reply on %s (visible-outcome guarantee)",
            getattr(self, "platform", "unknown"),
        )
        return text

    def fire_message_sent(
        self, channel_id: str, content: str, message_id: str = ""
    ) -> None:
        """Fire MESSAGE_SENT hook after a message was successfully sent.

        Args:
            channel_id: The channel the message was sent to.
            content: The sent content.
            message_id: Platform message ID of the sent message.
        """
        runner = self._get_hook_runner()
        if runner is None:
            return
        try:
            from praisonaiagents.hooks.types import HookEvent
            from praisonaiagents.hooks.events import MessageSentInput

            platform = getattr(self, 'platform', 'unknown')
            event_input = MessageSentInput(
                session_id="",
                cwd=os.getcwd(),
                event_name=HookEvent.MESSAGE_SENT,
                timestamp=str(time.time()),
                agent_name=getattr(getattr(self, '_agent', None), 'agent_name', 'bot'),
                platform=platform,
                content=content,
                channel_id=channel_id,
                message_id=message_id,
            )
            runner.execute_sync(HookEvent.MESSAGE_SENT, event_input)
        except Exception as e:
            logger.debug(f"MESSAGE_SENT hook error (non-fatal): {e}")

    @staticmethod
    def _platform_event_hook(kind: str) -> Any:
        """Map a normalised ``PlatformEvent.kind`` onto the HookEvent it fires.

        Reaction add/remove both fire ``REACTION_RECEIVED`` (the ``kind`` field
        on the payload disambiguates); the rest are 1:1. Referencing each
        member explicitly (not via ``getattr``) keeps them visible to the
        dead-hook-event ratchet that greps for real emission sites.
        """
        from praisonaiagents.hooks.types import HookEvent

        return {
            "reaction_added": HookEvent.REACTION_RECEIVED,
            "reaction_removed": HookEvent.REACTION_RECEIVED,
            "message_edited": HookEvent.MESSAGE_EDITED,
            "message_deleted": HookEvent.MESSAGE_DELETED,
            "member_joined": HookEvent.MEMBER_JOINED,
            "member_left": HookEvent.MEMBER_LEFT,
            "thread_created": HookEvent.THREAD_CREATED,
        }.get(kind)

    def fire_platform_event(self, event: Any) -> None:
        """Fire the hook for a normalised inbound :class:`PlatformEvent`.

        The single DRY emission site every adapter calls after translating a
        native SDK event (reaction/edit/delete/membership/thread) into a
        core ``PlatformEvent``. Routes to the matching ``HookEvent`` so an
        agent, guardrail or plugin can subscribe uniformly across platforms
        (Issue #5161). Best-effort and non-fatal — a hook error never breaks
        the adapter's event loop, and when no hook runner is present this is a
        cheap no-op (zero overhead unless a hook is registered).

        Args:
            event: A :class:`~praisonaiagents.bots.protocols.PlatformEvent`.
        """
        runner = self._get_hook_runner()
        if runner is None:
            return
        try:
            from praisonaiagents.hooks.events import PlatformEventInput

            kind = getattr(event, 'kind', '') or ''
            hook_event = self._platform_event_hook(kind)
            if hook_event is None:
                logger.debug("Unknown PlatformEvent.kind %r; not emitting", kind)
                return

            event_input = PlatformEventInput(
                session_id="",
                cwd=os.getcwd(),
                event_name=hook_event,
                timestamp=str(time.time()),
                agent_name=getattr(getattr(self, '_agent', None), 'agent_name', 'bot'),
                kind=kind,
                platform=getattr(event, 'platform', getattr(self, 'platform', 'unknown')),
                chat_id=getattr(event, 'chat_id', ''),
                user_id=getattr(event, 'user_id', ''),
                message_id=getattr(event, 'message_id', None),
                emoji=getattr(event, 'emoji', None),
                new_text=getattr(event, 'new_text', None),
                thread_id=getattr(event, 'thread_id', None),
            )
            _emit(runner, hook_event, event_input)
        except Exception as e:  # noqa: BLE001 — hooks must never break the loop
            logger.debug(f"platform-event hook error (non-fatal): {e}")


def _resolve_runner_from_agent(agent: Any) -> Any:
    """Resolve the HookRunner from an agent instance, if available."""
    if agent is None:
        return None
    return getattr(agent, '_hook_runner', None)


# Strong references to in-flight fire-and-forget hook tasks. Without this the
# event loop only holds a weak reference and the task may be garbage-collected
# before it completes (see asyncio.create_task docs).
_PENDING_HOOK_TASKS: Set[Any] = set()


def _on_hook_task_done(task: Any) -> None:
    """Drop the finished task and log any swallowed coroutine exception."""
    _PENDING_HOOK_TASKS.discard(task)
    try:
        exc = task.exception()
    except Exception:  # noqa: BLE001 — cancelled or loop teardown; nothing to log
        return
    if exc is not None:
        logger.debug(f"hook task error (non-fatal): {exc}")


def _emit(runner: Any, event: Any, input_data: Any) -> None:
    """Dispatch a hook event, working in both sync and async contexts.

    ``HookRunner.execute_sync`` raises inside a running event loop, so when
    one is detected we schedule the async ``execute`` coroutine as a
    fire-and-forget task instead.  Outside a loop we use ``execute_sync``.
    Always best-effort — never raises to the caller.
    """
    if runner is None:
        return
    import asyncio

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    try:
        if loop is not None and loop.is_running():
            # Fire-and-forget inside a running loop, but keep a strong
            # reference until completion so the task is not GC'd mid-flight,
            # and surface any coroutine exception via a done callback.
            task = loop.create_task(runner.execute(event, input_data))
            _PENDING_HOOK_TASKS.add(task)
            task.add_done_callback(_on_hook_task_done)
        else:
            runner.execute_sync(event, input_data)
    except Exception as e:  # noqa: BLE001 — best-effort: hooks must never break the runtime
        logger.debug(f"hook emit error for {event} (non-fatal): {e}")


def fire_gateway_start(runner: Any, platforms: List[str], agent_name: str = "gateway") -> None:
    """Fire GATEWAY_START hook when a gateway/BotOS starts.

    Args:
        runner: The HookRunner (or None — no-op).
        platforms: Platform names the gateway is starting.
        agent_name: Name to attach to the event.
    """
    if runner is None:
        return
    try:
        from praisonaiagents.hooks.types import HookEvent
        from praisonaiagents.hooks.events import GatewayStartInput

        event_input = GatewayStartInput(
            session_id="",
            cwd=os.getcwd(),
            event_name=HookEvent.GATEWAY_START,
            timestamp=str(time.time()),
            agent_name=agent_name,
            platforms=list(platforms),
            bot_count=len(platforms),
        )
        _emit(runner, HookEvent.GATEWAY_START, event_input)
    except Exception as e:
        logger.debug(f"GATEWAY_START hook error (non-fatal): {e}")


def fire_gateway_stop(
    runner: Any, platforms: List[str], agent_name: str = "gateway", reason: str = "stop"
) -> None:
    """Fire GATEWAY_STOP hook when a gateway/BotOS stops."""
    if runner is None:
        return
    try:
        from praisonaiagents.hooks.types import HookEvent
        from praisonaiagents.hooks.events import GatewayStopInput

        event_input = GatewayStopInput(
            session_id="",
            cwd=os.getcwd(),
            event_name=HookEvent.GATEWAY_STOP,
            timestamp=str(time.time()),
            agent_name=agent_name,
            platforms=list(platforms),
            bot_count=len(platforms),
            reason=reason,
        )
        _emit(runner, HookEvent.GATEWAY_STOP, event_input)
    except Exception as e:
        logger.debug(f"GATEWAY_STOP hook error (non-fatal): {e}")


def fire_schedule_trigger(
    runner: Any,
    job_name: str,
    job_id: str = "",
    message: str = "",
    agent_name: str = "scheduler",
) -> None:
    """Fire SCHEDULE_TRIGGER hook when a scheduled job fires."""
    if runner is None:
        return
    try:
        from praisonaiagents.hooks.types import HookEvent
        from praisonaiagents.hooks.events import ScheduleTriggerInput

        event_input = ScheduleTriggerInput(
            session_id="",
            cwd=os.getcwd(),
            event_name=HookEvent.SCHEDULE_TRIGGER,
            timestamp=str(time.time()),
            agent_name=agent_name,
            job_name=job_name,
            job_id=job_id,
            message=message,
        )
        _emit(runner, HookEvent.SCHEDULE_TRIGGER, event_input)
    except Exception as e:
        logger.debug(f"SCHEDULE_TRIGGER hook error (non-fatal): {e}")


def fire_job_completed(
    runner: Any,
    job_id: str,
    status: str,
    *,
    result: Any = None,
    error: Optional[str] = None,
    deliver: str = "",
    platform: str = "",
    chat_id: str = "",
    thread_id: str = "",
    session_id: str = "",
    agent_name: str = "background",
) -> None:
    """Fire JOB_COMPLETED hook when a background job reaches a terminal state.

    Best-effort and non-fatal: an observability/delivery plugin may subscribe
    to this to react to background completion, but delivery itself is routed by
    the gateway's ``on_job_complete`` callback (see :class:`BotOS`).
    """
    if runner is None:
        return
    try:
        from praisonaiagents.hooks.types import HookEvent
        from praisonaiagents.hooks.events import JobCompletedInput

        event_input = JobCompletedInput(
            session_id=session_id,
            cwd=os.getcwd(),
            event_name=HookEvent.JOB_COMPLETED,
            timestamp=str(time.time()),
            agent_name=agent_name,
            job_id=job_id,
            status=status,
            result=result,
            error=error,
            deliver=deliver,
            platform=platform,
            chat_id=chat_id,
            thread_id=thread_id,
        )
        _emit(runner, HookEvent.JOB_COMPLETED, event_input)
    except Exception as e:
        logger.debug(f"JOB_COMPLETED hook error (non-fatal): {e}")


def fire_session_start(
    runner: Any,
    session_id: str,
    platform: str = "",
    agent_name: str = "bot",
    source: str = "startup",
) -> None:
    """Fire SESSION_START hook when a per-user session is created."""
    if runner is None:
        return
    try:
        from praisonaiagents.hooks.types import HookEvent
        from praisonaiagents.hooks.events import SessionStartInput

        event_input = SessionStartInput(
            session_id=session_id,
            cwd=os.getcwd(),
            event_name=HookEvent.SESSION_START,
            timestamp=str(time.time()),
            agent_name=agent_name,
            source=source,
            session_name=platform,
        )
        _emit(runner, HookEvent.SESSION_START, event_input)
    except Exception as e:
        logger.debug(f"SESSION_START hook error (non-fatal): {e}")


def fire_prompt_prefix_invalidated(
    runner: Any,
    session_id: str,
    old_sig: str,
    new_sig: str,
    agent_name: str = "bot",
    reason: str = "",
) -> None:
    """Fire PROMPT_PREFIX_INVALIDATED when a turn's cached prefix changes.

    Advisory only (Issue #3352): signals that this turn's model/tool-schema/
    system-prompt prefix differs from the previous turn on the same session,
    so the provider prompt cache will miss. Best-effort — never raises.
    """
    if runner is None:
        return
    try:
        from praisonaiagents.hooks.types import HookEvent, HookInput

        event_input = HookInput(
            session_id=session_id,
            cwd=os.getcwd(),
            event_name=HookEvent.PROMPT_PREFIX_INVALIDATED,
            timestamp=str(time.time()),
            agent_name=agent_name,
            extra={"old_sig": old_sig, "new_sig": new_sig, "reason": reason},
        )
        _emit(runner, HookEvent.PROMPT_PREFIX_INVALIDATED, event_input)
    except Exception as e:
        logger.debug(f"PROMPT_PREFIX_INVALIDATED hook error (non-fatal): {e}")


def fire_session_end(
    runner: Any,
    session_id: str,
    agent_name: str = "bot",
    reason: str = "clear",
) -> None:
    """Fire SESSION_END hook when a per-user session is reset/ended."""
    if runner is None:
        return
    try:
        from praisonaiagents.hooks.types import HookEvent
        from praisonaiagents.hooks.events import SessionEndInput

        event_input = SessionEndInput(
            session_id=session_id,
            cwd=os.getcwd(),
            event_name=HookEvent.SESSION_END,
            timestamp=str(time.time()),
            agent_name=agent_name,
            reason=reason,
        )
        _emit(runner, HookEvent.SESSION_END, event_input)
    except Exception as e:
        logger.debug(f"SESSION_END hook error (non-fatal): {e}")
