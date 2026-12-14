"""Gateway enactment of a core conversation room (Issue #5768).

Core ships the pure turn planner and a storage-agnostic :class:`~praisonaiagents.rooms.Room`.
:class:`GatewayRoom` makes a room usable over a live platform by presenting it
as an *agent-shaped* route target (``chat`` / ``achat`` / ``astart`` +
``chat_history``). That lets it slot in exactly where a single agent is bound
today — ``routes: {group: room:standup}``, ``Bot(agent=room)`` or
``BotOS(agent=room)`` — and reuse the existing session machinery unchanged:

* **Durable transcript** — the room transcript lives in ``chat_history``, which
  :class:`~praisonai_bot.bots._session.BotSessionManager` swaps in per
  user/chat and persists through its configured session store. A restart
  reloads completed turns and their recorded routing decisions.
* **Single writer** — the session's per-agent lock serialises turns per room.
* **Delivery** — the combined reply is returned like any agent reply, so it
  flows through the adapter's existing (outbox-backed) delivery path.
* **Voices (optional)** — ``voices: {member: channel}`` posts each member's
  turn through that channel's own bot as soon as the turn finishes, so every
  agent appears as a separate member of the group. Turns without a voice, or
  whose post fails, stay in the combined reply.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import inspect
import json
import logging
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

from praisonaiagents.rooms import Room, RoomConfig, RoomEvent, RoundRobinRoomPlanner, extract_mentions

logger = logging.getLogger(__name__)

ROOM_ROUTE_PREFIX = "room:"

# Returned when every spoken turn was already posted by its own voice, so the
# receiving adapter sends nothing more (see ``fire_message_sending``).
ROOM_DELIVERED = "[room:delivered]"


@dataclass(frozen=True)
class ReplyTarget:
    """Where the inbound message came from, for posting voiced turns."""

    chat_id: str
    thread_id: str = ""
    loop: Optional[asyncio.AbstractEventLoop] = None


# Bound by :func:`reply_target` for one turn (copied into executor threads), so
# a room knows which chat and thread to post voiced turns into.
REPLY_TARGET: contextvars.ContextVar[Optional[ReplyTarget]] = contextvars.ContextVar(
    "praisonai_bot_room_reply_target", default=None
)


def is_room_delivered(reply: Any) -> bool:
    """True when a voiced room already posted every turn, so nothing is left to send."""
    return isinstance(reply, str) and reply.strip() == ROOM_DELIVERED


@contextlib.contextmanager
def reply_target(agent: Any, chat_id: Any, thread_id: Any = "") -> Iterator[None]:
    """Let a voiced room post into this chat while the block runs.

    Only callers that also drop :data:`ROOM_DELIVERED` (see
    :func:`is_room_delivered`) open this; every other path gets the combined
    reply, so the marker can never reach a user.
    """
    if not getattr(agent, "voices", None) or not chat_id:
        yield
        return
    token = REPLY_TARGET.set(ReplyTarget(str(chat_id), str(thread_id or ""), asyncio.get_running_loop()))
    try:
        yield
    finally:
        REPLY_TARGET.reset(token)


def _is_set(token: Any) -> bool:
    return token is not None and bool(token.is_set())


class _TurnDeadline:
    """Cancel token for one room turn: trips at ``turn_timeout`` or with the run's own token."""

    def __init__(self, seconds: float, parent: Any = None) -> None:
        self._at = time.monotonic() + seconds
        self._parent = parent

    def expired(self) -> bool:
        return time.monotonic() >= self._at

    def is_set(self) -> bool:
        return self.expired() or _is_set(self._parent)

    @property
    def reason(self) -> str:
        if _is_set(self._parent):
            return getattr(self._parent, "reason", None) or "cancelled"
        return "room turn_timeout reached"


@dataclass(frozen=True)
class _RoutedOpener(RoomEvent):
    recipients: tuple[str, ...] = ()


class _RecipientPlanner(RoundRobinRoomPlanner):
    def admitted(self, roster_list, roster_set, activity, rnd):
        if rnd == 0 and activity and isinstance(activity[0], _RoutedOpener):
            return [aid for aid in roster_list if aid in activity[0].recipients]
        return super().admitted(roster_list, roster_set, activity, rnd)


def _validate_routing(routing: str) -> str:
    if routing not in ("mentions", "auto"):
        raise ValueError(f"Unknown room routing {routing!r}, expected 'mentions' or 'auto'")
    return routing


async def _select_recipients(
    members: Mapping[str, Any], roster: Sequence[str], opener: RoomEvent, cancel_token: Any,
) -> List[str]:
    """Make one tool-free selection using the configured auxiliary model."""
    from praisonaiagents import Agent
    from praisonaiagents.config.loader import get_small_model
    from praisonaiagents.llm.model_providers import default_auxiliary_model

    selector = Agent(
        name="Room recipient selector",
        instructions="Choose the smallest set of participants suited to the message. "
                     "Return only a JSON array of IDs from the supplied roster.",
        model=get_small_model(fallback=default_auxiliary_model()),
        tools=[], autonomy=False, skills=False, rules=False, output="silent",
    )
    # Plugins can attach tools during construction. Selection is tool-free.
    selector.tools = []
    participants = {
        aid: {"role": getattr(members[aid], "role", None), "goal": getattr(members[aid], "goal", None)}
        for aid in roster if aid in members
    }
    prompt = json.dumps({"roster": participants, "message": opener.content})
    answer = await selector.achat(prompt, tools=[], stream=False, cancel_token=cancel_token)
    return json.loads(selector.clean_json_output(answer))


class GatewayRoom:
    """Run a :class:`RoomConfig` roster as a single agent-shaped route target.

    Args:
        config: Room roster + planner caps (``RoomConfig``).
        agents: Mapping of agent id -> Agent. Roster ids missing here are
            recorded as a pass by the core runtime. Each member is cloned via
            ``clone_for_channel`` so a member shared with another room or
            route never has its history/tools swapped concurrently; members
            that cannot be cloned are left out (they pass) rather than shared.

    Example::

        room = GatewayRoom(
            RoomConfig(name="standup", roster=["researcher", "critic"]),
            {"researcher": researcher, "critic": critic},
        )
        Bot("telegram", agent=room).start()
    """

    def __init__(
        self,
        config: RoomConfig,
        agents: Mapping[str, Any],
        *,
        routing: str = "mentions",
        voices: Optional[Mapping[str, str]] = None,
        channel_resolver: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.config = config
        self.routing = _validate_routing(routing)
        # member id -> channel name whose bot posts that member's turns.
        self.voices: Dict[str, str] = {str(k): str(v) for k, v in (voices or {}).items()}
        self.channel_resolver = channel_resolver
        self.agents = {}
        for aid, agent in agents.items():
            member = _private(aid, agent)
            if member is not None:
                self.agents[aid] = member
        self.name = f"{ROOM_ROUTE_PREFIX}{config.name}"
        # Swapped in/out per session by BotSessionManager (durable transcript).
        self.chat_history: List[Dict[str, Any]] = []
        # Speaker ids for non-roster events; never collide with a member id.
        self._human = _outsider("user", config.roster)
        self._system = _outsider("summary", config.roster)
        # Route tool policy narrowing (see ``tools``); ``None`` = unrestricted.
        self._allowed_tools: Optional[set] = None

    # ── route tool policy (BotSessionManager._apply_tool_policy) ────────
    @property
    def tools(self) -> List[Any]:
        """Union of member tools, so a route ``tool_policy`` can scope them."""
        out: List[Any] = []
        for agent in self.agents.values():
            out.extend(getattr(agent, "tools", None) or [])
        if self._allowed_tools is not None:
            out = [t for t in out if id(t) in self._allowed_tools]
        return out

    @tools.setter
    def tools(self, value: List[Any]) -> None:
        # The session assigns the filtered subset for one turn, then restores
        # the full list; a full list clears the restriction.
        allowed = {id(t) for t in value or []}
        everything = {
            id(t) for a in self.agents.values() for t in (getattr(a, "tools", None) or [])
        }
        self._allowed_tools = None if everything <= allowed else allowed

    # ── transcript <-> chat_history ─────────────────────────────────────
    # Members are stored as ``{"role": "assistant", "content": "<id>: <text>"}``
    # Routing decisions belong to the session message's metadata.
    def _to_events(self, history: List[Dict[str, Any]]) -> List[RoomEvent]:
        # Longest id first so an id containing ": " (or prefixing another id)
        # is matched whole rather than split at the first separator.
        prefixes = sorted(self.config.roster, key=len, reverse=True)
        events: List[RoomEvent] = []
        for msg in history or []:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = str(msg.get("content") or "")
            routing = (msg.get("metadata") or {}).get("room_routing") or {}
            if role == "assistant":
                for aid in prefixes:
                    if content.startswith(f"{aid}: "):
                        events.append(RoomEvent(aid, content[len(aid) + 2:], routing.get("round", 0)))
                        break
            elif role == "user":
                selected = routing.get("recipients")
                if selected:
                    events.append(_RoutedOpener(self._human, content, recipients=tuple(selected)))
                else:
                    events.append(RoomEvent(self._human, content))
            elif role == "system" and content:
                # Compaction summary: context for members, not a human turn
                # (the planner only reacts to the trailing human message).
                events.append(RoomEvent(speaker=self._system, content=content))
            for aid, rnd, passed in routing.get("silent_turns", ()):
                events.append(RoomEvent(aid, round=rnd, passed=passed))
        return events

    def _planner(self) -> _RecipientPlanner:
        return _RecipientPlanner(
            max_rounds=self.config.max_rounds, max_messages=self.config.max_messages,
            lead=getattr(self.config, "lead", None),
        )

    async def _opener(self, prompt: str, cancel_token: Any) -> RoomEvent:
        event = RoomEvent(self._human, prompt)
        roster = self.config.roster
        if self.routing != "auto" or getattr(self.config, "lead", None):
            return event
        if len(roster) < 2 or self.config.max_messages < 2:
            return event
        if any(name == "all" or name in roster for name in extract_mentions(prompt)):
            return event
        try:
            selected = await _select_recipients(self.agents, roster, event, cancel_token)
            if not isinstance(selected, list):
                raise ValueError("expected a JSON list of room members")
            recipients = tuple(aid for aid in roster if aid in selected and aid in self.agents)
            if not recipients:
                raise ValueError("selector returned no available members")
        except InterruptedError:
            raise
        except Exception:
            logger.warning("Room %r selection failed; using the roster", self.config.name, exc_info=True)
            recipients = tuple(roster)
        return _RoutedOpener(self._human, prompt, recipients=recipients)

    def _speaker(self, agent_id: str, agent: Any, blocking: bool, opts: Dict[str, Any]):
        cancel_token = opts.get("cancel_token")

        async def reply(transcript: str) -> str:
            if cancel_token is not None and cancel_token.is_set():
                raise InterruptedError(f"room {self.config.name!r} run cancelled")
            lead_hint = (
                "You lead this room: answer the latest message yourself and "
                "@mention only the participants who should also reply. "
                if agent_id == getattr(self.config, "lead", None)
                else ""
            )
            prompt = (
                f"You are @{agent_id} in the multi-agent room "
                f"'{self.config.name}' with {', '.join('@' + a for a in self.config.roster)}. "
                f"Mention @name to hand another participant a turn. {lead_hint}\n\n"
                f"Conversation so far:\n{transcript}\n\n@{agent_id}:"
            )
            # The transcript is the context; keep the member's own history from
            # leaking across rooms/sessions by running each turn on a clean slate.
            saved = getattr(agent, "chat_history", None)
            if saved is not None:
                agent.chat_history = []
            # Decide narrowing once per turn: the session may restore the full
            # tool list (clearing ``_allowed_tools``) while this call still runs,
            # and the restore below must not depend on that shared state.
            allowed = self._allowed_tools
            saved_tools = getattr(agent, "tools", None)
            narrowed = allowed is not None and bool(saved_tools)
            if narrowed:
                agent.tools = [t for t in saved_tools if id(t) in allowed]
            # turn_timeout is enforced here, around the agent call only, so a
            # post that follows is never cut short. The deadline rides on the
            # member's cancel token: the agent stops at its next step and this
            # call returns before tools and history are restored below.
            timeout = getattr(self.config, "turn_timeout", None)
            deadline = _TurnDeadline(timeout, cancel_token) if timeout else None
            turn_opts = {**opts, "cancel_token": deadline} if deadline else opts
            try:
                if blocking or not hasattr(agent, "achat"):
                    # Sync path: already on an executor thread (see ``chat``),
                    # so call ``agent.chat`` directly rather than binding the
                    # member's async clients to a throwaway event loop.
                    out = agent.chat(prompt, **_supported(agent.chat, turn_opts))
                else:
                    call = agent.achat(prompt, **_supported(agent.achat, turn_opts))
                    out = await (asyncio.wait_for(call, timeout) if timeout else call)
            except (InterruptedError, asyncio.TimeoutError):
                if deadline is not None and deadline.expired() and not _is_set(cancel_token):
                    raise asyncio.TimeoutError(f"@{agent_id} passed: turn_timeout reached") from None
                raise
            finally:
                if saved is not None:
                    agent.chat_history = saved
                if narrowed:
                    agent.tools = saved_tools
            if out is None and deadline is not None and deadline.expired():
                raise asyncio.TimeoutError(f"@{agent_id} passed: turn_timeout reached")
            return "" if out is None else str(getattr(out, "output", out))

        return reply

    async def _post_voice(self, agent_id: str, content: str) -> bool:
        """Post one turn through the member's own channel bot; ``True`` if sent."""
        channel = self.voices.get(agent_id)
        target = REPLY_TARGET.get()
        if not channel or target is None or not target.chat_id or self.channel_resolver is None:
            return False
        bot = self.channel_resolver(channel)
        if bot is None or not hasattr(bot, "send_message"):
            logger.warning("Room %r voice %r: channel %r is not running", self.config.name, agent_id, channel)
            return False
        async def send(text: str) -> Any:
            kwargs = {"thread_id": target.thread_id} if target.thread_id else {}
            return await bot.send_message(target.chat_id, text, **kwargs)

        try:
            text = content
            gate = getattr(bot, "fire_message_sending", None)
            if callable(gate):
                # Same outbound gate as a normal reply (silence tokens, secret scrubbing).
                result = gate(target.chat_id, text) or {}
                if result.get("cancel"):
                    return True
                text = result.get("content", text)
            running = asyncio.get_running_loop()
            if target.loop is None or target.loop is running or target.loop.is_closed():
                await send(text)
            else:
                # The turn runs on a worker loop; the bot belongs to the gateway loop.
                await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(send(text), target.loop))
        except Exception:
            logger.warning(
                "Room %r voice %r could not post via %r; keeping it in the reply",
                self.config.name, agent_id, channel, exc_info=True,
            )
            return False
        return True

    # ── agent-shaped surface consumed by BotSessionManager ──────────────
    async def achat(
        self,
        prompt: str,
        attachments: Optional[List[str]] = None,
        cancel_token: Any = None,
        **_: Any,
    ) -> str:
        return await self._run(prompt, False, attachments, cancel_token)

    async def _run(
        self, prompt: str, blocking: bool, attachments: Any, cancel_token: Any
    ) -> str:
        opts = {k: v for k, v in (("attachments", attachments), ("cancel_token", cancel_token)) if v}
        if cancel_token is not None and cancel_token.is_set():
            raise InterruptedError(f"room {self.config.name!r} run cancelled")
        posted: List[tuple] = []  # (speaker, text) per successful post, in order

        def voiced(aid: str, speak: Any) -> Any:
            if aid not in self.voices:
                return speak

            async def reply(transcript: str) -> str:
                content = await speak(transcript)
                if content and content.strip():
                    cap = getattr(self.config, "max_chars", None)
                    shown = content[: max(cap - 1, 0)].rstrip() + "…" if cap and len(content) > cap else content
                    if await self._post_voice(aid, shown):
                        posted.append((aid, shown))
                return content

            return reply

        # The timeout is applied around each agent call in ``_speaker`` so it
        # never cuts a voice post short; the core loop must not time it again.
        core_config = replace(self.config, turn_timeout=None) if getattr(self.config, "turn_timeout", None) else self.config
        room = Room(
            core_config,
            {aid: voiced(aid, self._speaker(aid, a, blocking, opts)) for aid, a in self.agents.items()},
            planner=self._planner() if self.routing == "auto" else None,
        )
        room.transcript = self._to_events(self.chat_history)
        opener = await self._opener(prompt, cancel_token)
        turns = await room.on_message(opener)

        spoken = [t for t in turns if t.content and not t.passed]
        history = list(self.chat_history or [])
        history.append({"role": "user", "content": prompt})
        routed = isinstance(opener, _RoutedOpener)
        if routed:
            history[-1]["metadata"] = {"room_routing": {"recipients": list(opener.recipients)}}
        for t in turns:
            if t.content and not t.passed:
                history.append({"role": "assistant", "content": f"{t.speaker}: {t.content}"})
                if routed and t.round:
                    history[-1]["metadata"] = {"room_routing": {"round": t.round}}
            elif routed:
                routing = history[-1].setdefault("metadata", {}).setdefault("room_routing", {})
                routing.setdefault("silent_turns", []).append([t.speaker, t.round, t.passed])
        self.chat_history = history
        pending = list(posted)
        unposted = []
        for t in spoken:
            if (t.speaker, t.content) in pending:
                pending.remove((t.speaker, t.content))
            elif not (t.speaker in self.voices and not t.content.strip()):
                unposted.append(t)  # a blank voiced turn has nothing to show
        if spoken and not unposted:
            return ROOM_DELIVERED
        return "\n\n".join(f"**{t.speaker}**: {t.content}" for t in unposted)

    async def astart(self, prompt: str, **kwargs: Any) -> str:
        return await self.achat(prompt, **kwargs)

    def chat(
        self,
        prompt: str,
        attachments: Optional[List[str]] = None,
        cancel_token: Any = None,
        **_: Any,
    ) -> str:
        """Sync entry point (the session runs this in an executor thread)."""
        return asyncio.run(self._run(prompt, True, attachments, cancel_token))

    def start(self, prompt: str, **kwargs: Any) -> str:
        return self.chat(prompt, **kwargs)


def _outsider(base: str, roster: List[str]) -> str:
    """Return ``base`` suffixed until it is not a roster id."""
    while base in roster:
        base += "_"
    return base


def _private(agent_id: str, agent: Any) -> Optional[Any]:
    """Return the room's own member copy, or ``None`` if it cannot be isolated.

    Each turn swaps the member's ``chat_history``/``tools``; doing that on an
    instance shared with other routes or rooms would leak state into them.
    """
    clone = getattr(agent, "clone_for_channel", None)
    if callable(clone):
        try:
            return clone()
        except Exception as e:
            logger.error("Room member %r could not be cloned; it will pass: %s", agent_id, e)
            return None
    logger.error(
        "Room member %r has no clone_for_channel(); it will pass instead of "
        "sharing a mutable instance", agent_id,
    )
    return None


def _supported(fn: Any, opts: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only the options ``fn`` accepts (named or via ``**kwargs``)."""
    if not opts:
        return {}
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return dict(opts)
    return {k: v for k, v in opts.items() if k in params}


def _validate_voices(name: str, voices: Any, roster: Sequence[str]) -> Dict[str, str]:
    """Return a ``member -> channel`` map, rejecting ids not on the roster."""
    if voices is None:
        return {}
    if not isinstance(voices, Mapping):
        raise ValueError(f"room {name!r}: voices must map member ids to channel names")
    unknown = [str(k) for k in voices if str(k) not in roster]
    if unknown:
        raise ValueError(f"room {name!r}: voices {unknown} are not on the roster")
    bad = [str(k) for k, v in voices.items() if not isinstance(v, str) or not v.strip()]
    if bad:
        raise ValueError(f"room {name!r}: voices {bad} need a channel name")
    return {str(k): str(v) for k, v in voices.items()}


def build_rooms(
    rooms_cfg: Optional[Mapping[str, Any]],
    agents: Mapping[str, Any],
    channel_resolver: Optional[Callable[[str], Any]] = None,
) -> Dict[str, GatewayRoom]:
    """Build ``{"room:<name>": GatewayRoom}`` from a parsed ``rooms:`` YAML block.

    ``channel_resolver`` maps a channel name to its running bot; rooms with
    ``voices`` use it to post each member's turn through that member's bot.
    """
    rooms: Dict[str, GatewayRoom] = {}
    for name, data in (rooms_cfg or {}).items():
        config = RoomConfig.from_dict(str(name), data or {})
        missing = [a for a in config.roster if a not in agents]
        if missing:
            logger.warning(
                "Room %r: roster ids %s are not defined under 'agents:' and will pass",
                config.name,
                missing,
            )
        members = {a: agents[a] for a in config.roster if a in agents}
        rooms[f"{ROOM_ROUTE_PREFIX}{config.name}"] = GatewayRoom(
            config,
            members,
            routing=(data or {}).get("routing", "mentions"),
            voices=_validate_voices(config.name, (data or {}).get("voices"), config.roster),
            channel_resolver=channel_resolver,
        )
    return rooms
