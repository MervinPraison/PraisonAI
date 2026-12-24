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
  agent appears as a separate member of the group. Only a Telegram group or
  supergroup caller that opens :func:`reply_target` gets this. A turn that is
  not fully posted (and every turn after it, to keep the order) goes into the
  primary reply, minus any part a voice already delivered.
* **Turn callback (optional, async only)** — ``achat(..., on_turn=fn)`` awaits
  ``fn(member, text)`` inline as each member finishes a non-blank turn (before
  any voice post), so a caller such as the browser team chat can show the
  turns one by one. Keep it quick. Without a group target, if a member fails
  after a turn was shown, the shown turns are kept in ``chat_history`` and the
  error is re-raised, so do not resend the same prompt on retry.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import inspect
import json
import logging
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

from praisonaiagents.rooms import Room, RoomConfig, RoomEvent, RoundRobinRoomPlanner, extract_mentions

logger = logging.getLogger(__name__)

ROOM_ROUTE_PREFIX = "room:"

@dataclass(frozen=True)
class VoicePost:
    """Outcome of posting one turn through a member's own bot.

    ``shown`` is true once any part of the turn reached the chat; ``rest`` is
    the text the primary reply must still carry (``""`` when fully handled).
    """

    shown: bool = False
    rest: str = ""


# ``(channel, chat_id, thread_id, text) -> VoicePost`` — supplied by the gateway.
VoiceSender = Callable[[str, str, str, str], Awaitable[VoicePost]]

# ``(member, text) -> None`` — awaited as each member finishes a non-blank turn.
# Async path only: ``achat(..., on_turn=fn)``.
TurnCallback = Callable[[str, str], Awaitable[None]]

# Room voices post as separate bots, which only makes sense in a shared chat.
VOICE_CHAT_TYPES = frozenset({"group", "supergroup"})


@dataclass
class ReplyTarget:
    """The chat a voiced room posts into for one turn.

    ``delivered`` is set by the room when every turn was posted by its own
    bot, telling the caller to send nothing more.
    """

    chat_id: str
    thread_id: str = ""
    loop: Optional[asyncio.AbstractEventLoop] = None
    delivered: bool = False


# Bound by :func:`reply_target` for one turn (copied into executor threads).
# Voice delivery has a gateway-side budget. The extra second lets an expired
# send return its partial result before the worker's cross-loop watchdog fires.
_VOICE_POST_TIMEOUT = 60.0
_VOICE_POST_RETURN_GRACE = 1.0

REPLY_TARGET: contextvars.ContextVar[Optional[ReplyTarget]] = contextvars.ContextVar(
    "praisonai_bot_room_reply_target", default=None
)


@contextlib.contextmanager
def reply_target(
    agent: Any, chat_id: Any, thread_id: Any = "", chat_type: str = ""
) -> Iterator[Optional[ReplyTarget]]:
    """Let a voiced room post into this Telegram group chat while the block runs.

    Yields the :class:`ReplyTarget` (``None`` for anything but a voiced room
    in a group or supergroup). The caller must skip its own send when
    ``target.delivered`` is true; every other caller gets the room's normal
    combined reply.
    """
    # ``str()``: PTB's ``ChatType`` enum hashes by name, not by value.
    if not getattr(agent, "voices", None) or not chat_id or str(chat_type) not in VOICE_CHAT_TYPES:
        yield None
        return
    target = ReplyTarget(str(chat_id), str(thread_id or ""), asyncio.get_running_loop())
    token = REPLY_TARGET.set(target)
    try:
        yield target
    finally:
        REPLY_TARGET.reset(token)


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
        execution_policy: Limits on every member turn, from ``rooms.<name>``:
            ``max_iterations`` (tool-loop steps) and ``tools`` (function names a
            member may call). They only tighten a member's own limits.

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
        voice_sender: Optional[VoiceSender] = None,
        execution_policy: Optional[Mapping[str, Any]] = None,
    ) -> None:
        self.config = config
        self.execution_policy = _validate_execution_policy(execution_policy)
        self.routing = _validate_routing(routing)
        # member id -> channel name whose bot posts that member's turns.
        self.voices: Dict[str, str] = {str(k): str(v) for k, v in (voices or {}).items()}
        self.voice_sender = voice_sender
        self.agents = {}
        for aid, agent in agents.items():
            member = _private(aid, agent)
            if member is not None:
                _apply_execution_policy(config.name, aid, member, self.execution_policy)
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
            try:
                if blocking or not hasattr(agent, "achat"):
                    # Sync path: already on an executor thread (see ``chat``),
                    # so call ``agent.chat`` directly rather than binding the
                    # member's async clients to a throwaway event loop.
                    out = agent.chat(prompt, **_supported(agent.chat, opts))
                else:
                    out = await agent.achat(prompt, **_supported(agent.achat, opts))
            finally:
                if saved is not None:
                    agent.chat_history = saved
                if narrowed:
                    agent.tools = saved_tools
            return "" if out is None else str(getattr(out, "output", out))

        return reply

    async def _post_voice(self, target: ReplyTarget, agent_id: str, content: str) -> VoicePost:
        """Post one turn through the member's own channel bot."""
        channel = self.voices.get(agent_id)
        if not channel or self.voice_sender is None:
            return VoicePost(rest=content)
        send = self.voice_sender(channel, target.chat_id, target.thread_id, content)
        try:
            running = asyncio.get_running_loop()
            if target.loop is None or target.loop is running or target.loop.is_closed():
                post = await send
            else:
                # The turn runs on a worker loop; the channel bots live on the gateway loop.
                future = asyncio.run_coroutine_threadsafe(send, target.loop)
                try:
                    post = await asyncio.wait_for(
                        asyncio.wrap_future(future), _VOICE_POST_TIMEOUT + _VOICE_POST_RETURN_GRACE
                    )
                except asyncio.TimeoutError:
                    future.cancel()
                    raise
        except Exception:
            logger.warning(
                "Room %r voice %r could not post via %r; keeping it in the reply",
                self.config.name, agent_id, channel, exc_info=True,
            )
            return VoicePost(rest=content)
        return post if isinstance(post, VoicePost) else VoicePost(rest=content)

    # ── agent-shaped surface consumed by BotSessionManager ──────────────
    async def achat(
        self,
        prompt: str,
        attachments: Optional[List[str]] = None,
        cancel_token: Any = None,
        on_turn: Optional[TurnCallback] = None,
        **_: Any,
    ) -> str:
        return await self._run(prompt, False, attachments, cancel_token, on_turn)

    async def _run(
        self,
        prompt: str,
        blocking: bool,
        attachments: Any,
        cancel_token: Any,
        on_turn: Optional[TurnCallback] = None,
    ) -> str:
        opts = {k: v for k, v in (("attachments", attachments), ("cancel_token", cancel_token)) if v}
        if cancel_token is not None and cancel_token.is_set():
            raise InterruptedError(f"room {self.config.name!r} run cancelled")
        target = REPLY_TARGET.get() if self.voices else None
        # One ``(speaker, rest)`` per non-blank turn, in turn order; ``rest`` is
        # what the primary reply still carries ("" = handled by the voice).
        outcomes: List[tuple] = []
        shown = False  # any part of any turn reached the chat
        viewed = False  # an on_turn callback showed a turn to its viewer
        pending_reply = False
        # A finished turn the room has not recorded yet: the room appends a
        # turn only after its reply returns, so a stop while the turn is being
        # shown would otherwise drop it from history.
        inflight: RoomEvent | None = None

        def voiced(aid: str, speak: Any) -> Any:
            if target is None and on_turn is None:
                return speak

            async def reply(transcript: str) -> str:
                nonlocal shown, viewed, pending_reply, inflight
                rnd = room._scheduled_round(aid)  # the round the room tags this turn with
                content = await speak(transcript) or ""
                if not content.strip():
                    return content  # a blank turn has nothing to show
                inflight = RoomEvent(speaker=aid, content=content, round=rnd)
                out = await show(content)
                inflight = None  # returned normally: the room records it now
                return out

            async def show(content: str) -> str:
                nonlocal shown, viewed, pending_reply
                if on_turn is not None:
                    try:
                        await on_turn(aid, content)
                        viewed = True
                    except Exception:  # a viewer's error must not stop the team
                        logger.warning("Room %r on_turn failed for %r", self.config.name, aid, exc_info=True)
                if target is None:
                    # No voice posted this turn: ``shown`` stays False, so the
                    # reply below is the full combined text as before.
                    return content
                if pending_reply:
                    # An earlier turn is waiting for the primary reply; posting
                    # this one now would show the group the turns out of order.
                    outcomes.append((aid, content))
                    return content
                post = await self._post_voice(target, aid, content)
                shown = shown or post.shown
                pending_reply = bool(post.rest)
                outcomes.append((aid, post.rest))
                return content

            return reply

        room = Room(
            self.config,
            {aid: voiced(aid, self._speaker(aid, a, blocking, opts)) for aid, a in self.agents.items()},
            planner=self._planner() if self.routing == "auto" else None,
        )
        room.transcript = self._to_events(self.chat_history)
        opener = await self._opener(prompt, cancel_token)
        stopped = False
        failure: Optional[BaseException] = None
        start = len(room.transcript) + 1  # first reply, after the opener
        try:
            turns = await room.on_message(opener)
        except (Exception, asyncio.CancelledError) as exc:  # incl. InterruptedError
            # A group run counts only what reached the group; a callback-only
            # run (no target) counts what the viewer saw.
            if not (shown or (viewed and target is None)):
                raise  # nothing reached anyone: the turn stays retryable
            # Someone already saw some turns: keep them (with their rounds) in
            # history so a retry does not redo them.
            turns = list(room.transcript[start:])
            if inflight is not None:
                turns.append(inflight)  # stopped while it was being shown
            # A user's stop is normal: no traceback. A real error keeps one.
            user_stop = isinstance(exc, (asyncio.CancelledError, InterruptedError))
            logger.log(
                logging.INFO if user_stop else logging.WARNING,
                "Room %r stopped early; keeping %d finished turn(s)",
                self.config.name, len(turns), exc_info=not user_stop,
            )
            stopped, failure = True, exc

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
        combined = "\n\n".join(f"**{t.speaker}**: {t.content}" for t in spoken)
        # Turns are saved; the caller still sees the error. A task cancel is
        # always passed on, on the group path too.
        if failure is not None and (target is None or isinstance(failure, asyncio.CancelledError)):
            raise failure
        if target is None:
            return combined
        # Per-turn outcomes, in turn order: only what no voice delivered
        # (including the unsent tail of a partly posted turn) is sent again.
        rest = [f"**{aid}**: {text}" for aid, text in outcomes if text]
        if spoken and not rest and not stopped:
            target.delivered = True  # the caller sends nothing more
            return combined  # still returned for the session's records
        if stopped:
            rest.append("_The team stopped early; see the gateway log._")
        return "\n\n".join(rest)

    async def astart(self, prompt: str, **kwargs: Any) -> str:
        return await self.achat(prompt, **kwargs)

    def chat(
        self,
        prompt: str,
        attachments: Optional[List[str]] = None,
        cancel_token: Any = None,
        **kwargs: Any,
    ) -> str:
        """Sync entry point (the session runs this in an executor thread)."""
        if kwargs.get("on_turn") is not None:
            raise TypeError("on_turn is supported by achat() only")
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


def _validate_execution_policy(policy: Any) -> Dict[str, Any]:
    """Return the room's member-turn limits, rejecting any it cannot apply."""
    if policy is None:
        return {}
    if not isinstance(policy, Mapping):
        raise ValueError("execution_policy must be a mapping")
    unknown = sorted(str(k) for k in policy if k not in ("max_iterations", "tools"))
    if unknown:
        raise ValueError(f"execution_policy: unknown keys {unknown}; expected max_iterations, tools")
    if "max_iterations" in policy:
        cap = policy["max_iterations"]
        if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
            raise ValueError("execution_policy.max_iterations must be an integer >= 1")
    if "tools" in policy:
        tools = policy["tools"]
        if not isinstance(tools, (list, tuple)) or not all(isinstance(t, str) and t.strip() for t in tools):
            raise ValueError("execution_policy.tools must be a list of tool names ([] allows none)")
    return dict(policy)


def _tool_name(tool: Any) -> str:
    if isinstance(tool, dict):
        return str((tool.get("function") or {}).get("name") or "")
    return str(getattr(tool, "name", None) or getattr(tool, "__name__", None) or "")


def _apply_execution_policy(room: str, agent_id: str, agent: Any, policy: Mapping[str, Any]) -> None:
    """Tighten the room's own copy of a member; the source agent is untouched."""
    if "max_iterations" in policy:
        execution = getattr(agent, "execution", None)
        if execution is None:
            raise ValueError(f"room {room!r}: member {agent_id!r} has no step budget for max_iterations")
        # A clone can share its config object with the source agent.
        agent.execution = copy.copy(execution)
        agent.execution.max_steps = min(execution.resolved_max_steps(), policy["max_iterations"])
    if "tools" in policy:
        # The model provider or an external CLI runs these, so the agent's
        # allow list never sees the call. Refuse rather than pretend.
        outside = [
            attr.lstrip("_") for attr in ("_cli_backend", "web_search", "web_fetch", "claude_memory")
            if getattr(agent, attr, None)
        ]
        tools = getattr(agent, "tools", None) or []
        for tool in tools if isinstance(tools, (list, tuple)) else ():
            outside += [
                str(t.get("type")) for t in (tool if isinstance(tool, list) else [tool])
                if isinstance(t, dict) and t.get("type") != "function"
            ]
        if outside:
            raise ValueError(
                f"room {room!r}: execution_policy.tools cannot limit {outside} on member "
                f"{agent_id!r}; remove them from the agent or drop 'tools'"
            )
        # The allow list refuses any other call. Dropping the named tools as well
        # keeps them out of the model's list; an MCP client has no single name.
        allowed = frozenset(policy["tools"])
        own = getattr(agent, "_perm_allow", None)
        agent._perm_allow = allowed if own is None else frozenset(own) & allowed
        if isinstance(tools, (list, tuple)):
            agent.tools = [t for t in tools if _tool_name(t) in allowed | {""}]


def build_rooms(
    rooms_cfg: Optional[Mapping[str, Any]],
    agents: Mapping[str, Any],
    voice_sender: Optional[VoiceSender] = None,
) -> Dict[str, GatewayRoom]:
    """Build ``{"room:<name>": GatewayRoom}`` from a parsed ``rooms:`` YAML block.

    ``voice_sender`` posts a turn through a named channel's bot; rooms with
    ``voices`` use it (see :class:`GatewayRoom`).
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
            voice_sender=voice_sender,
            execution_policy=(data or {}).get("execution_policy"),
        )
    return rooms
