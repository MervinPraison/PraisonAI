"""Room config + a minimal, storage-agnostic runtime that *enacts* the planner.

Issue #5067. The pure turn planner (:mod:`praisonaiagents.rooms.protocols`)
decides *who* speaks next; it was previously orphaned — nothing consumed it. A
room needs one more thing to be usable end-to-end: something that appends each
message to a transcript and drains :meth:`RoomTurnPlannerProtocol.plan_next`,
running the scheduled agent each turn.

This module supplies that piece while staying faithful to the package's
"no heavy imports, no I/O" contract: the transcript is an in-memory list and the
agents are injected as a mapping of ``id -> async callable``. The *durable*
transcript store, platform delivery and CLI/YAML surface remain a wrapper
(``praisonai-bot``) concern; the wrapper can subclass or wrap :class:`Room`,
persist :attr:`Room.transcript`, and replay it after a restart — determinism of
the planner guarantees the identical schedule resumes.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Dict, Iterator, List, Optional, Sequence

from .protocols import RoomEvent, RoomTurnPlannerProtocol, RoundRobinRoomPlanner

__all__ = ["RoomConfig", "Room", "RoomExecutionPolicy", "bind_room_execution_policy"]

logger = logging.getLogger(__name__)


# An agent turn: given the rendered transcript, produce this speaker's reply.
AgentReply = Callable[[str], Awaitable[str]]


@dataclass(frozen=True)
class RoomExecutionPolicy:
    """Room-wide limits applied to every member turn (tighten-only).

    Attributes:
        max_iterations: Hard cap on tool-loop steps per member turn. The member
            runs with the lower of this and its own budget.
        tools: Tool names a member turn may call. Intersected with the member's
            own allow list, so a room can narrow a member but never widen it.
            Enforced where the agent offers and executes tools, not only by
            filtering the tool list. ``None`` = no room restriction.
    """

    max_iterations: Optional[int] = None
    tools: Optional[tuple] = None

    def __post_init__(self) -> None:
        cap = self.max_iterations
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
            raise ValueError("execution_policy.max_iterations must be an integer >= 1")
        if self.tools is not None:
            if isinstance(self.tools, (str, bytes)) or not isinstance(self.tools, Sequence):
                raise ValueError(
                    "execution_policy.tools must be a list of tool names, e.g. tools: [web_search]"
                )
            object.__setattr__(self, "tools", tuple(str(t) for t in self.tools))

    @classmethod
    def from_dict(cls, data: Any) -> Optional["RoomExecutionPolicy"]:
        """Build from a ``rooms.<name>.execution_policy`` mapping (``None`` passes through)."""
        if data is None or isinstance(data, RoomExecutionPolicy):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("execution_policy must be a mapping")
        unknown = sorted(set(data) - {"max_iterations", "tools"})
        if unknown:
            raise ValueError(
                f"execution_policy: unknown keys {unknown}; expected max_iterations, tools"
            )
        return cls(max_iterations=data.get("max_iterations"), tools=data.get("tools"))

    def to_dict(self) -> Dict[str, object]:
        return {
            "max_iterations": self.max_iterations,
            "tools": None if self.tools is None else list(self.tools),
        }


@contextlib.contextmanager
def bind_room_execution_policy(
    policy: Optional[RoomExecutionPolicy], agent: Any
) -> Iterator[None]:
    """Apply ``policy`` to ``agent`` for one member turn, then restore it.

    Uses the agent's own enforcement points: ``execution.max_steps`` (read by
    both tool loops) and the ``_perm_allow`` set (checked when tools are
    offered and when they run). Call it only on an agent the room owns for the
    turn (for example a ``clone_for_channel()`` copy), not on a shared one.
    """
    if policy is None or agent is None:
        yield
        return
    saved_execution = getattr(agent, "execution", None)
    saved_allow = getattr(agent, "_perm_allow", None)
    try:
        if policy.max_iterations is not None:
            if saved_execution is None:
                raise TypeError(
                    "room execution_policy.max_iterations needs an agent with an "
                    "ExecutionConfig (agent.execution)"
                )
            resolver = getattr(saved_execution, "resolved_max_steps", None)
            current = resolver() if callable(resolver) else getattr(saved_execution, "max_steps", None)
            capped = copy.copy(saved_execution)
            capped.max_steps = min(int(current), policy.max_iterations) if current is not None else policy.max_iterations
            agent.execution = capped
        if policy.tools is not None:
            allowed = frozenset(policy.tools)
            agent._perm_allow = allowed if saved_allow is None else frozenset(saved_allow) & allowed
        yield
    finally:
        if policy.max_iterations is not None and saved_execution is not None:
            agent.execution = saved_execution
        if policy.tools is not None:
            agent._perm_allow = saved_allow


@dataclass
class RoomConfig:
    """Declarative description of a conversation room (roster + planner caps).

    A room is the live, message-driven counterpart of ``AgentTeam``: a named
    roster of agent ids that take bounded, ``@``-addressed turns in one shared
    transcript. This is the small, pure config the wrapper binds to a
    channel/thread exactly where a single ``agent`` is bound today; the planner
    itself already exists in :mod:`praisonaiagents.rooms.protocols`.

    Attributes:
        name: Room identifier (used when binding to a channel, e.g. ``room:standup``).
        roster: Ordered agent ids that take turns.
        planner: Planner selector; ``"round_robin"`` -> :class:`RoundRobinRoomPlanner`.
        max_rounds: Hard cap on turn-taking rounds (passed to the planner).
        max_messages: Hard cap on messages per human-initiated activity.
        lead: Optional roster id that alone answers an unaddressed message and
            ``@``-mentions who else should reply (``None`` = everyone replies).
        execution_policy: Optional :class:`RoomExecutionPolicy` applied to every
            member turn (``None`` = members run under their own settings). A
            mapping is accepted and converted.
    """

    name: str
    roster: List[str] = field(default_factory=list)
    planner: str = "round_robin"
    max_rounds: int = 3
    max_messages: int = 20
    lead: Optional[str] = None
    execution_policy: Optional[RoomExecutionPolicy] = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("RoomConfig.name must be a non-empty string")
        try:
            self.execution_policy = RoomExecutionPolicy.from_dict(self.execution_policy)
        except ValueError as exc:
            raise ValueError(f"RoomConfig {self.name!r}: {exc}") from None
        if self.lead is not None and self.lead not in self.roster:
            raise ValueError(
                f"RoomConfig {self.name!r}: lead {self.lead!r} must be on the roster"
            )
        if self.planner != "round_robin":
            raise ValueError(
                f"Unknown room planner {self.planner!r}; expected 'round_robin'"
            )
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        if self.max_messages < 1:
            raise ValueError("max_messages must be >= 1")

    def build_planner(self) -> RoomTurnPlannerProtocol:
        """Construct the planner this config selects."""
        return RoundRobinRoomPlanner(
            max_rounds=self.max_rounds,
            max_messages=self.max_messages,
            lead=self.lead,
        )

    def to_dict(self) -> Dict[str, object]:
        """Convert to a plain dict (for YAML round-tripping / diagnostics)."""
        return {
            "name": self.name,
            "roster": list(self.roster),
            "planner": self.planner,
            "max_rounds": self.max_rounds,
            "max_messages": self.max_messages,
            "lead": self.lead,
            "execution_policy": (
                None if self.execution_policy is None else self.execution_policy.to_dict()
            ),
        }

    @classmethod
    def from_dict(cls, name: str, data: Dict[str, object]) -> "RoomConfig":
        """Create from a parsed ``rooms.<name>`` YAML mapping.

        Accepts either ``roster:`` or the issue's ``agents:`` key for the list of
        agent ids so the declarative surface reads naturally.
        """
        data = data or {}
        roster = data.get("roster")
        key = "roster"
        if roster is None:
            roster = data.get("agents", [])
            key = "agents"
        if roster is None:
            roster = []
        # A roster must be a sequence of ids. Reject a bare string (which would
        # silently split into character-sized entries, e.g. "researcher" ->
        # ['r','e','s',...]) and mappings, with an actionable error instead of a
        # room that is silently unusable.
        if isinstance(roster, (str, bytes)) or isinstance(roster, Mapping):
            raise ValueError(
                f"RoomConfig {name!r}: {key!r} must be a list of agent ids, "
                f"got {type(roster).__name__}; "
                f"use a YAML list, e.g. {key}: [researcher, critic]"
            )
        if not isinstance(roster, Sequence):
            raise ValueError(
                f"RoomConfig {name!r}: {key!r} must be a list of agent ids, "
                f"got {type(roster).__name__}"
            )
        return cls(
            name=name,
            roster=[str(a) for a in roster],
            planner=str(data.get("planner", "round_robin")),
            max_rounds=int(data.get("max_rounds", 3)),
            max_messages=int(data.get("max_messages", 20)),
            lead=None if data.get("lead") is None else str(data.get("lead")),
            execution_policy=data.get("execution_policy"),
        )


class Room:
    """Minimal storage-agnostic runtime that enacts the turn planner.

    :class:`Room` owns the (in-memory) transcript and drains the planner: after
    each incoming :class:`RoomEvent` it repeatedly asks the planner for the next
    speaker and runs that agent, appending the reply, until the planner settles.
    It performs no I/O and holds no durable state — the wrapper supplies durable
    persistence/delivery by subclassing or wrapping this and persisting
    :attr:`transcript`. Because the planner is pure, replaying a persisted
    transcript resumes the identical schedule.

    Args:
        config: The room's roster + planner caps.
        agents: Mapping of agent id -> async callable ``reply(prompt) -> str``.
            Typically wraps ``Agent.achat``. Only ids in ``config.roster`` are
            scheduled; unknown roster ids are skipped (treated as a pass).
        planner: Optional planner override (defaults to ``config.build_planner()``).
        render: Optional transcript renderer -> the prompt handed to each agent.
    """

    def __init__(
        self,
        config: RoomConfig,
        agents: Dict[str, AgentReply],
        planner: Optional[RoomTurnPlannerProtocol] = None,
        render: Optional[Callable[[List[RoomEvent]], str]] = None,
    ) -> None:
        self.config = config
        self.agents = agents
        self.planner = planner or config.build_planner()
        self._render = render or self._default_render
        self.transcript: List[RoomEvent] = []
        # Serialize the whole append-and-drain per room: concurrent
        # ``on_message`` calls must not interleave against the shared transcript,
        # or two drains could schedule and execute the same agent twice.
        self._lock = asyncio.Lock()

    @staticmethod
    def _default_render(transcript: List[RoomEvent]) -> str:
        """Render the transcript as ``speaker: content`` lines."""
        return "\n".join(
            f"{ev.speaker}: {ev.content}" for ev in transcript if ev.content
        )

    def _current_round(self) -> int:
        """The round currently being filled in the active (post-human) slice."""
        roster_set = set(self.config.roster)
        last_human = -1
        for idx, ev in enumerate(self.transcript):
            if ev.speaker not in roster_set:
                last_human = idx
        activity = self.transcript[last_human:] if last_human >= 0 else []
        return max((ev.round for ev in activity), default=0)

    def _scheduled_round(self, speaker: str) -> int:
        """Round the planner scheduled ``speaker`` into for the current activity.

        Only :class:`RoundRobinRoomPlanner` defines round semantics (round 0
        opening, later rounds admitted by ``@``-mentions). For any other custom
        planner the round taxonomy is unknown, so we simply tag turns with the
        activity's current round rather than inventing round-robin admission —
        imposing round-robin rules on a custom planner would mislabel its turns
        and could feed it an event that makes it re-select and loop unbounded.
        """
        if not isinstance(self.planner, RoundRobinRoomPlanner):
            return self._current_round()

        roster_list = list(self.config.roster)
        roster_set = set(roster_list)
        last_human = -1
        for idx, ev in enumerate(self.transcript):
            if ev.speaker not in roster_set:
                last_human = idx
        activity = self.transcript[last_human:] if last_human >= 0 else []
        current_round = max((ev.round for ev in activity), default=0)
        max_rounds = getattr(self.planner, "max_rounds", self.config.max_rounds)

        for rnd in range(current_round, max_rounds):
            spoken = {ev.speaker for ev in activity if ev.round == rnd}
            admitted = self.planner.admitted(roster_list, roster_set, activity, rnd)
            if speaker in admitted and speaker not in spoken:
                return rnd
        return current_round

    async def on_message(self, event: RoomEvent) -> List[RoomEvent]:
        """Append ``event`` then drain the plan, returning the agent replies.

        Each new human (non-roster) message opens a fresh round-0 activity; the
        planner scopes its accounting to messages since that last human turn, so
        a settled room reliably restarts when the next human speaks.
        """
        async with self._lock:
            self.transcript.append(event)
            produced: List[RoomEvent] = []
            roster = self.config.roster
            roster_set = set(roster)
            routing_lead = None
            if (
                isinstance(self.planner, RoundRobinRoomPlanner)
                and self.planner.lead in roster_set
                and event.speaker not in roster_set
                and not self.planner._opening_addresses(event, roster, roster_set)
            ):
                routing_lead = self.planner.lead
            while True:
                nxt = self.planner.plan_next(roster, self.transcript)
                if nxt is None:
                    break
                rnd = self._scheduled_round(nxt)
                reply = self.agents.get(nxt)
                if reply is None:
                    # Unknown roster id: record a pass so the planner advances
                    # instead of re-scheduling the same missing agent forever.
                    turn = RoomEvent(speaker=nxt, content="", round=rnd, passed=True)
                else:
                    prompt = self._render(self.transcript)
                    is_routing_turn = rnd == 0 and nxt == routing_lead
                    try:
                        content = await reply(prompt) or ""
                    except InterruptedError:
                        raise
                    except Exception:
                        if not is_routing_turn:
                            raise
                        logger.warning(
                            "Room %r lead %r failed, continuing with the roster",
                            self.config.name,
                            nxt,
                            exc_info=True,
                        )
                        content = ""
                    if is_routing_turn and not content.strip():
                        turn = RoomEvent(speaker=nxt, content="", round=rnd, passed=True)
                    else:
                        turn = RoomEvent(speaker=nxt, content=content, round=rnd)
                self.transcript.append(turn)
                produced.append(turn)
            return produced
