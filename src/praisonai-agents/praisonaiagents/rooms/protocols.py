"""Pure turn-planner protocol + reference planner for conversation rooms.

Issue #4917. Everything here is pure and dependency-free (stdlib + typing): the
planner takes an immutable ``(roster, transcript)`` snapshot and names the next
agent to speak. Same input -> same output, so a gateway that persists the
transcript can reconstruct the identical schedule after a restart with no
double-execution and no lost turn. The wrapper owns the transcript store,
durable delivery and platform adapters; it merely *enacts* the plan this
module returns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional, Protocol, Sequence, Tuple, runtime_checkable

__all__ = [
    "RoomEvent",
    "RoomRecipientRouterProtocol",
    "RoomTurnPlannerProtocol",
    "RoundRobinRoomPlanner",
    "extract_mentions",
]

# ``@name`` addressing. Names are agent ids: letters, digits, underscore, dash
# and dot. A leading ``@`` must not be glued to a preceding word character so
# email-like ``foo@bar`` is not mistaken for a mention.
# A name may contain ``.``/``-`` but must end on a word character, so a
# sentence-final ``@coder.`` resolves to ``coder`` while ``@agent.v2`` is kept.
_MENTION_RE = re.compile(r"(?<![\w@])@([A-Za-z0-9](?:[\w\-.]*\w)?)")


def extract_mentions(text: str) -> List[str]:
    """Return the ordered, de-duplicated ``@name`` mentions found in ``text``.

    Pure helper shared by planners and (optionally) the wrapper. Case is
    preserved; duplicates are collapsed keeping first-seen order so addressing
    is deterministic.
    """
    if not text:
        return []
    seen: dict = {}
    for match in _MENTION_RE.finditer(text):
        name = match.group(1)
        if name not in seen:
            seen[name] = None
    return list(seen.keys())


@dataclass(frozen=True)
class RoomEvent:
    """One immutable message in a room's shared transcript.

    Attributes:
        speaker: id of who produced the message — an agent id from the roster
            or any non-roster id (e.g. a human participant).
        content: the message text. Used to detect ``@name`` addressing.
        round: the turn-taking round this event belongs to. Round 0 is the
            opening round seeded by the human message; agent replies to the
            opener are round 0, replies admitted by ``@``-mentions are round 1,
            and so on.
        passed: ``True`` when the speaker was scheduled but explicitly passed
            (produced no substantive message). A pass still consumes the turn
            so the planner advances instead of re-scheduling the same agent.
    """

    speaker: str
    content: str = ""
    round: int = 0
    passed: bool = False
    # Recorded on the opener so planning and replay never invoke a model.
    recipients: Tuple[str, ...] = ()


@runtime_checkable
class RoomRecipientRouterProtocol(Protocol):
    """Select roster IDs for an unaddressed human opener before planning."""

    async def route(self, roster: Sequence[str], opener: RoomEvent) -> Sequence[str]: ...


@runtime_checkable
class RoomTurnPlannerProtocol(Protocol):
    """Contract for deciding who speaks next in a room.

    Implementations MUST be pure and deterministic: given the same ``roster``
    and ``transcript`` they MUST return the same result, and MUST NOT perform
    I/O. This is what makes a room restart-safe — the gateway persists the
    transcript and replays the planner to rebuild the exact schedule.
    """

    def plan_next(
        self,
        roster: Sequence[str],
        transcript: Sequence[RoomEvent],
    ) -> Optional[str]:
        """Return the id of the next agent to speak, or ``None`` when settled.

        ``None`` means the current activity is complete and the room should
        wait for the next human message.
        """
        ...


@dataclass
class RoundRobinRoomPlanner:
    """Default bounded, deterministic room planner (Issue #4917).

    Turn-taking rules:

    * **Round 0 (opening).** If the human message ``@``-mentions rostered
      agents, only those speak (in roster order). Otherwise every rostered
      agent speaks once, in roster order.
    * **Later rounds (addressing).** A round *N+1* admits only the agents that
      were ``@``-mentioned by an agent during round *N* — and only agents that
      are actually on the roster. Mentions are honoured in roster order and an
      agent speaks at most once per round.
    * **Lead (optional).** With ``lead`` set to a roster id, an unaddressed
      opener admits only the lead in round 0; the lead answers and
      ``@``-mentions whoever else should reply, which admits them to round 1
      under the rule above. If the lead passes or replies empty, the rest of
      the roster takes round 0 so the room never goes silent.
    * **Bounded.** Hard caps stop a room ever looping unbounded:
        - ``max_rounds`` — no turns are scheduled at or beyond this round.
        - ``max_messages`` — no turns once the transcript reaches this many
          events (human + agent, counting passes).

    Determinism: the plan is a pure function of ``(roster, transcript)``. It
    never reads a clock, RNG or external state, so replaying a persisted
    transcript yields the identical next speaker.
    """

    max_rounds: int = 3
    max_messages: int = 20
    lead: Optional[str] = None

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be >= 1")
        if self.max_messages < 1:
            raise ValueError("max_messages must be >= 1")

    def plan_next(
        self,
        roster: Sequence[str],
        transcript: Sequence[RoomEvent],
    ) -> Optional[str]:
        roster_list = list(roster)
        if not roster_list:
            return None
        roster_set = set(roster_list)

        # Scope all accounting to the *current activity*: the slice of the
        # transcript from the last human (non-roster) message onward. A durable
        # room transcript accumulates many activities; each new human message
        # opens a fresh round 0 and resets the message cap, so a settled
        # room reliably restarts when the next human speaks and can never be
        # permanently disabled by lifetime history.
        last_human = -1
        for idx, ev in enumerate(transcript):
            if ev.speaker not in roster_set:
                last_human = idx
        if last_human < 0:
            # A room only starts once a human (non-roster) message has been seen.
            return None
        activity = transcript[last_human:]

        # Message cap (counts every event in the current activity, passes
        # included) — bounds a single human-initiated activity, not lifetime.
        if len(activity) >= self.max_messages:
            return None

        # Determine the round currently being filled: the highest round present
        # in the current activity. New agent turns are always scheduled into
        # that round until it is complete, then the next round opens.
        current_round = max((ev.round for ev in activity), default=0)

        for rnd in range(current_round, self.max_rounds):
            speaker = self._next_in_round(roster_list, roster_set, activity, rnd)
            if speaker is not None:
                return speaker
            # Round ``rnd`` is settled; a later round only exists if it has
            # admitted speakers via @mentions. Keep scanning forward.
        return None

    def _next_in_round(
        self,
        roster_list: List[str],
        roster_set: set,
        transcript: Sequence[RoomEvent],
        rnd: int,
    ) -> Optional[str]:
        """Return the next roster agent eligible to speak in round ``rnd``.

        An agent speaks at most once per round, and admitted agents are
        honoured in roster order for determinism.
        """
        admitted = self.admitted(roster_list, roster_set, transcript, rnd)
        spoken = {ev.speaker for ev in transcript if ev.round == rnd}
        for name in roster_list:
            if name in admitted and name not in spoken:
                return name
        return None

    def _opening_addresses(
        self, opener: RoomEvent, roster_list: List[str], roster_set: set
    ) -> List[str]:
        mentions = extract_mentions(opener.content)
        addressed = [name for name in mentions if name in roster_set]
        if "all" in mentions and "all" not in roster_set and (self.lead or not addressed):
            return roster_list
        return addressed

    def admitted(
        self,
        roster_list: List[str],
        roster_set: set,
        activity: Sequence[RoomEvent],
        rnd: int,
    ) -> List[str]:
        """Return the agents admitted to round ``rnd`` of the current activity.

        ``activity`` starts at the human message that opened it. Round 0 admits
        the agents that human ``@``-mentioned, else the ``lead`` (when set and
        it has not passed or replied empty), else the whole roster. A later
        round admits only agents ``@``-mentioned by an agent during the
        previous round.
        """
        if rnd == 0:
            opener = activity[0] if activity and activity[0].speaker not in roster_set else None
            if opener is not None:
                addressed = self._opening_addresses(opener, roster_list, roster_set)
                if addressed:
                    return addressed
            if self.lead in roster_set:
                lead_turn = next(
                    (ev for ev in activity if ev.round == 0 and ev.speaker == self.lead),
                    None,
                )
                if lead_turn is None or (lead_turn.content.strip() and not lead_turn.passed):
                    return [self.lead]
            elif opener and opener.recipients:
                return [name for name in roster_list if name in opener.recipients]
            return roster_list
        admitted: List[str] = []
        for ev in activity:
            if ev.round != rnd - 1 or ev.speaker not in roster_set:
                continue
            for name in extract_mentions(ev.content):
                if name in roster_set and name not in admitted:
                    admitted.append(name)
        return admitted
