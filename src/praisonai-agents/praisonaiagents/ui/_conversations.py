"""One history per conversation for the servers that share an agent or a team.

A conversation is an A2A ``contextId`` or an AG-UI ``threadId``. An agent is
copied for each one. A team is not copied: its runs take turns, and its agents
see only the messages of the conversation that runs.
"""

import asyncio
import hashlib
import threading
import types
from collections import OrderedDict
from contextlib import nullcontext
from typing import Any, Dict, Tuple

from praisonaiagents._logging import get_logger

logger = get_logger(__name__)

# Conversations kept in memory; the one that was idle longest goes first.
_MAX_CONVERSATIONS = 1_000


class Conversations:
    """Hands out what answers a conversation: a copy of the agent, or the team with its history."""

    def __init__(self, server: Any):
        self._server = server  # its ``agent`` or ``agents``
        self._kept: "OrderedDict[str, Tuple[Any, Any]]" = OrderedDict()
        self._lock = threading.Lock()
        self._team_turn = threading.Lock()

    def get(self, conversation_id: str) -> Any:
        """Return the agent or team of ``conversation_id``. It offers what the original offers."""
        source = self._server.agent or self._server.agents
        if not source:
            raise RuntimeError("No agent or agents configured")
        with self._lock:
            known, entry = self._kept.get(conversation_id, (None, None))
            if known is not source:  # new, or the host replaced its agent
                if self._server.agent:
                    entry = _copy_agent(source, conversation_id)
                else:
                    entry = _TeamConversation(source, self._team_turn)
                self._kept[conversation_id] = (source, entry)
            self._kept.move_to_end(conversation_id)
            while len(self._kept) > _MAX_CONVERSATIONS:
                self._kept.popitem(last=False)
            return entry


def _copy_agent(agent: Any, conversation_id: str) -> Any:
    from praisonaiagents.agent.agent import Agent

    if not isinstance(agent, Agent):
        return agent  # an object of the caller's own that only answers
    if agent.backend is not None:
        logger.warning(
            "Agent %r runs on a backend that keeps one conversation. All callers of this "
            "server share it: run one server per caller to keep them apart.", agent.name,
        )
        return agent
    copy = agent.clone_for_channel()
    for name, value in vars(agent).items():
        # Settings that the host changed on the agent after it was built.
        if not name.startswith("_") and isinstance(value, (str, int, float, bool, type(None))):
            if vars(copy).get(name) != value:
                setattr(copy, name, value)
    # One budget, usage total and request rate for all callers.
    copy._rate_limiter = agent._rate_limiter
    copy._record_llm_usage, copy._budget_cost = _usage_recorder(agent, copy), agent._budget_cost
    copy._hooks_registry_param = agent._hooks_registry_param
    copy._runtime_config = agent._runtime_config
    copy.stream_emitter = agent.stream_emitter  # callbacks that the host added
    for name in ("chat", "achat"):  # replaced on the instance by the host
        if name in vars(agent):
            override = vars(agent)[name]
            if isinstance(override, types.MethodType) and override.__self__ is agent:
                setattr(copy, name, types.MethodType(override.__func__, copy))
            else:
                logger.warning(
                    "Agent %r has an instance-level %r override; copying it onto per-conversation "
                    "clones may route all conversations through the source agent's history if the "
                    "override closes over the original agent.",
                    agent.name,
                    name,
                )
                setattr(copy, name, override)
    stored = agent._session_id or agent.auto_save
    if stored or agent._db is not None:
        # Stored apart too, under a name that is the same after a restart.
        digest = hashlib.sha256(conversation_id.encode("utf-8", "surrogatepass")).hexdigest()[:16]
        copy._bind_channel_session(f"{stored or agent.name}-{digest}")
    return copy


def _usage_recorder(agent: Any, copy: Any) -> Any:
    def record(prompt_tokens, completion_tokens, cost_usd):
        with copy._cost_lock:  # its own totals, which its stored session saves
            copy._total_tokens_in += prompt_tokens
            copy._total_tokens_out += completion_tokens
            copy._total_cost += cost_usd
            copy._llm_call_count += 1
        agent._record_llm_usage(prompt_tokens, completion_tokens, cost_usd)

    return record


class _TeamConversation:
    """A team whose agents see the messages of one conversation only."""

    def __init__(self, team: Any, turn: threading.Lock):
        self._team, self._turn = team, turn
        self._histories: Dict[int, Any] = {}
        if hasattr(team, "astart"):
            self.astart = self._astart

    def _scope(self):
        scope = getattr(type(self._team), "_conversation_histories", None)
        return scope(self._team, self._histories) if scope else nullcontext()

    def start(self, content: Any, wanted: Any = None) -> Any:
        """Run the team. ``wanted`` is asked after the wait: False leaves the turn out."""
        with self._turn, self._scope():
            if wanted is not None and not wanted():
                return None
            return self._team.start(content)

    async def _astart(self, content: Any) -> Any:
        while not self._turn.acquire(blocking=False):
            await asyncio.sleep(0.05)
        try:
            with self._scope():
                return await self._team.astart(content)
        finally:
            self._turn.release()
