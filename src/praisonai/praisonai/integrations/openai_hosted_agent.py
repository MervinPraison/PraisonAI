"""Hosted backend for the OpenAI Agents API: OpenAI runs the whole agent loop.

Usage::

    from praisonai.integrations import HostedAgent
    from praisonaiagents import Agent

    hosted = HostedAgent(
        provider="openai-hosted",
        config={"model": "gpt-6-luna", "system": "You are a concise assistant."},
    )
    agent = Agent(name="a", backend=hosted)
    print(agent.start("Summarise the repository"))

Needs ``openai>=3.13.0``, which is imported on first use. Plain ``openai`` is not
this backend: that name means a local loop with an OpenAI model.
"""

import asyncio
import functools
import inspect
import json
import logging
import os
import sys
import threading
import uuid
from dataclasses import fields, is_dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Set

from praisonai._errors import _WrapperError

from ._managed_base import ManagedBackendBase
from ._session_info import SessionInfo
from .managed_agents import ManagedConfig

logger = logging.getLogger(__name__)

_CONFIG_KEYS = {"model", "system", "tools", "environment", "metadata"}
_UPGRADE = "Install with: pip install 'openai>=3.13.0'"
# Events that stop the whole session, whatever turn was running.
_SESSION_STOPS = {
    "agent.session.failed": "failed",
    "agent.session.expired": "expired",
    "agent.session.budget_reached": "reached its budget",
}
# Events after which the prompt gets no answer, but the turn may still be running.
_RUN_STOPS = {
    "agent.session.environment.failed": "lost its environment",
    "error": "reported an error",
}


class OpenAIHostedAgentError(_WrapperError, RuntimeError):
    """The hosted session could not take the prompt, or stopped before its answer."""


def _get(source: Any, name: str) -> Any:
    """Read a field of an SDK object, or of the dict used where the SDK has no type."""
    return source.get(name) if isinstance(source, dict) else getattr(source, name, None)


def _reason(event: Any) -> str:
    """Return ``": <why>"`` for an event that ends a run, or an empty string."""
    for source in (event, *(_get(event, name) for name in ("turn", "session", "environment"))):
        error = _get(source, "error")
        if error:
            return f": {_get(error, 'message') or error}"
    message = _get(event, "message")
    return f": {message}" if message else ""


def _parse_arguments(arguments: Any) -> Dict[str, Any]:
    parsed = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
    if not isinstance(parsed, dict):
        raise ValueError("The tool arguments are not a JSON object.")
    return parsed


def _call(callback: Callable, *args: Any) -> Any:
    answer = callback(*args)
    if inspect.isawaitable(answer):
        if inspect.iscoroutine(answer):
            answer.close()
        raise TypeError("The callback must be a plain function, not async.")
    return answer


def _read_config(config: Any) -> Dict[str, Any]:
    if is_dataclass(config):
        # The defaults of ManagedConfig (= HostedAgentConfig) are a Claude model and an
        # Anthropic toolset, so only what the user changed is taken from it.
        default = ManagedConfig() if isinstance(config, ManagedConfig) else None
        values = {f.name: getattr(config, f.name) for f in fields(config)}
        config = {k: v for k, v in values.items() if default is None or v != getattr(default, k)}
    config = dict(config or {})
    unknown = sorted(set(config) - _CONFIG_KEYS)
    if unknown:
        raise ValueError(
            f"The openai-hosted backend does not support: {', '.join(unknown)}. "
            f"Config keys: {', '.join(sorted(_CONFIG_KEYS))}."
        )
    return config


class OpenAIHostedAgent(ManagedBackendBase):
    """OpenAI Agents API backend. Satisfies ``ManagedBackendProtocol`` (Core SDK).

    One instance holds one session, which remembers its conversation. A prompt is
    refused while the session is busy, because it would steer the work in progress.
    ``execute()`` raises when a run does not complete; ``stream()`` logs it and ends.

    Args:
        config: a dict with ``model``, ``system``, ``tools``, ``environment`` and
            ``metadata``, or a ``HostedAgentConfig`` (which has no ``environment``).
        on_custom_tool: ``f(name, arguments)`` runs a function tool on this machine.
            Without it, the model is told that the call failed.
        on_tool_confirmation: ``f({"name", "input", "tool_use_id", "request"})``
            decides on an MCP call. Only ``True`` approves. ``request`` is the
            request as OpenAI sent it. A request without a tool name is denied.
    """

    def __init__(
        self,
        provider: str = "openai-hosted",
        api_key: Optional[str] = None,
        config: Optional[Any] = None,
        timeout: int = 600,
        instructions: str = "You are a helpful coding assistant.",
        on_tool_confirmation: Optional[Callable[[Dict[str, Any]], bool]] = None,
        on_custom_tool: Optional[Callable[[str, Dict[str, Any]], Any]] = None,
    ):
        self.provider = provider
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.timeout = timeout
        self.instructions = instructions
        self.on_tool_confirmation = on_tool_confirmation
        self.on_custom_tool = on_custom_tool
        self._cfg = _read_config(config)
        self._session_id: Optional[str] = None
        self._client: Any = None
        self._active: Set[str] = set()  # sessions that run a prompt of this instance
        # Never held while a stream is read. See AnthropicManagedAgent.
        self._resource_lock = threading.Lock()
        self._client_lock = threading.Lock()

    def _get_client(self) -> Any:
        """Lazy-init OpenAI client (double-checked locking)."""
        if self._client is not None:
            return self._client
        with self._client_lock:
            if self._client is None:
                try:
                    import openai
                except ImportError as e:
                    raise ImportError(f"openai SDK required for openai-hosted. {_UPGRADE}") from e
                if not self.api_key:
                    raise OpenAIHostedAgentError(
                        "OPENAI_API_KEY not set. Export it or pass api_key= to HostedAgent."
                    )
                self._client = openai.OpenAI(api_key=self.api_key, timeout=self.timeout)
            return self._client

    def _sessions(self) -> Any:
        beta = self._get_client().beta
        if not hasattr(beta, "agents"):
            raise OpenAIHostedAgentError(f"The installed openai SDK has no Agents API. {_UPGRADE}")
        return beta.agents.sessions

    def _send(self, session_id: str, event: Dict[str, Any]) -> None:
        self._sessions().events.create(session_id, events=[event], idempotency_key=str(uuid.uuid4()))

    # ------------------------------------------------------------------
    # Running a prompt
    # ------------------------------------------------------------------
    def _ensure_session(self) -> str:
        """Create session if not cached, return session_id (double-checked locking)."""
        session_id = self._session_id
        if session_id:
            return session_id
        self._sessions()  # reports an SDK without the Agents API
        # No retry: OpenAI does not deduplicate this call, so a retry could leave a
        # second, billed session behind.
        sessions = self._get_client().with_options(max_retries=0).beta.agents.sessions
        with self._resource_lock:
            session_id = self._session_id
            if not session_id:
                c = self._cfg
                agent = {
                    "model": c.get("model") or "gpt-6-luna",
                    "instructions": c.get("system") or self.instructions,
                }
                if c.get("tools") is not None:
                    agent["tools"] = c["tools"]
                kwargs = {"metadata": c["metadata"]} if c.get("metadata") else {}
                environment = c.get("environment") or {"type": "openai_hosted"}
                session_id = sessions.create(agent=agent, environment=environment, **kwargs).id
                self._session_id = session_id
                logger.info("[openai-hosted] session created: %s", session_id)
            return session_id

    def _iter_events(self, session_id: str, prompt: str) -> Iterator[str]:
        """Send ``prompt`` and yield the text of its main turn.

        An empty chunk carries no text. It lets the reader stop there, so that nothing
        more is sent or run for a caller that has left. Any exit before the turn ended
        cancels the turn, because nobody would answer its required actions.
        """
        sessions = self._sessions()
        with self._resource_lock:
            if session_id in self._active:
                raise self._busy(session_id, "in_progress")
            self._active.add(session_id)
        running = False
        try:
            status = _get(sessions.retrieve(session_id), "status")
            if status != "idle":
                raise self._busy(session_id, status)
            # Streams do not replay: open it before sending.
            with sessions.events.stream(session_id) as stream:
                events = iter(stream)
                yield ""
                running = True
                self._send(session_id, {
                    "type": "agent.session.input.message",
                    "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
                })
                main_turn = None
                answered: Set[tuple] = set()
                for event in events:
                    kind = _get(event, "type")
                    turn_id = _get(event, "turn_id") or _get(_get(event, "turn"), "id")
                    text = ""
                    if kind in _SESSION_STOPS or kind in _RUN_STOPS:
                        running = kind in _RUN_STOPS
                        why = _SESSION_STOPS.get(kind) or _RUN_STOPS[kind]
                        raise OpenAIHostedAgentError(f"OpenAI session {session_id} {why}{_reason(event)}")
                    if kind == "agent.session.requires_action":
                        for action in _get(_get(event, "session"), "required_actions") or []:
                            key = (_get(action, "type"), _get(action, "turn_id"),
                                   _get(action, "call_id") or _get(action, "request_id"))
                            if key in answered:
                                continue
                            yield ""
                            reply = self._reply(session_id, action)
                            yield ""  # the callback may have taken long
                            self._send(session_id, reply)
                            answered.add(key)
                    elif kind == "agent.session.turn.created":
                        if main_turn is None and _get(_get(event, "turn"), "subagent_id") is None:
                            main_turn = turn_id
                    elif main_turn is not None and turn_id == main_turn:
                        if kind == "agent.session.turn.completed":
                            running = False
                            self._wait_until_idle(events)
                            return
                        if kind in ("agent.session.turn.failed", "agent.session.turn.cancelled"):
                            running = False
                            self._wait_until_idle(events)
                            raise OpenAIHostedAgentError(
                                f"OpenAI turn {turn_id} was {kind.rsplit('.', 1)[1]}{_reason(event)}"
                            )
                        if kind == "agent.session.turn.output_text.delta":
                            text = _get(event, "delta") or ""
                    yield text
            raise OpenAIHostedAgentError(
                f"The event stream of OpenAI session {session_id} closed before the turn ended."
            )
        finally:
            if running:
                self._cancel(session_id)
            with self._resource_lock:
                self._active.discard(session_id)

    @staticmethod
    def _wait_until_idle(events: Iterator[Any]) -> None:
        """Read on after the main turn ended, until the session takes a new prompt.

        The session turns idle a moment after its turn ends. The result of the turn is
        known by now, so a lost connection does not change it.
        """
        try:
            for event in events:
                kind = _get(event, "type")
                if kind in ("agent.session.idle", "agent.session.requires_action") or kind in _SESSION_STOPS:
                    return
        except Exception as exc:
            logger.debug("[openai-hosted] stream ended before the session was idle: %s", exc)

    def _cancel(self, session_id: str) -> None:
        """Best-effort cancel, for a run that has already failed or lost its caller."""
        try:
            self._send(session_id, {"type": "agent.session.input.cancel"})
        except Exception as exc:
            logger.warning("[openai-hosted] could not cancel session %s: %s", session_id, exc)

    @staticmethod
    def _busy(session_id: str, status: Any) -> OpenAIHostedAgentError:
        return OpenAIHostedAgentError(
            f"OpenAI session {session_id} is {status!r}, not 'idle', so the prompt was not sent. "
            "Call reset_session() to start a new one. If it is still working, you can also wait "
            "or call interrupt()."
        )

    def _reply(self, session_id: str, action: Any) -> Dict[str, Any]:
        """Run or decide one required action and return the event that answers it."""
        kind = _get(action, "type")
        if kind == "function_call":
            return self._run_function(action)
        if kind == "mcp_approval_request":
            return {
                "type": "agent.session.input.mcp_approval_request_result",
                "request_id": _get(action, "request_id"),
                "response": {
                    "type": "mcp_tool_call",
                    "decision": "approve" if self._approves(action) else "deny",
                },
            }
        raise OpenAIHostedAgentError(
            f"OpenAI session {session_id} was stopped: it asks for {kind!r}, "
            "which this backend cannot answer."
        )

    def _run_function(self, action: Any) -> Dict[str, Any]:
        name = _get(action, "name")
        reply = {
            "type": "agent.session.input.tool_result",
            "call_id": _get(action, "call_id"),
            "turn_id": _get(action, "turn_id"),
        }
        try:
            if self.on_custom_tool is None:
                raise LookupError("No on_custom_tool function is set to run this tool.")
            output = _call(self.on_custom_tool, name, _parse_arguments(_get(action, "arguments")))
            return {**reply, "success": True, "output": str(output)}
        except Exception as exc:
            logger.warning("[openai-hosted] function %r failed: %s", name, exc)
            return {**reply, "success": False, "error": str(exc) or type(exc).__name__}

    def _approves(self, action: Any) -> bool:
        request = _get(action, "request")
        name = _get(request, "name")
        if not name:  # a function that only blocks some names would let it through
            logger.warning("[openai-hosted] Denied an MCP request that does not name its tool")
            return False
        if self.on_tool_confirmation is None:
            logger.warning(
                "[openai-hosted] Denied the tool %r: it needs approval and no on_tool_confirmation is set. "
                "Pass on_tool_confirmation=<function that returns True or False> to decide yourself.", name)
            return False
        try:
            arguments = _get(request, "arguments")
            answer = _call(self.on_tool_confirmation, {
                "name": name,
                "input": None if arguments is None else _parse_arguments(arguments),
                "tool_use_id": _get(action, "request_id"),
                "request": request,
            })
        except Exception as exc:
            logger.warning("[openai-hosted] Denied the tool %r: on_tool_confirmation failed: %s", name, exc)
            return False
        if not isinstance(answer, bool):
            logger.warning(
                "[openai-hosted] Denied the tool %r: on_tool_confirmation must return True or False, not %s",
                name, type(answer).__name__)
        return answer is True

    async def execute(self, prompt: str, **kwargs) -> str:
        """Run ``prompt`` and return the full answer; raise if the run did not complete."""
        left = threading.Event()  # the worker thread outlives a timeout or a cancelled task
        try:
            return await self._execute_in_executor(
                functools.partial(self._execute_sync, left=left), prompt, **kwargs)
        except asyncio.CancelledError:
            left.set()  # first, so that the worker answers nothing on its way out
            self._interrupt_in_background()
            raise
        finally:
            left.set()

    def _execute_sync(
        self, prompt: str, stream_live: bool = False, left: Optional[threading.Event] = None
    ) -> str:
        """Blocking ``execute()``. ``stream_live`` also prints the text as it arrives.

        Setting ``left`` ends the run early: nobody waits for its answer any more.
        """
        parts: List[str] = []
        for chunk in self._iter_events(self._ensure_session(), prompt):
            if left is not None and left.is_set():
                break
            parts.append(chunk)
            if stream_live and chunk:
                sys.stdout.write(chunk)
                sys.stdout.flush()
        if stream_live:
            sys.stdout.write("\n")
            sys.stdout.flush()
        return "".join(parts)

    # ------------------------------------------------------------------
    # Session management — ManagedBackendProtocol
    # ------------------------------------------------------------------
    def interrupt(self) -> None:
        """Cancel what the session is doing."""
        session_id = self._session_id
        if not session_id:
            logger.warning("[openai-hosted] interrupt called but no active session")
            return
        self._send(session_id, {"type": "agent.session.input.cancel"})
        logger.info("[openai-hosted] interrupt sent to session %s", session_id)

    def _interrupt_in_background(self) -> None:
        # stream() also calls this just after a normal end. A cancel sent then could
        # reach the next prompt instead.
        session_id = self._session_id
        if session_id in self._active:
            threading.Thread(target=self._cancel, args=(session_id,), daemon=True).start()

    def reset_session(self) -> None:
        """Discard cached session; next execute() creates a fresh one."""
        self._session_id = None

    def reset_all(self) -> None:
        """Discard all cached state (session, client)."""
        self._session_id = None
        self._client = None

    def update_agent(self, **kwargs) -> None:
        """Change config keys. The next prompt starts a new session with them."""
        self._cfg = _read_config({**self._cfg, **kwargs})
        self.reset_session()

    def retrieve_session(self) -> Dict[str, Any]:
        """Return ``id``, ``status``, ``title`` and ``usage`` of the current session."""
        session_id = self._session_id
        if not session_id:
            return SessionInfo().to_dict()
        session = self._sessions().retrieve(session_id)
        usage = _get(session, "usage")
        return SessionInfo(
            id=_get(session, "id") or session_id,
            status=_get(session, "status") or "unknown",
            title=_get(session, "title") or "",
            usage={k: _get(usage, k) or 0 for k in ("input_tokens", "output_tokens")},
        ).to_dict()

    def list_sessions(self, **kwargs) -> List[Dict[str, Any]]:
        """List one page of the sessions this API key can see. Only ``limit`` is used."""
        params = {"limit": kwargs["limit"]} if "limit" in kwargs else {}
        page = self._sessions().list(**params)
        return [
            {name: _get(session, name) for name in ("id", "status", "title")}
            for session in getattr(page, "data", page)
        ]

    def resume_session(self, session_id: str) -> None:
        """Continue an existing session, with the context it already has."""
        self._session_id = session_id

    def save_ids(self) -> Dict[str, Any]:
        """Return the session ID for ``restore_ids()`` in a later process. Never holds keys."""
        return {"session_id": self._session_id}

    def restore_ids(self, ids: Dict[str, Any]) -> None:
        """Restore what ``save_ids()`` returned."""
        self._session_id = ids.get("session_id")

    @property
    def managed_session_id(self) -> Optional[str]:
        """The current OpenAI session ID."""
        return self._session_id
