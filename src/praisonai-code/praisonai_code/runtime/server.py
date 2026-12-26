"""
Warm local runtime server.

A long-lived loopback HTTP process that keeps provider clients (and, through the
agent, any configured MCP connections) warm across ``praisonai run`` invocations.
It holds one warm :class:`~praisonaiagents.Agent` per model and reuses it, so the
second and subsequent runs skip per-invocation cold-start.

Built only on the standard library (``http.server``) to keep the dependency
surface and import cost minimal. Local-first security: binds loopback, requires a
per-process bearer token, and auto-shuts down after an idle timeout.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
import queue
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlsplit

from .client import RuntimeResult
from .descriptor import RuntimeDescriptor, get_runtime_version


logger = logging.getLogger(__name__)


class SessionEventHub:
    """Fan out per-session events to all attached clients.

    Each ``/run`` carries an optional ``session_id``. While a prompt executes,
    the runtime publishes structured events (start, result, error) tagged with
    that session id; any number of ``attach`` clients subscribed to the same id
    receive them in real time via Server-Sent Events. This is the building block
    that lets a second terminal observe a live session.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # session_id -> list of subscriber queues
        self._subscribers: Dict[str, List["queue.Queue[Optional[Dict[str, Any]]]"]] = {}

    def subscribe(self, session_id: str) -> "queue.Queue[Optional[Dict[str, Any]]]":
        """Register a subscriber for ``session_id`` and return its queue."""
        q: "queue.Queue[Optional[Dict[str, Any]]]" = queue.Queue()
        with self._lock:
            self._subscribers.setdefault(session_id, []).append(q)
        return q

    def unsubscribe(self, session_id: str, q: "queue.Queue[Optional[Dict[str, Any]]]") -> None:
        """Remove a subscriber queue for ``session_id`` (idempotent)."""
        with self._lock:
            subs = self._subscribers.get(session_id)
            if not subs:
                return
            try:
                subs.remove(q)
            except ValueError:
                pass
            if not subs:
                self._subscribers.pop(session_id, None)

    def publish(self, session_id: str, event: Dict[str, Any]) -> None:
        """Publish ``event`` to every subscriber of ``session_id``."""
        if not session_id:
            return
        with self._lock:
            subs = list(self._subscribers.get(session_id, ()))
        for q in subs:
            q.put(event)

    def has_subscribers(self, session_id: str) -> bool:
        with self._lock:
            return bool(self._subscribers.get(session_id))


def _apply_cold_path_parity(config: Dict[str, Any]) -> None:
    """Give a runtime-built agent the context and tools the cold path gives it.

    In-process, ``praisonai run`` registers the AGENTS.md/CLAUDE.md subtree hook
    and auto-discovers project-local ``.praisonai/tools/*.py``. The warm runtime
    built a bare ``Agent``, so attaching to a running daemon produced an agent
    with no project rules and no local tools -- which returns fluent text and
    exits 0 with nothing done, indistinguishable from success until you check
    the filesystem.

    ``run_main`` already refuses to attach when ``--tools``/``--toolset``/
    ``--mcp``/``--instructions`` are supplied, so only the two *implicit*
    sources were missing here. Both are project-scoped, and the runtime
    descriptor is project-scoped too, so the daemon resolves the same ones the
    client would have.

    Best-effort in both halves: parity wiring must never stop the daemon
    serving a turn.
    """
    try:
        from ..cli.commands.run import (
            _auto_discover_project_tools,
            _wire_subtree_context_hook,
        )
    except Exception:
        return

    try:
        local_tools = _auto_discover_project_tools([])
        if local_tools:
            config["tools"] = list(config.get("tools") or []) + local_tools
    except Exception:
        pass

    try:
        _wire_subtree_context_hook(config)
    except Exception:
        pass


def _enable_live_control(config: Dict[str, Any]) -> None:
    """Let an attached client steer or interrupt a live turn.

    Reuses the core seams: ``message_steering`` queues guidance drained between
    tool iterations, and an ``InterruptController`` provides cooperative cancel.
    """
    from praisonaiagents.agent.interrupt import InterruptController

    config["message_steering"] = True
    config["interrupt_controller"] = InterruptController()


def _definitions_fingerprint() -> Any:
    """Fingerprint of rules/definition files, or ``None`` when unavailable."""
    try:
        from ..cli.features.custom_definitions import definitions_fingerprint

        return definitions_fingerprint()
    except Exception:
        return None


class WarmRuntime:
    """Holds warm agent state and executes prompts for the runtime server."""

    def __init__(self, model: Optional[str] = None, hub: Optional[SessionEventHub] = None):
        self._default_model = model
        self._agents: Dict[str, Any] = {}
        self._lock = threading.Lock()
        self._agent_locks: Dict[str, threading.Lock] = {}
        # Per-session warm agents: keyed by session id, each holds retained
        # conversation state so `--continue`/`--session` turns reuse a warm,
        # stateful agent instead of cold-loading history every turn. Distinct
        # from the per-model cache above, which stays stateless (history cleared
        # each call) for the anonymous path.
        self._session_agents: Dict[str, Any] = {}
        # Model each session agent was built with, so a later run that overrides
        # the model rebuilds the agent instead of silently reusing the old one.
        self._session_models: Dict[str, Optional[str]] = {}
        # Fingerprint of rules/tools/definition files the cached agents were
        # built from; a change drops them so edits apply on the next run.
        self._definitions_fingerprint = _definitions_fingerprint()
        self.last_activity = time.time()
        # Event hub used to fan out live session events to attached clients.
        self.hub = hub or SessionEventHub()
        # Event-stream id -> agents currently executing a turn for it, so an
        # attached client can steer/interrupt the live turn. A list because two
        # runs (different sessions/models) may share one ``--attach`` label.
        self._live: Dict[str, List[Any]] = {}

    def _refresh_if_definitions_changed(self) -> None:
        """Drop warm agents when rules/tools/definition files were edited.

        Session agents rehydrate their history from the session store on
        rebuild, so this only refreshes the project context, not the
        conversation.
        """
        fingerprint = _definitions_fingerprint()
        with self._lock:
            if fingerprint == self._definitions_fingerprint:
                return
            self._definitions_fingerprint = fingerprint
            self._agents.clear()
            self._session_agents.clear()
            self._session_models.clear()

    def _agent_key(self, model: Optional[str]) -> str:
        return model or self._default_model or "__default__"

    def _get_agent(self, key: str):
        """Return a warm Agent for ``key``, creating it once and reusing it."""
        with self._lock:
            agent = self._agents.get(key)
            if agent is None:
                from praisonaiagents import Agent

                config: Dict[str, Any] = {
                    "name": "RuntimeAgent",
                    "role": "Assistant",
                    "goal": "Complete the task",
                }
                resolved = None if key == "__default__" else key
                resolved = resolved or self._default_model
                if resolved:
                    config["llm"] = resolved
                _apply_cold_path_parity(config)
                _enable_live_control(config)
                agent = Agent(**config)
                self._agents[key] = agent
            return agent

    def _lock_for(self, key: str) -> threading.Lock:
        """Return a per-agent lock so concurrent /run calls serialize per model."""
        with self._lock:
            lock = self._agent_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._agent_locks[key] = lock
            return lock

    def _evict_agent(self, key: str) -> None:
        """Drop the cached agent for ``key`` so the next call gets a fresh one."""
        with self._lock:
            self._agents.pop(key, None)

    def _get_session_agent(self, session_id: str, model: Optional[str]):
        """Return a warm, stateful Agent for ``session_id``.

        On first use the agent is built and its prior conversation is rehydrated
        once from the project session store; subsequent turns reuse the same
        agent so history and warm model/tool state are retained across turns.
        Rehydration reuses the existing CLI store wiring
        (``apply_cli_session_continuity``), so per-turn deltas are persisted back
        through the same store the cold path uses — a crash/eviction resumes
        deterministically.
        """
        resolved = model or self._default_model
        with self._lock:
            agent = self._session_agents.get(session_id)
            if agent is not None:
                # Only reuse when the requested model matches the one the warm
                # agent was built with; a model override must rebuild the agent
                # rather than silently run the previous provider/model.
                if self._session_models.get(session_id) == resolved:
                    return agent
                # Model changed: drop the stale agent and rebuild below.
                self._session_agents.pop(session_id, None)
                self._session_models.pop(session_id, None)

        from praisonaiagents import Agent

        config: Dict[str, Any] = {
            "name": "RuntimeAgent",
            "role": "Assistant",
            "goal": "Complete the task",
        }
        if resolved:
            config["llm"] = resolved
        _apply_cold_path_parity(config)
        _enable_live_control(config)
        agent = Agent(**config)

        # Rehydrate prior history + wire persistence via the shared CLI helper.
        # Imported lazily so the runtime module stays importable without the CLI
        # state package and to keep cold-start cost off the anonymous path.
        try:
            from ..cli.state.project_sessions import apply_cli_session_continuity

            apply_cli_session_continuity(agent, session_id, auto_save=session_id)
        except Exception:
            # Continuity wiring failed (store lock, filesystem, config, or import
            # error). Do NOT cache this unwired agent: caching it would silently
            # run without loading prior history or persisting the new turn, and
            # keep serving that uncoupled agent after the store recovers. Return
            # a one-shot agent for this turn and let the next turn retry wiring.
            return agent

        with self._lock:
            existing = self._session_agents.get(session_id)
            if existing is not None and self._session_models.get(session_id) == resolved:
                return existing
            self._session_agents[session_id] = agent
            self._session_models[session_id] = resolved
            return agent

    def _evict_session_agent(self, session_id: str) -> None:
        """Drop the warm agent for ``session_id`` (e.g. after a failed turn)."""
        with self._lock:
            self._session_agents.pop(session_id, None)
            self._session_models.pop(session_id, None)

    def _start_live(self, agent: Any, prompt: str, stream_id: Optional[str]) -> Any:
        """Run ``agent.start`` while registered as a live turn for ``stream_id``.

        Any interrupt or steering left over from a previous turn is cleared first
        so it cannot leak into this one (the warm agent is reused across turns
        and, on the anonymous path, across clients).

        A turn that a limit or a cancel cut raises on every model route.
        """
        from praisonaiagents.agent.chat_mixin import chat_or_raise_if_cut

        _reset_live_control(agent)
        if stream_id:
            with self._lock:
                self._live.setdefault(stream_id, []).append(agent)
        try:
            return chat_or_raise_if_cut(agent, prompt, _method="start")
        finally:
            if stream_id:
                with self._lock:
                    live = self._live.get(stream_id, [])
                    if agent in live:
                        live.remove(agent)
                    if not live:
                        self._live.pop(stream_id, None)
            _reset_live_control(agent)

    def steer(self, stream_id: str, message: str, priority: int = 5) -> bool:
        """Queue a steering message into the live turn(s) for ``stream_id``.

        Returns False when no turn is running for that id.
        """
        # Lookup and delivery share the lock that deregisters a finished turn,
        # so a late request can never reach the agent's next (unrelated) turn.
        with self._lock:
            ok = False
            for agent in self._live.get(stream_id, []):
                ok = bool(agent.steer(message, priority=priority)) or ok
        if ok:
            self.hub.publish(stream_id, {
                "type": "run.steer",
                "session_id": stream_id,
                "message": message,
            })
        return ok

    def interrupt(self, stream_id: str, reason: str = "attach") -> bool:
        """Request cooperative cancel of the live turn(s) for ``stream_id``.

        Returns False when no turn is running for that id.
        """
        with self._lock:
            ok = False
            for agent in self._live.get(stream_id, []):
                controller = getattr(agent, "interrupt_controller", None)
                if controller is not None:
                    controller.request(reason)
                    ok = True
        if ok:
            self.hub.publish(stream_id, {
                "type": "run.interrupt",
                "session_id": stream_id,
                "reason": reason,
            })
        return ok

    def run(
        self,
        prompt: str,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> str:
        """Execute a prompt against the warm agent and return the result text.

        Access to each cached Agent is serialized via a per-model lock because
        the ThreadingHTTPServer dispatches requests on parallel threads and a
        single ``Agent`` instance is not safe for concurrent ``start`` calls.

        If ``agent.start`` raises (LLM error, timeout, etc.) the agent may be
        left with partial conversation state (e.g. an unmatched user turn), so
        it is evicted from the cache and the next call rebuilds a clean agent.

        ``session_id`` is the *persistence/conversation* identity: when given,
        the run attaches to a warm, *stateful* per-session agent whose history
        is rehydrated once and then retained across turns, so an iterative
        ``--continue``/``--session`` loop reuses the warm agent instead of
        cold-loading history every turn. The anonymous (no-session) path is
        unchanged: it clears history each call to stay isolated.

        ``event_id`` is the *event-stream* identity used only to fan out live
        events (start/result/error) to attached clients (``praisonai attach``).
        It is kept distinct from ``session_id`` so an ``--attach <id>`` label
        never selects or persists a conversation: a ``--no-save --attach <id>``
        run streams events to ``<id>`` while still running the isolated,
        non-persisted anonymous path. Defaults to ``session_id`` so a plain
        ``--session`` run is observable under its own id.
        """
        self.last_activity = time.time()
        self._refresh_if_definitions_changed()
        stream_id = event_id or session_id
        if stream_id:
            self.hub.publish(stream_id, {
                "type": "run.start",
                "session_id": stream_id,
                "prompt": prompt,
            })
        if session_id:
            # Serialize per session id (not per model) so concurrent turns of the
            # same session queue on one live agent and no cross-session state
            # leaks between distinct ids.
            with self._lock_for(f"__session__:{session_id}"):
                agent = self._get_session_agent(session_id, model)
                try:
                    result = self._start_live(agent, prompt, stream_id)
                except Exception as e:
                    # A failed turn can leave partial state; drop the warm agent
                    # so the next turn rehydrates cleanly from the store.
                    self._evict_session_agent(session_id)
                    if stream_id:
                        self.hub.publish(stream_id, {
                            "type": "run.error",
                            "session_id": stream_id,
                            "error": str(e),
                        })
                    raise
                # History is intentionally retained here (stateful session).
                stop_reason = _stop_reason(agent)
            self.last_activity = time.time()
            text = RuntimeResult(str(result) if result is not None else "", stop_reason)
            if stream_id:
                self.hub.publish(stream_id, {
                    "type": "run.result",
                    "session_id": stream_id,
                    "ok": True,
                    "result": text,
                })
            return text

        key = self._agent_key(model)
        with self._lock_for(key):
            agent = self._get_agent(key)
            try:
                result = self._start_live(agent, prompt, stream_id)
            except Exception as e:
                self._evict_agent(key)
                if stream_id:
                    self.hub.publish(stream_id, {
                        "type": "run.error",
                        "session_id": stream_id,
                        "error": str(e),
                    })
                raise
            stop_reason = _stop_reason(agent)
            # Each /run call must be isolated: clear in-memory history so prior
            # prompts cannot leak into the next invocation (the warm agent is
            # reused only for client/MCP cold-start savings, not conversation state).
            if hasattr(agent, "_replace_chat_history"):
                agent._replace_chat_history([])
            elif hasattr(agent, "chat_history"):
                agent.chat_history = []
        self.last_activity = time.time()
        text = RuntimeResult(str(result) if result is not None else "", stop_reason)
        if stream_id:
            self.hub.publish(stream_id, {
                "type": "run.result",
                "session_id": stream_id,
                "ok": True,
                "result": text,
            })
        return text


def _stop_reason(agent: Any) -> Optional[str]:
    """Best-effort ``agent.last_stop_reason`` so clients keep the outcome contract."""
    try:
        reason = getattr(agent, "last_stop_reason", None)
    except Exception:  # noqa: BLE001 - a raising accessor means "not reported"
        logger.debug("Could not read the warm agent's stop reason", exc_info=True)
        return None
    return reason if isinstance(reason, str) else None


def _reset_live_control(agent: Any) -> None:
    """Clear pending interrupt/steering state on a reused warm agent."""
    controller = getattr(agent, "interrupt_controller", None)
    if controller is not None:
        controller.clear()
    steering = getattr(agent, "_message_steering", None)
    if steering is not None:
        steering.clear_messages()


def _make_handler(token: str, runtime: WarmRuntime):
    """Build a request handler bound to the runtime's token and state."""

    class _Handler(BaseHTTPRequestHandler):
        # Silence default stderr request logging to keep the daemon quiet.
        def log_message(self, *args: Any) -> None:  # noqa: D401
            return

        def _authorized(self) -> bool:
            header = self.headers.get("Authorization", "")
            expected = f"Bearer {token}"
            return secrets.compare_digest(header, expected)

        def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8")) if raw else {}
            except ValueError:
                return {}

        def do_POST(self) -> None:  # noqa: N802
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return

            if self.path == "/healthz":
                # Advertise the runtime version so clients can run the
                # version-compat handshake over the wire as well as via the
                # lockfile descriptor.
                self._send_json(200, {
                    "ok": True,
                    "version": get_runtime_version(),
                    "run_stop_reason": True,
                })
                return

            if self.path == "/run":
                payload = self._read_json()
                prompt = payload.get("prompt")
                if not prompt:
                    self._send_json(400, {"ok": False, "error": "missing prompt"})
                    return
                try:
                    result = runtime.run(
                        prompt,
                        model=payload.get("model"),
                        session_id=payload.get("session_id"),
                        event_id=payload.get("event_id"),
                    )
                    self._send_json(200, {
                        "ok": True,
                        "result": str(result),
                        "stop_reason": getattr(result, "stop_reason", None),
                    })
                except InterruptedError as e:
                    # A limit or a cancel ended the turn: the client must not run it again.
                    self._send_json(200, {"ok": False, "interrupted": True, "error": str(e)})
                except Exception as e:  # noqa: BLE001 - surface to client as error
                    self._send_json(200, {"ok": False, "error": str(e)})
                return

            # Live-turn control from an attached client:
            # /sessions/{id}/steer and /sessions/{id}/interrupt.
            path = urlsplit(self.path).path
            prefix = "/sessions/"
            for action in ("steer", "interrupt"):
                suffix = f"/{action}"
                if path.startswith(prefix) and path.endswith(suffix):
                    session_id = unquote(path[len(prefix):-len(suffix)])
                    if not session_id:
                        self._send_json(400, {"ok": False, "error": "missing session id"})
                        return
                    payload = self._read_json()
                    if action == "steer":
                        message = payload.get("message")
                        if not message:
                            self._send_json(400, {"ok": False, "error": "missing message"})
                            return
                        try:
                            priority = int(payload.get("priority", 5))
                        except (TypeError, ValueError):
                            priority = 5
                        ok = runtime.steer(session_id, str(message), priority=priority)
                    else:
                        ok = runtime.interrupt(session_id)
                    if ok:
                        self._send_json(200, {"ok": True})
                    else:
                        self._send_json(200, {"ok": False, "error": "no live run for session"})
                    return

            self._send_json(404, {"ok": False, "error": "not found"})

        def do_GET(self) -> None:  # noqa: N802
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return

            # Live session event stream: /sessions/{id}/events (Server-Sent
            # Events). An attached client opens this and receives each event the
            # runtime publishes for that session until it disconnects.
            # Strip any query string before matching the path, then percent-
            # decode the session id so it round-trips with the client's
            # ``quote(session_id, safe="")`` encoding.
            path = urlsplit(self.path).path
            prefix, suffix = "/sessions/", "/events"
            if path.startswith(prefix) and path.endswith(suffix):
                session_id = unquote(path[len(prefix):-len(suffix)])
                if not session_id:
                    self._send_json(400, {"ok": False, "error": "missing session id"})
                    return
                self._stream_session_events(session_id)
                return

            self._send_json(404, {"ok": False, "error": "not found"})

        def _stream_session_events(self, session_id: str) -> None:
            """Stream session events as SSE until the client disconnects."""
            q = runtime.hub.subscribe(session_id)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                # Initial comment so the client knows the stream is live.
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        event = q.get(timeout=15.0)
                    except queue.Empty:
                        # Heartbeat keeps idle connections (and proxies) alive.
                        self.wfile.write(b": keep-alive\n\n")
                        self.wfile.flush()
                        continue
                    if event is None:
                        break
                    line = "data: " + json.dumps(event) + "\n\n"
                    self.wfile.write(line.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                # Client disconnected; fall through to cleanup.
                pass
            finally:
                runtime.hub.unsubscribe(session_id, q)

    return _Handler


def serve_runtime(
    host: str = "127.0.0.1",
    port: int = 0,
    model: Optional[str] = None,
    idle_timeout: float = 1800.0,
    project_path: Optional[str] = None,
    origin: str = "manual",
) -> None:
    """Start the warm runtime, write the lockfile, and serve until stopped.

    Args:
        host: Loopback host to bind (defaults to ``127.0.0.1``).
        port: Port to bind; ``0`` auto-selects a free port.
        model: Default model for warm agents.
        idle_timeout: Seconds of inactivity before auto-shutdown (``0`` disables).
        project_path: Project root for the lockfile location.
        origin: How the runtime was started (``"manual"`` or ``"auto"``),
            recorded in the descriptor for ``daemon status``.
    """
    runtime = WarmRuntime(model=model)
    token = secrets.token_urlsafe(32)
    handler = _make_handler(token, runtime)

    from praisonaiagents.agent.launch_security import require_bind_token

    require_bind_token(host, token, server="warm runtime", hint="(always token-gated)")
    httpd = ThreadingHTTPServer((host, port), handler)
    bound_host, bound_port = httpd.server_address[0], httpd.server_address[1]

    descriptor = RuntimeDescriptor(
        host=str(bound_host),
        port=int(bound_port),
        token=token,
        pid=os.getpid(),
        version=get_runtime_version(),
        origin=origin,
    )
    descriptor.write(project_path)

    # Background idle-shutdown watcher: stop the server when inactive too long.
    stop_event = threading.Event()

    def _idle_watch() -> None:
        if idle_timeout and idle_timeout > 0:
            while not stop_event.wait(timeout=min(idle_timeout, 30.0)):
                if time.time() - runtime.last_activity > idle_timeout:
                    httpd.shutdown()
                    return

    watcher = threading.Thread(target=_idle_watch, daemon=True)
    watcher.start()

    try:
        httpd.serve_forever()
    finally:
        stop_event.set()
        httpd.server_close()
        RuntimeDescriptor.remove(project_path)
