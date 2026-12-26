"""
Thin client used by ``praisonai run`` to forward a prompt to a warm runtime.

The client speaks a tiny loopback HTTP protocol against the runtime described by
the project lockfile. It uses only the standard library (``urllib``) so importing
it never pulls in heavy/optional dependencies, keeping the cold path fast.

If the runtime is unreachable, the client raises :class:`RuntimeUnavailable` so
the caller can fall back to in-process execution transparently.
"""

from __future__ import annotations

import http.client as _httpclient
import json
from typing import Any, Dict, Iterator, Optional
from urllib import request as _urlrequest
from urllib import error as _urlerror
from urllib.parse import quote as _urlquote

from .descriptor import RuntimeDescriptor


class RuntimeUnavailable(Exception):
    """Raised when the warm runtime cannot be reached or returns an error."""


class RuntimeResult(str):
    """Result text from a warm run, carrying the agent's ``last_stop_reason``.

    A ``str`` subclass so existing callers that treat the result as text are
    unchanged; ``stop_reason`` lets ``run`` apply the same blocked/truncated
    outcome contract as the in-process path. ``None`` when not reported (e.g.
    an older runtime).
    """

    stop_reason: Optional[str] = None

    def __new__(cls, text: str = "", stop_reason: Optional[str] = None) -> "RuntimeResult":
        obj = super().__new__(cls, text)
        obj.stop_reason = stop_reason
        return obj


class RuntimeClient:
    """Minimal HTTP client for a warm PraisonAI runtime."""

    def __init__(self, descriptor: RuntimeDescriptor, timeout: float = 300.0):
        self._descriptor = descriptor
        self._timeout = timeout

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = f"{self._descriptor.base_url}{path}"
        body = json.dumps(payload).encode("utf-8")
        req = _urlrequest.Request(url, data=body, method="POST")
        req.add_header("Content-Type", "application/json")
        req.add_header("Authorization", f"Bearer {self._descriptor.token}")
        try:
            with _urlrequest.urlopen(req, timeout=self._timeout) as resp:
                data = resp.read().decode("utf-8")
        except _urlerror.HTTPError as e:
            if e.code == 404:
                raise RuntimeUnavailable(
                    f"runtime does not support {path} (older daemon? restart it with "
                    "praisonai daemon stop && praisonai daemon start)"
                ) from e
            raise RuntimeUnavailable(f"runtime returned HTTP {e.code}") from e
        except (_urlerror.URLError, OSError) as e:
            raise RuntimeUnavailable(f"runtime unreachable: {e}") from e
        try:
            return json.loads(data) if data else {}
        except ValueError as e:
            raise RuntimeUnavailable("runtime returned invalid response") from e

    def ping(self) -> bool:
        """Return True if the runtime responds to a health check."""
        try:
            result = self._post("/healthz", {})
        except RuntimeUnavailable:
            return False
        return bool(result.get("ok"))

    def supports_stop_reason(self) -> bool:
        """Check that a warm runtime can preserve structured outcomes."""
        return self._post("/healthz", {}).get("run_stop_reason") is True

    def run(
        self,
        prompt: str,
        *,
        model: Optional[str] = None,
        session_id: Optional[str] = None,
        event_id: Optional[str] = None,
    ) -> "RuntimeResult":
        """Forward a prompt to the warm runtime and return the result text.

        ``session_id`` is the persistence/conversation identity (drives the warm
        stateful path); ``event_id`` is the event-stream identity used only to
        fan out live events to ``praisonai attach`` clients. They are sent as
        separate fields so an ``--attach <id>`` label never selects or persists
        a conversation.

        Raises:
            RuntimeUnavailable: if the runtime is unreachable or errors out.
            InterruptedError: if a limit or a cancel ended the turn. Its tools
                may have run, so the caller must not run the prompt again.
        """
        payload: Dict[str, Any] = {"prompt": prompt}
        if model:
            payload["model"] = model
        if session_id:
            payload["session_id"] = session_id
        if event_id:
            payload["event_id"] = event_id
        result = self._post("/run", payload)
        if result.get("interrupted") is True:
            raise InterruptedError(result.get("error") or "Agent run was interrupted")
        if not result.get("ok", False):
            raise RuntimeUnavailable(result.get("error", "runtime run failed"))
        stop_reason = result.get("stop_reason")
        return RuntimeResult(
            str(result.get("result", "")),
            stop_reason if isinstance(stop_reason, str) else None,
        )

    def _control(self, session_id: str, action: str, payload: Dict[str, Any]) -> None:
        path = f"/sessions/{_urlquote(session_id, safe='')}/{action}"
        result = self._post(path, payload)
        if not result.get("ok", False):
            raise RuntimeUnavailable(result.get("error", f"{action} failed"))

    def steer(self, session_id: str, message: str, priority: int = 5) -> None:
        """Inject a steering message into the live turn for ``session_id``.

        Raises:
            RuntimeUnavailable: if the runtime is unreachable, lacks the
                endpoint, or no turn is running for ``session_id``.
        """
        self._control(session_id, "steer", {"message": message, "priority": priority})

    def interrupt(self, session_id: str) -> None:
        """Request cooperative cancel of the live turn for ``session_id``.

        Raises:
            RuntimeUnavailable: if the runtime is unreachable, lacks the
                endpoint, or no turn is running for ``session_id``.
        """
        self._control(session_id, "interrupt", {})

    def attach(self, session_id: str) -> Iterator[Dict[str, Any]]:
        """Yield live events for ``session_id`` as they are published.

        Opens the runtime's Server-Sent Events stream for the session and yields
        each decoded event dict until the stream closes or the runtime goes away.
        Heartbeat/comment lines are skipped.

        Raises:
            RuntimeUnavailable: if the stream cannot be opened.
        """
        # Percent-encode so session ids containing path/query-reserved
        # characters (``/``, ``?``, ``#``, spaces, ...) round-trip to the
        # server and match the id the run was tagged with.
        encoded_session_id = _urlquote(session_id, safe="")
        url = f"{self._descriptor.base_url}/sessions/{encoded_session_id}/events"
        req = _urlrequest.Request(url, method="GET")
        req.add_header("Authorization", f"Bearer {self._descriptor.token}")
        req.add_header("Accept", "text/event-stream")
        try:
            # No read timeout: the stream is long-lived and uses heartbeats.
            resp = _urlrequest.urlopen(req)
        except _urlerror.HTTPError as e:
            raise RuntimeUnavailable(f"runtime returned HTTP {e.code}") from e
        except (_urlerror.URLError, OSError) as e:
            raise RuntimeUnavailable(f"runtime unreachable: {e}") from e
        try:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").rstrip("\n")
                if not line or line.startswith(":"):
                    # Blank separators and comment/heartbeat lines.
                    continue
                if line.startswith("data:"):
                    data = line[len("data:"):].strip()
                    if not data:
                        continue
                    try:
                        yield json.loads(data)
                    except ValueError:
                        continue
        except (_urlerror.URLError, OSError, _httpclient.HTTPException) as e:
            # A mid-stream disconnect (runtime stopped, network drop) surfaces
            # here as a raw read error; normalize it so callers can catch a
            # single RuntimeUnavailable instead of leaking a traceback.
            raise RuntimeUnavailable(f"runtime stream interrupted: {e}") from e
        finally:
            try:
                resp.close()
            except Exception:
                pass
