"""Codex App Server client for an existing, explicitly selected local session."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Literal

_REJECTED = object()


class CodexSession:
    provider = "codex"

    def __init__(self, socket: Path, session_id: str, *, exclusive: bool = False):
        self.exclusive = exclusive
        self.socket = socket
        self.session_id = session_id
        self._request_id = 0
        self._results = {}

    async def __aenter__(self):
        from aiohttp import ClientSession, UnixConnector

        if os.name != "posix":
            raise OSError("Codex Unix transport requires macOS/Linux")
        # Codex creates a stable symlink to its versioned Unix socket.
        socket = self.socket.resolve(strict=True)
        if (
            self.socket.lstat().st_uid != os.getuid()
            or not socket.is_socket()
            or socket.stat().st_uid != os.getuid()
            or socket.stat().st_mode & 0o022
        ):
            raise OSError("Expected a local, owner-controlled Codex socket")
        self.session = ClientSession(connector=UnixConnector(path=str(socket)))
        try:
            self.connection = await asyncio.wait_for(
                self.session.ws_connect(
                    "http://localhost/", max_msg_size=8 * 1024 * 1024
                ),
                10,
            )
            await self._call(
                "initialize",
                {
                    "clientInfo": {
                        "name": "praisonai-bot",
                        "title": "PraisonAI Session Bridge",
                        "version": "1",
                    }
                },
            )
            await self.connection.send_json({"method": "initialized"})
        except BaseException:
            await self.session.close()
            raise
        return self

    async def __aexit__(self, *_):
        await self.session.close()

    async def _call(self, method, params):
        return await asyncio.wait_for(self._exchange(method, params), 15)

    async def _exchange(self, method, params):
        from aiohttp import WSMsgType

        self._request_id += 1
        request_id = self._request_id
        await self.connection.send_json(
            {"id": request_id, "method": method, "params": params}
        )
        while True:
            frame = await self.connection.receive()
            if frame.type != WSMsgType.TEXT:
                raise ConnectionError("Codex disconnected")
            msg = json.loads(frame.data)
            if "method" in msg:
                params = msg.get("params") or {}
                if (
                    msg["method"] == "turn/completed"
                    and params.get("threadId") == self.session_id
                ):
                    turn = params["turn"]
                    self._results[turn["id"]] = turn["status"]
                if "id" in msg:
                    # Never grant approval or execute tools on behalf of a chat sender.
                    await self.connection.send_json(
                        {
                            "id": msg["id"],
                            "error": {
                                "code": -32601,
                                "message": "Unsupported bridge request",
                            },
                        }
                    )
                continue
            if msg.get("id") == request_id:
                if "error" in msg:
                    error = msg["error"]
                    # Only a well-formed, matching RPC rejection proves no turn was accepted.
                    if (
                        method == "turn/start"
                        and "result" not in msg
                        and isinstance(error, dict)
                        and type(error.get("code")) is int
                        and error["code"] in {-32601, -32602}
                        and isinstance(error.get("message"), str)
                    ):
                        return _REJECTED
                    raise RuntimeError(f"Codex rejected {method}")
                if "result" not in msg:
                    raise RuntimeError("Missing Codex response")
                return msg["result"]

    async def _thread(self, method="thread/read", **kwargs):
        result = await self._call(method, {"threadId": self.session_id, **kwargs})
        thread = result["thread"]
        if thread["id"] != self.session_id:
            raise RuntimeError("Codex returned a different session")
        return thread

    async def ready(self):
        # A different app server can read the same files and see notLoaded
        # while the desktop owner is working. Never attach on that evidence.
        if (await self._thread())["status"]["type"] != "idle":
            return False
        return (await self._thread("thread/resume", excludeTurns=True))["status"][
            "type"
        ] == "idle"

    async def submit(self, prompt: str) -> str | Literal[False]:
        if self.exclusive is not True:
            raise ValueError("Use host handoff for shared Codex sessions")
        result = await self._call(
            "turn/start",
            {
                "threadId": self.session_id,
                "input": [{"type": "text", "text": prompt, "text_elements": []}],
                "approvalPolicy": "never",
                "sandboxPolicy": {"type": "readOnly", "networkAccess": False},
            },
        )
        if result is _REJECTED:
            return False
        turn = result.get("turn") if isinstance(result, dict) else None
        receipt = turn.get("id") if isinstance(turn, dict) else None
        if not isinstance(receipt, str) or not receipt.strip():
            raise RuntimeError("Unverified Codex turn receipt")
        return receipt

    async def outcome(
        self, turn_id: str
    ) -> Literal["completed", "failed", "inProgress", "unknown"]:
        status = self._results.pop(turn_id, None)
        # Request only turn headers. Loading the whole thread can expose history
        # and exceed WebSocket limits for long-lived development sessions.
        params = {"threadId": self.session_id, "limit": 50, "itemsView": "notLoaded"}
        seen = set()
        while status is None:
            page = await self._call("thread/turns/list", params.copy())
            status = next(
                (t["status"] for t in page["data"] if t["id"] == turn_id), None
            )
            cursor = page.get("nextCursor")
            if not cursor or cursor in seen:
                break
            seen.add(cursor)
            params["cursor"] = cursor
        if status in ("failed", "interrupted"):
            return "failed"
        return status if status in ("completed", "inProgress") else "unknown"
