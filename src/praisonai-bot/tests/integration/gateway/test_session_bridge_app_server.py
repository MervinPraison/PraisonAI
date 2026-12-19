import asyncio
import json
import os
import shutil
import subprocess
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import pytest

pytestmark = pytest.mark.skipif(
    os.name != "posix"
    or not shutil.which("codex")
    or os.getenv("PRAISONAI_CODEX_E2E") != "1",
    reason="Opt in with PRAISONAI_CODEX_E2E=1 and a local Codex CLI",
)
from praisonai_bot import SessionBridge
from praisonaiagents.bots import BotChannel, BotMessage, BotUser

reply = "Synthetic tracker notification received."
part = {"type": "output_text", "text": reply, "annotations": []}
item = {
    "type": "message",
    "id": "msg_fixture",
    "role": "assistant",
    "status": "completed",
    "content": [part],
}
response = {
    "id": "resp_fixture",
    "object": "response",
    "created_at": 0,
    "model": "gpt-5.5",
    "status": "completed",
    "output": [item],
    "usage": {
        "input_tokens": 12,
        "output_tokens": 6,
        "total_tokens": 18,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": 0},
    },
}
model_inputs = []


class Provider(BaseHTTPRequestHandler):
    def log_message(self, *args):
        return

    def do_POST(self):
        if self.path != "/v1/responses":
            self.send_error(404)
            return
        request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        model_inputs.append(request["input"])
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        events = [
            (
                "response.created",
                {
                    "response": {
                        **response,
                        "status": "in_progress",
                        "output": [],
                        "usage": None,
                    }
                },
            ),
            (
                "response.output_item.added",
                {
                    "output_index": 0,
                    "item": {**item, "status": "in_progress", "content": []},
                },
            ),
            (
                "response.content_part.added",
                {
                    "item_id": item["id"],
                    "output_index": 0,
                    "content_index": 0,
                    "part": {**part, "text": ""},
                },
            ),
            (
                "response.output_text.delta",
                {
                    "item_id": item["id"],
                    "output_index": 0,
                    "content_index": 0,
                    "delta": reply,
                },
            ),
            (
                "response.output_text.done",
                {
                    "item_id": item["id"],
                    "output_index": 0,
                    "content_index": 0,
                    "text": reply,
                },
            ),
            (
                "response.content_part.done",
                {
                    "item_id": item["id"],
                    "output_index": 0,
                    "content_index": 0,
                    "part": part,
                },
            ),
            ("response.output_item.done", {"output_index": 0, "item": item}),
            ("response.completed", {"response": response}),
        ]
        for i, (kind, fields) in enumerate(events):
            wire = {"type": kind, "sequence_number": i, **fields}
            self.wfile.write((f"event: {kind}\ndata: {json.dumps(wire)}\n\n").encode())


async def test_codex_transport_offline():
    """Real local App Server, isolated CODEX_HOME and loopback-only model fixture."""
    CodexSession = pytest.importorskip(
        "praisonai_code.cli_backends.codex_session"
    ).CodexSession
    model_inputs.clear()
    with (
        TemporaryDirectory(prefix="bot-e2e-", dir="/tmp") as folder,
        ThreadingHTTPServer(("127.0.0.1", 0), Provider) as endpoint,
    ):
        Thread(target=endpoint.serve_forever, daemon=True).start()
        root = Path(folder)
        isolated = root / "isolated"
        isolated.mkdir(mode=0o700)
        (isolated / "config.toml").write_text(
            'model = "gpt-5.5"\nmodel_provider = "fixture"\n'
            '[model_providers.fixture]\nname = "Offline fixture"\nwire_api = "responses"\n'
            f'base_url = "http://127.0.0.1:{endpoint.server_port}/v1"\n'
        )
        socket = root / "codex.sock"
        proc = await asyncio.create_subprocess_exec(
            "codex",
            "app-server",
            "--listen",
            f"unix://{socket}",
            cwd=root,
            env={
                "PATH": os.environ["PATH"],
                "HOME": str(root),
                "CODEX_HOME": str(isolated),
            },
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                if socket.exists() or proc.returncode is not None:
                    break
                await asyncio.sleep(0.03)
            async with CodexSession(socket, "new-fixture", exclusive=True) as client:
                created = await client._call(
                    "thread/start",
                    {
                        "cwd": str(root),
                        "sandbox": "read-only",
                        "approvalPolicy": "never",
                    },
                )
                thread_id = created["thread"]["id"]
                client.session_id = thread_id
                seed = await client.submit("Seed the temporary protocol test thread.")
                for _ in range(60):
                    await asyncio.sleep(0.1)
                    if await client.outcome(seed) == "completed":
                        break
                bridge = SessionBridge(
                    source="slack",
                    workspace="TTEST",
                    channel="CTEST",
                    authors=["UTEST"],
                    slug="example",
                    session_id=thread_id,
                    socket=str(socket),
                    exclusive_session=True,
                    directory=str(root / "private"),
                )
                message = BotMessage(
                    message_id="1700000000.000001",
                    content="SYNTHETIC_PRIVATE_BODY_MUST_NOT_LEAVE_SLACK",
                    sender=BotUser(user_id="UTEST"),
                    channel=BotChannel(channel_id="CTEST"),
                )
                for _ in range(2):
                    await bridge.receive(message, workspace="TTEST")
                async with bridge.connect() as remote:
                    result = await bridge.step(remote)

                    assert result == "submitted"
                for _ in range(60):
                    async with bridge.connect() as remote:
                        result = await bridge.step(remote)
                    if result == "sent":
                        break
                    await asyncio.sleep(0.1)
                assert result == "sent", result
                assert bridge.status() == {"sent": 1}
                assert len(model_inputs) == 2
                assert "example.slack.com" in json.dumps(model_inputs[1])
                assert "SYNTHETIC_PRIVATE_BODY_MUST_NOT_LEAVE_SLACK" not in json.dumps(
                    model_inputs[1]
                )
                history = await client._thread(includeTurns=True)
                assert reply in json.dumps(history["turns"][-1])

        finally:
            if proc.returncode is None:
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.wait()
            await asyncio.to_thread(endpoint.shutdown)
