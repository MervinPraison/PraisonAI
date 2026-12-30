"""The artifact tools read the store of the agent that calls them, on every run path."""

import asyncio
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from praisonaiagents import Agent
from praisonaiagents.config.feature_configs import ToolConfig
from praisonaiagents.context import FileSystemArtifactStore


class _Model(BaseHTTPRequestHandler):
    """Calls ``big``, then two artifact tools in one reply, then answers with their results."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        results = [str(m["content"]) for m in body["messages"] if m["role"] == "tool"]
        calls = []
        if not results:
            calls = [("big", {})]
        elif len(results) == 1:
            output = json.loads(results[0]) if results[0].startswith('"') else results[0]
            match = re.search(r"^\[Artifact from big: (.+\.artifact) \(", output, re.MULTILINE)
            if match is None:
                self.send_error(400, "Tool response did not include an artifact reference")
                return
            calls = [("artifact_tail", {"artifact_path": match.group(1), "lines": 1}), ("artifact_list", {})]
        message = {"role": "assistant", "content": None if calls else "\n".join(results[1:])}
        if calls:
            message["tool_calls"] = [
                {"index": i, "id": f"c{len(results)}{i}", "type": "function",
                 "function": {"name": name, "arguments": json.dumps(args)}}
                for i, (name, args) in enumerate(calls)]
        reason = "tool_calls" if calls else "stop"
        base = {"id": "x", "created": 1, "model": "gpt-4o-mini"}
        if body.get("stream"):
            chunk = {**base, "object": "chat.completion.chunk",
                     "choices": [{"index": 0, "delta": message, "finish_reason": reason}]}
            kind, out = "text/event-stream", f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n"
        else:
            kind, out = "application/json", json.dumps({
                **base, "object": "chat.completion",
                "choices": [{"index": 0, "message": message, "finish_reason": reason}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(out.encode())))
        self.end_headers()
        self.wfile.write(out.encode())


@pytest.fixture
def artifact_root(tmp_path):
    return tmp_path / "artifact stores"


@pytest.fixture
def make_agent(monkeypatch, tmp_path, artifact_root):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / ".praisonai"))
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.chdir(tmp_path)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")

    def make(tag, **tool_config):
        def big() -> str:
            """Return a long text."""
            return "\n".join(f"{tag} line {i}" for i in range(4000))

        # All agents share one name: the name must not decide which store is read.
        return Agent(name="same", instructions="x", model="gpt-4o-mini", tools=[big], output="silent",
                     tool_config=ToolConfig(enable_artifacts=True, **tool_config,
                                            artifact_store=FileSystemArtifactStore(base_dir=str(artifact_root / tag))))

    yield make
    server.shutdown()
    server.server_close()


def _check(answer, directory):
    answer = str(answer)
    assert f"{directory.name} line 3999" in answer
    encoded_paths = re.findall(r'"path": ("(?:[^"\\]|\\.)+")', answer)
    assert len(encoded_paths) == 1
    path = Path(json.loads(encoded_paths[0]))
    assert path.is_relative_to(directory / "same")


@pytest.mark.parametrize("tool_config", [{}, {"timeout": 20}, {"parallel": True}],
                         ids=["plain", "timeout", "parallel"])
@pytest.mark.parametrize("run", [
    lambda agent: agent.chat("go"),
    lambda agent: asyncio.run(agent.achat("go")),
    lambda agent: asyncio.run(agent.astart("go")),
], ids=["chat", "achat", "astart"])
def test_an_agent_reads_its_own_artifacts(make_agent, artifact_root, run, tool_config):
    _check(run(make_agent("one", **tool_config)), artifact_root / "one")


def test_two_agents_side_by_side_keep_their_stores_apart(make_agent, artifact_root):
    one, two = make_agent("one"), make_agent("two")

    async def both():
        return await asyncio.gather(one.achat("go"), two.achat("go"))

    for answer, tag in zip(asyncio.run(both()), ("one", "two")):
        _check(answer, artifact_root / tag)
    # The tools are registered now; a second round in one thread, one after the other.
    for agent, tag in ((one, "one"), (two, "two")):
        listed = agent.execute_tool("artifact_list", {})
        assert listed and all(Path(item["path"]).is_relative_to(artifact_root / tag) for item in listed)


def test_an_agent_without_a_store_does_not_get_the_one_of_another_agent(make_agent):
    one = make_agent("one")
    one.execute_tool("big", {})
    other = Agent(name="same", instructions="x", model="gpt-4o-mini", output="silent",
                  tools=[t for t in one.tools if getattr(t, "__name__", "") == "artifact_list"])
    assert other.execute_tool("artifact_list", {}) == [{"error": "Artifact store not available"}]
