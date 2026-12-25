"""A verbose team task shows the task's words, not the memory and results built into its prompt."""

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from praisonaiagents import Agent, AgentTeam, Task
from praisonaiagents import main as display


@pytest.fixture
def model(monkeypatch):
    prompts = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompts.append(body["messages"][-1]["content"])
            reply = json.dumps({
                "id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "all done"}}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("OPENAI_API_BASE", base)
    monkeypatch.setenv("OPENAI_BASE_URL", base)
    yield prompts
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("use_async", [False, True])
def test_team_context_reaches_the_model_and_not_the_screen(model, capsys, use_async):
    seen = []
    display.register_display_callback("interaction", lambda message, **_: seen.append(message))
    try:
        agent = Agent(name="A", instructions="Answer.", model="gpt-4o-mini", output="verbose")
        task = Task(name="t", description="Name the animal", expected_output="a word",
                    agent=agent, context=["recalled ZEBRA-7"], async_execution=use_async)
        team = AgentTeam(agents=[agent], tasks=[task])
        asyncio.run(team.astart()) if use_async else team.start()
    finally:
        display.sync_display_callbacks.pop("interaction", None)

    screen = capsys.readouterr().out
    assert "ZEBRA-7" in model[0]
    assert "Name the animal" in screen
    assert "ZEBRA-7" not in screen
    # Callbacks still receive the prompt that was sent.
    assert seen and all("ZEBRA-7" in message for message in seen)


@pytest.mark.parametrize("use_async", [False, True])
def test_the_screen_shows_the_task_with_its_variables_filled_in(model, capsys, use_async):
    agent = Agent(name="A", instructions="Answer.", model="gpt-4o-mini", output="verbose")
    task = Task(name="t", description="Name the {{kind}}", expected_output="a word",
                agent=agent, async_execution=use_async)
    team = AgentTeam(agents=[agent], tasks=[task], variables={"kind": "otter"})
    asyncio.run(team.astart()) if use_async else team.start()
    assert "📝 Name the otter" in capsys.readouterr().out


def test_async_display_shows_the_task_words_too(capsys):
    asyncio.run(display.adisplay_interaction(
        "built prompt ZEBRA-7", "ok", task_description="Name the animal"))
    screen = capsys.readouterr().out
    assert "Name the animal" in screen
    assert "ZEBRA-7" not in screen


def test_a_plain_chat_still_shows_its_prompt(capsys):
    display.display_interaction("What is 2+2?", "4")
    assert "What is 2+2?" in capsys.readouterr().out
