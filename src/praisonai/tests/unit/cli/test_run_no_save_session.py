"""``praisonai run --session X --no-save`` reads session X and leaves it unchanged."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import run as run_cmd
from praisonaiagents.llm.llm import LLM
from praisonaiagents.llm.openai_client import OpenAIClient


@pytest.fixture
def model(monkeypatch, tmp_path):
    """A local model server. Returns the message lists it was sent."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append([message.get("content") for message in body["messages"]])
            if body.get("stream"):
                kind = "text/event-stream"
                chunk = {"id": "1", "object": "chat.completion.chunk", "created": 1, "model": "m"}
                deltas = [({"role": "assistant", "content": "PONG"}, None), ({}, "stop")]
                data = "".join(
                    "data: " + json.dumps(
                        {**chunk, "choices": [{"index": 0, "delta": d, "finish_reason": f}]}
                    ) + "\n\n"
                    for d, f in deltas
                ) + "data: [DONE]\n\n"
            else:
                kind = "application/json"
                message = {"role": "assistant", "content": "PONG"}
                data = json.dumps({
                    "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                })
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data.encode())

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    # The server speaks chat completions only. Which model and client the command picks
    # depends on the environment and on earlier tests in the process (CI names a model),
    # so keep every route off the Responses API.
    for name in ("MODEL_NAME", "OPENAI_MODEL_NAME", "OPENAI_API_BASE"):
        monkeypatch.delenv(name, raising=False)
    # A model's known output limit, when one resolves, keeps the run off the warm runtime.
    monkeypatch.setattr(
        run_cmd, "_resolve_max_tokens",
        lambda model, requested, **kwargs: requested or run_cmd.DEFAULT_MAX_TOKENS,
    )
    monkeypatch.setattr(LLM, "_supports_responses_api", lambda self: False)
    monkeypatch.setattr(OpenAIClient, "_supports_responses_api", staticmethod(lambda model: False))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    yield seen
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("mode", [[], ["--output", "json"], ["--profile"], ["--stream"], ["--memory"]])
def test_no_save_reads_the_session_only(model, isolated_session_stores, mode):
    stores = isolated_session_stores
    stores[0].add_message("X", "user", "first question")
    stores[0].add_message("X", "assistant", "first answer")

    result = CliRunner().invoke(run_cmd.app, ["--session", "X", "--no-save", *mode, "SECRET"])

    assert result.exit_code == 0, result.output
    turn = next(messages for messages in model if any("SECRET" in str(m) for m in messages))
    assert "first question" in turn and "first answer" in turn
    assert [m["content"] for m in stores[0].get_chat_history("X")] == ["first question", "first answer"]
    assert not stores[1].get_chat_history("X")


@pytest.mark.parametrize("mode", ["plain", "silent"])
def test_plain_and_silent_output_print_the_answer_once(model, isolated_session_stores, mode):
    result = CliRunner().invoke(run_cmd.app, ["--output", mode, "hi"])
    assert result.exit_code == 0, result.output
    assert result.output.count("PONG") == 1, result.output


def test_without_no_save_the_session_grows(model, isolated_session_stores):
    store = isolated_session_stores[0]
    store.add_message("X", "user", "first question")
    CliRunner().invoke(run_cmd.app, ["--session", "X", "second question"])
    assert "second question" in [m["content"] for m in store.get_chat_history("X")]


@pytest.mark.parametrize("options, attached", [(["--no-save"], False), ([], True)])
def test_a_read_only_session_does_not_use_the_warm_runtime(
    model, isolated_session_stores, monkeypatch, options, attached
):
    """The warm runtime saves every turn of a session."""
    isolated_session_stores[0].add_message("X", "user", "first question")
    calls = []
    monkeypatch.setattr(
        run_cmd, "_try_attach_runtime", lambda *a, **k: calls.append(k["session_id"]) or True
    )
    CliRunner().invoke(run_cmd.app, ["--session", "X", *options, "hello"])
    assert calls == (["X"] if attached else [])
