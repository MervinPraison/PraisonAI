"""Commands that build an ``Agent`` of their own reach the model and use its answer."""
import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from typer.testing import CliRunner


@pytest.fixture
def model(monkeypatch, tmp_path):
    """A local model server: ``answer`` is what it says, ``asked`` what it was sent."""
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not self.path.endswith("/chat/completions"):
                self.send_error(404)  # as a server without the Responses API answers
                return
            server.asked.append([m["content"] for m in body["messages"] if m["role"] != "system"])
            key = "delta" if body.get("stream") else "message"
            data = json.dumps({
                "id": "1", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "finish_reason": "stop",
                             key: {"role": "assistant", "content": server.answer}}]})
            stream = key == "delta"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if stream else "application/json")
            self.end_headers()
            self.wfile.write((f"data: {data}\n\ndata: [DONE]\n\n" if stream else data).encode())

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.asked, server.answer = [], "blue"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OPENAI_API_KEY", "dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("answer, status, score", [
    ("SCORE: 9\nREASONING: good", "passed", 9.0),
    ("SCORE: 2\nREASONING: weak", "failed", 2.0),
    ("I cannot say", "failed", None),
    ("SCORE: 10\nREASONING: best", "passed", 10.0),
    ("SCORE: 1\nREASONING: poor", "failed", 1.0),
    ("SCORE: 7.5\nREASONING: good", "passed", 7.5),
    ("SCORE: 8 / 10\nREASONING: good", "passed", 8.0),
    ("SCORE: 10.5\nREASONING: invalid", "failed", None),
    ("SCORE: 0.5\nREASONING: invalid", "failed", None),
    ("SCORE: 9e2\nREASONING: invalid", "failed", None),
    ("SCORE: 7.5.1\nREASONING: invalid", "failed", None),
    ("SCORE: 8 / 100\nREASONING: invalid", "failed", None),
    ("9 was suggested.\nSCORE: unknown", "failed", None),
    ("8.5", "passed", 8.5),
    ("**8.5 / 10**", "passed", 8.5),
    ("8.5 is my assessment", "failed", None),
    ("The rubric calls 9 an example SCORE: 9", "failed", None),
    ('The model quoted "SCORE: 9" as an example.\nSCORE: 2.', "failed", 2.0),
    ("SCORE: 9\n**SCORE:** 2\nREASONING: conflicting", "failed", None),
    ("SCORE: 9\nSCORE: unknown", "failed", None),
    ("> SCORE: 9\nSCORE: 2", "failed", 2.0),
    ("~~~text\nSCORE: 9\n~~~\nSCORE: 2", "failed", 2.0),
    ("An example:\n    SCORE: 9\nSCORE: 2", "failed", 2.0),
    ("    SCORE: 9\nSCORE: 2", "failed", None),
    ("SCORE:\n9", "failed", None),
    ("SCORE: 9 is an example", "failed", None),
    ("**SCORE: 8**\nREASONING: good", "passed", 8.0),
    ("**SCORE:** **7.5**\nREASONING: good", "passed", 7.5),
    ("SCORE: **8 / 10**\nREASONING: good", "passed", 8.0),
    ("__SCORE__: __10__\nREASONING: best", "passed", 10.0),
    ("**SCORE: 10.5**\nREASONING: invalid", "failed", None),
    ("SCORE: **9e2**\nREASONING: invalid", "failed", None),
    ("SCORE: **9**e2\nREASONING: invalid", "failed", None),
])
def test_the_judge_decides_an_interactive_test(model, tmp_path, answer, status, score):
    from praisonai_code.cli.features.csv_test_runner import CSVTestRunner

    model.answer = answer
    path = tmp_path / "tests.csv"
    path.write_text("id,name,prompts,judge_rubric\n1,one,say hi,is friendly\n")
    result = CSVTestRunner(str(path), artifacts_dir=tmp_path / "out").run().results[0]
    assert (result.status, result.judge_score) == (status, score)
    assert model.asked[-1] == ["Please evaluate the response based on the rubric."]
    if score is None:
        assert "no score in the answer of the judge" in result.judge_reasoning


def test_persistence_run_and_resume_keep_the_conversation(model, tmp_path, capsys):
    from praisonai.cli.features.persistence import handle_persistence_command

    store = ["--session-id", "s1", "--conversation-url", f"sqlite:///{tmp_path}/chat.db"]
    handle_persistence_command(["run", *store, "remember blue"])
    assert "[Session: s1]" in capsys.readouterr().out
    handle_persistence_command(["resume", *store, "--show-history"])
    history = capsys.readouterr().out
    assert "[USER] remember blue" in history
    assert "[ASSISTANT] blue" in history
    assert len(model.asked) == 1

    handle_persistence_command(["resume", *store, "--continue", "what colour"])
    assert model.asked[-1] == ["remember blue", "blue", "what colour"]


@pytest.mark.parametrize("continue_args", [[], ["--continue", "continue here"]])
def test_persistence_resume_missing_session_does_not_create_it(
    model, tmp_path, capsys, continue_args
):
    from praisonai.cli.features.persistence import handle_persistence_command
    from praisonaiagents import db

    database_url = f"sqlite:///{tmp_path}/chat.db"
    handle_persistence_command([
        "resume", "--conversation-url", database_url, "--session-id", "missing",
        "--show-history", *continue_args,
    ])

    assert "Error: Session missing not found" in capsys.readouterr().out
    assert model.asked == []
    with db(database_url=database_url) as adapter:
        assert not adapter.export_session("missing")


def test_persistence_resume_existing_empty_session(model, tmp_path, capsys):
    from praisonai.cli.features.persistence import handle_persistence_command
    from praisonaiagents import db

    database_url = f"sqlite:///{tmp_path}/chat.db"
    with db(database_url=database_url) as adapter:
        adapter.on_agent_start(agent_name="Assistant", session_id="empty")
    handle_persistence_command([
        "resume", "--conversation-url", database_url, "--session-id", "empty",
        "--show-history",
    ])

    output = capsys.readouterr().out
    assert "[Session: empty]" in output
    assert "Messages in history: 0" in output
    assert model.asked == []


def test_persistence_run_prints_a_resumable_generated_id(model, tmp_path, capsys):
    from praisonai.cli.features.persistence import handle_persistence_command

    store = ["--conversation-url", f"sqlite:///{tmp_path}/chat.db"]
    handle_persistence_command(["run", *store, "remember blue"])
    output = capsys.readouterr().out
    session_line = next(line for line in output.splitlines() if line.startswith("[Session: "))
    session_id = session_line.removeprefix("[Session: ").removesuffix("]")
    assert session_id and session_id != "None"

    handle_persistence_command(["resume", *store, "--session-id", session_id, "--continue", "what colour"])
    assert model.asked[-1] == ["remember blue", "blue", "what colour"]


def test_a_markdown_workflow_and_an_inline_workflow_run(model, tmp_path):
    from praisonai.cli.main import PraisonAI

    folder = tmp_path / ".praisonai" / "workflows"
    folder.mkdir(parents=True)
    (folder / "demo.md").write_text(
        "---\nname: demo\n---\n\n## Step 1: One\nSay one\n\n```action\nSay one\n```\n")
    cli = PraisonAI()
    assert not cli.handle_workflow_command("run", ["demo"])
    assert len(model.asked) == 1
    cli.args = argparse.Namespace(workflow="a:do a,b:do b", verbose=True)
    assert cli._run_inline_workflow("start") == "blue"
    assert len(model.asked) == 3


def test_profile_snapshot_measures_and_compares(model):
    from praisonai.cli.commands.profile import app

    result = CliRunner().invoke(app, ["snapshot", "--baseline"])
    assert result.exit_code == 0, result.output
    assert "ERROR" not in result.output and len(model.asked) == 7
    result = CliRunner().invoke(app, ["snapshot", "--compare", "--format", "json"])
    assert json.loads(result.stdout), result.output


def test_compare_runs_the_basic_and_the_web_search_mode(model):
    from praisonai_code.cli.features.compare import CompareHandler

    results = CompareHandler().compare("hello", ["basic", "web_search"]).comparisons
    assert [(r.output, r.error) for r in results] == [("blue", None)] * 2


def test_an_inline_workflow_stops_when_the_model_call_fails(model, capsys, monkeypatch):
    from praisonai_code.cli.legacy.praison_ai import PraisonAI

    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    cli = PraisonAI()
    cli.args = argparse.Namespace(workflow="one,two", llm={"model": "gpt-4o-mini", "max_retries": 0})
    cli._run_inline_workflow("go")
    out = capsys.readouterr().out
    assert "Failed: one" in out and "Completed" not in out and "Step 2" not in out


def test_ctrl_c_ends_a_comparison(model, monkeypatch):
    from praisonai_code.cli.features.compare import CompareHandler
    from praisonaiagents import Agent

    asked = []

    def interrupted(self, *args, **kwargs):
        asked.append(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(Agent, "chat", interrupted)
    with pytest.raises(KeyboardInterrupt):
        CompareHandler().compare("hi", ["basic", "tools"])
    assert len(asked) == 1
