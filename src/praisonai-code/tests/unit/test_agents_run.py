"""``praisonai agents run`` must run the agents, end to end.

The handler existed but no command reached it ("No such command 'run'"), and
behind that it dropped every tool, ignored ``--instructions`` and exited 0 when
the model call failed. Only the model is faked here, by a local HTTP server, so
the command, handler, team, agents and tools are the real ones.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands.agents import app


@pytest.fixture(autouse=True)
def no_tool_policy(monkeypatch):
    monkeypatch.delenv("ALLOWED_TOOLS", raising=False)
    monkeypatch.delenv("HERMES_ONLY_TOOLS", raising=False)


@pytest.fixture
def model(tmp_path, monkeypatch):
    """A fake OpenAI endpoint; yields the requests it got and its status code."""

    class Model:
        requests = []
        status = 200

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Model.requests.append(body)
            message, finish = {"role": "assistant", "content": f"reply {len(Model.requests)}"}, "stop"
            if body.get("tools") and body["messages"][-1]["role"] != "tool":
                call = {"name": "read_file", "arguments": json.dumps({"filepath": "notes.txt"})}
                message = {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"index": 0, "id": "c1", "type": "function", "function": call}],
                }
                finish = "tool_calls"
            reply = {"id": "x", "created": 1, "model": body["model"]}
            content_type = "application/json"
            if Model.status != 200:
                data = json.dumps({"error": {"message": "bad key", "code": "invalid_api_key"}})
            elif body.get("stream"):
                content_type = "text/event-stream"
                reply["object"] = "chat.completion.chunk"
                chunks = [
                    {**reply, "choices": [{"index": 0, "delta": message, "finish_reason": None}]},
                    {**reply, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                ]
                data = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            else:
                choice = {"index": 0, "message": message, "finish_reason": finish}
                data = json.dumps({**reply, "object": "chat.completion", "choices": [choice]})
            self.send_response(Model.status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data.encode())

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    monkeypatch.setenv("OPENAI_API_BASE", url)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.chdir(tmp_path)
    yield Model
    server.shutdown()
    server.server_close()


def test_run_passes_the_task_through_both_agents(model, tmp_path):
    (tmp_path / "notes.txt").write_text("the launch is on Friday")

    result = CliRunner().invoke(app, [
        "run",
        "--agent", "researcher:Research Analyst:read_file",
        "--agent", "writer:Content Writer",
        "--task", "Report on the notes",
        "--llm", "gpt-4o-mini",
        "--instructions", "Answer in French",
    ])

    assert result.exit_code == 0, result.output
    asks_tool, sends_tool_result, writer = model.requests
    assert [t["function"]["name"] for t in asks_tool["tools"]] == ["read_file"]
    assert "the launch is on Friday" in sends_tool_result["messages"][-1]["content"]
    assert "Report on the notes" in asks_tool["messages"][-1]["content"]
    # The second agent continues from the first one's answer.
    assert "reply 2" in writer["messages"][-1]["content"]
    assert "tools" not in writer
    for request, role in ((asks_tool, "Research Analyst"), (writer, "Content Writer")):
        assert request["model"] == "gpt-4o-mini"
        assert role in request["messages"][0]["content"]
        assert "Answer in French" in request["messages"][0]["content"]
    assert result.output.rstrip().endswith("reply 3")


def test_run_exits_non_zero_when_the_model_call_fails(model):
    model.status = 401

    result = CliRunner().invoke(app, ["run", "-a", "writer:Writer", "-t", "hi", "-m", "gpt-4o-mini"])

    assert result.exit_code == 1, result.output
    assert "bad key" in result.output
    assert "RESULT:" not in result.output


@pytest.mark.parametrize("status", [200, 401])
def test_json_mode_prints_one_json_document(model, monkeypatch, capfd, status):
    from praisonai_code.cli.output import console

    model.status = status
    monkeypatch.setattr(console, "_output_controller", console.OutputController(mode=console.OutputMode.JSON))

    with pytest.raises(SystemExit) as exc:
        app(["run", "-a", "a:Writer:no_such_tool", "-t", "hi", "-m", "gpt-4o-mini"])

    out, err = capfd.readouterr()
    assert "no_such_tool" in err
    if status == 200:
        assert exc.value.code == 0
        assert json.loads(out)["result"] == "reply 1"
    else:
        assert exc.value.code == 1
        assert out == ""
        assert "bad key" in err


@pytest.mark.parametrize("status, event", [(200, "result"), (401, "error")])
def test_stream_json_ends_with_an_event(model, monkeypatch, capfd, status, event):
    from praisonai_code.cli.output import console

    model.status = status
    monkeypatch.setattr(
        console, "_output_controller", console.OutputController(mode=console.OutputMode.STREAM_JSON)
    )

    with pytest.raises(SystemExit) as exc:
        app(["run", "-a", "a:Writer", "-t", "hi", "-m", "gpt-4o-mini"])

    assert exc.value.code == (0 if status == 200 else 1)
    events = [json.loads(line) for line in capfd.readouterr().out.splitlines()]
    assert [e["event"] for e in events] == [event]


@pytest.mark.parametrize("args, code", [
    (["--task", "hi"], 2),
    (["--agent", "a:Role"], 2),
    # AgentTeam has no parallel process.
    (["--agent", "a:Role", "--task", "hi", "--process", "parallel"], 1),
])
def test_run_refuses_bad_options_before_calling_the_model(model, args, code):
    result = CliRunner().invoke(app, ["run", *args])

    assert result.exit_code == code, result.output
    assert model.requests == []


def test_one_missing_tool_does_not_drop_the_others():
    from praisonai_code.cli.features.agents import MultiAgentHandler

    tools = MultiAgentHandler(verbose=False)._load_tools(["no_such_tool", "read_file", "write_file"])

    assert [tool.__name__ for tool in tools] == ["read_file", "write_file"]


def test_a_tool_that_is_not_allowed_is_not_even_looked_up(monkeypatch):
    from praisonai_code.cli.features.agents import MultiAgentHandler
    from praisonai_code.tool_resolver import ToolResolver

    looked_up = []
    resolve = ToolResolver.resolve
    monkeypatch.setattr(
        ToolResolver, "resolve", lambda self, name, *a, **kw: looked_up.append(name) or resolve(self, name, *a, **kw)
    )
    monkeypatch.setenv("ALLOWED_TOOLS", "read_file")

    tools = MultiAgentHandler(verbose=False)._load_tools(["write_file", "read_file"])

    assert [tool.__name__ for tool in tools] == ["read_file"]
    assert looked_up == ["read_file"]
