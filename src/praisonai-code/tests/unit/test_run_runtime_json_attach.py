"""`run --output json` attaches to a warm runtime with an unchanged envelope.

The runtime reports the agent's ``last_stop_reason`` alongside the result text,
so the attached path emits the same single-line ``{result, status}`` envelope
and exit code as the in-process path (ok / failed / truncated / blocked).
Streaming structured modes still stay in-process.
"""

import json
import sys
import types
from http.server import ThreadingHTTPServer
from threading import Thread

import pytest
import typer

from praisonai_code.cli.commands import run as run_cmd
from praisonai_code.cli.output.console import OutputController
from praisonai_code.runtime import client as client_mod
from praisonai_code.runtime import server as server_mod
from praisonai_code.runtime.client import RuntimeClient, RuntimeResult
from praisonai_code.runtime.descriptor import RuntimeDescriptor


class _Output:
    is_json_mode = False
    is_quiet = False

    def __init__(self):
        self.results = []

    def emit_result(self, message=None, data=None):
        self.results.append((message, data))

    def emit_error(self, message=None, data=None):
        pass

    def print_error(self, *a, **k):
        pass

    def print_warning(self, *a, **k):
        pass


@pytest.fixture
def fake_runtime(monkeypatch):
    calls = []
    reply = {"value": RuntimeResult("answer"), "supports_stop_reason": True}

    class _Client:
        def __init__(self, descriptor):
            pass

        def supports_stop_reason(self):
            return reply["supports_stop_reason"]

        def run(self, prompt, model=None, session_id=None, event_id=None):
            calls.append({"prompt": prompt, "session_id": session_id})
            return reply["value"]

    class _Unavailable(Exception):
        pass

    mod = types.ModuleType("praisonai_code.runtime")
    mod.get_runtime_descriptor = lambda require_compatible=True: object()
    mod.RuntimeClient = _Client
    mod.RuntimeUnavailable = _Unavailable
    monkeypatch.setitem(sys.modules, "praisonai_code.runtime", mod)
    monkeypatch.setattr(run_cmd, "get_output_controller", lambda: _Output())
    return calls, reply


def _attach(mode="json", json_stdout=True, session_id=None):
    return run_cmd._try_attach_runtime(
        "hi", model=None, output_mode=mode, session_id=session_id,
        json_stdout=json_stdout,
    )


def test_json_envelope_attaches_with_session(fake_runtime, capsys):
    calls, _ = fake_runtime
    assert _attach(session_id="s1") is True
    assert calls == [{"prompt": "hi", "session_id": "s1"}]
    out = capsys.readouterr().out.strip().splitlines()
    assert [json.loads(line) for line in out] == [{"result": "answer", "status": "ok"}]


def test_json_truncated_keeps_status_and_exit_2(fake_runtime, capsys):
    _, reply = fake_runtime
    reply["value"] = RuntimeResult("partial", "max_steps")
    with pytest.raises(typer.Exit) as exc:
        _attach()
    assert exc.value.exit_code == 2
    assert json.loads(capsys.readouterr().out) == {"result": "partial", "status": "truncated"}


def test_json_blocked_keeps_reason(fake_runtime, capsys):
    _, reply = fake_runtime
    reply["value"] = RuntimeResult("", "content_filtered")
    with pytest.raises(typer.Exit) as exc:
        _attach()
    assert exc.value.exit_code == 2
    assert json.loads(capsys.readouterr().out)["status"] == "content_filtered"


def test_json_empty_result_fails(fake_runtime, capsys):
    _, reply = fake_runtime
    reply["value"] = RuntimeResult("")
    with pytest.raises(typer.Exit) as exc:
        _attach()
    assert exc.value.exit_code == 1
    assert json.loads(capsys.readouterr().out) == {"result": None, "status": "failed"}


def test_text_attach_ignores_stop_reason(fake_runtime, capsys):
    _, reply = fake_runtime
    reply["value"] = RuntimeResult("partial", "max_steps")
    assert _attach(mode=None, json_stdout=False) is True
    assert capsys.readouterr().out.strip() == "partial"


@pytest.mark.parametrize(
    "mode,json_stdout",
    [("json", False), ("actions", False), ("stream", True), ("stream-json", False)],
)
def test_streaming_structured_modes_stay_in_process(fake_runtime, mode, json_stdout):
    calls, _ = fake_runtime
    assert _attach(mode=mode, json_stdout=json_stdout) is False
    assert calls == []


def test_client_carries_stop_reason(monkeypatch):
    descriptor = RuntimeDescriptor(host="127.0.0.1", port=1, token="t", pid=1)
    client = RuntimeClient(descriptor)
    monkeypatch.setattr(
        client, "_post",
        lambda path, payload: {"ok": True, "result": "x", "stop_reason": "max_steps"},
    )
    result = client.run("hi")
    assert result == "x" and result.stop_reason == "max_steps"

    # An older runtime that does not report it stays a plain completion.
    monkeypatch.setattr(client, "_post", lambda path, payload: {"ok": True, "result": "y"})
    assert client.run("hi").stop_reason is None
    assert client_mod.RuntimeResult is RuntimeResult


def test_server_reads_stop_reason():
    class _Agent:
        last_stop_reason = "refused"

    class _Raising:
        @property
        def last_stop_reason(self):
            raise RuntimeError("boom")

    assert server_mod._stop_reason(_Agent()) == "refused"
    assert server_mod._stop_reason(_Raising()) is None
    assert server_mod._stop_reason(object()) is None


def test_old_runtime_falls_back_before_running(fake_runtime, capsys):
    calls, reply = fake_runtime
    reply["supports_stop_reason"] = False
    assert _attach() is False
    assert calls == []
    assert capsys.readouterr().out == ""


@pytest.fixture
def isolated_project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("PRAISON_NO_RULES", raising=False)


@pytest.mark.parametrize("flag,env", [(True, ""), (False, "yes")])
def test_no_rules_keeps_json_run_in_process(isolated_project, fake_runtime, monkeypatch, capsys, flag, env):
    import praisonaiagents

    class ColdAgent:
        def __init__(self, **config):
            pass

        def start(self, prompt):
            return "cold answer"

    monkeypatch.setattr(praisonaiagents, "Agent", ColdAgent)
    monkeypatch.setenv("PRAISON_NO_RULES", env)
    monkeypatch.setattr(run_cmd, "get_output_controller", OutputController)

    run_cmd._run_prompt("hi", output_mode="json", no_save=True, no_rules=flag)

    calls, _ = fake_runtime
    assert not calls
    assert json.loads(capsys.readouterr().out) == {"result": "cold answer", "status": "ok"}


@pytest.mark.parametrize("session_id", [None, "s1"])
def test_stop_reason_crosses_runtime_http_boundary(isolated_project, monkeypatch, session_id, capsys):
    import praisonai_code.runtime as runtime_mod
    from praisonai_code.cli.state import project_sessions

    monkeypatch.setattr(project_sessions, "session_exists_anywhere", lambda value: value == session_id)

    class ReusedAgent:
        def start(self, prompt):
            self.last_stop_reason = "max_steps" if prompt == "truncated" else "completed"
            return prompt

        def _replace_chat_history(self, history):
            self.last_stop_reason = None

    agent = ReusedAgent()
    runtime = server_mod.WarmRuntime()
    monkeypatch.setattr(runtime, "_get_agent", lambda key: agent)
    monkeypatch.setattr(runtime, "_get_session_agent", lambda sid, model: agent)

    with ThreadingHTTPServer(("127.0.0.1", 0), server_mod._make_handler("test", runtime)) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            descriptor = RuntimeDescriptor(host="127.0.0.1", port=server.server_port, token="test", pid=1)
            monkeypatch.setattr(runtime_mod, "get_runtime_descriptor", lambda **kwargs: descriptor)
            monkeypatch.setattr(run_cmd, "get_output_controller", OutputController)
            with pytest.raises(typer.Exit) as exc:
                run_cmd._run_prompt("truncated", output_mode="json", no_save=not session_id, session=session_id)
            assert exc.value.exit_code == 2
            assert json.loads(capsys.readouterr().out) == {"result": "truncated", "status": "truncated"}

            run_cmd._run_prompt("answer", output_mode="json", no_save=not session_id, session=session_id)
            assert json.loads(capsys.readouterr().out) == {"result": "answer", "status": "ok"}
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("session_id", [None, "s1"])
def test_attached_clients_see_a_cut_turn_as_an_error(monkeypatch, session_id, litellm_cut):
    class _Agent:
        def start(self, prompt):
            return litellm_cut(self, "attach") if prompt == "cut" else "answer"

    runtime, agent = server_mod.WarmRuntime(), _Agent()
    monkeypatch.setattr(runtime, "_get_agent", lambda key: agent)
    monkeypatch.setattr(runtime, "_get_session_agent", lambda sid, model: agent)
    events = []
    monkeypatch.setattr(runtime.hub, "publish", lambda stream_id, event: events.append(event))
    with pytest.raises(InterruptedError):
        runtime.run("cut", session_id=session_id, event_id="e")
    assert runtime.run("go", session_id=session_id, event_id="e") == "answer"
    assert [e["type"] for e in events] == ["run.start", "run.error", "run.start", "run.result"]
    assert events[1]["error"] == "Task interrupted: attach"


@pytest.mark.parametrize("route", ["native", "litellm"])
@pytest.mark.parametrize("session_id", [None, "s1"])
def test_a_turn_that_was_cut_is_not_run_again_in_process(
        isolated_project, monkeypatch, capsys, session_id, route, litellm_cut):
    """The native route raises for a cut turn, LiteLLM replies with a notice. Its tools may have run."""
    import praisonai_code.runtime as runtime_mod
    import praisonaiagents

    started, cold = [], []
    monkeypatch.setattr(praisonaiagents, "Agent", lambda **config: cold.append(config))

    class _Agent:
        def start(self, prompt):
            started.append(prompt)
            if prompt != "hi":
                raise RuntimeError("no model")
            if route == "native":
                raise InterruptedError("Task interrupted: timeout")
            return litellm_cut(self, "timeout")

    runtime, agent = server_mod.WarmRuntime(), _Agent()
    monkeypatch.setattr(runtime, "_get_agent", lambda key: agent)
    monkeypatch.setattr(runtime, "_get_session_agent", lambda sid, model: agent)
    with ThreadingHTTPServer(("127.0.0.1", 0), server_mod._make_handler("test", runtime)) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            descriptor = RuntimeDescriptor(host="127.0.0.1", port=server.server_port, token="test", pid=1)
            monkeypatch.setattr(runtime_mod, "get_runtime_descriptor", lambda **kwargs: descriptor)
            monkeypatch.setattr(run_cmd, "get_output_controller", OutputController)
            with pytest.raises(InterruptedError, match="timeout$"):
                _attach(mode=None, json_stdout=False, session_id=session_id)
            if session_id is None:
                with pytest.raises(typer.Exit) as exc:
                    run_cmd._run_prompt("hi", output_mode="json", no_save=True)
                assert exc.value.exit_code == 1
                assert json.loads(capsys.readouterr().out) == {"result": None, "status": "failed"}
                assert (started, cold) == (["hi", "hi"], [])
            # Any other failure of the runtime still falls back to a run in this process.
            with pytest.raises(runtime_mod.RuntimeUnavailable, match="no model"):
                RuntimeClient(descriptor).run("other", session_id=session_id)
        finally:
            server.shutdown()
            thread.join()
