"""``praisonai schedule start <name> "task"`` / ``--recipe`` start a working daemon."""

import http.server
import json
import os
import subprocess
import sys
import threading

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands.schedule import app


@pytest.fixture
def commands(tmp_path, monkeypatch):
    """Record daemon command lines instead of launching them (HOME is temporary)."""
    from praisonai.scheduler.daemon_manager import DaemonManager

    recorded = []
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(
        DaemonManager,
        "start_daemon",
        lambda self, name, task, interval, command: recorded.append(command) or os.getpid(),
    )
    return recorded


def _invoke(*args):
    return CliRunner().invoke(app, list(args))


def test_start_with_task_is_visible_to_other_commands(commands, monkeypatch):
    from praisonai.scheduler.daemon_manager import DaemonManager

    result = _invoke("start", "news", "Check AI news", "--interval", "daily",
                     "--timeout", "30", "--max-cost", "1.5", "--max-retries", "5")
    assert result.exit_code == 0, result.output
    assert commands[0][3:] == ["schedule", "Check AI news", "--interval", "daily",
                               "--schedule-max-retries", "5", "--timeout", "30",
                               "--max-cost", "1.5"]

    assert "Check AI news" in _invoke("list").output
    assert "Check AI news" in _invoke("describe", "news").output

    stopped = []
    monkeypatch.setattr(DaemonManager, "stop_daemon",
                        lambda self, pid, **kw: stopped.append(pid) or True)
    assert _invoke("stop", "news").exit_code == 0
    assert stopped == [os.getpid()]


def test_the_delivery_target_reaches_the_daemon(commands):
    result = _invoke("start", "news", "Check AI news", "--deliver", "telegram:123:7")
    assert result.exit_code == 0, result.output
    assert commands[0][-2:] == ["--deliver", "telegram:123:7"]


def test_deliver_replaces_the_target_of_the_yaml_file(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from praisonai.cli.features.agent_scheduler import AgentSchedulerHandler
    from praisonai.scheduler import AgentScheduler

    path = tmp_path / "agents.yaml"
    path.write_text(
        "agents:\n  - name: News\n    role: Reporter\n    instructions: Report\n"
        "task: Check AI news\nschedule:\n  interval: hourly\n  deliver: telegram:111\n"
    )
    started = []
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(AgentScheduler, "start_from_yaml_config",
                        lambda self: started.append(self) and False)
    AgentSchedulerHandler.handle_schedule_command(
        SimpleNamespace(schedule_deliver="telegram:222"), [str(path)])
    assert started[0]._delivery._deliver == "telegram:222"


def test_a_zero_budget_reaches_the_daemon(commands):
    assert _invoke("start", "news", "Check AI news", "--max-cost", "0").exit_code == 0
    assert commands[0][-2:] == ["--max-cost", "0.0"]


@pytest.mark.parametrize("option", ["--max-retries=0", "--max-retries=-1", "--max-cost=-1", "--timeout=0"])
def test_limits_that_make_no_sense_are_refused(commands, option):
    assert _invoke("start", "news", "Check AI news", option).exit_code == 2
    assert commands == []


def test_start_with_recipe_is_visible_to_other_commands(commands, monkeypatch):
    from praisonai.recipe import bridge

    monkeypatch.setattr(bridge, "resolve", lambda name: object())
    result = _invoke("start", "news", "--recipe", "news-monitor", "--interval", "hourly")
    assert result.exit_code == 0, result.output
    assert commands[0][3:5] == ["schedule", "news-monitor"]

    listed = _invoke("list")
    assert listed.exit_code == 0, listed.output
    assert "news-monitor" in listed.output
    assert json.loads(_invoke("list", "--json").output)["daemon"][0]["task"] == "news-monitor"
    assert "news-monitor" in _invoke("describe", "news").output


@pytest.mark.parametrize("args", [
    ["agents.yaml"],
    [],
    ["news", "--recipe", "no-such-recipe-here"],
    ["--recipe", "news-monitor"],
    ["news", "a task", "--recipe", "news-monitor"],
    ["news", "a task", "--no-daemon"],
])
def test_start_that_cannot_run_exits_1_without_a_daemon(commands, args):
    result = _invoke("start", *args)
    assert result.exit_code == 1, result.output
    assert commands == []


def test_daemon_command_line_really_runs_the_task(commands, tmp_path):
    """Run the recorded command for real against a local stand-in for the model."""
    asked = []
    called = threading.Event()

    class Model(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            asked.append(self.rfile.read(int(self.headers["Content-Length"])).decode())
            called.set()
            chunk = {"id": "x", "object": "chat.completion.chunk", "created": 1, "model": "m",
                     "choices": [{"index": 0, "finish_reason": "stop",
                                  "delta": {"role": "assistant", "content": "hello"}}]}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())

        def log_message(self, *args):
            pass

    assert _invoke("start", "greeter", "Say hi to the team", "--max-retries", "5",
                   "--deliver", "telegram:123").exit_code == 0

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}/v1"
    env = {k: v for k, v in os.environ.items() if k != "PYTEST_CURRENT_TEST"}
    env.update(OPENAI_API_KEY="test", OPENAI_BASE_URL=url, OPENAI_API_BASE=url,
               OPENAI_MODEL_NAME="gpt-4o-mini", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1",
               PYTHONUNBUFFERED="1", PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    log = tmp_path / "daemon.log"
    with open(log, "w") as out:
        proc = subprocess.Popen(commands[0], stdin=subprocess.DEVNULL, stdout=out,
                                stderr=subprocess.STDOUT, env=env, cwd=tmp_path)
    try:
        for _ in range(120):
            if called.wait(0.5) or proc.poll() is not None:
                break
        output = log.read_text()
        assert proc.poll() is None, output
        assert asked and "Say hi to the team" in asked[0], output
        assert "Max Retries: 5" in output
        assert "Deliver to: telegram:123" in output
        # The documented safe defaults apply when the options are left out.
        assert "Timeout: 300s" in output and "Budget: $1.0" in output
    finally:
        proc.kill()
        proc.wait()
        server.shutdown()
        server.server_close()


def _saved_file_run(tmp_path, monkeypatch, state, options=()):
    """Save a scheduler and return the scheduler that its file starts."""
    from types import SimpleNamespace

    import yaml

    from praisonai.cli.features.agent_scheduler import AgentSchedulerHandler
    from praisonai.scheduler import AgentScheduler

    path = tmp_path / "saved.yaml"
    manager = SimpleNamespace(load_state=lambda name: state)
    assert AgentSchedulerHandler._handle_save(["news", str(path)], manager) == 0
    started = []
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(AgentScheduler, "start_from_yaml_config", lambda self: started.append(self) and False)
    AgentSchedulerHandler.handle_schedule_command(SimpleNamespace(**dict(options)), [str(path)])
    return yaml.safe_load(path.read_text()), started[0]


def test_a_saved_recipe_schedule_runs_the_recipe(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from praisonai.recipe import bridge

    monkeypatch.setattr(bridge, "resolve", lambda name, **kw: SimpleNamespace(name=name, runtime_config=None))
    monkeypatch.setattr(bridge, "get_recipe_task_description", lambda resolved: f"Recipe {resolved.name}")
    state = {"task": None, "recipe_name": "news-monitor", "interval": "daily", "max_retries": 5,
             "timeout": 60, "max_cost": 0.0, "deliver": "telegram:1"}
    content, scheduler = _saved_file_run(tmp_path, monkeypatch, state)
    assert content["recipe"] == "news-monitor" and "agents" not in content
    assert scheduler._recipe_name == "news-monitor"
    assert (scheduler.timeout, scheduler.max_cost, scheduler.deliver) == (60, 0.0, "telegram:1")
    settings = scheduler._yaml_schedule_config
    assert (settings["interval"], settings["max_retries"], settings["run_immediately"]) == ("daily", 5, True)


def test_the_interval_of_a_file_is_used_unless_an_option_replaces_it(tmp_path, monkeypatch):
    state = {"task": "Check AI news", "recipe_name": None, "interval": "daily", "max_retries": 5}
    _, scheduler = _saved_file_run(tmp_path, monkeypatch, state)
    assert scheduler._yaml_schedule_config["interval"] == "daily"
    assert scheduler._yaml_schedule_config["max_retries"] == 5
    _, scheduler = _saved_file_run(tmp_path, monkeypatch, state, {"schedule_interval": "*/30m"})
    assert scheduler._yaml_schedule_config["interval"] == "*/30m"
