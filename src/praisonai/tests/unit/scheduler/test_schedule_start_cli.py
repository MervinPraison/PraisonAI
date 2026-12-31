"""``praisonai schedule start <name> "task"`` / ``--recipe`` start a working daemon."""

import http.server
import json
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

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


AGENTS_YAML = """
framework: praisonai
agents:
  - {name: a, role: r, instructions: hi}
task: say hi
schedule: {interval: "*/2h", max_retries: 1, timeout: 20}
"""


@pytest.fixture
def agents_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    path = tmp_path / "agents.yaml"
    path.write_text(AGENTS_YAML)
    return path


@pytest.mark.parametrize("args, name", [
    (["agents.yaml"], "agents"),
    ([], "agents"),
    (["agents.yaml", "--name", "news"], "news"),
    (["news", "agents.yaml"], "news"),
])
def test_an_agents_file_keeps_its_own_schedule(commands, agents_file, args, name):
    result = _invoke("start", *args)
    assert result.exit_code == 0, result.output
    assert commands[0][3:] == ["schedule", str(agents_file)]  # nothing replaces the file's values
    assert "Interval: */2h" in result.output and "Timeout: 20s" in result.output
    [shown] = json.loads(_invoke("list", "--json").output)["daemon"]
    assert (shown["name"], shown["interval"]) == (name, "*/2h")


def test_an_option_wins_over_the_agents_file(commands, agents_file):
    result = _invoke("start", "agents.yaml", "--interval", "daily", "--max-cost", "0")
    assert result.exit_code == 0, result.output
    assert commands[0][4:] == [str(agents_file), "--interval", "daily", "--max-cost", "0.0"]
    assert "Interval: daily" in result.output


def test_restart_reads_the_agents_file_again(commands, agents_file, monkeypatch, tmp_path_factory):
    from praisonai.scheduler.daemon_manager import DaemonManager

    monkeypatch.setattr(DaemonManager, "stop_daemon", lambda self, pid, **kw: True)
    assert _invoke("start", "news", "agents.yaml", "--max-retries", "5").exit_code == 0
    agents_file.write_text(AGENTS_YAML.replace("*/2h", "*/3h"))
    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    result = _invoke("restart", "news")
    assert result.exit_code == 0, result.output
    assert commands[1] == commands[0]
    assert commands[1][4:] == [str(agents_file), "--schedule-max-retries", "5"]
    assert json.loads(_invoke("list", "--json").output)["daemon"][0]["interval"] == "*/3h"


def test_restart_reads_a_state_file_of_an_older_version(commands, tmp_path):
    from praisonai.scheduler.state_manager import SchedulerStateManager

    SchedulerStateManager().save_state("old", {
        "name": "old", "pid": 0, "task": "Check AI news", "recipe_name": None, "interval": "daily",
        "timeout": None, "max_cost": None, "max_retries": 2, "deliver": ""})
    result = _invoke("restart", "old")
    assert result.exit_code == 0, result.output
    assert commands[0][4:] == ["Check AI news", "--interval", "daily", "--schedule-max-retries", "2"]


@pytest.mark.parametrize("text, message", [
    ("agents: []\ntask: x\n", "No agents defined"),
    ("agents:\n  - {name: a}\n", "No task"),
    ("agents: [", "Invalid YAML"),
])
def test_a_wrong_agents_file_is_reported_at_once(commands, agents_file, text, message):
    agents_file.write_text(text)
    result = _invoke("start", "agents.yaml")
    assert result.exit_code == 1 and message in result.output
    assert commands == []


def test_a_wrong_interval_is_refused_before_anything_stops(commands, agents_file, monkeypatch):
    from praisonai.scheduler.daemon_manager import DaemonManager

    stopped = []
    monkeypatch.setattr(DaemonManager, "stop_daemon", lambda self, pid, **kw: stopped.append(pid) or True)
    assert _invoke("start", "news", "agents.yaml").exit_code == 0
    agents_file.write_text(AGENTS_YAML.replace("*/2h", "typo"))
    for args in (["restart", "news"], ["start", "other", "agents.yaml"], ["start", "third", "a task", "--interval", "typo"]):
        result = _invoke(*args)
        assert result.exit_code == 1 and "Unsupported schedule format: typo" in result.output, args
    assert len(commands) == 1 and stopped == []


@pytest.mark.parametrize("schedule, message", [
    ("interval: 'cron:bad'", "Invalid cron expression 'bad'"),
    ("interval: 'cron:'", "Invalid cron expression ''"),
    ("cron: '99 99 * * *'", "Invalid cron expression '99 99 * * *'"),
    ("max_retries: 0", "max_retries must be"),
    ("max_retries: '3'", "max_retries must be"),
    ("max_retries: true", "max_retries must be"),
])
def test_a_schedule_that_cannot_run_is_refused(commands, agents_file, monkeypatch, schedule, message):
    from praisonai.scheduler.daemon_manager import DaemonManager

    stopped = []
    monkeypatch.setattr(DaemonManager, "stop_daemon", lambda self, pid, **kw: stopped.append(pid) or True)
    assert _invoke("start", "news", "agents.yaml").exit_code == 0
    agents_file.write_text(AGENTS_YAML.split("schedule:")[0] + f"schedule: {{{schedule}}}\n")
    for args in (["restart", "news"], ["start", "other", "agents.yaml"], ["start", "agents.yaml", "--no-daemon"]):
        result = _invoke(*args)
        assert result.exit_code == 1 and message in result.output, (args, result.output)
    assert len(commands) == 1 and stopped == []


def test_a_foreground_start_that_fails_exits_1(commands, agents_file, monkeypatch):
    from praisonai.scheduler import AgentScheduler

    result = _invoke("start", "agents.yaml", "--no-daemon", "--interval", "typo")
    assert result.exit_code == 1 and "typo" in result.output
    monkeypatch.setattr(AgentScheduler, "start", lambda self, *args, **kwargs: False)
    result = _invoke("start", "agents.yaml", "--no-daemon")
    assert result.exit_code == 1 and "did not start" in result.output


def test_restart_works_in_the_folder_of_the_first_start(commands, agents_file, monkeypatch, tmp_path_factory):
    from praisonai.cli.features.agent_scheduler import AgentSchedulerHandler
    from praisonai.scheduler.daemon_manager import DaemonManager

    folders = []
    monkeypatch.setattr(DaemonManager, "stop_daemon", lambda self, pid, **kw: True)
    options, start = AgentSchedulerHandler._effective_options, DaemonManager.start_scheduler_daemon
    monkeypatch.setattr(AgentSchedulerHandler, "_effective_options",
                        staticmethod(lambda *a: folders.append(os.getcwd()) or options(*a)))
    monkeypatch.setattr(DaemonManager, "start_scheduler_daemon",
                        lambda self, **kw: folders.append(os.getcwd()) or start(self, **kw))
    assert _invoke("start", "news", "agents.yaml").exit_code == 0
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    monkeypatch.chdir(elsewhere)
    result = _invoke("restart", "news")
    assert result.exit_code == 0, result.output
    assert [os.path.realpath(folder) for folder in folders] == [os.path.realpath(agents_file.parent)] * 4
    assert os.path.realpath(os.getcwd()) == os.path.realpath(elsewhere)


def test_the_ending_of_an_agents_file_can_be_in_capitals(commands, agents_file, monkeypatch):
    from praisonai.scheduler import AgentScheduler

    started = []
    monkeypatch.setattr(AgentScheduler, "start_from_yaml_config",
                        lambda self: started.append(self._yaml_schedule_config["interval"]) or True)
    agents_file.rename(agents_file.with_name("NEWS.YAML"))
    assert _invoke("start", "NEWS.YAML", "--no-daemon").exit_code == 0
    assert started == ["*/2h"]


def test_an_agents_file_runs_in_the_foreground(commands, agents_file, monkeypatch):
    from praisonai.scheduler import AgentScheduler

    started = []
    monkeypatch.setattr(AgentScheduler, "start_from_yaml_config",
                        lambda self: started.append(self._yaml_schedule_config) or True)
    result = _invoke("start", "agents.yaml", "--no-daemon")
    assert result.exit_code == 0, result.output
    assert commands == []
    assert (started[0]["interval"], started[0]["max_retries"]) == ("*/2h", 1)


@pytest.mark.parametrize("name", ["news", "role", "goal"])
def test_the_agents_of_a_file_can_be_a_mapping(agents_file, name):
    from praisonai.scheduler.yaml_loader import load_agent_yaml_with_schedule

    agents_file.write_text(f"agents:\n  {name}: {{role: Reporter, instructions: Report}}\ntask: x\n")
    agent = load_agent_yaml_with_schedule(str(agents_file))[0]
    assert (agent["name"], agent["role"], agent["instructions"]) == (name, "Reporter", "Report")


def test_a_flat_agent_with_only_tasks_is_not_an_agent_named_tasks(agents_file):
    from praisonai.scheduler.yaml_loader import load_agent_yaml_with_schedule

    agents_file.write_text("agents:\n  tasks:\n    first: {description: say hi}\n")
    assert load_agent_yaml_with_schedule(str(agents_file))[0]["task"] == "say hi"


def test_save_shows_a_command_that_works(commands, agents_file, capsys):
    from praisonai.cli.features.agent_scheduler import AgentSchedulerHandler

    assert _invoke("start", "news", "Check AI news", "--interval", "*/3h").exit_code == 0
    assert AgentSchedulerHandler.handle_daemon_command("save", None, ["news"]) == 0
    shown = capsys.readouterr().out.strip().splitlines()[-1].split()
    assert shown == ["praisonai", "schedule", "start", "news.yaml"]
    result = _invoke("start", "news.yaml", "--name", "again")
    assert result.exit_code == 0, result.output
    assert "Interval: */3h" in result.output
    # This one runs from a file already.
    assert AgentSchedulerHandler.handle_daemon_command("save", None, ["again"]) == 1


def test_the_permissions_of_an_agent_in_a_mapping_are_used(agents_file):
    from praisonai.scheduler.yaml_loader import create_agent_from_config, load_agent_yaml_with_schedule

    rules = "permissions: {'read:secret/*': deny}"
    found = []
    for agents in (f"  news: {{role: r, instructions: hi, {rules}}}", f"  - {{name: news, role: r, instructions: hi, {rules}}}"):
        agents_file.write_text(f"agents:\n{agents}\ntask: x\n")
        config = load_agent_yaml_with_schedule(str(agents_file))[0]
        create_agent_from_config(config)
        found.append(config)
    assert found[0] == found[1]
    assert found[0]["permissions"] == {"read:secret/*": "deny"}


@pytest.mark.parametrize("source", ["commands/schedule.py", "features/agent_scheduler.py"])
def test_the_commands_in_the_messages_exist(source):
    import re
    from pathlib import Path

    import praisonai.cli
    from typer.main import get_command

    text = (Path(praisonai.cli.__file__).parent / source).read_text()
    named = set(re.findall(r"praisonai schedule ([^\s'\"`]+)", text))
    assert "start" in named
    # "save" has a handler, but the command itself is not registered here.
    assert named - {"save"} <= set(get_command(app).commands)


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


def test_a_saved_recipe_schedule_starts_with_the_printed_command(commands, tmp_path, monkeypatch):
    import praisonai.recipe.bridge as bridge

    recipe = SimpleNamespace(name="news-monitor", runtime_config=None)
    monkeypatch.setattr(bridge, "resolve", lambda name, **kwargs: recipe)
    monkeypatch.setattr(bridge, "get_recipe_task_description", lambda resolved: "Check the news")
    monkeypatch.chdir(tmp_path)
    assert _invoke("start", "news", "--recipe", "news-monitor", "--interval", "daily").exit_code == 0
    saved = _invoke("save", "news", "--output", "saved.yaml")
    assert "praisonai schedule start saved.yaml" in saved.output

    result = _invoke("start", "saved.yaml")
    assert result.exit_code == 0, result.output
    # The interval and the attempts come from the file.
    assert commands[1][3:] == ["schedule", str(tmp_path / "saved.yaml")]
    assert "daily" in _invoke("describe", "saved").output


@pytest.mark.parametrize("target", ["whatsapp:", ":1", "telegram::5", " "])
def test_incomplete_delivery_target_is_refused_before_anything_happens(
    target, commands, tmp_path, monkeypatch
):
    import praisonaiagents.tools.schedule_tools as tools
    from praisonaiagents.scheduler.config_store import ConfigYamlScheduleStore

    store = ConfigYamlScheduleStore(str(tmp_path / "c.yaml"))
    monkeypatch.setattr(tools, "_get_store", lambda: store)
    for option, args in (
        ("--deliver", ("add", "j", "-s", "hourly", "--deliver", target)),
        ("--failure-deliver", ("add", "j", "-s", "hourly", "--deliver", "telegram:1",
                               "--failure-deliver", target)),
        ("--deliver", ("start", "n", "task", "--deliver", target)),
    ):
        result = _invoke(*args)
        assert result.exit_code == 1, (option, result.output)
        assert option in result.output
    assert store.list() == []
    assert commands == []
