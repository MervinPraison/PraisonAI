"""The documented ``praisonai recipe`` commands and options.

16 commands of ``RecipeHandler`` ended with "No such command", and ``recipe
run --input`` with "No such option".
"""

import json

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands import recipe as commands
from praisonai.cli.features.recipe import RecipeHandler
from praisonai.recipe import history


@pytest.fixture(autouse=True)
def _own_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-dummy")
    monkeypatch.setattr(history, "_default_history", history.RunHistory(tmp_path / "runs"))
    return tmp_path


@pytest.fixture
def prompts(monkeypatch):
    """The prompts that would go to the model."""
    from praisonaiagents import Agent

    prompts = []
    monkeypatch.setattr(Agent, "chat", lambda self, prompt, *a, **k: prompts.append(str(prompt)) or "done")
    return prompts


def _run(*args, code=0):
    result = CliRunner().invoke(commands.app, [str(arg) for arg in args])
    assert result.exit_code == code, result.output
    return result.output


def test_every_command_of_the_handler_is_registered():
    offered = {name[4:] for name in dir(RecipeHandler) if name.startswith("cmd_")}
    assert offered <= {command.name for command in commands.app.registered_commands}


def test_the_handler_knows_every_option(monkeypatch):
    class Parsed(Exception):
        pass

    def parse(self, args, spec):
        raise Parsed(spec)

    monkeypatch.setattr(RecipeHandler, "_parse_args", parse)
    for name, _, _, options in commands.COMMANDS:
        with pytest.raises(Parsed) as parsed:
            RecipeHandler().handle([name])
        spec = parsed.value.args[0]
        shorts = {entry.get("short") for entry in spec.values()}
        for option in options:
            assert option in shorts or option[2:].replace("-", "_") in spec, f"{name} {option}"


def test_from_a_new_recipe_to_a_registry_and_back(_own_folder):
    assert "recipe validate ./demo" in _run("init", "demo")
    _run("validate", "./demo")
    _run("test", "./demo")
    _run("pack", "./demo", "--output", "demo.praison")
    _run("unpack", "demo.praison", "--output", "out")
    assert (_own_folder / "out" / "demo" / "agents.yaml").is_file()
    _run("publish", "./demo", "--registry", "./registry")
    assert "demo" in _run("search", "demo", "--registry", "./registry")
    assert "demo" in _run("list", "--registry", "./registry", "--json")
    _run("pull", "demo", "--registry", "./registry", "--output", "pulled")
    assert (_own_folder / "pulled" / "demo" / "agents.yaml").is_file()
    assert json.loads(_run("info", "./demo", "--json"))["name"] == "demo"


def test_policy_and_wrong_calls(_own_folder):
    _run("policy", "init", "-o", "policy.yaml")
    _run("policy", "validate", "policy.yaml")
    _run("policy", "show")
    _run("validate", "missing", code=2)
    _run("validate", "missing", "--bogus", code=2)


@pytest.mark.parametrize("args", [
    ["--input", "blue whale"], ["-i", '{"input": "blue whale"}'], ["blue whale"], ["--input-file", "input.json"],
])
def test_run_takes_an_input(_own_folder, prompts, args):
    _run("init", "demo")
    (_own_folder / "input.json").write_text('{"input": "blue whale"}')
    _run("run", "./demo", *args)
    assert "Process the input: blue whale" in prompts[0]


@pytest.mark.parametrize("args", [
    ["--input-file", "missing.json"], ["--input-file", "text.json"], ["--input-file", "list.json"],
    ["one", "--input", "two"],
])
def test_a_wrong_input_stops_before_the_run(_own_folder, prompts, args):
    _run("init", "demo")
    (_own_folder / "text.json").write_text("no json")
    (_own_folder / "list.json").write_text("[1]")
    _run("run", "./demo", *args, code=2)
    assert prompts == []


def test_replay_starts_with_the_same_input(_own_folder, prompts):
    _run("init", "demo")
    _run("run", "./demo", "--input", "blue whale", "--session", "s1", "--export", "one.json")
    run_id = json.loads(_run("runs", "--session", "s1", "--json"))["runs"][0]["run_id"]
    _run("export", run_id, "--output", "two.json")
    for bundle in ("one.json", "two.json"):
        assert "No drift detected" in _run("replay", bundle, "--compare")
    assert len(prompts) == 3 and all("blue whale" in prompt for prompt in prompts)
    assert "Total runs" in _run("runs", "stats")


def test_run_passes_the_other_options(monkeypatch):
    calls = []
    monkeypatch.setattr(commands, "_run_recipe_handler", calls.append)
    _run("run", "demo", "--config", "{}", "--stream", "--offline", "--allow-dangerous-tools", "--save")
    assert calls == [["run", "demo", "--config", "{}", "--stream", "--offline", "--allow-dangerous-tools", "--save"]]


def test_init_keeps_existing_files(_own_folder):
    _run("init", "demo")
    (_own_folder / "demo" / "agents.yaml").write_text("mine")
    assert "already has" in _run("init", "demo", code=2)
    assert (_own_folder / "demo" / "agents.yaml").read_text() == "mine"


def test_export_with_json_prints_one_document(_own_folder, prompts):
    _run("init", "demo")
    result = json.loads(_run("run", "./demo", "--input", "hi", "--json", "--export", "run.json"))
    assert result["ok"] is True
    assert json.loads((_own_folder / "run.json").read_text())["run_id"] == result["run_id"]
    # The run is done and paid for, so its result is printed all the same.
    result = json.loads(_run("run", "./demo", "--input", "hi", "--json", "--export", "no/run.json", code=3))
    assert result["ok"] is True and "no/run.json" in result["export_error"]


def test_export_with_stream(_own_folder, prompts):
    _run("init", "demo")
    _run("run", "./demo", "--input", "hi", "--stream", "--export", "run.json")
    bundle = json.loads((_own_folder / "run.json").read_text())
    assert bundle["status"] == "success" and bundle["input"] == {"input": "hi"} and bundle["output"]
    _run("replay", "run.json")
    assert len(prompts) == 2
    _run("run", "./demo", "--input", "hi", "--stream", "--json", "--export", "no/run.json", code=3)
