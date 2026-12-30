"""The settings a recipe states in TEMPLATE.yaml apply when it runs."""

import json
import logging

import pytest

from praisonai import recipe
from praisonai.recipe import core, history

AGENTS = "agents:\n  helper:\n    role: r\n    tools: [internet_search]\ntasks:\n  - {agent: helper, description: d}\n"
STEPS = "steps:\n  - name: one\n    agent: {name: helper, tools: [internet_search]}\n"
NESTED = "steps:\n  - loop: {over: x}\n    steps:\n      - agent: {name: helper, tools: internet_search}\n"


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(history, "_history", None, raising=False)

    def _make(template, workflow=AGENTS):
        folder = tmp_path / "my-recipe"
        folder.mkdir(exist_ok=True)
        (folder / "TEMPLATE.yaml").write_text("name: my-recipe\nworkflow: agents.yaml\n" + template)
        (folder / "agents.yaml").write_text(workflow)
        return str(folder)
    return _make


@pytest.fixture
def executed(monkeypatch):
    """Runs of the workflow itself, which stays a stand-in."""
    seen = []
    monkeypatch.setattr(core, "_execute_recipe",
                        lambda cfg, merged, *a, **k: seen.append(merged) or {"reply": "write to ann@example.com"})
    return seen


@pytest.mark.parametrize("deny", ["[internet_search]", "internet_search", "[Internet-Search]"])
@pytest.mark.parametrize("workflow", [AGENTS, STEPS, NESTED], ids=["agents", "steps", "nested steps"])
def test_a_denied_tool_stops_the_run(make, executed, deny, workflow):
    path = make(f"tools: {{deny: {deny}}}\n", workflow)
    result = recipe.run(path)
    assert result.status == "policy_denied" and "internet_search" in result.error
    events = list(recipe.run_stream(path))
    assert events[-1].data["code"] == "policy_denied"
    assert executed == []


@pytest.mark.parametrize("workflow", [AGENTS, STEPS], ids=["agents", "steps"])
def test_templates_run_checks_the_list_too(make, capsys, monkeypatch, workflow):
    from praisonai.cli.features.templates import TemplatesHandler

    path = make("tools: {deny: [internet_search]}\n", workflow)
    assert TemplatesHandler().cmd_run([path]) == 1
    assert "'internet_search' is explicitly denied" in capsys.readouterr().out


@pytest.mark.parametrize("deny", ["{a: b}", "[1]", "5", "false", "0", "{}"])
def test_a_list_that_cannot_be_read_stops_the_run(make, executed, deny):
    result = recipe.run(make(f"tools: {{deny: {deny}}}\n"))
    assert not result.ok and "tools.deny" in result.error
    assert executed == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_policy_that_cannot_be_read_stops_the_run_and_stores_no_input(make, executed, tmp_path, monkeypatch, stream):
    store = history.RunHistory(path=tmp_path / "runs")
    monkeypatch.setattr(history, "get_history", lambda *a, **k: store)
    path = make("data_policy: deny\n")
    if stream:
        last = list(recipe.run_stream(path, input={"to": "bob@example.com"}))[-1]
        assert last.event_type == "error" and "data_policy" in last.data["message"]
    else:
        result = recipe.run(path, input={"to": "bob@example.com"})
        assert not result.ok and "data_policy" in result.error
    assert executed == [] and "bob@example.com" not in _stored(tmp_path / "runs")


def test_a_step_that_leads_back_to_itself_is_read_once():
    step = {"agent": {"tools": ["internet_search"]}}
    step["steps"] = [step]
    assert core._agent_tool_names({"steps": [step]}) == {"internet_search"}


def test_templates_run_checks_what_the_command_line_adds(make, capsys, monkeypatch):
    from praisonai.cli.features.templates import TemplatesHandler

    path = make("tools: {deny: [internet_search]}\n", AGENTS.replace("internet_search", "read_file"))
    added = {"agents": {"helper": {"role": "r", "tools": ["internet_search"]}}}
    monkeypatch.setattr(TemplatesHandler, "_parse_template_args", lambda *a: added)
    assert TemplatesHandler().cmd_run([path]) == 1
    assert "'internet_search' is explicitly denied" in capsys.readouterr().out


def test_other_tools_run(make, executed):
    assert recipe.run(make("tools: {deny: [execute_command]}\n")).ok
    assert len(executed) == 1


def test_a_recipe_does_not_lift_a_default_limit(make, executed, caplog):
    path = make("tools: {allow: [execute_command]}\n", AGENTS.replace("internet_search", "execute_command"))
    with caplog.at_level(logging.WARNING):
        assert recipe.run(path).status == "policy_denied"
    assert "tools.allow" in caplog.text


def test_settings_without_effect_are_named(make, executed, caplog):
    with caplog.at_level(logging.WARNING):
        recipe.run(make("governance: {max_cost_usd: 1}\nruntimes: {a: 1}\n"))
    assert "without effect: runtimes, governance" in caplog.text


def test_defaults_apply_below_the_input(make, executed):
    path = make("defaults: {tone: calm, topic: tea}\n")
    recipe.run(path, input={"topic": "rain"})
    assert (executed[0]["tone"], executed[0]["topic"]) == ("calm", "rain")

    from praisonai.recipe.bridge import resolve
    assert resolve(path, input_data={"topic": "rain"}, config={"extra": 1}).config == {"tone": "calm", "extra": 1}
    assert resolve(path, input_data="rain", config={"topic": "sun"}).config == {"tone": "calm", "topic": "sun"}
    path = make("defaults: {input: tea}\n", AGENTS + "topic: 'on {{input}}'\n")
    assert resolve(path, input_data="rain").config == {}
    assert "on rain" in str(resolve(path, input_data="rain").agents_config)
    assert "on tea" in str(resolve(path).agents_config)
    assert resolve(path).config == {"input": "tea"}


def _stored(tmp_path):
    return "".join(p.read_text() for p in tmp_path.rglob("*.json") if p.name in ("run.json", "input.json", "output.json"))


@pytest.mark.parametrize("policy, kept", [
    ("{}", ["bob@example.com", "ann@example.com"]),
    ("{pii: {mode: redact}}", ["[REDACTED:email]"]),
    ("{export_allowed: false, retention_days: 3}", ['"retention_days": 3']),
])
@pytest.mark.parametrize("stream", [False, True])
def test_the_history_follows_the_data_policy(make, executed, tmp_path, monkeypatch, policy, kept, stream):
    store = history.RunHistory(path=tmp_path / "runs")
    monkeypatch.setattr(history, "get_history", lambda *a, **k: store)
    path = make(f"data_policy: {policy}\n")
    run = (lambda *a, **k: list(recipe.run_stream(*a, **k))) if stream else recipe.run
    run(path, input={"to": "bob@example.com"})
    text = _stored(tmp_path / "runs")
    assert all(word in text for word in kept)
    if policy != "{}":
        assert "@example.com" not in text


def test_a_policy_that_denies_personal_data_stores_nothing(make, executed, tmp_path, monkeypatch, caplog):
    store = history.RunHistory(path=tmp_path / "runs")
    monkeypatch.setattr(history, "get_history", lambda *a, **k: store)
    assert recipe.run(make("data_policy: {pii: {mode: deny}}\n"), input={"to": "bob@example.com"}).ok
    assert _stored(tmp_path / "runs") == ""
    assert "policy is 'deny'" in caplog.text
