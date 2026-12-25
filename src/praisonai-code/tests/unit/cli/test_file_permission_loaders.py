"""Every loader that builds agents from a file applies its ``permissions``, or refuses them."""

import asyncio
import importlib
import sys
from types import SimpleNamespace

import pytest
import yaml

DENY = {"bash:touch *": "deny"}


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setattr("praisonaiagents.permissions.manager.DEFAULT_PERMISSIONS_DIR", str(tmp_path / "saved"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def ran(monkeypatch):
    """The agents that ran, with a stubbed model."""
    from praisonaiagents import Agent

    agents = []
    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: agents.append(self) or "DONE")
    return agents


def rules(agent):
    manager = agent._permission_manager
    return {r.pattern: r.action.value for r in manager._rules} if manager else {}


def write(path, data):
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return str(path)


def test_job_and_hybrid_agent_steps_run_under_the_rules_of_the_file(ran, monkeypatch):
    from praisonai_code.cli.features.hybrid_workflow import HybridWorkflowExecutor
    from praisonai_code.cli.features.job_workflow import JobWorkflowExecutor

    monkeypatch.setenv("PRAISONAI_ALLOW_JOB_WORKFLOWS", "true")
    agent = {"name": "A", "instructions": "go", "permissions": {"read:*": "ask"}}
    job = {"permissions": DENY, "steps": [{"name": "s", "agent": agent}]}
    assert JobWorkflowExecutor(job, "job.yaml").run([])["ok"]
    hybrid = {"permissions": DENY, "agents": {"a": agent}, "steps": [{"workflow": {"agent": "a", "action": "go"}}]}
    assert HybridWorkflowExecutor(hybrid, "hybrid.yaml").run([])["ok"]
    assert [rules(a) for a in ran] == [{"read:*": "ask", **DENY}] * 2

    result = JobWorkflowExecutor({**job, "permissions": []}, "job.yaml").run([])
    assert not result["ok"] and "must map patterns" in result["results"][0]["error"]
    assert len(ran) == 2


def test_the_gateway_and_app_agents_have_the_rules_of_their_file(tmp_path):
    from rich.console import Console

    serve = importlib.import_module("praisonai_code.cli.commands.serve")
    app = importlib.import_module("praisonai_code.cli.app")
    path = write(tmp_path / "a.yaml", {"permissions": DENY, "agents": [{"name": "A", "instructions": "i"}]})
    assert [rules(a) for a in serve._load_gateway_agents(path, None)] == [DENY]
    assert [rules(a) for a in app.LazyCommandGroup._load_agents_from_config_file(None, path, Console())] == [DENY]


def test_served_agents_have_the_rules_of_their_file(tmp_path, monkeypatch):
    from praisonai_code.cli.legacy.praison_ai import PraisonAI

    served = []
    monkeypatch.setattr("praisonaiagents.AgentTeam",
                        lambda agents, **k: served.extend(agents) or SimpleNamespace(launch=lambda **k: None))
    monkeypatch.setattr("time.sleep", lambda s: (_ for _ in ()).throw(KeyboardInterrupt()))
    path = write(tmp_path / "a.yaml", {"permissions": DENY, "agents": {"a": {"name": "A", "role": "r"}}})
    try:
        PraisonAI()._handle_serve_command(SimpleNamespace(command="serve", port=1, host="x"), [path])
    except SystemExit:
        pass
    assert [rules(a) for a in served] == [DENY]


def test_a_queued_run_has_the_rules_of_its_agent_file(monkeypatch):
    from praisonaiagents import Agent
    from praisonai_code.cli.features.queue import QueueConfig, QueueManager

    ran = []
    monkeypatch.setattr("praisonaiagents.Agent", lambda verbose=False, session_id=None, **k: Agent(**k))
    monkeypatch.setattr(Agent, "start", lambda self, *a, **k: ran.append(self) or "DONE")
    monkeypatch.setattr(Agent, "chat", lambda self, *a, **k: ran.append(self) or "DONE")

    async def run():
        manager = QueueManager(config=QueueConfig(enable_persistence=False))
        await manager.start(recover=False)
        await manager.submit(input_content="go", agent_name="A", config={"agent_config": {"permissions": DENY}})
        for _ in range(100):
            if ran:
                break
            await asyncio.sleep(0.05)
        await manager.stop()

    asyncio.run(run())
    assert rules(ran[0]) == DENY


def test_a_new_team_project_applies_the_rules_of_its_agents_file(tmp_path, monkeypatch):
    from praisonai_code.cli.commands.init_team import scaffold_team_project

    root = scaffold_team_project("demo-rules")
    path = root / "demo_rules" / "config" / "agents.yaml"
    config = yaml.safe_load(path.read_text())
    config["permissions"] = DENY
    next(iter(config["agents"].values()))["permissions"] = {"read:*": "ask"}
    write(path, config)
    monkeypatch.syspath_prepend(str(root))
    try:
        team = importlib.import_module("demo_rules.team").build_team()
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "demo_rules"]:
            del sys.modules[name]
    assert rules(team.agents[0]) == {"read:*": "ask", **DENY}
    assert all(rules(agent) == DENY for agent in team.agents[1:])


@pytest.mark.parametrize("suffix, text", [
    ("md", "---\nrole: r\n{}\n---\ngo\n"), ("yaml", "role: r\ninstructions: go\n{}\n")])
def test_an_agent_definition_names_the_key_that_holds_its_rules(tmp_path, monkeypatch, caplog, suffix, text):
    from praisonai_code.cli.features.custom_definitions import CustomDefinitionsDiscovery

    path = tmp_path / f"a.{suffix}"
    load = CustomDefinitionsDiscovery()._load_agent
    path.write_text(text.format('permission: {"bash:*": deny}'))
    assert load(path, "user").permission == {"bash:*": "deny"}
    path.write_text(text.format('permissions: {"bash:*": deny}'))
    assert load(path, "user") is None
    assert "under 'permission'" in caplog.text
