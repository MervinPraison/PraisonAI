"""A recipe is UTF-8 on every platform, and one saved in the platform's encoding still loads."""
import importlib
import io
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import yaml
from typer.testing import CliRunner

from praisonai.agents_generator import AgentsGenerator
from praisonai.cli.commands.recipe import app
from praisonai.cli.features.recipe_creator import RecipeCreator
from praisonai.cli.features.recipe_optimizer import RecipeOptimizer
from praisonai.replay.judge import _detect_yaml_structure
from praisonai.replay.applier import PlanApplier
from praisonai.replay.plan import ActionableFix, JudgePlan
from praisonai.templates.cache import TemplateCache
from praisonai.templates.loader import TemplateLoader
from praisonaiagents.workflows import YAMLWorkflowParser

GOAL = "Álvaro, un café à Paris"  # cp1252 has no byte 0x81, the second one of a UTF-8 "Á"
RECIPE = f"""metadata: {{description: "{GOAL}"}}
goal: "{GOAL}"
agents: {{a: {{role: r, goal: "{GOAL}", instructions: x}}}}
steps: [{{agent: a, action: x}}]
"""


@pytest.fixture(autouse=True)
def cp1252(monkeypatch):
    """Windows: a text file opened without an encoding is cp1252."""
    real, guessed = io.open, []

    def windows_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if "b" not in mode and encoding in (None, "locale"):
            if encoding is None and "r" in mode and str(file).endswith("agents.yaml"):
                guessed.append(file)
            encoding = "cp1252"
        return real(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr("builtins.open", windows_open)
    monkeypatch.setattr("io.open", windows_open)
    monkeypatch.setattr("io.text_encoding", lambda encoding, *_: encoding)
    return guessed


def test_a_new_recipe_is_utf8(tmp_path, monkeypatch):
    creator = RecipeCreator()
    monkeypatch.setattr(creator, "generate_agents_yaml", lambda *a, **k: RECIPE + "# 日本\n")
    monkeypatch.setattr(creator, "generate_tools_py", lambda *a, **k: f"X = '{GOAL}'\n")
    path = creator.create("x", output_dir=tmp_path)
    assert "# 日本" in (path / "agents.yaml").read_bytes().decode("utf-8")
    compile((path / "tools.py").read_bytes(), "tools.py", "exec")


@pytest.mark.parametrize("newline", ["\n", "\r\n"], ids=["lf", "crlf"])
@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_every_reader_reads_the_recipe(tmp_path, monkeypatch, encoding, newline):
    recipe = tmp_path / "agents.yaml"
    recipe.write_bytes(RECIPE.replace("\n", newline).encode(encoding))
    loader = TemplateLoader(cache=TemplateCache(cache_dir=tmp_path / "cache"))
    parser, optimizer = YAMLWorkflowParser(), RecipeOptimizer()

    template = loader._parse_template_file(tmp_path)
    assert template.description == GOAL
    assert loader.load_workflow_config(template)["goal"] == GOAL
    assert loader.load_agents_config(template)["goal"] == GOAL
    assert _detect_yaml_structure(str(recipe))["recipe_goal"] == GOAL
    parser.parse_file(recipe)
    assert parser._agents["a"].goal == GOAL
    assert AgentsGenerator(str(recipe), "praisonai", [{}])._load_config()["goal"] == GOAL
    info = CliRunner().invoke(app, ["info", str(tmp_path), "--verbose"])
    assert info.exit_code == 0 and GOAL in info.output and "Ã" not in info.output

    prompts = []
    monkeypatch.setattr(optimizer, "_complete", lambda p, *a, **k: prompts.append(p) or RECIPE)
    optimizer.propose_improvements(None, tmp_path)
    assert optimizer.apply_improvements(tmp_path, ["x"])
    assert [GOAL in p for p in prompts] == [True, True]
    assert GOAL in recipe.read_bytes().decode("utf-8")
    assert (tmp_path / "agents.yaml.bak").read_bytes() == RECIPE.replace("\n", newline).encode(encoding)

    (tmp_path / "TEMPLATE.yaml").write_bytes(f'name: t{newline}description: "{GOAL}"'.encode(encoding))
    assert loader._parse_template_file(tmp_path).description == GOAL


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_apply_keeps_the_text_and_writes_utf8(tmp_path, encoding):
    recipe = tmp_path / "agents.yaml"
    recipe.write_bytes(RECIPE.encode(encoding))
    fix = ActionableFix("f1", "a", "replace_instruction", "agents.a.instructions",
                        "x", "résumé あ", "why", 1.0, "high")
    applier = PlanApplier(JudgePlan("t", str(recipe), None, 5.0, [fix]))
    assert applier.apply(backup=False)["applied"] == ["f1"]
    assert applier.validate()
    agent = yaml.safe_load(recipe.read_bytes().decode("utf-8"))["agents"]["a"]
    assert (agent["goal"], agent["instructions"]) == (GOAL, "résumé あ")


def _mcp_tool(module, name):
    tools = {}
    with patch.object(module, "register_tool", lambda tool: lambda f: tools.setdefault(tool, f)):
        module.register_cli_tools()
    return tools[name]


SELF = SimpleNamespace()
CODE = "praisonai_code.cli."
READERS = {
    "validate": ("praisonai.config.validator", lambda m, p: m.ConfigValidator().validate_yaml_file(p)),
    "audit": (CODE + "features.audit_cli", lambda m, p: m.SecurityAudit().scan(str(Path(p).parent))),
    "workflow run": ("praisonai.cli.features.workflow", lambda m, p: m.WorkflowHandler.action_run(
        MagicMock(_get_file_from_args=lambda args: p, _get_parser=lambda: None), [p])),
    "workflow validate": ("praisonai.cli.features.workflow", lambda m, p: m.WorkflowHandler().action_validate([p])),
    "old workflow validate": ("praisonai.cli.legacy.workflow_commands", lambda m, p: m._validate_yaml_workflow(SELF, p)),
    "schedule": ("praisonai.scheduler.yaml_loader", lambda m, p: m.load_agent_yaml_with_schedule(p)),
    "auto merge": ("praisonai.auto", lambda m, p: m.AutoGenerator.merge_with_existing_agents(SimpleNamespace(agent_file=p), {})),
    "auto merge workflow": ("praisonai.auto", lambda m, p: m.WorkflowAutoGenerator.merge_with_existing_workflow(SimpleNamespace(workflow_file=p), {})),
    "serve agents": ("praisonai.cli.features.serve", lambda m, p: m.ServeHandler()._create_agents_app({"file": p})),
    "serve query": ("praisonai.cli.features.serve", lambda m, p: m.ServeHandler._yaml_query_runner(p)),
    "eval": ("praisonai.cli.features.eval", lambda m, p: m._framework_from_yaml(p)),
    "n8n export": ("praisonai.cli.commands.n8n", lambda m, p: m.export(Path(p), None, "n8n")),
    "n8n preview": ("praisonai.n8n.preview", lambda m, p: m.preview_workflow(p, "http://127.0.0.1:9", auto_open=False)),
    "n8n sync": ("praisonai.n8n.preview", lambda m, p: m.sync_workflow(p, "w", "http://127.0.0.1:9")),
    "app": ("praisonai.cli.commands.app", lambda m, p: m._load_agents_from_config(p, MagicMock())),
    "recipe run": ("praisonai.recipe.core", lambda m, p: m._load_yaml_file(Path(p))),
    "save_replay": ("praisonai.replay.yaml_run", lambda m, p: m.yaml_wants_replay(p)),
    "replay": ("praisonai.replay.yaml_run", lambda m, p: m.yaml_kind(p)),
    "templates list": ("praisonai.cli.features.templates", lambda m, p: m.TemplatesHandler._read_metadata(Path(p).parent)),
    "tools validate": (CODE + "commands.tools", lambda m, p: m.tools_validate(p)),
    "serve gateway": (CODE + "commands.serve", lambda m, p: m._load_gateway_agents(p, MagicMock())),
    "github": (CODE + "commands.github", lambda m, p: m._load_yaml_steps_as_todos(p, MagicMock())),
    "flow display": (CODE + "features.flow_display", lambda m, p: m.FlowDisplayHandler().display_flow_diagram(p)),
    "n8n": (CODE + "features.n8n", lambda m, p: m.N8nHandler().convert_yaml_to_n8n(p)),
    "doctor": (CODE + "features.doctor.checks.config_checks", lambda m, p: m._validate_yaml_syntax(p)),
    "doctor runtime": (CODE + "features.doctor.checks.runtime_checks",
                       lambda m, p: m.RuntimeCompatibilityChecker._parse_yaml_config(SELF, p)),
    "doctor fix": (CODE + "features.doctor.handler", lambda m, p: m.DoctorHandler()._run_fix_mode(
        SimpleNamespace(quiet=True, config_file=p, execute=False))),
    "agents.yaml": (CODE + "state.yaml_run_session", lambda m, p: m._load_yaml_mapping(p)),
    "mcp recipe": ("praisonai_mcp.mcp_server.recipe_adapter", lambda m, p: m.RecipeMCPAdapter._load_yaml_file(SELF, p)),
    "mcp validate": ("praisonai_mcp.mcp_server.adapters.cli_tools",
                     lambda m, p: _mcp_tool(m, "praisonai.workflow.validate")("agents.yaml")),
    "deploy": ("praisonai_deploy.schema", lambda m, p: m.validate_agents_yaml(p)),
}


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
@pytest.mark.parametrize("reader", READERS)
def test_every_command_reads_the_recipe(tmp_path, monkeypatch, cp1252, reader, encoding):
    (tmp_path / "agents.yaml").write_bytes(RECIPE.encode(encoding))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("praisonai.n8n.client.N8nClient.test_connection", lambda self: False)
    loaded, load = [], yaml.safe_load
    monkeypatch.setattr(yaml, "safe_load", lambda stream: loaded.append(load(stream)) or loaded[-1])
    name, read = READERS[reader]
    module = importlib.import_module(name)
    with suppress(Exception):  # what a command does with this small recipe is not the point
        read(module, str(tmp_path / "agents.yaml"))
    assert loaded and all(GOAL in str(data) for data in loaded)
    assert cp1252 == []


def test_audit_reads_legacy_recipes_with_older_core(tmp_path, monkeypatch):
    import sys
    from praisonai_code.cli.features.audit_cli import SecurityAudit

    (tmp_path / "agents.yaml").write_bytes(RECIPE.encode("cp1252"))
    monkeypatch.setitem(sys.modules, "praisonaiagents.utils.text_file", None)
    loaded = []
    load = yaml.safe_load

    def record(stream):
        data = load(stream)
        loaded.append(data)
        return data

    monkeypatch.setattr(yaml, "safe_load", record)
    SecurityAudit().scan(str(tmp_path))
    assert len(loaded) == 1 and loaded[0]["goal"] == GOAL


def test_mcp_shows_the_recipe(tmp_path, monkeypatch):
    from praisonai_mcp.mcp_server.adapters import cli_tools

    (tmp_path / "agents.yaml").write_bytes(RECIPE.encode("utf-8"))
    monkeypatch.chdir(tmp_path)
    assert _mcp_tool(cli_tools, "praisonai.workflow.show")("agents.yaml") == RECIPE


@pytest.mark.parametrize("name", ["plan.yaml", "plan.json"])
def test_a_plan_keeps_its_text(tmp_path, name):
    fix = ActionableFix("f1", "a", "replace_instruction", "agents.a.goal", "x", GOAL + " 日本", "why", 1.0, "high")
    JudgePlan("t", "agents.yaml", None, 5.0, [fix]).save(str(tmp_path / name))
    assert JudgePlan.load(str(tmp_path / name)).fixes[0].suggested_value == GOAL + " 日本"


def test_a_yaml_error_names_the_file(tmp_path):
    recipe = tmp_path / "agents.yaml"
    recipe.write_text("agents: [", encoding="utf-8")
    with pytest.raises(yaml.YAMLError, match="agents.yaml"):
        AgentsGenerator(str(recipe), "praisonai", [{}])._load_config()
