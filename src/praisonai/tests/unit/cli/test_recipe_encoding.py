"""A recipe is UTF-8 on every platform, and one saved in the platform's encoding still loads."""
import io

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
from praisonai.templates.loader import TemplateLoader
from praisonaiagents.workflows import YAMLWorkflowParser

GOAL = "Un café à Paris"
RECIPE = f"""metadata: {{description: "{GOAL}"}}
goal: "{GOAL}"
agents: {{a: {{role: r, goal: "{GOAL}", instructions: x}}}}
steps: [{{agent: a, action: x}}]
"""


@pytest.fixture(autouse=True)
def cp1252(monkeypatch):
    """Windows: a text file opened without an encoding is cp1252."""
    real = io.open

    def windows_open(file, mode="r", buffering=-1, encoding=None, *args, **kwargs):
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "cp1252"
        return real(file, mode, buffering, encoding, *args, **kwargs)

    monkeypatch.setattr("builtins.open", windows_open)
    monkeypatch.setattr("io.open", windows_open)
    monkeypatch.setattr("io.text_encoding", lambda encoding, *_: encoding or "locale")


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
    loader, parser, optimizer = TemplateLoader(), YAMLWorkflowParser(), RecipeOptimizer()

    template = loader._parse_template_file(tmp_path)
    assert template.description == GOAL
    assert loader.load_workflow_config(template)["goal"] == GOAL
    assert loader.load_agents_config(template)["goal"] == GOAL
    assert _detect_yaml_structure(str(recipe))["recipe_goal"] == GOAL
    parser.parse_file(recipe)
    assert parser._agents["a"].goal == GOAL
    assert AgentsGenerator(str(recipe), "praisonai", [{}])._load_config()["goal"] == GOAL
    info = CliRunner().invoke(app, ["info", str(tmp_path), "--verbose"])
    assert info.exit_code == 0 and info.output.count(GOAL) >= 2

    prompts = []
    monkeypatch.setattr(optimizer, "_complete", lambda p, *a, **k: prompts.append(p) or RECIPE)
    assert optimizer.apply_improvements(tmp_path, ["x"])
    assert GOAL in prompts[0]
    assert GOAL in recipe.read_bytes().decode("utf-8")
    assert GOAL in (tmp_path / "agents.yaml.bak").read_bytes().decode("utf-8")


@pytest.mark.parametrize("encoding", ["utf-8", "cp1252"])
def test_apply_keeps_the_text_and_writes_utf8(tmp_path, encoding):
    recipe = tmp_path / "agents.yaml"
    recipe.write_bytes(RECIPE.encode(encoding))
    fix = ActionableFix("f1", "a", "replace_instruction", "agents.a.instructions",
                        "x", "résumé 日本", "why", 1.0, "high")
    applier = PlanApplier(JudgePlan("t", str(recipe), None, 5.0, [fix]))
    assert applier.apply(backup=False)["applied"] == ["f1"]
    assert applier.validate()
    agent = yaml.safe_load(recipe.read_bytes().decode("utf-8"))["agents"]["a"]
    assert (agent["goal"], agent["instructions"]) == (GOAL, "résumé 日本")
