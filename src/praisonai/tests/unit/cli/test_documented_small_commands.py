"""Documented commands of the groups tools, eval, research, skills, docs, schedule and knowledge."""

import json
import sys
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from praisonai.cli.commands import docs, knowledge, schedule
from praisonai_code.cli.commands import eval as eval_commands
from praisonai_code.cli.commands import research, skills, tools


def _run(module, *args):
    return CliRunner().invoke(module.app, list(args))


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return tmp_path


# tools -----------------------------------------------------------------------------------------

def test_tools_discover_and_sources():
    assert _run(tools, "discover").exit_code == 0
    assert _run(tools, "show-sources").exit_code == 0


def test_tools_resolve_takes_options_before_the_name(folder):
    (folder / "local.py").write_text("def my_tool(text: str) -> str:\n    \"\"\"Mine.\"\"\"\n    return text\n")
    assert _run(tools, "resolve", "--tools", "local.py", "my_tool").exit_code == 0
    assert _run(tools, "resolve", "my_tool", "--tools", "local.py").exit_code == 0
    assert _run(tools, "resolve", "--tools", "local.py").exit_code == 1


def test_tools_resolve_tells_success_by_its_exit_code():
    assert _run(tools, "resolve", "internet_search").exit_code == 0
    assert _run(tools, "resolve", "no_such_tool").exit_code == 1
    assert _run(tools, "resolve", "internet_search", "--name", "x").exit_code == 2


# eval ------------------------------------------------------------------------------------------

@pytest.fixture
def evaluation(monkeypatch):
    from praisonai.cli.features.eval import EvalHandler

    calls = {}

    def fake(method, result):
        def _method(self, **arguments):
            calls[method] = arguments
            return result
        monkeypatch.setattr(EvalHandler, method, _method)
    return SimpleNamespace(calls=calls, fake=fake)


def test_eval_reliability(evaluation):
    evaluation.fake("run_reliability", {"status": "PASSED"})
    result = _run(eval_commands, "reliability", "-a", "a.yaml", "-i", "hi", "--expected-tools", "search, calculate",
                  "--forbidden-tools", "delete_file", "-o", "r.json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"status": "PASSED"}
    assert evaluation.calls["run_reliability"] == {
        "agent_file": "a.yaml", "input_text": "hi", "expected_tools": ["search", "calculate"],
        "forbidden_tools": ["delete_file"], "output_file": "r.json",
    }


def test_eval_criteria(evaluation):
    evaluation.fake("run_criteria", {"passed": True})
    result = _run(eval_commands, "criteria", "-i", "hi", "--criteria", "polite", "--scoring", "binary", "-n", "2")
    assert result.exit_code == 0, result.output
    assert evaluation.calls["run_criteria"]["scoring_type"] == "binary"
    assert evaluation.calls["run_criteria"]["iterations"] == 2
    assert _run(eval_commands, "criteria", "-i", "hi", "--criteria", "x", "--scoring", "no").exit_code == 2


@pytest.mark.parametrize("result", [{"error": "no key"}, {"passed": False}, {"status": "FAILED"}])
def test_eval_that_fails_ends_with_1(evaluation, result):
    evaluation.fake("run_criteria", result)
    assert _run(eval_commands, "criteria", "-i", "hi", "--criteria", "polite").exit_code == 1


def test_eval_batch(evaluation, folder):
    (folder / "tests.json").write_text(json.dumps([{"input": "2+2?", "expected": "4"}] * 2))
    evaluation.fake("run_accuracy", {"passed": True})
    result = _run(eval_commands, "batch", "--test-file", "tests.json")
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["total_tests"] == 2
    evaluation.fake("run_accuracy", {"error": "no key"})
    assert _run(eval_commands, "batch", "--test-file", "tests.json").exit_code == 1


def test_eval_prints_only_json_on_stdout(monkeypatch):
    from praisonai.cli.features.eval import EvalHandler

    monkeypatch.setattr(EvalHandler, "run_criteria", lambda self, **kw: print("Summary") or {"passed": True})
    result = _run(eval_commands, "criteria", "-i", "hi", "--criteria", "polite")
    assert json.loads(result.stdout) == {"passed": True}
    assert "Summary" in result.stderr


# research --------------------------------------------------------------------------------------

def test_research_options(monkeypatch, folder):
    from praisonai_code.cli.main import PraisonAI

    calls = []

    def fake(self, *args):
        calls.append(args)
        return "REPORT"

    monkeypatch.setattr(PraisonAI, "handle_research_command", fake)
    result = _run(research, "--save", "--tools", "internet_search", "--query-rewrite", "--rewrite-tools", "t.py",
                  "-o", "sub/out.md", "AI trends")
    assert result.exit_code == 0, result.output
    assert calls == [("AI trends", None, False, True, True, "internet_search", "t.py")]
    assert (folder / "sub" / "out.md").read_text() == "REPORT"


def test_research_needs_a_query():
    assert _run(research).exit_code == 1


# skills ----------------------------------------------------------------------------------------

def _skill(folder, name="my-skill"):
    path = folder / "skills" / name
    path.mkdir(parents=True)
    (path / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Does things.\n---\nText\n")
    return path


def test_skills_prompt(folder):
    _skill(folder)
    result = _run(skills, "prompt", "--dirs", "skills")
    assert result.exit_code == 0, result.output
    assert "<available_skills>" in result.output and "my-skill" in result.output


def test_skills_upload(folder, monkeypatch):
    path = _skill(folder)
    (path / "scripts").mkdir()
    (path / "scripts" / "run.py").write_text("print(1)\n")
    (path / ".env").write_text("SECRET=1\n")
    (path / "link.txt").symlink_to(folder / "outside.txt")
    (folder / "outside.txt").write_text("private\n")
    path = str(path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert _run(skills, "upload", "--path", path).exit_code == 1
    assert _run(skills, "upload", "--path", "nothere").exit_code == 1

    sent = {}

    class Client:
        def __init__(self, api_key):
            self.beta = SimpleNamespace(skills=SimpleNamespace(create=self._create))

        def _create(self, **arguments):
            sent.update(arguments)
            if arguments["display_title"] == "Refused":
                raise RuntimeError("refused")
            return SimpleNamespace(id="skill_1", display_title=arguments["display_title"])

    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=Client))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy")
    result = _run(skills, "upload", "--path", path, "--title", "Mine")
    assert result.exit_code == 0 and "skill_1" in result.output
    assert sent["display_title"] == "Mine"
    assert [(name, content) for name, content, _ in sent["files"]][1:] == [("my-skill/scripts/run.py", b"print(1)\n")]
    assert sent["files"][0][0] == "my-skill/SKILL.md"
    assert ".env, link.txt" in result.output
    result = _run(skills, "upload", "--path", path, "--title", "Refused")
    assert result.exit_code == 1 and "refused" in result.output


# docs ------------------------------------------------------------------------------------------

def test_docs_create_show_delete():
    assert _run(docs, "create", "style", "Use type hints.").exit_code == 0
    assert "Use type hints." in _run(docs, "show", "style").output
    assert "style" in _run(docs, "show").output
    assert _run(docs, "delete", "style").exit_code == 0
    assert _run(docs, "show", "style").exit_code == 1
    assert _run(docs, "delete", "style").exit_code == 1


def test_docs_delete_keeps_global_documents(folder):
    from praisonaiagents.memory.docs_manager import DocsManager

    DocsManager(workspace_path=str(folder)).create_doc(name="style", content="Global.", scope="global")
    assert "Global." in _run(docs, "show", "style").output
    assert _run(docs, "delete", "style").exit_code == 1
    assert "Global." in _run(docs, "show", "style").output


# schedule --------------------------------------------------------------------------------------

def test_schedule_save_and_stop_all(monkeypatch):
    calls = []
    monkeypatch.setattr(schedule, "_run_schedule", lambda args, **options: calls.append(args) or 0)
    assert _run(schedule, "stop-all").exit_code == 0
    assert _run(schedule, "save", "news", "--output", "n.yaml").exit_code == 0
    assert _run(schedule, "save", "news").exit_code == 0
    assert calls == [["stop-all"], ["save", "news", "n.yaml"], ["save", "news"]]


# knowledge -------------------------------------------------------------------------------------

def test_knowledge_query_is_search():
    callbacks = {command.name: command.callback for command in knowledge.app.registered_commands}
    assert callbacks["query"] is callbacks["search"]
