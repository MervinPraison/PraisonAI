"""praisonai rag index uses the same scope as query (#7635)."""

import pytest
from typer.testing import CliRunner

import praisonaiagents.knowledge as knowledge_module
import praisonai.cli.commands.rag as rag


@pytest.fixture
def index_source(tmp_path, monkeypatch):
    source = tmp_path / "doc.md"
    source.write_text("scope test\n", encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-real")
    return source


@pytest.mark.parametrize(
    ("flags", "yaml_scope", "expected"),
    [
        ([], None, {"user_id": "default_user"}),
        (["-u", "user", "-a", "agent", "-r", "run"], None,
         {"user_id": "user", "agent_id": "agent", "run_id": "run"}),
        ([], "user_id: yaml-user\nrun_id: yaml-run\n",
         {"user_id": "yaml-user", "run_id": "yaml-run"}),
        (["-u", "cli-user"], "user_id: yaml-user\nagent_id: yaml-agent\n",
         {"user_id": "cli-user", "agent_id": "yaml-agent"}),
    ],
)
def test_rag_index_passes_scope_to_knowledge(
    index_source, monkeypatch, flags, yaml_scope, expected,
):
    calls = []

    class Knowledge:
        def __init__(self, config=None, verbose=False):
            pass

        def add(self, source, **scope):
            calls.append((source, scope))
            return {"results": ["id1"]}

    monkeypatch.setattr(knowledge_module, "Knowledge", Knowledge)
    args = ["index", str(index_source), *flags]
    if yaml_scope is not None:
        config = index_source.with_suffix(".yaml")
        config.write_text(yaml_scope, encoding="utf-8")
        args.extend(["-f", str(config)])
    result = CliRunner().invoke(rag.app, args)

    assert result.exit_code == 0, result.output
    assert calls == [(str(index_source), expected)]


@pytest.mark.parametrize("failure", [{"failed_chunks": 1}, {"errors": ["unreadable"]}])
def test_rag_index_reports_partial_failure(index_source, monkeypatch, failure):
    class Knowledge:
        def __init__(self, config=None, verbose=False):
            pass

        def add(self, source, **scope):
            return {"results": ["id1"], **failure}

    monkeypatch.setattr(knowledge_module, "Knowledge", Knowledge)
    result = CliRunner().invoke(rag.app, ["index", str(index_source), "-u", "user"])

    assert result.exit_code == 1
    assert "1 failed source(s)" in result.output
    assert "Indexed 1 chunks" in result.output
    assert "Indexing complete!" not in result.output
