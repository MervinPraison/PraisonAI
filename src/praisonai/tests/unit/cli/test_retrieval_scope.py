"""What `index` stores, every other command finds, with and without a scope."""
import json
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

import praisonaiagents.knowledge as knowledge_module
import praisonaiagents.rag as rag_module
from praisonai.cli.commands import rag
from praisonai_code.cli.commands import retrieval, serve
from praisonaiagents.rag import Citation, RAGResult

RealKnowledge = knowledge_module.Knowledge
STORE = {"provider": "sqlite", "config": {"db_path": "k.db"}}


class LineChunker:
    """Stands in for the optional chonkie package: one chunk for each line."""

    def chunk(self, text):
        return [line for line in text.splitlines() if line.strip()]


class FoundText(rag_module.RAG):
    """Answers with the text it found instead of asking a model."""

    def query(self, question, **scope):
        found = self.knowledge.search(question, **scope).results
        return RAGResult(answer=" ".join(item.text for item in found),
                         citations=[Citation(id="1", source="terms.md", text=item.text) for item in found])

    def stream(self, question, **scope):
        yield self.query(question, **scope).answer

    def get_citations(self, question, **scope):
        return self.query(question, **scope).citations


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """A folder with a document, and commands that all use one SQLite store."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "terms.md").write_text("Refunds take 14 days.\n")
    (tmp_path / "tests.json").write_text(json.dumps(
        [{"query": "refunds", "expected_answer_contains": "14 days"}]))

    def open_store(config=None, verbose=False):
        store = RealKnowledge(config={**config, "vector_store": STORE})
        store.__dict__["chunker"] = LineChunker()
        return store

    monkeypatch.setattr(knowledge_module, "Knowledge", open_store)
    monkeypatch.setattr(rag_module, "RAG", FoundText)
    return tmp_path


def run(module, *args, **options):
    return CliRunner().invoke(module.app, list(args), **options)


ASK = {
    "search": lambda *scope: run(retrieval, "search", "refunds", *scope),
    "rag query": lambda *scope: run(rag, "query", "refunds", *scope),
    "rag chat": lambda *scope: run(rag, "chat", *scope, input="refunds\nexit\n"),
    "rag chat --no-stream": lambda *scope: run(rag, "chat", "--no-stream", *scope, input="refunds\nexit\n"),
}


@pytest.mark.parametrize("index", [retrieval, rag])
@pytest.mark.parametrize("scope", [
    (), ("-u", "alice"), ("-a", "helper"), ("-r", "r1"), ("-u", "alice", "-r", "r1")])
@pytest.mark.parametrize("ask", ASK)
def test_the_same_scope_finds_the_text(folder, index, scope, ask):
    result = run(index, "index", "terms.md", *scope)
    assert result.exit_code == 0, result.output
    assert "Refunds take 14 days." in ASK[ask](*scope).output
    other = ASK[ask]("-u", "bob").output
    assert "14 days" not in other and "Error" not in other


@pytest.mark.parametrize("scope", [(), ("-u", "alice")])
def test_eval_searches_in_the_scope(folder, scope):
    run(rag, "index", "terms.md", *scope)
    assert run(rag, "eval", "tests.json", *scope).exit_code == 0
    assert run(rag, "eval", "tests.json", "-u", "bob").exit_code == 1


@pytest.mark.parametrize("ask", ["rag query", "rag chat"])
def test_the_scope_can_come_from_the_config_file(folder, ask):
    (folder / "c.yaml").write_text("user_id: alice\n")
    run(rag, "index", "terms.md", "-u", "alice")
    assert "14 days" in ASK[ask]("-f", "c.yaml").output


@pytest.mark.parametrize("command", [(rag, "serve", "--openai-compat"), (serve, "rag")])
@pytest.mark.parametrize("config, args", [("knowledge:\n", ()), ("user_id: alice\n", ("-u", "alice"))])
def test_the_server_searches_in_the_scope(folder, config, args, command):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from fastapi.testclient import TestClient

    (folder / "c.yaml").write_text(config)
    run(rag, "index", "terms.md", *args)
    with patch("uvicorn.run") as start:
        result = run(*command, "-f", "c.yaml")
    assert start.called, result.output
    client = TestClient(start.call_args.args[0], base_url="http://127.0.0.1")
    requests = [("/rag/query", {"question": "refunds"}), ("/rag/chat", {"question": "refunds"})]
    if "--openai-compat" in command:
        requests.append(("/v1/chat/completions", {"messages": [{"role": "user", "content": "refunds"}]}))
    for path, body in requests:
        answer = client.post(path, json=body)
        assert answer.status_code == 200 and "14 days" in answer.text, path
