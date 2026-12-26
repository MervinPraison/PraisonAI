"""The ignore files of a folder count for every way of storing that folder."""

import logging
import sqlite3

import pytest

from praisonaiagents import Agent
from praisonaiagents.config import KnowledgeConfig
from praisonaiagents.knowledge import Knowledge


@pytest.fixture(autouse=True)
def _own_praisonai_home(monkeypatch, tmp_path):
    from praisonaiagents.config.loader import clear_config_cache
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    clear_config_cache()
    yield
    clear_config_cache()


@pytest.fixture
def docs(tmp_path):
    folder = tmp_path / "docs"
    for name in ("guide.txt", "private/plan.txt", "sub/draft.txt", "sub/keep.txt", "build.txt"):
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"text of {name}")
    (folder / ".praisonignore").write_text("private/\nsub/*.txt\n!sub/keep.txt\n")
    (folder / ".gitignore").write_text("/build.txt\n")
    return folder


def _store(tmp_path):
    return {"provider": "sqlite", "config": {"db_path": str(tmp_path / "kb.db")}}


def _stored(tmp_path):
    with sqlite3.connect(tmp_path / "kb.db") as conn:
        return sorted(row[0] for row in conn.execute("SELECT content FROM knowledge"))


def _run_agent(tmp_path, *sources):
    agent = Agent(name="A", instructions="x", output="silent",
                  knowledge=KnowledgeConfig(sources=[str(s) for s in sources], agent_id="docs",
                                            vector_store=_store(tmp_path)))
    agent._ensure_knowledge_processed()


KEPT = ["text of guide.txt", "text of sub/keep.txt"]


def test_agent_knowledge_follows_the_ignore_files(tmp_path, docs):
    _run_agent(tmp_path, docs)
    assert _stored(tmp_path) == KEPT


def test_add_follows_the_ignore_files(tmp_path, docs):
    Knowledge(config={"vector_store": _store(tmp_path)}).add(str(docs), user_id="u")
    assert _stored(tmp_path) == KEPT


def test_a_file_that_is_named_itself_is_stored(tmp_path, docs):
    _run_agent(tmp_path, docs, docs / "private/plan.txt")
    assert _stored(tmp_path) == sorted([*KEPT, "text of private/plan.txt"])


def test_an_ignore_file_in_another_encoding_counts(tmp_path, docs):
    (docs / ".praisonignore").write_bytes("# privé\nprivate/\nsub/\n".encode("latin-1"))
    _run_agent(tmp_path, docs)
    assert _stored(tmp_path) == ["text of guide.txt"]


def test_text_stored_before_the_rule_is_reported(tmp_path, docs, caplog):
    rules = (docs / ".praisonignore").read_text()
    (docs / ".praisonignore").unlink()
    _run_agent(tmp_path, docs)
    (docs / ".praisonignore").write_text(rules)
    with caplog.at_level(logging.WARNING, logger="praisonaiagents"):
        _run_agent(tmp_path, docs)
    assert "still in the knowledge store" in caplog.text


@pytest.mark.parametrize("git_rules, own_rules, kept", [
    # A folder that is only kept out of git ("*") was still given to the agent.
    ("*\n!.gitignore\n", None, ["build.txt", "guide.txt", "private/plan.txt", "sub/draft.txt", "sub/keep.txt"]),
    ("*\n", "private/\nsub\n", ["build.txt", "guide.txt"]),
    ("*\n!.gitignore\nprivate/\n", None, ["build.txt", "guide.txt", "sub/draft.txt", "sub/keep.txt"]),
    ("*\n!guide.txt\n", None, ["guide.txt"]),
    # The last rule that matches decides, and .praisonignore comes after .gitignore.
    ("*.txt\n!guide.txt\n!sub/*\n", "sub/draft.txt\n", ["guide.txt", "sub/keep.txt"]),
    ("*.txt\n", "!guide.txt\n", ["guide.txt"]),
    ("!guide.txt\n*.txt\n", None, []),
    # A folder that is kept says nothing about the files in it, but undoes a rule for the folder.
    ("*.txt\n!guide.txt\n!sub/deep\n", None, ["guide.txt"]),
    ("/build.txt\nprivate\nsub/k*\nsub/deep\n!sub/deep\n", "sub/draft.txt\n", ["guide.txt", "sub/deep/x.txt"]),
    # A folder can be named by its path, with or without a slash at the end.
    ("/build.txt\nsub/deep\n", "./x\n", ["guide.txt", "private/plan.txt", "sub/draft.txt", "sub/keep.txt"]),
])
def test_which_rules_count(tmp_path, docs, caplog, git_rules, own_rules, kept):
    (docs / "sub/deep").mkdir()
    if "deep" in git_rules:
        (docs / "sub/deep/x.txt").write_text("text of sub/deep/x.txt")
    (docs / ".gitignore").write_text(git_rules)
    (docs / ".praisonignore").unlink() if own_rules is None else (docs / ".praisonignore").write_text(own_rules)
    with caplog.at_level(logging.WARNING, logger="praisonaiagents"):
        _run_agent(tmp_path, docs)
        assert _stored(tmp_path) == [f"text of {name}" for name in kept]
        if not kept:
            Knowledge(config={"vector_store": _store(tmp_path)}).add(str(docs), user_id="u")
            assert caplog.text.count("its ignore files name all 5") == 2
