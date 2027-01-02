"""Both old names of the instruction-file loader behave the same."""

import importlib
import subprocess

import pytest

NAMES = ["praisonai_code.integration.context_files", "praisonai_bot.integration.context_files"]


@pytest.fixture(params=NAMES)
def ctx(request):
    return importlib.import_module(request.param)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "home")
    # The global file is read from PRAISONAI_HOME when that is set.
    monkeypatch.delenv("PRAISONAI_HOME", raising=False)
    (tmp_path / "AGENTS.md").write_text("OUTSIDE")
    root = tmp_path / "repo"
    (root / "pkg" / "deep").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "AGENTS.md").write_text("ROOT")
    (root / "pkg" / "CLAUDE.md").write_text("PKG")
    return root


def test_walk_up_stops_at_the_git_root(ctx, repo):
    assert ctx.load_context_files(cwd=repo / "pkg" / "deep") == "ROOT\n\nPKG"
    assert ctx.load_context_files(cwd=repo / "pkg", walk_up=False) == "PKG"
    assert ctx.load_context_files(["AGENTS.md"], cwd=repo) == "ROOT"


def test_attacher_dedupes_and_keeps_the_budget(ctx, repo):
    a = ctx.PathContextAttacher("ROOT", max_chars=40)
    assert a.attach_for_path(repo / "pkg" / "x.py") == "PKG"
    assert a.attach_for_path(repo / "pkg" / "deep" / "y.py") == ""
    (repo / "pkg" / "CLAUDE.md").write_text("N" * 100)
    text = a.attach_for_path(repo / "pkg" / "x.py")
    assert text.endswith("[subtree context truncated]") and len(text) == 37


def test_sources_and_hook(ctx, repo, caplog):
    (repo / "a.md").write_text("A")
    (repo / "b.md").write_text("B")
    assert ctx.resolve_instruction_sources(["*.md", "missing.txt"], cwd=repo) == "ROOT\n\nA\n\nB"
    assert "Instruction source not found: missing.txt" in caplog.text

    class Call:
        tool_input = {"file_path": str(repo / "pkg" / "x.py")}

    hook = ctx.build_subtree_context_hook("ROOT")
    result = hook(Call())
    assert (result.decision, result.additional_context) == ("allow", "PKG")
    assert hook(Call()).additional_context == "PKG"  # the cached answer
    assert "read_file" in ctx.file_tool_matcher()


@pytest.mark.parametrize("address, allowed", [("8.8.8.8", True), ("10.0.0.1", False), ("127.0.0.1", False), ("::1", False)])
def test_remote_address_check(ctx, address, allowed, monkeypatch):
    monkeypatch.delenv("PRAISONAI_INSTRUCTIONS_ALLOW_LOCAL_URLS", raising=False)
    monkeypatch.setattr("socket.getaddrinfo", lambda host, port, *a, **k: [(2, 1, 6, "", (address, 80))])
    assert ctx._url_is_fetchable("https://rules.example/a.md") is allowed
    assert ctx._url_is_fetchable("ftp://rules.example/a.md") is False
