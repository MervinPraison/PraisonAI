"""Both old names of the instruction-file loader behave the same."""

import importlib
import subprocess
import sys
from unittest import mock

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


@pytest.mark.parametrize("address, allowed", [
    ("8.8.8.8", True), ("10.0.0.1", False),
    ("127.0.0.1", False), ("::1", False),
    # As in ``tools.url_safety``: shared address space, and public IPv4 written as IPv6.
    ("100.64.0.1", False), ("::ffff:8.8.8.8", True), ("64:ff9b::808:808", True)])
def test_remote_address_check(ctx, address, allowed, monkeypatch):
    monkeypatch.delenv("PRAISONAI_INSTRUCTIONS_ALLOW_LOCAL_URLS", raising=False)
    monkeypatch.setattr("socket.getaddrinfo", lambda host, port, *a, **k: [(2, 1, 6, "", (address, 80))])
    assert ctx._url_is_fetchable("https://rules.example/a.md") is allowed
    assert ctx._url_is_fetchable("ftp://rules.example/a.md") is False


@pytest.mark.parametrize("value", ["custom", "  "])
def test_user_global_file_of_each_name(ctx, repo, tmp_path, monkeypatch, value):
    for home, text in ((tmp_path / "home" / ".praisonai", "DEFAULT"), (tmp_path / "custom", "CUSTOM")):
        home.mkdir(parents=True)
        (home / "AGENTS.md").write_text(text)
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / value) if value.strip() else value)
    # Only the bot follows PRAISONAI_HOME; the code/CLI name keeps ~/.praisonai.
    follows = ctx.__name__.startswith("praisonai_bot") and value.strip()
    assert ctx.load_context_files(cwd=repo) == f"{'CUSTOM' if follows else 'DEFAULT'}\n\nROOT"
    assert ctx.load_context_files(cwd=repo, walk_up=False) == "ROOT"


def test_old_names_use_the_core_module():
    core = importlib.import_module("praisonaiagents.memory.instruction_files")
    code, bot = (importlib.import_module(name) for name in NAMES)
    assert code is core
    assert bot.PathContextAttacher is core.PathContextAttacher
    assert bot._get_git_root is core._get_git_root
    names = {}
    exec(f"from {bot.__name__} import *", names)
    assert names["load_context_files"] is bot.load_context_files
    assert names["resolve_instruction_sources"] is core.resolve_instruction_sources


@pytest.mark.parametrize("name", NAMES)
def test_replacing_a_name_reaches_the_loader_and_is_undone(name):
    core = importlib.import_module("praisonaiagents.memory.instruction_files")
    module = importlib.import_module(name)
    original = core._get_git_root
    for patcher in (pytest.MonkeyPatch.context, None):
        if patcher:
            with patcher() as patch:
                patch.setattr(f"{name}._get_git_root", len)
                assert core._get_git_root is len
        else:
            with mock.patch(f"{name}._get_git_root", len):
                assert core._get_git_root is len
        assert core._get_git_root is original and module._get_git_root is original


def _run(code, *args):
    done = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return done


def test_bot_without_praisonai_code_stops_at_the_git_root(repo):
    code = (
        "import pathlib, sys\n"
        "sys.modules['praisonai_code'] = None\n"
        "pathlib.Path.home = classmethod(lambda cls: pathlib.Path(sys.argv[2]))\n"
        "from praisonai_bot.integration.context_files import load_context_files\n"
        "sys.stdout.write(load_context_files(cwd=pathlib.Path(sys.argv[1])))\n"
    )
    assert _run(code, str(repo / "pkg" / "deep"), str(repo.parent / "home")).stdout == "ROOT\n\nPKG"


@pytest.mark.parametrize("name", NAMES)
def test_core_without_the_loader_is_reported(name):
    # praisonaiagents 1.15.0 has no such module; callers that skip the ImportError
    # must not drop the instruction files without a word.
    code = (
        "import importlib, sys\n"
        "sys.modules['praisonaiagents.memory.instruction_files'] = None\n"
        "try:\n"
        "    importlib.import_module(sys.argv[1])\n"
        "except ImportError as exc:\n"
        "    sys.stdout.write(str(exc))\n"
    )
    done = _run(code, name)
    assert "upgrade praisonaiagents" in done.stdout
    assert "are not loaded" in done.stderr


def test_import_praisonaiagents_does_not_load_the_module():
    _run(
        "import sys, praisonaiagents, praisonaiagents.memory\n"
        "assert 'praisonaiagents.memory.instruction_files' not in sys.modules\n"
    )
