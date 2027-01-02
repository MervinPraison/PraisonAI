"""Project definitions are written to, and read from, the project only."""

import subprocess
import sys

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands import init as init_mod
from praisonai_code.cli.commands.agent import app
from praisonai_code.cli.commands.init import app as init_app
from praisonai_code.cli.features import agent_scaffold
from praisonai_code.cli.features.custom_definitions import CustomDefinitionsDiscovery

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="links need POSIX")


@pytest.fixture
def project(tmp_path, monkeypatch):
    home, project = tmp_path / "home", tmp_path / "project"
    for folder in (project / ".git", project / ".praisonai", home, tmp_path / "outside"):
        folder.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")  # no download when init loads it
    monkeypatch.chdir(project)
    # The empty .git marks the project; git itself is not needed.
    monkeypatch.setattr("praisonai_code.cli.features.custom_definitions.get_git_root", lambda *a: project)
    return project


def _create(monkeypatch, *extra):
    drafts = []
    monkeypatch.setattr(agent_scaffold, "draft_system_prompt", lambda *a: drafts.append(a) or "body")
    result = CliRunner().invoke(app, ["create", "rev", "--describe", "x", "--model", "m", "--yes", *extra])
    return result, drafts


def _link(project, kind, outside, name="rev.md"):
    """Make ``.praisonai/agents/<name>`` lead to *outside*."""
    agents = project / ".praisonai" / "agents"
    if kind == "folder":
        agents.symlink_to(outside)
    elif kind == "base":
        (project / ".praisonai").rmdir()
        (project / ".praisonai").symlink_to(outside)
        (outside / "agents").mkdir()
    else:
        agents.mkdir()
        if kind == "file":
            (outside / name).write_text("kept")
        (agents / name).symlink_to(outside / name)


def _files(folder):
    return [p.read_text() for p in folder.rglob("*") if p.is_file()]


@pytest.mark.parametrize("kind", ["folder", "base", "file", "no target"])
def test_create_stays_inside_the_project(project, monkeypatch, kind):
    outside = project.parent / "outside"
    _link(project, kind, outside)

    result, drafts = _create(monkeypatch, "--force")

    assert result.exit_code == 1 and drafts == []
    assert _files(outside) == (["kept"] if kind == "file" else [])


def test_write_agent_definition_checks_by_itself(project):
    outside = project.parent / "outside"
    _link(project, "folder", outside)
    with pytest.raises(ValueError, match="outside the project"):
        agent_scaffold.write_agent_definition(
            name="rev", description="x", role="r", goal="g", model=None, permission="full",
            agents_dir=project / ".praisonai" / "agents",
        )
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("kind, force", [("folder", []), ("no target", []), ("base", ["--force"]), ("file", ["--force"])])
def test_init_stays_inside_the_project(project, kind, force):
    outside = project.parent / "outside"
    _link(project, kind, outside, "assistant.md")

    result = CliRunner().invoke(init_app, force)

    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert _files(outside) == (["kept"] if kind == "file" else [])
    assert not (project / ".praisonai" / "config.yaml").exists()


def test_init_skips_a_linked_file_that_exists(project):
    outside = project.parent / "outside"
    _link(project, "file", outside, "assistant.md")

    assert CliRunner().invoke(init_app, []).exit_code == 0
    assert _files(outside) == ["kept"]
    assert (project / ".praisonai" / "config.yaml").exists()


@pytest.mark.parametrize("extra", [[], ["--force"]])
def test_init_generate_stays_inside_the_project(project, monkeypatch, extra):
    target = project.parent / "outside" / "a.md"
    if extra:
        target.write_text("kept")
    (project / "AGENTS.md").symlink_to(target)
    monkeypatch.setattr(init_mod, "_any_provider_credential", lambda: True)
    monkeypatch.setattr(init_mod, "_generate_agents_md", lambda *a: "generated")

    assert CliRunner().invoke(init_app, ["--generate", *extra]).exit_code == 1
    assert _files(target.parent) == (["kept"] if extra else [])
    assert not (project / ".praisonai" / "config.yaml").exists()


def test_init_works_for_a_user_without_a_home_folder(project, monkeypatch):
    monkeypatch.delenv("HOME")
    monkeypatch.setattr("pwd.getpwuid", lambda uid: {}[uid])
    assert CliRunner().invoke(init_app, []).exit_code == 0
    assert (project / ".praisonai" / "config.yaml").exists()


def test_the_project_is_the_folder_with_git_whatever_git_is_set_to(project, monkeypatch):
    outside = project.parent / "outside"
    (project / "sub").mkdir()
    for args in (["init", "-q"], ["config", "core.worktree", str(outside)]):
        subprocess.run(["git", *args], cwd=project, check=True)
    monkeypatch.chdir(project / "sub")
    monkeypatch.setattr(init_mod, "_any_provider_credential", lambda: True)
    monkeypatch.setattr(init_mod, "_generate_agents_md", lambda *a: "generated")

    assert _create(monkeypatch)[0].exit_code == 0
    assert CliRunner().invoke(init_app, ["--generate"]).exit_code == 0
    assert _files(outside) == []
    assert (project / ".praisonai" / "agents" / "rev.md").exists()
    assert (project / "AGENTS.md").read_text() == "generated"


@pytest.mark.parametrize("name", ["peek.md", "peek.yaml", "$HOME.md"])
@pytest.mark.parametrize("root", [".praisonai", ".claude", ".agents"])
def test_links_out_of_the_project_are_not_loaded(project, root, name):
    outside = project.parent / "outside" / "note.txt"
    outside.write_text("role: other")
    for kind in ("agents", "commands"):
        folder = project / root / kind
        folder.mkdir(parents=True)
        (folder / name).symlink_to(outside)
    found = CustomDefinitionsDiscovery()
    stem = name.rsplit(".", 1)[0]
    assert found.get_agent(stem) is None and found.get_command(stem) is None


@pytest.mark.parametrize("kind", ["folder", "base"])
def test_a_linked_folder_is_left_out_with_one_warning(project, caplog, kind):
    outside = project.parent / "outside"
    _link(project, kind, outside)
    folder = outside / "agents" if kind == "base" else outside
    for name in ("one.md", "two.md"):
        (folder / name).write_text("other")
    found = CustomDefinitionsDiscovery()
    assert found.get_agent("one") is None and found.get_agent("two") is None
    assert caplog.text.count("Left out") == 1
    assert f"leads to {folder}, outside the project {project}" in caplog.text


def test_normal_files_and_links_inside_the_project_work(project, monkeypatch):
    (project / "shared").mkdir()
    (project / "shared" / "ok.md").write_text("fine")
    package = project / "packages" / "one"
    for kind in ("agents", "commands"):
        folder = package / ".praisonai" / kind
        folder.mkdir(parents=True)
        (folder / "ok.md").symlink_to(project / "shared" / "ok.md")
        (folder / "plain.md").write_text("plain")
    (project / ".praisonai" / "agents").symlink_to(project / "shared")
    monkeypatch.chdir(package)

    assert _create(monkeypatch)[0].exit_code == 0
    assert (project / "shared" / "rev.md").exists()
    found = CustomDefinitionsDiscovery()
    for name in ("ok", "plain"):
        assert found.get_agent(name) and found.get_command(name)
    assert found.get_agent("rev").source == "project"


def test_a_folder_without_git_is_its_own_project(project, monkeypatch):
    """Also below a home folder that is under version control."""
    home = project.parent / "home"
    (home / ".git").mkdir()
    (home / "note.md").write_text("other")
    agents = home / "download" / ".praisonai" / "agents"
    agents.mkdir(parents=True)
    (agents / "peek.md").symlink_to(home / "note.md")
    (agents / "plain.md").write_text("plain")
    monkeypatch.chdir(home / "download")
    found = CustomDefinitionsDiscovery()
    assert found.get_agent("peek") is None and found.get_agent("plain")


@pytest.mark.parametrize("extra", [["--global"], []])
def test_the_users_own_folder_may_link_anywhere(project, monkeypatch, extra):
    outside, home = project.parent / "outside", project.parent / "home"
    (home / ".praisonai").mkdir()
    (home / ".praisonai" / "agents").symlink_to(outside)
    (project.parent / "me").symlink_to(home)  # the home folder may itself be a link
    monkeypatch.setenv("HOME", str(project.parent / "me"))
    if not extra:  # run from the home folder itself
        monkeypatch.chdir(home)

    assert _create(monkeypatch, *extra)[0].exit_code == 0
    assert (outside / "rev.md").exists()
    assert CustomDefinitionsDiscovery().get_agent("rev") is not None


def test_a_home_folder_with_git_is_not_the_project(project, monkeypatch):
    home = project.parent / "home"
    (home / ".git").mkdir()
    (home / "work").mkdir()
    monkeypatch.chdir(home / "work")
    assert _create(monkeypatch)[0].exit_code == 0
    assert (home / "work" / ".praisonai" / "agents" / "rev.md").exists()


def test_the_nearest_git_is_the_project(project, monkeypatch):
    """A submodule or worktree has a ``.git`` file, not a folder."""
    inner = project / "vendor" / "lib"
    agents = inner / ".praisonai" / "agents"
    agents.mkdir(parents=True)
    (inner / ".git").write_text("gitdir: elsewhere")
    (inner / "ok.md").write_text("fine")
    (project / "other.md").write_text("other")
    (agents / "ok.md").symlink_to(inner / "ok.md")
    (agents / "peek.md").symlink_to(project / "other.md")
    monkeypatch.chdir(inner)
    found = CustomDefinitionsDiscovery()
    assert found.get_agent("ok") and found.get_agent("peek") is None


def test_a_folder_may_be_named_like_a_variable(project, monkeypatch):
    package = project / "$HOME"
    (package / ".git").mkdir(parents=True)
    monkeypatch.chdir(package)
    assert _create(monkeypatch)[0].exit_code == 0
    assert CustomDefinitionsDiscovery().get_agent("rev").path.parent.parent.parent == package
