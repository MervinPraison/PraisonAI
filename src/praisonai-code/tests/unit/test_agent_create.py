"""Tests for ``praisonai agent create`` (issue #3376).

Covers the golden-file round-trip (write → discover → assert frontmatter/prompt)
and the non-interactive CLI form, with LLM drafting stubbed so tests never call
a provider.
"""

import os
from pathlib import Path

import pytest
from typer.testing import CliRunner

from praisonai_code.cli.commands.agent import app
from praisonai_code.cli.features import agent_scaffold
from praisonai_code.cli.features.agent_scaffold import (
    render_agent_markdown,
    validate_agent_name,
    write_agent_definition,
)
from praisonai_code.cli.features.custom_definitions import (
    CustomDefinitionsDiscovery,
    resolve_permission_config,
)


def test_render_roundtrips_through_discovery(tmp_path):
    agents_dir = tmp_path / ".praisonai" / "agents"
    path = write_agent_definition(
        name="reviewer",
        description="Review code and suggest improvements",
        role="Reviewer",
        goal="Review code and suggest improvements",
        model="gpt-4o-mini",
        permission="read-only",
        agents_dir=agents_dir,
        body="You are a careful code reviewer.",
    )

    discovery = CustomDefinitionsDiscovery()
    agent = discovery._load_agent(path, source="project")

    assert agent is not None
    assert agent.name == "reviewer"
    assert agent.model == "gpt-4o-mini"
    assert agent.role == "Reviewer"
    assert agent.mode == "read-only"
    assert "careful code reviewer" in (agent.system_prompt or "")
    # The mode preset must resolve to a real, restrictive permission config.
    resolved = resolve_permission_config(agent.permission, agent.mode)
    assert resolved is not None
    assert resolved.get("edit:*") == "deny"


def test_full_preset_omits_mode(tmp_path):
    content = render_agent_markdown(
        description="do things",
        role="Doer",
        goal="do things",
        model=None,
        permission="full",
        body="You do things.",
    )
    assert "mode:" not in content
    # Must still start with valid frontmatter.
    assert content.startswith("---\n")


def test_unknown_permission_rejected():
    with pytest.raises(ValueError):
        render_agent_markdown(
            description="x",
            role="X",
            goal="x",
            model=None,
            permission="bogus",
            body="body",
        )


def test_cli_create_non_interactive(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Stub LLM drafting so the test is deterministic and offline.
    monkeypatch.setattr(
        agent_scaffold,
        "draft_system_prompt",
        lambda description, role, model: "You are a helpful test agent.",
    )

    result = CliRunner().invoke(
        app,
        [
            "create",
            "helper",
            "--describe",
            "Assist with tasks",
            "--model",
            "gpt-4o-mini",
            "--permission",
            "read-only",
            "--yes",
        ],
    )

    assert result.exit_code == 0, result.output
    written = tmp_path / ".praisonai" / "agents" / "helper.md"
    assert written.exists()
    text = written.read_text()
    assert "mode: read-only" in text
    assert "helpful test agent" in text


@pytest.mark.parametrize(
    "bad_name",
    ["../evil", "../../etc/passwd", "a/b", "a\\b", "/abs", ".", "..", "  "],
)
def test_write_rejects_path_unsafe_names(tmp_path, bad_name):
    agents_dir = tmp_path / ".praisonai" / "agents"
    with pytest.raises(ValueError):
        write_agent_definition(
            name=bad_name,
            description="d",
            role="R",
            goal="g",
            model=None,
            permission="full",
            agents_dir=agents_dir,
            body="body",
        )


def test_validate_agent_name_accepts_simple_names():
    assert validate_agent_name("code-reviewer") == "code-reviewer"
    assert validate_agent_name("  helper  ") == "helper"


def test_cli_create_rejects_traversal_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        agent_scaffold,
        "draft_system_prompt",
        lambda description, role, model: "stub",
    )
    result = CliRunner().invoke(
        app,
        ["create", "../escape", "--describe", "d", "--permission", "full", "--yes"],
    )
    assert result.exit_code == 1
    assert not (tmp_path.parent / "escape.md").exists()


def test_cli_create_global_warns_on_project_shadow(tmp_path, monkeypatch):
    """A --global write shadowed by a same-named project agent must warn."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    monkeypatch.setattr(
        agent_scaffold,
        "draft_system_prompt",
        lambda description, role, model: "stub",
    )

    # Pre-existing project agent with the same name.
    project_dir = tmp_path / ".praisonai" / "agents"
    project_dir.mkdir(parents=True)
    (project_dir / "shared.md").write_text("---\nrole: Proj\n---\nproject body\n")

    result = CliRunner().invoke(
        app,
        ["create", "shared", "--describe", "d", "--permission", "full",
         "--global", "--yes"],
    )
    assert result.exit_code == 0, result.output
    # The global file must actually be written.
    assert (tmp_path / "home" / ".praisonai" / "agents" / "shared.md").exists()
    # And the user must be warned that the project definition takes precedence.
    assert "precedence" in result.output.lower()


def test_cli_create_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        agent_scaffold,
        "draft_system_prompt",
        lambda description, role, model: "stub",
    )
    args = ["create", "dup", "--describe", "d", "--permission", "full", "--yes"]

    first = CliRunner().invoke(app, args)
    assert first.exit_code == 0, first.output

    second = CliRunner().invoke(app, args)
    assert second.exit_code == 1
    assert "already exists" in second.output.lower()


def _record_drafts(monkeypatch, during=None):
    """Stub the model call; return the list of drafts it was asked for."""
    drafts = []

    def draft(description, role, model):
        drafts.append(role)
        if during is not None:
            during()
        return "new body"

    monkeypatch.setattr(agent_scaffold, "draft_system_prompt", draft)
    return drafts


@pytest.mark.parametrize("global_", [False, True])
def test_cli_create_checks_the_name_before_asking_the_model(tmp_path, monkeypatch, global_):
    """A taken name must be refused before the paid, slow drafting call."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))
    base = tmp_path / "home" if global_ else tmp_path
    existing = base / ".praisonai" / "agents" / "dup.md"
    existing.parent.mkdir(parents=True)
    existing.write_text("mine")
    drafts = _record_drafts(monkeypatch)

    # No --yes: the interactive questions must not be asked either.
    args = ["create", "dup"] + (["--global"] if global_ else [])
    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1, result.output
    assert "already exists" in result.output.lower()
    assert "Describe what this agent does" not in result.output
    assert drafts == []
    assert existing.read_text() == "mine"

    forced = CliRunner().invoke(app, args + ["--describe", "d", "--force", "--yes"])

    assert forced.exit_code == 0, forced.output
    assert drafts == ["Dup"]
    assert "new body" in existing.read_text()


def test_cli_create_still_refuses_a_name_taken_while_drafting(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    existing = tmp_path / ".praisonai" / "agents" / "dup.md"

    def someone_else_writes():
        existing.parent.mkdir(parents=True)
        existing.write_text("theirs")

    drafts = _record_drafts(monkeypatch, during=someone_else_writes)

    result = CliRunner().invoke(app, ["create", "dup", "--describe", "d", "--yes"])

    assert result.exit_code == 1, result.output
    assert "already exists" in result.output.lower()
    assert drafts == ["Dup"]
    assert existing.read_text() == "theirs"
