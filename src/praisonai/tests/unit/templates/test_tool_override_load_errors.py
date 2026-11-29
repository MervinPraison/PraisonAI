"""Tool files the operator names must not fail silently (#6820).

``--tools my_tools.py`` and ``--tools-dir DIR`` are the highest-priority tool
sources. If one of them fails to load (a missing file, an import error at
module load, a syntax error), the agent would otherwise start without those
tools and nothing would say why.
"""

from __future__ import annotations

import logging
import sys
import textwrap
from pathlib import Path

import pytest

from praisonai.templates.tool_override import create_tool_registry_with_overrides

LOGGER = "praisonai.templates.tool_override"

GOOD = textwrap.dedent(
    """
    def brew_tea(size: str) -> str:
        return "ready"
    """
)

BROKEN = textwrap.dedent(
    """
    import praisonai_no_such_package_6820

    def brew_coffee(size: str) -> str:
        return "ready"
    """
)


@pytest.fixture(autouse=True)
def _allow_local_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_LOCAL_TOOLS", "true")
    # Never read the developer's machine or write into the checkout.
    monkeypatch.setenv("PRAISONAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PRAISONAI_NO_UPDATE_CHECK", "1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PRAISONAI_ALLOW_TEMPLATE_TOOLS", raising=False)


def _warnings_naming(caplog, name: str):
    return [
        r for r in caplog.records
        if r.name == LOGGER and r.levelno >= logging.WARNING and name in r.getMessage()
    ]


@pytest.mark.parametrize("workflow", ["team", "steps"])
def test_cli_warns_for_broken_overrides_and_runs_with_valid_tools(tmp_path, caplog, monkeypatch, workflow):
    from praisonai.__main__ import main
    from praisonaiagents import AgentFlow, AgentTeam
    import yaml

    broken = tmp_path / "my_tools.py"
    broken.write_text(BROKEN)
    tools_dir = tmp_path / "tools"
    tools_dir.mkdir()
    (tools_dir / "good.py").write_text(GOOD)
    (tools_dir / "bad.py").write_text(BROKEN)
    template = tmp_path / "tea"
    template.mkdir()
    agent = {"name": "brewer", "tools": ["brew_tea"]}
    loaded_tools = []
    if workflow == "team":
        config = {
            "agents": [agent],
            "tasks": [{"agent": "brewer", "description": "Brew tea", "expected_output": "Tea"}],
        }
        monkeypatch.setattr(AgentTeam, "start", lambda team: loaded_tools.extend(team.agents[0].tools))
    else:
        config = {"steps": [{"name": "brew", "agent": agent}]}
        monkeypatch.setattr(AgentFlow, "run", lambda flow: loaded_tools.extend(flow.steps[0]["agent"]["tools"]))
    (template / "TEMPLATE.yaml").write_text(yaml.safe_dump({"name": "tea", "workflow": config}))
    monkeypatch.setattr(sys, "argv", [
        "praisonai", "templates", "run", str(template), "--offline",
        "--tools", str(broken), "--tools-dir", str(tools_dir),
    ])

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        with pytest.raises(SystemExit) as raised:
            main()

    assert raised.value.code == 0
    assert [tool("small") for tool in loaded_tools] == ["ready"]
    assert _warnings_naming(caplog, "my_tools.py")
    assert _warnings_naming(caplog, "bad.py")


def test_missing_tools_file_is_reported(tmp_path: Path, caplog):
    missing = tmp_path / "my_toolz.py"
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        create_tool_registry_with_overrides(
            override_files=[str(missing)], include_defaults=False,
        )
    assert _warnings_naming(caplog, "my_toolz.py"), "a --tools typo must be logged"


def test_broken_template_sources_stay_at_debug(tmp_path, caplog, monkeypatch):
    monkeypatch.setenv("PRAISONAI_ALLOW_TEMPLATE_TOOLS", "true")
    direct = tmp_path / "direct.py"
    direct.write_text(BROKEN)
    source_dir = tmp_path / "sources"
    source_dir.mkdir()
    nested = source_dir / "nested.py"
    nested.write_text(BROKEN)

    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        create_tool_registry_with_overrides(
            tools_sources=[str(direct), str(source_dir)], include_defaults=False,
        )

    for path in (direct, nested):
        assert [
            record.levelno for record in caplog.records
            if record.name == LOGGER and path.name in record.getMessage()
        ] == [logging.DEBUG]


def test_missing_tools_dir_is_reported(tmp_path: Path, caplog):
    missing = tmp_path / "no_such_tools_dir"
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        create_tool_registry_with_overrides(
            override_dirs=[str(missing)], include_defaults=False,
        )
    assert _warnings_naming(caplog, "no_such_tools_dir"), "a --tools-dir typo must be logged"


def test_broken_file_in_default_dir_stays_at_debug(tmp_path: Path, caplog, monkeypatch):
    # The implicit ~/.praison/tools scan is not something the operator asked
    # for on this run, so a stale file there is DEBUG noise, not a warning.
    from praisonai.templates.tool_override import ToolOverrideLoader

    default_dir = tmp_path / "default_tools"
    default_dir.mkdir()
    (default_dir / "good.py").write_text(GOOD)
    (default_dir / "stale.py").write_text(BROKEN)
    monkeypatch.setattr(ToolOverrideLoader, "get_default_tool_dirs", lambda self: [default_dir])
    with caplog.at_level(logging.DEBUG, logger=LOGGER):
        registry = create_tool_registry_with_overrides(include_defaults=True)
    assert "brew_tea" in registry
    assert not _warnings_naming(caplog, "stale.py")
    assert any(
        r.name == LOGGER and r.levelno == logging.DEBUG and "stale.py" in r.getMessage()
        for r in caplog.records
    ), "the skipped default-dir file should still be logged at DEBUG"
